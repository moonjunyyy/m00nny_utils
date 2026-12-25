"""The inference engine: each request continues its session from the session's cache, and the requests in hand are
served in turn, one forward call each (a chunk of the tokens not yet in the cache, or the last token sampled).

A request gives the whole token history of its session (as a chat API sends the whole conversation). What of it
the session's cache already holds (the longest common prefix) is not computed again; the rest is. A history that
departs from what the cache holds crops the cache back to where they agree, when the cache can be cropped, or
starts it again.

The requests that are decoding (one token to feed each) are served together, one forward call for all of them:
their sessions' caches (MetaCache, cache.py) are stacked into one batch, kept as long as the same requests are
decoding, and given back to the sessions when one leaves or another joins. The rows hold different numbers of
tokens: the cache gives the attention MetaTensors, whose positions mask each row (each row's position is passed
as position_ids). A request feeding more than one token (its prefill) is served alone.

A session may have adapters and a prompt of its own (set_adapter, set_prompt). The adapters are chosen for each
row of every forward call (the model's _LayerLoRA weights: set_rows, the rows of a batch each with its session's),
a session without its own using the model's active ones; the prompt is put into every cache made for the session
(MetaCache's prompt slots), so a cache started again has it too. Either change starts the session's cache again:
its next request computes its history with them.

The model is a module whose forward takes input_ids, position_ids and a transformers Cache back and returns
logits (a transformers causal LM: the keyword is `cache`, or `past_key_values` in older versions; logits_to_keep
is used when the forward has it). Its attention function is replaced (attention.py); a model that computes
attention otherwise than through it, or scaled_dot_product_attention, is not batched. The device and the sizes
come from the KVStore and the model; build() plans the device's bytes between the weights (plan_offload) and the
caches.
"""
import collections
import contextlib
import inspect
import queue
import threading
from typing import NamedTuple, Optional

import torch

from ...system.log import Log
from .cache import MetaCache
from .kv import KVStore, storage_bytes

log = Log(name="engine")


class Sampling(NamedTuple):
    """temperature 0: the most likely token; else sampled from the softmax at that temperature, within the
    smallest set of tokens whose probability reaches top_p; seed: the request's own generator."""
    temperature: float = 0.0
    top_p: float = 1.0
    seed: Optional[int] = None


class Control:
    """A change to a session (its adapters, its prompt), made by the engine's worker between its requests, in
    the order it was submitted among them. wait() returns when it is made (and raises what it raised)."""

    def __init__(self, session_id, change):
        self.session_id, self._change = session_id, change
        self._done = threading.Event()
        self.error = None

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise TimeoutError(f"the change to session {self.session_id!r} is not made yet")
        if self.error is not None:
            raise self.error


def sample(logits: torch.Tensor, sampling: Sampling, generator: Optional[torch.Generator]) -> int:
    logits = logits.float()
    if sampling.temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / sampling.temperature, dim=-1).cpu()
    if sampling.top_p < 1.0:
        sorted_probs, order = probs.sort(descending=True)
        keep = sorted_probs.cumsum(0) - sorted_probs < sampling.top_p  # the first token is always kept
        probs = torch.zeros_like(probs).scatter_(0, order[keep], sorted_probs[keep])
    return int(torch.multinomial(probs, 1, generator=generator))


class Request:
    """One request: iterate it for the tokens as they come; result() waits for all of them."""

    _numbers = iter(range(1, 1 << 62))

    def __init__(self, session_id, tokens, max_new_tokens, sampling, stop):
        self.number = next(Request._numbers)
        self.session_id = session_id
        self.history = list(tokens)
        self.max_new_tokens = max_new_tokens
        self.sampling = sampling
        self.stop = set(stop)
        self.generated: list[int] = []
        self.reused = 0             # tokens of the history the cache already held
        self.error: Optional[BaseException] = None
        self.cancelled = False
        self._out = queue.Queue()
        self._done = threading.Event()
        self._pending: Optional[list[int]] = None
        self._generator = None
        if sampling.seed is not None:
            self._generator = torch.Generator().manual_seed(sampling.seed)

    def __iter__(self):
        while True:
            t = self._out.get()
            if t is None:
                if self.error is not None:
                    raise self.error
                return
            yield t

    def result(self, timeout=None) -> list[int]:
        if not self._done.wait(timeout):
            raise TimeoutError(f"request {self.number} not finished in {timeout} s")
        if self.error is not None:
            raise self.error
        return list(self.generated)

    def cancel(self):
        self.cancelled = True

    def _emit(self, token):
        self.generated.append(token)
        self._out.put(token)

    def _finish(self, error=None):
        self.error = error
        self._out.put(None)
        self._done.set()


def _forward_keywords(model):
    params = inspect.signature(model.forward).parameters
    return ("cache" if "cache" in params else "past_key_values"), ("logits_to_keep" in params)


class Engine:
    """Serves requests on `model` with the sessions' caches in `store`. prefill_chunk: at most this many tokens a
    forward call (None: all that are pending), so that a long prompt does not hold the others back for long.
    max_batch: at most this many decoding requests in one forward call (None: all of them; 1: each alone)."""

    def __init__(self, model: torch.nn.Module, store: KVStore, prefill_chunk: Optional[int] = None,
                 max_batch: Optional[int] = None, loras=None):
        self.model = model.eval()
        self.store = store
        self.device = store.device
        self.prefill_chunk = prefill_chunk
        self.max_batch = max_batch
        self._cache_kw, self._keep = _forward_keywords(model)
        # the attention is the one function replaced (attention.py): the q·k·v product of the rows at once
        from .attention import use as use_meta_attention
        self.meta_attention = use_meta_attention(model)
        self._windows = MetaCache.for_model(model).windows
        # the adapted weights whose adapters are chosen per row (the model's _LayerLoRA, or those given), and each
        # session's own: {"adapter": spec}, {"prompt": {layer: (keys, values)}, "on": ...}
        self._loras = list(loras) if loras is not None else _find_loras(model)
        self._conf: dict = {}
        self._batch: list = []          # the decoding requests whose sessions are in _batch_cache, in its rows
        self._batch_sessions: list = []
        self._batch_cache = None
        self.batches = collections.deque(maxlen=100000)  # the rows of each batched forward call
        self._incoming = queue.Queue()
        self._active: list[Request] = []
        self._waiting: list[Request] = []
        self.trace = collections.deque(maxlen=100000)  # (request number, tokens fed) for each forward call
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="m00nny-engine", daemon=True)
        self._thread.start()

    # ── the interface ──

    def submit(self, session_id, tokens, max_new_tokens: int = 256, sampling: Sampling = Sampling(),
               stop=()) -> Request:
        """A request continuing `session_id` with the whole history `tokens` (token ids)."""
        if not tokens:
            raise ValueError("a request needs at least one token of history")
        r = Request(session_id, tokens, max_new_tokens, sampling, stop)
        self._incoming.put(r)
        return r

    def generate(self, session_id, tokens, max_new_tokens: int = 256, sampling: Sampling = Sampling(),
                 stop=()) -> list[int]:
        return self.submit(session_id, tokens, max_new_tokens, sampling, stop).result()

    def set_adapter(self, session_id, spec) -> Control:
        """The session's adapters from its next request on: an adapter's name, a dict of names and weights (their
        weighted sum), {} for none; None: the model's active ones (_LayerLoRA.set_rows takes one of these a row).
        The session's cache starts again."""
        if spec is not None and not self._loras:
            raise ValueError("the model has no adapted weights (_LayerLoRA) to choose adapters of")

        def change(conf):
            if spec is None:
                conf.pop("adapter", None)
            else:
                conf["adapter"] = spec if isinstance(spec, str) else dict(spec)
        return self._control(session_id, change)

    def set_prompt(self, session_id, prompt, on=None) -> Control:
        """The session's prompt from its next request on: for each layer (a list in layer order, None for a layer
        without, or a dict of layer indices) its keys and values (heads, P, D), or (1, heads, P, D); `on` which of
        its slots are seen (MetaLayer.prompt_on: a bool, P of them, or a dict of layer indices); prompt None: none.
        The session's cache starts again."""
        if prompt is not None:
            items = prompt.items() if isinstance(prompt, dict) else enumerate(prompt)
            prompt = {int(i): (kv[0], kv[1]) for i, kv in items if kv is not None}

        def change(conf):
            if not prompt:
                conf.pop("prompt", None)
                conf.pop("on", None)
            else:
                conf["prompt"], conf["on"] = prompt, on
        return self._control(session_id, change)

    def _control(self, session_id, change) -> Control:
        c = Control(session_id, change)
        self._incoming.put(c)
        return c

    def close(self):
        self._running = False
        self._incoming.put(None)
        self._thread.join()

    # ── the worker ──

    def _loop(self):
        while self._running:
            self._take(block=not self._active)
            for r in self._active:
                if r.cancelled and not r._done.is_set():
                    r._finish()
            live = [r for r in self._active if not r._done.is_set()]
            decoding = [r for r in live if self._decoding(r)]
            batch = decoding[:self.max_batch] if len(decoding) >= 2 and (self.max_batch is None
                                                                         or self.max_batch > 1) else []
            self._compose(batch)
            if batch:
                self._advance_batch(batch)
            in_batch = {id(r) for r in batch}
            for r in live:
                if id(r) not in in_batch:
                    self._advance(r)
            self._active = [r for r in self._active if not r._done.is_set()]
            busy = {r.session_id for r in self._active}
            for r in list(self._waiting):
                if r.session_id not in busy:
                    self._waiting.remove(r)
                    if isinstance(r, Control):
                        self._apply(r)
                    else:
                        self._active.append(r)
                        busy.add(r.session_id)
        self._compose([])

    def _apply(self, c: Control):
        # a change to a session that has no request in hand: its rows given back from the batch, its settings
        # changed, its cache started again
        try:
            if any(s.id == c.session_id for s in self._batch_sessions):
                self._compose([])
            conf = self._conf.setdefault(c.session_id, {})
            c._change(conf)
            if not conf:
                del self._conf[c.session_id]
            self.store.use(c.session_id).reset()
        except BaseException as e:
            c.error = e
        finally:
            c._done.set()

    def _new_cache(self, session_id):
        cache = MetaCache(self._windows)
        conf = self._conf.get(session_id, {})
        if conf.get("prompt"):
            if self._windows is None:
                raise ValueError("a prompt needs the model's layers known (the cache its config describes)")
            on = conf.get("on")
            for i, (keys, values) in conf["prompt"].items():
                cache.set_prompt(i, keys.to(self.device), values.to(self.device),
                                 on.get(i) if isinstance(on, dict) else on)
        return cache

    @contextlib.contextmanager
    def _rows(self, session_ids):
        # the adapters of each row for one forward call: a session's own, the active ones for the others; nothing
        # is set when no session of the call has its own
        confs = [self._conf.get(i, {}) for i in session_ids]
        if not self._loras or not any("adapter" in c for c in confs):
            yield
            return
        specs = [c.get("adapter") for c in confs]
        try:
            for lora in self._loras:
                lora.set_rows(specs)
            yield
        finally:
            for lora in self._loras:
                lora.set_rows(None)

    def _decoding(self, r: Request) -> bool:
        # one token to feed, after the history: its session's cache holds what came before
        if r._pending is None or len(r._pending) != 1:
            return False
        s = self.store.sessions.get(r.session_id)
        return s is not None and bool(s.tokens) and s.cache is not None or (s is not None and r in self._batch)

    def _compose(self, batch):
        """The batch cache holding exactly `batch`'s sessions, in order: the current one given back to its
        sessions and another stacked when they differ."""
        if [id(r) for r in batch] == [id(r) for r in self._batch]:
            return
        if self._batch_cache is not None:
            for s, c in zip(self._batch_sessions, self._batch_cache.unstack()):
                s.cache = c
        self._batch, self._batch_sessions, self._batch_cache = [], [], None
        self.store.extra_bytes = 0
        if batch:
            sessions = [self.store.use(r.session_id) for r in batch]
            self._batch_cache = MetaCache.stack([s.cache for s in sessions])
            for s in sessions:
                s.cache = None  # its rows are in the batch until it is given back
            self._batch, self._batch_sessions = list(batch), sessions
            self.store.extra_bytes = self._batch_bytes()

    def _batch_bytes(self):
        if self._batch_cache is None:
            return 0
        from .kv import _get, _slots
        return storage_bytes([_get(h, k) for h, k in _slots(self._batch_cache)])

    def _advance_batch(self, batch):
        sessions = self._batch_sessions
        for s in sessions:
            self.store.use(s.id)  # used now
        try:
            ids = torch.tensor([[r._pending[0]] for r in batch], device=self.device)
            positions = torch.tensor([[len(s.tokens)] for s in sessions], device=self.device)
            keywords = {self._cache_kw: self._batch_cache, "use_cache": True, "position_ids": positions}
            if self._keep:
                keywords["logits_to_keep"] = 1
            with torch.inference_mode(), self._rows([s.id for s in sessions]):
                out = self.model(input_ids=ids, **keywords)
            self.batches.append(len(batch))
            for i, (r, s) in enumerate(zip(batch, sessions)):
                s.tokens.append(r._pending[0])
                self.trace.append((r.number, 1))
                token = sample(out.logits[i, -1], r.sampling, r._generator)
                if token in r.stop:
                    r._finish()
                    continue
                r._emit(token)
                if len(r.generated) >= r.max_new_tokens:
                    r._finish()
                    continue
                r._pending = [token]
        except BaseException as e:  # the batch's requests fail; their sessions start again
            log.error(f"batch of {len(batch)} requests: {type(e).__name__}: {e}")
            for r, s in zip(batch, sessions):
                s.reset()
                if not r._done.is_set():
                    r._finish(e)
            self._batch, self._batch_sessions, self._batch_cache = [], [], None
        finally:
            self.store.extra_bytes = self._batch_bytes()
            self.store.settle(active=set(sessions))

    def _take(self, block):
        try:
            r = self._incoming.get(block=block)
        except queue.Empty:
            return
        while True:
            if isinstance(r, Control):
                # made after the session's requests in hand (until they end the cache is theirs)
                if any(a.session_id == r.session_id for a in self._active + self._waiting):
                    self._waiting.append(r)
                else:
                    self._apply(r)
            elif r is not None:
                # one request a session at a time: the cache is the session's
                if any(a.session_id == r.session_id for a in self._active):
                    self._waiting.append(r)
                else:
                    self._active.append(r)
            try:
                r = self._incoming.get_nowait()
            except queue.Empty:
                return

    def _advance(self, r: Request):
        if r.cancelled:
            r._finish()
            return
        s = self.store.use(r.session_id)
        try:
            if r._pending is None:
                r._pending = self._begin(r, s)
            n = len(r._pending) if self.prefill_chunk is None else min(self.prefill_chunk, len(r._pending))
            chunk, r._pending = r._pending[:n], r._pending[n:]
            logits = self._forward(s, chunk)
            self.trace.append((r.number, n))
            if r._pending:
                return  # more of the history to feed
            token = sample(logits, r.sampling, r._generator)
            if token in r.stop:
                r._finish()
                return
            r._emit(token)
            if len(r.generated) >= r.max_new_tokens:
                r._finish()
                return
            r._pending = [token]  # its KV is computed with the next call
        except BaseException as e:  # the request fails; the engine goes on
            log.error(f"request {r.number} (session {r.session_id!r}): {type(e).__name__}: {e}")
            s.reset()
            r._finish(e)
        finally:
            self.store.settle(active=s)

    def _begin(self, r: Request, s) -> list[int]:
        """The tokens of the history to feed: those after what the cache holds of it."""
        history = r.history
        common = 0
        for a, b in zip(s.tokens, history):
            if a != b:
                break
            common += 1
        common = min(common, len(history) - 1)  # the last token of the history is fed, for its logits
        if common < len(s.tokens):
            cropped = False
            if s.cache is not None and getattr(s.cache, "is_croppable", False) and common > 0:
                try:
                    s.cache.crop(common - len(s.tokens))  # a negative count: the tokens removed from its end
                    s.tokens, cropped = s.tokens[:common], True
                except (ValueError, RuntimeError, NotImplementedError) as e:
                    log.info(f"session {s.id!r}: its cache is not cropped ({e}); it starts again")
            if not cropped:
                s.reset()
                common = 0
        r.reused = common
        return history[common:]

    def _forward(self, s, chunk) -> torch.Tensor:
        if s.cache is None:
            s.cache = self._new_cache(s.id)
        ids = torch.tensor([chunk], device=self.device)
        keywords = {self._cache_kw: s.cache, "use_cache": True}
        if self._keep:
            keywords["logits_to_keep"] = 1
        with torch.inference_mode(), self._rows([s.id]):
            out = self.model(input_ids=ids, **keywords)
        cache = out.get("cache") if hasattr(out, "get") else None
        s.cache = cache if cache is not None else out.get("past_key_values")
        s.tokens.extend(chunk)
        return out.logits[0, -1]


def _find_loras(model):
    """The model's adapted weights whose adapters can be chosen per row (_LayerLoRA among its modules)."""
    try:
        from ..layer.lora import _LayerLoRA
    except ImportError:
        return []
    return [m for m in model.modules() if isinstance(m, _LayerLoRA)]


def build(model_name_or_path: str, directory: str, kv_bytes: int, device=None, budget: Optional[int] = None,
          reserve: int = 0, host_kv_bytes: int = 0, quantize_ids: list[str] = [], quantize_group: int = 32,
          prefill_chunk: Optional[int] = None, max_batch: Optional[int] = None, config_kwargs: dict = {},
          **expressions) -> Engine:
    """An engine on the transformers causal LM of `model_name_or_path`, the device's bytes planned at run time.

    budget: the bytes the weights and the caches may take on the device (None: what the device has free now, less
    `reserve` for the activations); kv_bytes of them go to the sessions' caches, the rest to the weights, which
    plan_offload fits by offloading the fewest blocks. directory: where pushed-out caches are written.
    quantize_ids, quantize_group and the split expressions: as load_as_sharded_module takes them."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from ..parallel.load_parallel import default_device, load_as_sharded_module
    from ..parallel.meta_device_context import MetaDeviceContext
    from ..parallel.placement import device_memory, plan_offload

    device = default_device() if device is None else torch.device(device)
    if budget is None:
        budget = device_memory(device)[0] - reserve
    config = AutoConfig.from_pretrained(model_name_or_path, **config_kwargs)
    with MetaDeviceContext():
        model = AutoModelForCausalLM.from_config(config)
    plan = plan_offload(model, budget - kv_bytes, quantize_ids=quantize_ids, quantize_group=quantize_group,
                        **expressions)
    log.info(f"weights: {plan.resident} bytes on {device}, {plan.host} in host memory "
             f"({len(plan.offloaded)} blocks); caches: {kv_bytes} bytes")
    model = load_as_sharded_module(model, model_name_or_path, device=device, quantize_ids=quantize_ids,
                                   quantize_group=quantize_group, offload_ids=plan.offload_ids,
                                   prefetch=plan.prefetch, **expressions)
    store = KVStore(device, kv_bytes, directory, host_budget=host_kv_bytes)
    engine = Engine(model, store, prefill_chunk=prefill_chunk, max_batch=max_batch)
    engine.plan = plan
    return engine
