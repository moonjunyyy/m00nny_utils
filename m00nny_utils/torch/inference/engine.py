"""The inference engine: each request continues its session from the session's cache, and the requests in hand are
served in turn, one forward call each (a chunk of the tokens not yet in the cache, or the last token sampled).

A request gives the whole token history of its session (as a chat API sends the whole conversation). What of it
the session's cache already holds (the longest common prefix) is not computed again; the rest is. A history that
departs from what the cache holds crops the cache back to where they agree, when the cache can be cropped, or
starts it again.

The model is any module whose forward takes input_ids and its own cache object back and returns logits and the
cache (a transformers causal LM: the keyword is `cache`, or `past_key_values` in older versions; logits_to_keep
is used when the forward has it). The device and the sizes come from the KVStore and the model; build() plans
the device's bytes between the weights (plan_offload) and the caches.
"""
import collections
import inspect
import queue
import threading
from typing import NamedTuple, Optional

import torch

from ...system.log import Log
from .kv import KVStore

log = Log(name="engine")


class Sampling(NamedTuple):
    """temperature 0: the most likely token; else sampled from the softmax at that temperature, within the
    smallest set of tokens whose probability reaches top_p; seed: the request's own generator."""
    temperature: float = 0.0
    top_p: float = 1.0
    seed: Optional[int] = None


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
    forward call (None: all that are pending), so that a long prompt does not hold the others back for long."""

    def __init__(self, model: torch.nn.Module, store: KVStore, prefill_chunk: Optional[int] = None):
        self.model = model.eval()
        self.store = store
        self.device = store.device
        self.prefill_chunk = prefill_chunk
        self._cache_kw, self._keep = _forward_keywords(model)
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

    def close(self):
        self._running = False
        self._incoming.put(None)
        self._thread.join()

    # ── the worker ──

    def _loop(self):
        while self._running:
            self._take(block=not self._active)
            for r in list(self._active):
                self._advance(r)
            self._active = [r for r in self._active if not r._done.is_set()]
            busy = {r.session_id for r in self._active}
            for r in list(self._waiting):
                if r.session_id not in busy:
                    self._waiting.remove(r)
                    self._active.append(r)
                    busy.add(r.session_id)

    def _take(self, block):
        try:
            r = self._incoming.get(block=block)
        except queue.Empty:
            return
        while True:
            if r is not None:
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
        ids = torch.tensor([chunk], device=self.device)
        keywords = {self._cache_kw: s.cache, "use_cache": True}
        if self._keep:
            keywords["logits_to_keep"] = 1
        with torch.inference_mode():
            out = self.model(input_ids=ids, **keywords)
        cache = out.get("cache") if hasattr(out, "get") else None
        s.cache = cache if cache is not None else out.get("past_key_values")
        s.tokens.extend(chunk)
        return out.logits[0, -1]


def build(model_name_or_path: str, directory: str, kv_bytes: int, device=None, budget: Optional[int] = None,
          reserve: int = 0, host_kv_bytes: int = 0, quantize_ids: list[str] = [], quantize_group: int = 32,
          prefill_chunk: Optional[int] = None, config_kwargs: dict = {}, **expressions) -> Engine:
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
    engine = Engine(model, store, prefill_chunk=prefill_chunk)
    engine.plan = plan
    return engine
