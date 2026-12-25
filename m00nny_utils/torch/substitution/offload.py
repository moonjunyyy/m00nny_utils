"""Offload: a parameter kept in host memory and brought to the device it computes on when a function takes it.

The representation shows the tensor on the device it computes on (its `target`): a module's forward sees the
parameter where it always saw it. What it stores, `host`, is in host memory (pinned where the device can copy
from it asynchronously), and may itself be a representation (an Int4: its codes and scales are what is held and
what is copied). Inside a Shard it is the part a rank holds.

When a function takes it, it is replaced, above everything else, by its form on the target (fetch): the function
then computes as it would on a resident tensor (the inner representation's rules included). The copy comes from
the target's Prefetcher, which records the order in which the offloaded tensors are taken and copies the ones
that follow on a stream of its own while the current one computes. An embedding's lookup is made on the host and
only the rows looked up are copied.

What keeps it as it is, rather than fetching it: what reads its metadata; a move or a cast (to, cuda, cpu, float
...: a module's to() changes its target, or its host's dtype, and it stays offloaded); an in-place op, a *_like
constructor, and any function of Offloads and scalars only (computed on the host: an optimizer's step on the
parameters, their gradients and its states runs there). A function that also takes a tensor on the device fetches
it. Its gradient comes back offloaded: the gradient of a trained parameter is kept on the host.

Nothing here names a device type: the target is any device torch has (an accelerator's streams and events are
torch.Stream / torch.Event); on the CPU the fetch is the host tensor itself.
"""
import threading
import weakref

import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten, tree_map

from ...system.log import Log
from .representation import Representation, aten

log = Log(name="offload")
HOST = torch.device("cpu")


# ── the tensors a tensor or a representation stores ──────────────────────────────────────────────────────────

def _leaves(t):
    if isinstance(t, Representation):
        names, _ = t.__tensor_flatten__()
        return [leaf for n in names for leaf in _leaves(getattr(t, n))]
    return [t]


def _map_leaves(t, fn):
    """The same tensor (or representation) with each stored tensor replaced by fn of it."""
    if isinstance(t, Representation):
        names, fields = t.__tensor_flatten__()
        inner = {n: _map_leaves(getattr(t, n), fn) for n in names}
        return type(t).__tensor_unflatten__(inner, fields, t.shape, t.stride())
    return fn(t)


def nbytes(t) -> int:
    """The bytes a tensor (or a representation) stores."""
    return sum(leaf.numel() * leaf.element_size() for leaf in _leaves(t))


_PIN_WARNED = []


def _pin(t):
    # Pinned, so that the device copies from it asynchronously; where the host cannot pin (no accelerator), as it is.
    try:
        return _map_leaves(t, lambda leaf: leaf if leaf.is_pinned() else leaf.pin_memory())
    except RuntimeError as e:
        if not _PIN_WARNED:
            _PIN_WARNED.append(True)
            log.warning(f"host memory not pinned ({e}): copies to the device are synchronous")
        return t


def _move(t, device):
    return _map_leaves(t, lambda leaf: leaf.to(device, non_blocking=True))


# ── the copies ahead of use ──────────────────────────────────────────────────────────────────────────────────

class Prefetcher:
    """Brings the offloaded tensors of one device ahead of their use.

    The order in which they are taken is recorded as each is first taken. Each take starts the copies of the ones
    that follow it in that order (going round to the first, for the next pass), on a stream of their own, as long
    as the bytes in flight stay within `limit` (None: the next one only). A copy taken waits for its event on the
    current stream. Copies left behind (taken out of order) are dropped.

    hits / misses count the takes found copied / copied at the take."""

    def __init__(self, device, limit=None):
        self.device = torch.device(device)
        self.limit = limit
        self.hits = self.misses = 0
        self._order = []        # weak references to the hosts, in the order first taken
        self._position = {}     # id(host) -> its place in _order
        self._ready = {}        # id(host) -> (weak reference, its form on the device, event, bytes)
        self._in_flight = 0
        self._lock = threading.Lock()
        self._stream = None if self.device.type == "cpu" else torch.Stream(device=self.device)

    def order(self):
        """The hosts in the order recorded (those still alive)."""
        return [h for h in (r() for r in self._order) if h is not None]

    def take(self, host):
        """host's form on the device: the copy made ahead, or one made now."""
        key = id(host)
        with self._lock:
            ref = None
            if key in self._position:
                ref = self._order[self._position[key]]
            if ref is None or ref() is not host:
                self._position[key] = len(self._order)
                self._order.append(weakref.ref(host))
            got = self._ready.pop(key, None)
            if got is not None and got[0]() is not host:
                got = None
            if got is not None:
                self._in_flight -= got[3]
        if got is not None:
            form, event = got[1], got[2]
            if event is not None:
                current = torch.accelerator.current_stream(self.device)
                current.wait_event(event)
                for leaf in _leaves(form):
                    leaf.record_stream(current)  # made on the copy stream, used on this one
            self.hits += 1
        else:
            form = _move(host, self.device)
            self.misses += 1
        self._ahead(key)
        return form

    def _ahead(self, key):
        with self._lock:
            n = len(self._order)
            position = self._position[key]
            window, started = set(), 0
            for step in range(1, n):
                ref = self._order[(position + step) % n]
                host = ref()
                if host is None:
                    continue
                k = id(host)
                if k in self._ready:
                    window.add(k)
                    continue
                size = nbytes(host)
                if (self.limit is None and started) or (self.limit is not None
                                                         and self._in_flight + size > self.limit):
                    break
                window.add(k)
                self._ready[k] = (ref,) + self._copy(host) + (size,)
                self._in_flight += size
                started += 1
            for k in [k for k in self._ready if k not in window]:
                self._in_flight -= self._ready.pop(k)[3]

    def _copy(self, host):
        if self._stream is None:
            return _move(host, self.device), None
        with self._stream:
            form = _move(host, self.device)
            event = torch.Event(device=self.device)
            event.record(self._stream)
        return form, event

    def clear(self):
        """Forget the order and the copies made ahead."""
        with self._lock:
            self._order, self._position, self._ready, self._in_flight = [], {}, {}, 0


_PREFETCHERS = {}
_REGISTRY_LOCK = threading.Lock()


def prefetcher(device) -> Prefetcher:
    """The Prefetcher of a device (made at first use)."""
    device = torch.device(device)
    with _REGISTRY_LOCK:
        if device not in _PREFETCHERS:
            _PREFETCHERS[device] = Prefetcher(device)
        return _PREFETCHERS[device]


def set_prefetch(device, limit):
    """The bytes a device's Prefetcher may hold in flight (None: the next tensor only)."""
    prefetcher(device).limit = limit


# ── the representation ───────────────────────────────────────────────────────────────────────────────────────

# what moves or casts it (it stays offloaded: its target or its host's dtype changes), by name
_KEPT = {"to", "cuda", "cpu", "type", "float", "half", "double", "bfloat16", "int", "long", "short", "char",
         "byte", "bool", "clone", "detach", "pin_memory", "share_memory_", "__deepcopy__", "__reduce_ex__",
         "__setstate__"}


class Offload(Representation):
    """`host` (a tensor or a representation, in host memory) seen on `target`, where it computes."""

    _inner = ("host",)
    _fields = ("target",)
    _above = True

    def __new__(cls, host, target, requires_grad=False):
        target = torch.device(target)
        t = Representation._wrap(cls, host.shape, host.dtype, target, requires_grad)
        t.host, t.target = host, target
        return t

    def __init__(self, *args, **kwargs):
        pass

    @classmethod
    def put(cls, tensor: torch.Tensor, target) -> "Offload":
        """tensor (or a representation) moved to host memory, pinned when the target is not the host."""
        target = torch.device(target)
        host = _map_leaves(tensor.detach(), lambda leaf: leaf.to(HOST))
        if target.type != HOST.type:
            host = _pin(host)
        return cls(host, target)

    def fetch(self):
        """Its form on the target (the Prefetcher's copy)."""
        return prefetcher(self.target).take(self.host)

    def dense(self) -> torch.Tensor:
        x = self.fetch()
        return x.dense() if isinstance(x, Representation) else x

    def seen_above(self):
        if self.requires_grad and torch.is_grad_enabled() and not isinstance(self.host, Representation):
            return _Fetch.apply(self)
        return self.fetch()

    def _above_for(self, func, args, kwargs) -> bool:
        # fetched where the function computes with tensors on the device: a tensor other than an Offload (a 0-dim
        # one on the host is a scalar); what takes only Offloads and scalars is computed on the host (an optimizer's
        # step on the parameters, their gradients and its states)
        name = getattr(func, "__name__", "")
        in_place = (name.endswith("_") and not name.endswith("__")) or name.startswith("__i")
        if in_place or name.endswith("_like") or name in _KEPT:
            return False
        return any(isinstance(x, torch.Tensor) and not isinstance(x, Offload)
                   and (x.dim() != 0 or x.device.type != HOST.type) for x in tree_flatten((args, kwargs))[0])

    def __repr__(self, *, tensor_contents=None):
        return f"Offload(target={self.target}, host={self.host!r})"

    # ── aten: computed on the host ──

    _LAYOUT = {aten.detach.default, aten.alias.default, aten.clone.default, aten._to_copy.default}

    def _commutes(self, func, args, kwargs):
        for x in tree_flatten((args, kwargs))[0]:
            if isinstance(x, Offload):
                if x.target != self.target or (isinstance(x.host, Representation) and func not in self._LAYOUT):
                    return False
            elif isinstance(x, Representation) or (isinstance(x, torch.Tensor) and x.dim() != 0):
                return False
        return True

    @classmethod
    def _map(cls, func, args, kwargs):
        first = next(x for x in tree_flatten((args, kwargs))[0] if isinstance(x, Offload))
        if func is aten._to_copy.default:
            # another device is another target (the host stays where it is); another dtype is the host's
            target = torch.device(kwargs["device"]) if kwargs.get("device") is not None else first.target
            host = first.host if kwargs.get("dtype") is None else first.host.to(dtype=kwargs["dtype"])
            if target.type != HOST.type:
                host = _pin(host)
            return Offload(host, target)
        out = func(*tree_map(lambda x: x.host if isinstance(x, Offload) else x, args),
                   **tree_map(lambda x: x.host if isinstance(x, Offload) else x, kwargs))
        if func._schema.is_mutable:
            return None if out is None else args[0]  # in place: the Offload written into (a _foreach_ op: nothing)
        return tree_map(lambda t: Offload(t, first.target) if isinstance(t, torch.Tensor) else t, out)


class _Fetch(torch.autograd.Function):
    """An offloaded parameter's form on its target, for a function's computation; its gradient comes back to the
    host, offloaded."""

    @staticmethod
    def forward(ctx, offload):
        ctx.target = offload.target
        return offload.fetch().detach()

    @staticmethod
    def backward(ctx, grad):
        return Offload(grad.to(HOST), ctx.target)


def _offload_embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False,
                       sparse=False):
    # The rows looked up on the host, and only they copied; a trained table, or a renormalized one, is fetched.
    plain = (isinstance(weight, Offload) and not isinstance(input, Representation) and max_norm is None
             and not (weight.requires_grad and torch.is_grad_enabled()))
    if not plain:
        above = lambda x: x.seen_above() if isinstance(x, Offload) else x  # noqa: E731
        return F.embedding(above(input), above(weight), padding_idx, max_norm, norm_type, scale_grad_by_freq,
                           sparse)
    rows = F.embedding(input.to(HOST), weight.host, padding_idx, None, norm_type, scale_grad_by_freq, sparse)
    return rows.to(weight.target, non_blocking=True)


Offload._rules = {F.embedding: _offload_embedding}
