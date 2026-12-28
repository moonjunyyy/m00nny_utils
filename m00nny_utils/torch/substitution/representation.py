"""Parameters held in another form: the modules stay as they are, and a parameter's tensor is replaced by a
representation of it.

A representation shows the whole tensor (its shape, dtype and device: a module's own forward sees the tensor it
always saw) and decides how it is stored and how the functions that take it compute. torch.nn.Parameter keeps a
tensor subclass as it is (it detaches it and marks it _is_param), so a representation put in a Parameter is a
parameter: the two are one object.

Three levels, in the order a call meets them:
 - __torch_function__: a representation's rules, by function (F.linear, F.embedding, F.conv1d, F.conv2d). A rule
   sees the whole call (a bias too) and computes it from the stored form. Without a rule the call goes down.
 - __torch_dispatch__: an aten op that commutes with the representation (a Shard's pointwise ops, detach, clone,
   a move to another device) is computed on the inner tensors, and the result has the same representation.
 - anything else is computed on the dense tensor (dense()), with one warning per op; an op that would write into
   a representation that way is refused (the write would land in a temporary).

The representations: Shard (shard.py: one part of one axis among the ranks), Int4 (int4.py: 4-bit codes in groups),
Delta (delta.py: a tensor plus an adapter's change), Offload (offload.py: kept in host memory, brought to the device
that computes). Some are replaced above autograd when a function has no rule for them (_above): one whose value
differs from the parameter it stands on (Delta) by its dense tensor, so that the gradient of what it adds still
flows; an Offload by its form on the device it computes on. The others go down to __torch_dispatch__.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten, tree_map

from ...system.log import Log

log = Log(name="representation")
aten = torch.ops.aten

_WARNED = set()


def _dense(x):
    return x.dense() if isinstance(x, Representation) else x


def _on_dense(func, args, kwargs, why):
    key = (why, getattr(func, "__name__", str(func)))
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(f"{key[1]} on a {why}: computed on its dense tensor")
    return func(*tree_map(_dense, args), **tree_map(_dense, kwargs or {}))


_METADATA = {torch.Tensor.size, torch.Tensor.dim, torch.Tensor.numel, torch.Tensor.stride,
             torch.Tensor.is_floating_point, torch.Tensor.is_complex, torch.Tensor.element_size,
             torch.Tensor.__len__, torch.Tensor.is_contiguous}


def _is_metadata(func) -> bool:
    # what reads a tensor's shape, dtype, device or flags (a property getter, size(), dim() ...), not its values
    return getattr(func, "__name__", None) == "__get__" or func in _METADATA


class Representation(torch.Tensor):
    """The base of the representations. A subclass names its inner tensors (_inner), its other fields (_fields),
    its rules (_rules: function -> rule) and the aten ops that commute with it (_commutes)."""

    _inner: tuple = ()
    _fields: tuple = ()
    _rules: dict = {}
    _above: bool = False  # replaced above autograd (by seen_above()) in a function without a rule

    def seen_above(self) -> torch.Tensor:
        """What a function without a rule sees in its place, when _above: its dense tensor."""
        return self.dense()

    def _above_for(self, func, args, kwargs) -> bool:
        """Whether `func` (called with args, kwargs) sees seen_above() (when _above); otherwise it goes down."""
        return True

    @staticmethod
    def _wrap(cls, shape, dtype, device, requires_grad):
        return torch.Tensor._make_wrapper_subclass(cls, tuple(shape), dtype=dtype, device=device,
                                                   requires_grad=requires_grad)

    def dense(self) -> torch.Tensor:
        raise NotImplementedError

    def _rebuild(self, inner: dict, **changed):
        """The same representation of other inner tensors (and changed fields)."""
        fields = {f: getattr(self, f) for f in self._fields}
        fields.update(changed)
        return type(self)(**inner, **fields)

    def _commutes(self, func, args, kwargs) -> bool:
        return False

    # ── torch ──────────────────────────────────────────────────────────────────

    def __tensor_flatten__(self):
        return list(self._inner), {f: getattr(self, f) for f in self._fields}

    @classmethod
    def __tensor_unflatten__(cls, inner, fields, outer_size, outer_stride):
        return cls(**inner, **fields)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for x in tree_flatten((args, kwargs))[0]:
            if isinstance(x, Representation):
                rule = type(x)._rules.get(func)
                if rule is not None:
                    return rule(*args, **kwargs)
        replaced = lambda x: (isinstance(x, Representation) and x._above  # noqa: E731
                              and x._above_for(func, args, kwargs))
        if not _is_metadata(func) and any(replaced(x) for x in tree_flatten((args, kwargs))[0]):
            # no rule: the function sees what the representation is replaced by, computed here (above autograd) —
            # a value-changing one's dense tensor, so that the gradient of what it adds flows; an offloaded one's
            # form on its device
            above = lambda x: x.seen_above() if replaced(x) else x  # noqa: E731
            return func(*tree_map(above, args), **tree_map(above, kwargs))
        with torch._C.DisableTorchFunctionSubclass():
            out = func(*args, **kwargs)
            if (func is torch.Tensor.to and args and out is args[0]
                    and not (torch.is_grad_enabled() and out.requires_grad)):
                # to() with nothing to change gives the tensor itself. Module._apply swaps a representation with
                # what to() gave (a parameter's grad too), and a tensor is not swapped with itself: outside
                # autograd it gets a new representation of the same inner tensors (a view would hold the first)
                out = out._rebuild({n: getattr(out, n) for n in out._inner})
            return out

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        reps = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, Representation)]
        first = reps[0]
        if all(type(x) is type(first) for x in reps) and first._commutes(func, args, kwargs):
            return type(first)._map(func, args, kwargs)
        if func._schema.is_mutable:
            for i, a in enumerate(func._schema.arguments):
                x = args[i] if i < len(args) else kwargs.get(a.name)
                if a.alias_info is not None and a.alias_info.is_write and isinstance(x, Representation):
                    raise NotImplementedError(f"{func}: writes into a {type(x).__name__}, which it does not commute "
                                              "with (computed on the dense tensor, the write would be lost)")
        return _on_dense(func, args, kwargs, type(first).__name__)

    @classmethod
    def _map(cls, func, args, kwargs):
        raise NotImplementedError
