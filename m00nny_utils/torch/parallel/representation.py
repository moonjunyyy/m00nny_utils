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

Shard: one part of one dimension, as the sharded modules split it (ceil division, cut at the end, parts may be
empty); its rules compute what ShardedEmbedding / ShardedLinear / ShardedConv1D / ShardedConv2D computed, with the
same collectives (sharded_modules.all_reduce / all_gather). Its inner tensor may itself be a representation.
Int4: 4-bit codes in groups along the last dimension, one scale per group (the native m00nny_utils.quant).
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten, tree_map

from ...system.log import Log
from . import sharded_modules as _collectives  # all_reduce / all_gather, looked up at each call

log = Log(name="representation")
aten = torch.ops.aten

_WARNED = set()


def _quant():
    # The native library's quant module (csrc/quant); imported at use, as the loader imports the reader.
    from ... import quant
    return quant


def _dense(x):
    return x.dense() if isinstance(x, Representation) else x


def _on_dense(func, args, kwargs, why):
    key = (why, getattr(func, "__name__", str(func)))
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(f"{key[1]} on a {why}: computed on its dense tensor")
    return func(*tree_map(_dense, args), **tree_map(_dense, kwargs or {}))


class Representation(torch.Tensor):
    """The base of the representations. A subclass names its inner tensors (_inner), its other fields (_fields),
    its rules (_rules: function -> rule) and the aten ops that commute with it (_commutes)."""

    _inner: tuple = ()
    _fields: tuple = ()
    _rules: dict = {}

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
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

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


# ── Shard ─────────────────────────────────────────────────────────────────────

def _part(shard: int, rank: int, size: int) -> slice:
    return _collectives._part(shard, rank, size)


def shard_part(size: int, rank: int, world: int) -> slice:
    """The part [a, b) of a dimension of `size` that `rank` of `world` holds: shares of ceil(size / world), cut
    at the end (the sharded modules' split)."""
    return _part(size // world + int(size % world != 0), rank, size)


def shard_index(shape, dim: int, rank: int, world: int):
    """The block of a tensor of `shape` that the part holds, as an index of the full tensor (what the loader
    reads): the part's rows for dim 0, else every index of the dimensions before `dim` and the part of `dim`."""
    part = shard_part(shape[dim], rank, world)
    return part if dim == 0 else (slice(None),) * dim + (part,)


class Shard(Representation):
    """The part of dimension `axis` that `rank` of `world` holds, of a tensor of `shape`: `local`, a tensor (or a
    representation) of the part's shape. (`axis`, not `dim`: a tensor's dim() is its number of dimensions.)"""

    _inner = ("local",)
    _fields = ("shape", "axis", "rank", "world")

    def __new__(cls, local, shape, axis, rank, world, requires_grad=False):
        shape = tuple(shape)
        part = shard_part(shape[axis], rank, world)
        want = shape[:axis] + (part.stop - part.start,) + shape[axis + 1:]
        if tuple(local.shape) != want:
            raise ValueError(f"Shard of {shape} on dimension {axis}, part {rank} of {world}: the part has shape "
                             f"{want}, not {tuple(local.shape)}")
        t = Representation._wrap(cls, shape, local.dtype, local.device, requires_grad)
        t.local, t.axis, t.rank, t.world = local, axis, rank, world
        return t

    def __init__(self, *args, **kwargs):
        pass

    @property
    def part(self) -> slice:
        return shard_part(self.shape[self.axis], self.rank, self.world)

    def placement(self):
        return (tuple(self.shape), self.axis, self.rank, self.world)

    def dense(self) -> torch.Tensor:
        """The whole tensor: every part gathered (a collective: every rank has to ask for it)."""
        return torch.cat(_collectives.all_gather(_dense(self.local).contiguous()), dim=self.axis)

    def __repr__(self, *, tensor_contents=None):
        p = self.part
        return (f"Shard(shape={tuple(self.shape)}, axis={self.axis}, part=[{p.start}, {p.stop}) of rank {self.rank} / "
                f"{self.world}, local={self.local!r})")

    _SAME_LAYOUT = {aten.clone.default, aten.detach.default, aten.alias.default, aten.zeros_like.default,
                    aten.ones_like.default, aten.empty_like.default, aten.full_like.default, aten.copy_.default,
                    aten._to_copy.default, aten.fill_.Scalar, aten.zero_.default}

    def _commutes(self, func, args, kwargs):
        # A pointwise op (or one that keeps the layout) of Shards of one placement, with nothing else but scalars.
        if not (func in self._SAME_LAYOUT or torch.Tag.pointwise in func.tags):
            return False
        for x in tree_flatten((args, kwargs))[0]:
            if isinstance(x, Shard):
                if x.placement() != self.placement():
                    return False
            elif isinstance(x, torch.Tensor) and x.dim() != 0:
                return False
        return True

    @classmethod
    def _map(cls, func, args, kwargs):
        first = next(x for x in tree_flatten((args, kwargs))[0] if isinstance(x, Shard))
        local = func(*tree_map(lambda x: x.local if isinstance(x, Shard) else x, args),
                     **tree_map(lambda x: x.local if isinstance(x, Shard) else x, kwargs))
        if func._schema.is_mutable:
            return args[0]  # in place: the Shard written into
        return tree_map(lambda t: Shard(t, first.shape, first.axis, first.rank, first.world)
                        if isinstance(t, torch.Tensor) else t, local)


class _ToLocal(torch.autograd.Function):
    """A Shard's local tensor, for a rule's computation; the gradient comes back as the Shard of the same part."""

    @staticmethod
    def forward(ctx, shard):
        ctx.placement = shard.placement()
        return shard.local.detach()

    @staticmethod
    def backward(ctx, grad):
        shape, dim, rank, world = ctx.placement
        return Shard(grad, shape, dim, rank, world)


def _local(x):
    if not isinstance(x, Shard):
        return x
    return _ToLocal.apply(x) if x.requires_grad and torch.is_grad_enabled() else x.local


def _shard_embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False,
                     sparse=False):
    if not (isinstance(weight, Shard) and weight.axis == 0) or isinstance(input, Representation):
        return _on_dense(F.embedding, (input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq,
                                       sparse), {}, "Shard")
    p = weight.part
    in_range = (input >= p.start) & (input < p.stop)
    index = (input - p.start).masked_fill(in_range.logical_not(), 0)
    if p.stop == p.start:
        # an empty part (more parts than shares of the vocabulary): it adds nothing to the sum
        output = torch.zeros(*input.shape, weight.shape[1], dtype=weight.dtype, device=weight.device)
    else:
        # padding_idx is a row of the whole table; in this part it is that row less the part's first, or none
        local_padding = None
        if padding_idx is not None:
            row = padding_idx if padding_idx >= 0 else padding_idx + weight.shape[0]
            local_padding = row - p.start if p.start <= row < p.stop else None
        output = F.embedding(index, _local(weight), local_padding, max_norm, norm_type, scale_grad_by_freq, sparse)
    output = output.masked_fill(in_range.logical_not().unsqueeze(-1), 0)
    return _collectives.all_reduce(output, op=dist.ReduceOp.SUM)


def _shard_linear(input, weight, bias=None):
    if not isinstance(weight, Shard) or isinstance(input, Representation):
        return _on_dense(F.linear, (input, weight, bias), {}, "Shard")
    p = weight.part
    if weight.axis == 0:
        # the output features are split (weight and bias rows): each part's outputs, gathered
        if isinstance(bias, Shard) and bias.placement()[1:] == (0, weight.rank, weight.world):
            bias = _local(bias)
        elif bias is not None:
            bias = _dense(bias)[p]
        output = F.linear(input, _local(weight), bias)
        return torch.cat(_collectives.all_gather(output), dim=-1)
    # the input features are split: each part gives its share of the products; the bias is added once, to the sum
    output = F.linear(input[..., p], _local(weight))
    output = _collectives.all_reduce(output, op=dist.ReduceOp.SUM)
    return output if bias is None else output + _dense(bias)


def _shard_conv(conv):
    def rule(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if not (isinstance(weight, Shard) and weight.axis == 1) or isinstance(input, Representation):
            return _on_dense(conv, (input, weight, bias, stride, padding, dilation, groups), {}, "Shard")
        if groups != 1:
            raise ValueError(f"a convolution whose input channels are split needs groups == 1 "
                             f"(this one has groups == {groups})")
        p, spatial = weight.part, weight.dim() - 2
        # the channel dimension comes before the spatial ones, with a batch or without
        x = input[(Ellipsis, p) + (slice(None),) * spatial]
        w = _local(weight)
        if p.stop == p.start:
            # an empty part: one channel of zeros, so that it adds zeros of the output's shape to the sum
            x = x.new_zeros(*x.shape[:-spatial - 1], 1, *x.shape[-spatial:])
            w = torch.zeros(w.shape[0], 1, *w.shape[2:], dtype=w.dtype, device=w.device)
        output = conv(x, w, None, stride, padding, dilation, groups)
        output = _collectives.all_reduce(output, op=dist.ReduceOp.SUM)
        return output if bias is None else output + _dense(bias).view(-1, *(1,) * spatial)
    return rule


Shard._rules = {F.embedding: _shard_embedding, F.linear: _shard_linear,
                F.conv1d: _shard_conv(F.conv1d), F.conv2d: _shard_conv(F.conv2d)}


# ── Int4 ──────────────────────────────────────────────────────────────────────

class Int4(Representation):
    """A matrix of `shape` (rows, columns) in 4-bit codes: each `group` columns of a row share one scale.
    codes (rows, columns / 2) uint8, two codes a byte (the even column in the low half); scales (rows,
    columns / group) in `dtype`, the dtype the matrix is seen in. The grid of a group is llama.cpp's Q4_0: with m
    its entry of the largest magnitude, d = m / -8, a code q = clamp(round(x / d) + 8, 0, 15) stands for (q - 8) d.
    The matrix is not trained (requires_grad stays False); the input's gradient flows."""

    _inner = ("codes", "scales")
    _fields = ("group", "shape", "dtype")

    def __new__(cls, codes, scales, group, shape, dtype, requires_grad=False):
        t = Representation._wrap(cls, shape, dtype, codes.device, False)
        t.codes, t.scales, t.group = codes, scales, group
        return t

    def __init__(self, *args, **kwargs):
        pass

    @classmethod
    def quantize(cls, matrix: torch.Tensor, group: int):
        """The matrix in codes and scales (native quantize_int4), seen in its own dtype."""
        codes, scales = _quant().quantize_int4(matrix.detach(), group, scale_dtype=matrix.dtype)
        return cls(codes, scales, group, matrix.shape, matrix.dtype)

    def dense(self) -> torch.Tensor:
        return _quant().dequantize_int4(self.codes, self.scales, self.group, dtype=self.dtype)

    def __repr__(self, *, tensor_contents=None):
        return f"Int4(shape={tuple(self.shape)}, group={self.group}, dtype={self.dtype}, device={self.device})"

    def _commutes(self, func, args, kwargs):
        return func in (aten.detach.default, aten.alias.default, aten.clone.default, aten._to_copy.default) and \
            len([x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]) == 1

    @classmethod
    def _map(cls, func, args, kwargs):
        self = args[0]
        if func is aten._to_copy.default:
            # another device moves the codes and the scales; another dtype is the dtype of the scales (and of
            # the matrix as it is seen): the codes stay
            device, dtype = kwargs.get("device") or self.device, kwargs.get("dtype") or self.dtype
            return self._rebuild({"codes": self.codes.to(device=device),
                                  "scales": self.scales.to(device=device, dtype=dtype)}, dtype=dtype)
        return self._rebuild({"codes": func(self.codes), "scales": func(self.scales)})


class _Int4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias):
        ctx.weight, ctx.bias_shape = weight, None if bias is None else bias.shape
        return _quant().int4_linear(input, weight.codes, weight.scales, weight.group, bias)

    @staticmethod
    def backward(ctx, grad):
        weight = ctx.weight
        grad_input = grad @ weight.dense()
        grad_bias = None
        if ctx.bias_shape is not None and ctx.needs_input_grad[2]:
            grad_bias = grad.reshape(-1, grad.shape[-1]).sum(0)
        return grad_input, None, grad_bias


def _int4_linear(input, weight, bias=None):
    if not isinstance(weight, Int4) or isinstance(input, Representation) or isinstance(bias, Representation):
        return _on_dense(F.linear, (input, weight, bias), {}, "Int4")
    return _Int4Linear.apply(input, weight, bias)


def _int4_embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False,
                    sparse=False):
    if not isinstance(weight, Int4) or isinstance(input, Representation):
        return _on_dense(F.embedding, (input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq,
                                       sparse), {}, "Int4")
    if max_norm is not None:
        raise NotImplementedError("embedding with max_norm renormalizes the table in place; an Int4 table is not "
                                  "written")
    # the rows looked up, and only those, back from their codes (padding_idx and the rest concern the gradient,
    # which the table does not take)
    rows = input.reshape(-1)
    out = _quant().dequantize_int4(weight.codes.index_select(0, rows), weight.scales.index_select(0, rows),
                                   weight.group, dtype=weight.dtype)
    return out.reshape(*input.shape, weight.shape[1])


Int4._rules = {F.linear: _int4_linear, F.embedding: _int4_embedding}
