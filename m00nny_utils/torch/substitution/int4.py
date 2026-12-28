"""Int4: a matrix in 4-bit codes, groups of columns sharing a scale (the native m00nny_utils.quant, csrc/quant)."""
import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten

from .representation import Representation, _on_dense, aten


def _quant():
    # The native library's quant module (csrc/quant); imported at use, as the loader imports the reader.
    from ... import quant
    return quant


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
