"""Delta: a tensor plus an adapter's change, seen as one tensor (the LoRA family's adapted weight).

The adapter (`owner`) gives the change either as factors — factors() → (A, B, scale, row_mask), the change being
scale * B Aᵀ, its rows masked by row_mask (out, 1) when there is one — or, when factors() gives None, as the dense
tensor delta(). F.linear is computed from the base (by the base's own rule: a Shard or an Int4 base stays as it is)
plus x A Bᵀ: the sum is never made. Any other function sees the dense sum, made above autograd (Representation), so
the adapter's gradient flows there too.
"""
import torch
import torch.nn.functional as F

from .representation import Representation, _dense


class Delta(Representation):
    _inner = ("base",)
    _fields = ("owner",)
    _dense_above = True

    def __new__(cls, base, owner, requires_grad=False):
        t = Representation._wrap(cls, base.shape, base.dtype, base.device, False)
        t.base, t.owner = base, owner
        return t

    def __init__(self, *args, **kwargs):
        pass

    def change(self) -> torch.Tensor:
        """The change alone, dense, in the base's dtype."""
        f = self.owner.factors()
        if f is None:
            return self.owner.delta().to(self.dtype)
        A, B, scale, mask = f
        d = (B @ A.T) * scale
        return (d if mask is None else d * mask).to(self.dtype)

    def dense(self) -> torch.Tensor:
        return _dense(self.base) + self.change()

    def __repr__(self, *, tensor_contents=None):
        return f"Delta(base={self.base!r}, owner={type(self.owner).__name__})"

    def _commutes(self, func, args, kwargs):
        return False


def _delta_linear(input, weight, bias=None):
    output = F.linear(input, weight.base, bias)
    f = weight.owner.factors()
    if f is None:
        return output + F.linear(input, weight.owner.delta().to(input.dtype))
    A, B, scale, mask = f
    low = (input.to(A.dtype) @ A) @ B.T * scale
    if mask is not None:
        low = low * mask.reshape(-1).to(low.dtype)
    return output + low.to(output.dtype)


Delta._rules = {F.linear: _delta_linear}
