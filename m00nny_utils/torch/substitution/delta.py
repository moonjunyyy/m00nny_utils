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
    _above = True

    def __new__(cls, base, owner, requires_grad=False):
        t = Representation._wrap(cls, base.shape, base.dtype, base.device, False)
        t.base, t.owner = base, owner
        return t

    def __init__(self, *args, **kwargs):
        pass

    def change(self) -> torch.Tensor:
        """The change alone, dense, in the base's dtype."""
        if _rank_weights(self.owner) is not None:
            raise NotImplementedError(f"{type(self.owner).__name__}: adapters per row have no single dense change")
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


def _rank_weights(owner):
    # (B, rank): each row's weight on each rank of the factors, for an owner whose adapters differ by row
    get = getattr(owner, "rank_weights", None)
    return get() if get is not None else None


def _delta_linear(input, weight, bias=None):
    output = F.linear(input, weight.base, bias)
    f = weight.owner.factors()
    w = _rank_weights(weight.owner)
    if f is None:
        if w is not None:
            raise NotImplementedError(f"{type(weight.owner).__name__}: adapters per row need factors")
        return output + F.linear(input, weight.owner.delta().to(input.dtype))
    A, B, scale, mask = f
    low = input.to(A.dtype) @ A
    if w is not None:
        if low.dim() < 2 or low.shape[0] != w.shape[0]:
            raise ValueError(f"adapters for {w.shape[0]} rows, an input of {tuple(input.shape)}")
        low = low * w.reshape(w.shape[0], *([1] * (low.dim() - 2)), w.shape[1]).to(low.dtype)
    low = low @ B.T * scale
    if mask is not None:
        low = low * mask.reshape(-1).to(low.dtype)
    return output + low.to(output.dtype)


Delta._rules = {F.linear: _delta_linear}
