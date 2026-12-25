"""MetaTensor: keys (or values) of rows that hold different numbers of tokens, as one padded tensor that carries
each row's facts — the position of every slot, the positions of the queries of this call, the window — so that
the attention computed on it knows which keys each query sees.

The shape is the padded one (B, ..., C, D): dimension 0 the rows, dimension -2 the slots. A slot of position -1
holds nothing; a slot of position PROMPT (-2) is seen by every query, whatever its position and the window (a
prompt's keys: they have no position). What a model does to keys between its cache and its attention (repeat or reshape the heads, make
them contiguous, cast them) keeps the rows and the slots: those ops are computed on the padded tensor and the
facts go along. Anything else (a product over the slots, a transpose) would mix padding into the result, so it is
refused rather than computed on the padding.

scaled_dot_product_attention with MetaTensor keys and values computes all the rows at once, with the mask their
positions give: a query at position p sees the slots of positions 0 <= k <= p (and k > p - window), and every
slot of position PROMPT. The model's own mask, made for rows of one length, is not used.
"""
import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten, tree_map

from .representation import Representation, aten

# The position of a slot every query sees (a prompt's): no position, no window.
PROMPT = -2


class MetaTensor(Representation):
    """`padded` (B, ..., C, D) with `positions` (B, C) the position of each slot (-1: empty, PROMPT: seen by every
    query), `queries` (B, T) the positions of the queries of this call, `window` the attention window (None: all
    earlier positions)."""

    _inner = ("padded", "positions", "queries")
    _fields = ("window",)

    def __new__(cls, padded, positions, queries, window=None, requires_grad=False):
        if padded.dim() < 2 or positions.shape != (padded.shape[0], padded.shape[-2]) \
                or queries.dim() != 2 or queries.shape[0] != padded.shape[0]:
            raise ValueError(f"MetaTensor: padded {tuple(padded.shape)}, positions {tuple(positions.shape)} and "
                             f"queries {tuple(queries.shape)} do not agree on the rows and the slots")
        # the padded tensor's strides too: a reshape decides between a view and a copy by them
        t = torch.Tensor._make_wrapper_subclass(cls, tuple(padded.shape), strides=padded.stride(),
                                                storage_offset=padded.storage_offset(), dtype=padded.dtype,
                                                device=padded.device, requires_grad=False)
        t.padded, t.positions, t.queries, t.window = padded, positions, queries, window
        return t

    def __init__(self, *args, **kwargs):
        pass

    def dense(self) -> torch.Tensor:
        raise NotImplementedError("a MetaTensor has no dense tensor apart from its positions: its padding would be "
                                  "read as keys (computed only by scaled_dot_product_attention)")

    def mask(self, length=None) -> torch.Tensor:
        """(B, 1, T, C): which slots each query sees; T = `length` (the queries of one position packed together:
        a single position for all of them), else this call's queries."""
        q = self.queries
        if length is not None and length != q.shape[1]:
            if q.shape[1] != 1:
                raise ValueError(f"{length} queries for {q.shape[1]} positions")
            q = q.expand(q.shape[0], length)
        k = self.positions[:, None, :]
        seen = (k >= 0) & (k <= q[:, :, None])
        if self.window is not None:
            seen &= k > q[:, :, None] - self.window
        seen |= k == PROMPT
        return seen[:, None]

    def __repr__(self, *, tensor_contents=None):
        return f"MetaTensor(shape={tuple(self.shape)}, window={self.window}, device={self.device})"

    # ── aten: what keeps the rows and the slots ──

    _KEEPS = {aten.view.default, aten._unsafe_view.default, aten.reshape.default, aten._reshape_alias.default,
              aten.expand.default, aten.unsqueeze.default, aten.slice.Tensor, aten.clone.default,
              aten.detach.default, aten.alias.default, aten._to_copy.default}

    def _commutes(self, func, args, kwargs):
        if not (func in self._KEEPS or torch.Tag.pointwise in func.tags):
            return False
        for x in tree_flatten((args, kwargs))[0]:
            if isinstance(x, MetaTensor):
                if x.positions is not self.positions:
                    return False
            elif isinstance(x, torch.Tensor) and x.dim() != 0:
                return False
        return True

    @classmethod
    def _map(cls, func, args, kwargs):
        first = next(x for x in tree_flatten((args, kwargs))[0] if isinstance(x, MetaTensor))
        out = func(*tree_map(lambda x: x.padded if isinstance(x, MetaTensor) else x, args),
                   **tree_map(lambda x: x.padded if isinstance(x, MetaTensor) else x, kwargs))
        if func._schema.is_mutable:
            return None if out is None else args[0]
        rows, slots = first.positions.shape

        def wrap(t):
            if not isinstance(t, torch.Tensor):
                return t
            if t.dim() < 2 or t.shape[0] != rows or t.shape[-2] != slots:
                raise NotImplementedError(f"{func} on a MetaTensor gives {tuple(t.shape)}: its rows ({rows}) or its "
                                          f"slots ({slots}) would not be where they were")
            return MetaTensor(t, first.positions, first.queries, first.window)
        return tree_map(wrap, out)


def _meta_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if not (isinstance(key, MetaTensor) and isinstance(value, MetaTensor)) or isinstance(query, Representation):
        raise NotImplementedError("scaled_dot_product_attention with a MetaTensor needs both key and value as "
                                  "MetaTensors (of one cache layer) and a plain query")
    if key.positions is not value.positions and not torch.equal(key.positions, value.positions):
        raise ValueError("key and value MetaTensors of different slots")
    # attn_mask and is_causal are the model's, for rows of one length: the positions decide instead
    mask = key.mask(query.shape[-2])
    return F.scaled_dot_product_attention(query, key.padded, value.padded, attn_mask=mask, dropout_p=dropout_p,
                                          is_causal=False, scale=scale, enable_gqa=enable_gqa)


MetaTensor._rules = {F.scaled_dot_product_attention: _meta_sdpa}
