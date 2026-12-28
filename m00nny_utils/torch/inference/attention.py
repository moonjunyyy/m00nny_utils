"""The attention function the engine puts in a transformers model's place: where the q·k·v product is computed.

A transformers model picks its attention by name (config._attn_implementation) from the AttentionInterface table,
and calls it with the projected query, key and value. META is registered there: with the MetaCache's MetaTensor
keys and values it computes every row at once by their positions, and otherwise it is the table's sdpa. The
model's own steps around it (projections, norms, rotary, the cache) stay as they are; a model that does not call
its attention through the table is served by the scaled_dot_product_attention rule of MetaTensor, if it calls that,
and gets no batching otherwise.

On MetaTensors the product is flex_attention's, with a block mask made from the rows' positions (blocks no query
of a row sees are skipped: a short row's padding is not computed), the grouped heads by enable_gqa (the keys are
not repeated) and a logit softcap as its score_mod. The mask is the one MetaTensor.mask() gives: a query of
position p sees the slots of positions 0 <= k <= p (and k > p - window), and every slot of position PROMPT (a
prompt's slots, fixed at the front of a layer's cache: seen whatever the position and the window). The layers of
one forward that hold the same positions share one block mask. Where torch has no flex_attention, the product is
scaled_dot_product_attention with that mask (no softcap).

META is a torch function: a rule active around the attention module's call (a CallSite's functions, by the name
meta_attention) answers it, as a prompt handler does to put its prefix into the slots of PROMPT.
"""
import torch
import torch.nn.functional as F
from torch.overrides import handle_torch_function, has_torch_function

from ..substitution.meta_tensor import MetaTensor, PROMPT

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # an older torch: scaled_dot_product_attention computes it
    create_block_mask = flex_attention = None

META = "m00nny_meta"

# The last block mask made for each window and device, with the positions and the query positions it was made
# for: the next layer of the same forward, whose MetaTensors hold the same ones (in tensors of its own), reuses it.
_masks = {}


def _block_mask(key):
    positions, queries, window = key.positions, key.queries, key.window
    slot = (window, str(positions.device))
    hit = _masks.get(slot)
    if hit is not None and hit[0].shape == positions.shape and hit[1].shape == queries.shape \
            and torch.equal(hit[0], positions) and torch.equal(hit[1], queries):
        return hit[2]
    k_pos, q_pos = positions.clone(), queries.clone()

    def mask_mod(b, h, q_idx, kv_idx):
        k, q = k_pos[b, kv_idx], q_pos[b, q_idx]
        seen = (k >= 0) & (k <= q)
        if window is not None:
            seen = seen & (k > q - window)
        return seen | (k == PROMPT)

    rows, slots = positions.shape
    mask = create_block_mask(mask_mod, rows, None, queries.shape[1], slots, device=positions.device,
                             _compile=False)
    _masks[slot] = (k_pos, q_pos, mask)
    return mask


def meta_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
    if has_torch_function((query,)):  # a mode around the module's call (a CallSite's rules) may answer it
        return handle_torch_function(meta_attention, (query,), module, query, key, value, attention_mask,
                                     dropout=dropout, scaling=scaling, softcap=softcap, **kwargs)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if not isinstance(key, MetaTensor):
        return ALL_ATTENTION_FUNCTIONS["sdpa"](module, query, key, value, attention_mask, dropout=dropout,
                                               scaling=scaling, softcap=softcap, **kwargs)
    if not isinstance(value, MetaTensor) or (value.positions is not key.positions
                                             and not torch.equal(value.positions, key.positions)):
        raise ValueError(f"{type(module).__name__}: key and value MetaTensors of different slots")
    if dropout and getattr(module, "training", False):
        raise NotImplementedError(f"{type(module).__name__}: dropout in the attention of MetaTensors")
    gqa = getattr(module, "num_key_value_groups", 1) > 1
    if flex_attention is None:
        if softcap is not None:
            raise NotImplementedError(f"{type(module).__name__}: a logit softcap on MetaTensors needs "
                                      "flex_attention (scaled_dot_product_attention has no softcap)")
        out = F.scaled_dot_product_attention(query, key, value, scale=scaling, enable_gqa=gqa)
    else:
        score_mod = None
        if softcap is not None:
            def score_mod(score, b, h, q_idx, kv_idx):
                return softcap * torch.tanh(score / softcap)
        out = flex_attention(query, key.padded, value.padded, score_mod=score_mod, block_mask=_block_mask(key),
                             scale=scaling, enable_gqa=gqa)
    return out.transpose(1, 2).contiguous(), None


def register():
    """META in transformers' AttentionInterface (once), and in its mask table as sdpa's masks: a call without
    MetaTensors (a model run without the engine's cache) is sdpa's, masks included (a sliding layer's too)."""
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if META not in ALL_ATTENTION_FUNCTIONS:
        AttentionInterface.register(META, meta_attention)
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    except ImportError:
        return META
    if META not in ALL_MASK_ATTENTION_FUNCTIONS:
        AttentionMaskInterface.register(META, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    return META


def use(model) -> bool:
    """The model's attention set to META, where it has a transformers config; False where it has none (the
    MetaTensor rule of scaled_dot_product_attention then serves it, if it calls that)."""
    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "_attn_implementation"):
        return False
    name = register()
    try:
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation(name)
        else:
            raise AttributeError
    except Exception:
        for c in {id(c): c for c in (config, getattr(config, "get_text_config", lambda: config)())}.values():
            c._attn_implementation = name
    return getattr(config, "_attn_implementation", None) == name
