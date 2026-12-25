"""The attention function the engine puts in a transformers model's place: where the q·k·v product is computed.

A transformers model picks its attention by name (config._attn_implementation) from the AttentionInterface table,
and calls it with the projected query, key and value. META is registered there: with the MetaCache's MetaTensor
keys and values it computes every row at once by their positions (scaled_dot_product_attention; the grouped
heads by enable_gqa, so the keys are not repeated), and otherwise it is the table's sdpa. The model's own steps
around it (projections, norms, rotary, the cache) stay as they are; a model that does not call its attention
through the table is served by the scaled_dot_product_attention rule of MetaTensor, if it calls that, and gets no
batching otherwise.
"""
import torch.nn.functional as F

from ..substitution.meta_tensor import MetaTensor

META = "m00nny_meta"


def meta_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if not isinstance(key, MetaTensor):
        return ALL_ATTENTION_FUNCTIONS["sdpa"](module, query, key, value, attention_mask, dropout=dropout,
                                               scaling=scaling, softcap=softcap, **kwargs)
    if softcap is not None:
        raise NotImplementedError(f"{type(module).__name__}: attention with a logit softcap is not computed on "
                                  "MetaTensors (scaled_dot_product_attention has no softcap)")
    groups = getattr(module, "num_key_value_groups", 1)
    out = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout, scale=scaling,
                                         enable_gqa=groups > 1)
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
