import torch
from typing import Callable, Optional

# Rules on aten ops at the dispatcher, in C++ (csrc/dispatch/dispatch.h; used by torch/substitution/aten.py).

def install() -> None:
    """Register the kernel of aten::scaled_dot_product_attention at every backend's Autograd key and at
    CompositeExplicitAutograd. Without an active rule a call goes straight to the op's own composite."""
    ...

def uninstall() -> None: ...
def installed() -> bool: ...

def set_handler(handler: Optional[Callable[..., torch.Tensor]]) -> None:
    """handler(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa), called (with the GIL) for each
    call made while a rule is active on the thread."""
    ...

def enter() -> None:
    """One more rule active on this thread."""
    ...

def exit_() -> None: ...

def sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Optional[torch.Tensor] = None,
         dropout_p: float = 0.0, is_causal: bool = False, scale: Optional[float] = None,
         enable_gqa: bool = False) -> torch.Tensor:
    """aten::scaled_dot_product_attention's own composite kernel."""
    ...
