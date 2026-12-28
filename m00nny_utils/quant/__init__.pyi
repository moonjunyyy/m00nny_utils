import torch
from typing import Optional, Tuple

# A matrix (rows, columns) as 4-bit codes in groups along its columns (csrc/quant/quant.h):
#   codes  (rows, columns / 2) uint8, two codes a byte, the even column in the low half;
#   scales (rows, columns / group), one a group.
# The grid of a group is llama.cpp's Q4_0: with m the group's entry of the largest magnitude, d = m / -8; an entry x
# is the code q = min(15, floor(x / d + 8.5)) (1 / d taken as 0 when d = 0), which stands for (q - 8) d.

def quantize_int4(W: torch.Tensor, group: int = 32, *, scale_dtype: Optional[torch.dtype] = None
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """(codes, scales) of the floating matrix W; scales in scale_dtype (default: W's dtype). columns % group == 0,
    group even. Runs on W's device."""
    ...

def dequantize_int4(codes: torch.Tensor, scales: torch.Tensor, group: int = 32, *,
                    dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """The matrix (rows, columns) the codes and scales stand for, in dtype (default: the scales' dtype)."""
    ...

def int4_linear(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, group: int = 32,
                bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """x (*, columns) times the matrix transposed, plus bias: (*, rows) in x's dtype. On the CPU the codes are read
    inside the product, accumulated in float32; on another device the matrix is made and multiplied."""
    ...
