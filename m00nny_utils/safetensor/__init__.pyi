import os
import torch
from typing import Dict, List, Mapping, Optional, Tuple, Union

_Index = Union[int, slice, Tuple[Union[int, slice], ...]]

class Safetensor:
    """One .safetensors file. The header is read when the object is made; tensors are read from the file when
    asked for. The object does not change after that: one object can be read from several threads at once, and a
    read does not hold the GIL."""

    @property
    def path(self) -> str: ...

    def __init__(self, path: Union[str, "os.PathLike[str]"]) -> None: ...

    def keys(self) -> List[str]:
        """The names of the tensors, sorted (the file's "__metadata__" entry is not one)."""
        ...

    def info(self, name: str) -> Dict[str, object]:
        """What the header says of the tensor: "dtype" (the format's name, e.g. "F32"), "shape" (a tuple) and
        "data_offsets" (begin, end; from the start of the file's data section). KeyError if there is no such
        tensor."""
        ...

    def read(self, name: str, index: Optional[_Index] = None, *, dtype: Optional[torch.dtype] = None,
             device: Union[torch.device, str, int, None] = None) -> torch.Tensor:
        """The tensor, or the block of it `index` names as tensor[index] would: an int, a slice of step 1, or a
        tuple of them for the leading dimensions. Only the bytes of the block are read from the file.

        dtype: None keeps the dtype stored in the file. device: None is the CPU; an int is the index of a CUDA
        device.
        """
        ...


def save(path: Union[str, "os.PathLike[str]"], tensors: Mapping[str, torch.Tensor],
         metadata: Optional[Mapping[str, str]] = None) -> None:
    """Writes the tensors as one .safetensors file, which Safetensor (and any reader of the format) reads back: the
    header (keys sorted, "__metadata__" when metadata is given) padded so that the data starts at a multiple of 8,
    then the tensors' bytes, row-major, in the mapping's order. A tensor on another device, or not contiguous, is
    copied to host memory first. The file is written as path + ".part" and renamed onto path once whole. The
    write does not hold the GIL."""
    ...
