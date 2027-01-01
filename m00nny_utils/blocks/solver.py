"""Large linear systems whose matrix is a product of matrices made of dense blocks, many of them alike.

    A = Blocks(bank, entries, shape)            # bank: (kinds, height, width); entries: (row, column, kind) of each block
    x, how = solve([A, B], b)                   # x - A B x = b, by GMRES

The work is C++ (csrc/): vector instructions on the processor, or kernels on a card by OpenCL or CUDA. Any number of
solutions may run at once in threads; none holds the GIL.
"""
from dataclasses import dataclass

import numpy as np

from ..util import devices as devices_
from ..util.words import say
from .native import native


class Blocks:
    """A matrix (rows, columns) that is zero but for dense blocks of one size, each a member of `bank`.

    The element (i, j) of a block stands at (row + i row_stride, column + j column_stride); blocks at one place add up.
    A kind that stands in many places is stored once, and multiplied once for many vectors together.
    On a card two blocks must have all their rows in common or none."""

    def __init__(self, bank, entries, shape, row_stride=1, column_stride=1):
        self.shape = tuple(int(_n) for _n in shape)
        self.bank = np.ascontiguousarray(bank, np.complex128)
        self.entries = np.ascontiguousarray(entries, np.intc).reshape(-1, 3)
        self._parts = (*self.shape, int(row_stride), int(column_stride), self.bank, self.entries)

    def __matmul__(self, x):
        return np.frombuffer(native.multiply(self._parts, np.ascontiguousarray(x, np.complex128), 1), np.complex128)


@dataclass(frozen=True)
class How:
    """steps: how often the matrices were applied; left: |b - A x| / |b|, taken in 64 bits whatever did the steps."""
    steps: int
    cycles: int
    left: float
    device: str


def devices():
    """{kind: name} of the cards that can be asked for, beside "cpu"."""
    return {_kind: _name for _kind, _name, *_ in native.devices() if _name}


def solve(factors, b, tolerance=1e-8, device=None, single=None, threads=1, restart=200, cycles=20):
    """x of x - F1 F2 .. x = b, and How it went.

    device: "cpu", "opencl", "cuda"; None: as util.devices chooses. single: the steps in 32-bit numbers, begun
    again from what is left over in 64 bits until the tolerance is met: for cards slow in 64 bits."""
    _on = devices_.choose(say("linear systems", "연립방정식"), len(b), 20_000, device=device, precision=None if single is None else "single" if single else "double")
    _device, single = _on.device, _on.single
    _x, _steps, _cycles, _left = native.solve(tuple(_f._parts for _f in factors), np.ascontiguousarray(b, np.complex128), _device, single,
                                              threads, restart, cycles, tolerance)
    return np.frombuffer(_x, np.complex128), How(_steps, _cycles, _left, _device)
