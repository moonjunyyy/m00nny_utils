"""The sum of the cylinder waves that leave many centres, at many places.

    outgoing(places, centres, k, a)         # sum over c, m of a[c, p, m] H_m(k_p |z - c|) e^{i m arg(z - c)}: [p, place]

The work is C++ (csrc/): vector instructions on the processor, or kernels on a card by OpenCL or CUDA. H_m is that of the
first kind. The tables it reads H_0 and H_1 from are made here, with scipy, to the last few of 64 bits.
"""
import functools

import numpy as np

from ..util import devices
from ..util.words import say
from .native import native

_TERMS = 12                                                             # as waves.h has it
_NODES = np.cos(np.pi * (np.arange(_TERMS) + 0.5) / _TERMS)


@functools.cache
def _fit():
    """[power, highest first; node]: from the values at the nodes to the polynomial through them."""
    _ret = np.cos(np.arange(_TERMS)[:, None] * np.arccos(_NODES)) * 2 / _TERMS          # the Chebyshev series
    _ret[0] /= 2
    _powers = np.zeros((_TERMS, _TERMS))
    for _n in range(_TERMS):
        _powers[:_n + 1, _n] = np.polynomial.chebyshev.cheb2poly(np.eye(_TERMS)[_n][:_n + 1])
    return (_powers @ _ret)[::-1]


def _table(k, first, last):
    """h_0 and h_1 of k r, without e^{i k r}, for r from first to last: [k, panel, power, 4]."""
    from scipy.special import hankel1e
    _key = np.array([first, last]).view(np.int64) >> 50                 # four panels to a doubling: the first bits of r
    _begins = (np.arange(_key[0], _key[1] + 1) << 50).view(np.float64)
    _eighth = 2.0 ** np.floor(np.log2(_begins)) / 8
    _r = _begins[:, None] + _eighth[:, None] * (1 + _NODES)
    _h = np.stack([hankel1e(_order, k[:, None, None] * _r) for _order in (0, 1)], axis=-1)
    _h = np.einsum("dn,kpnh->kpdh", _fit(), _h)
    return np.ascontiguousarray(np.stack([_h.real, _h.imag], axis=-1).reshape(*_h.shape[:3], 4))


def outgoing(places, centres, k, a, begin=0.0, cutoff=np.inf, closest=0.0, device=None, single=None, threads=1):
    """places, centres: complex x + iy. k: a number or several, their imaginary parts not below 0. a: [centre, k, order], the
    orders from -M to M (without the axis of k when k is one number, and then what is returned has none either).

    begin: for each centre the radius R its wave begins at. a is then of H_m(k r) e^{-i k R}: waves that die out quickly
    neither run out of the numbers' range nor cost anything where they have fallen by e^-cutoff since R.
    closest: a place nearer to a centre than this counts as so far away; at a centre itself there is no other way.
    device: "cpu", "opencl", "cuda"; None: as util.devices chooses. single: a card counts in 32 bits."""
    _one = np.ndim(k) == 0
    _k = np.atleast_1d(np.asarray(k, complex))
    _z, _c = np.asarray(places, complex).ravel(), np.asarray(centres, complex).ravel()
    _a = np.asarray(a, complex)
    _a = np.ascontiguousarray(_a[:, None] if _one else _a)
    if (_k.imag < 0).any() or not (np.abs(_k) > 0).all():
        raise ValueError("k is not 0, and its imaginary part not below 0")
    if _a.ndim != 3 or _a.shape[:2] != (len(_c), len(_k)) or _a.shape[2] % 2 != 1:
        raise ValueError(f"a is [centre, k, order]: ({len(_c)}, {len(_k)}, an odd number), not {_a.shape}")
    if not len(_z) or not len(_c):
        _ret = np.zeros((len(_k), len(_z)), complex)
        return _ret[0] if _one else _ret
    _at = np.ascontiguousarray(_z).view(np.float64).reshape(-1, 2)
    _from = np.stack([_c.real, _c.imag, np.broadcast_to(np.asarray(begin, float), _c.shape)], axis=1)
    if not (np.isfinite(_at).all() and np.isfinite(_from).all() and np.isfinite(_a).all()):
        raise ValueError("a place, a centre or a coefficient is not finite")
    _low, _high = native.extent(_at, _from, threads)
    _low = max(_low, closest)
    if not _low > 0:
        raise ValueError("a place is at a centre, where the wave has no value: name the closest that counts")
    _numbers = _table(_k, _low, max(_low, _high))
    _inverse = 1 / _k
    _wave = np.stack([_k.real, _k.imag, _inverse.real, _inverse.imag], axis=1)
    _on = devices.choose(say("the sum of waves", "파동의 합"), _a.size * len(_z), 50_000_000, device=device, precision=None if single is None else "single" if single else "double")
    _data = native.outgoing(_at, _from, _wave, _numbers, _a, _low, float(cutoff), _on.device, _on.single, threads)
    _ret = np.frombuffer(_data, complex).reshape(len(_k), len(_z))
    return _ret[0] if _one else _ret
