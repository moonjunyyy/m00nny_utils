"""m00nny_utils.waves against the same sum by scipy, on every device this machine has."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.special import hankel1, hankel1e  # noqa: E402

from m00nny_utils.waves.native import native  # noqa: E402
from m00nny_utils.waves.outgoing import outgoing  # noqa: E402

MOST, BEGIN, CUTOFF = 6, .2, 14
ORDERS = np.arange(-MOST, MOST + 1)
CARDS = {_kind: _name for _kind, _name, *_ in native.devices()}


@pytest.fixture(scope="module")
def case():
    """(places, centres, k, a, the sum): from a wave that goes far to one that dies out at once."""
    _random = np.random.default_rng(0)
    _some = lambda _size, *_shape: _random.uniform(-_size, _size, _shape) + 1j * _random.uniform(-_size, _size, _shape)  # noqa: E731
    _k = np.array([4.1, 2 + .01j, .3 + 3j, .01 + 20j, 1e-3 + .5j])
    _centres, _places = _some(3, 13), _some(9, 700)
    _places = _places[np.abs(_places[:, None] - _centres).min(axis=1) > BEGIN]
    _a = _some(1, 13, 5, 2 * MOST + 1) / hankel1e(ORDERS, _k[:, None] * BEGIN)
    _sum = np.zeros((len(_k), len(_places)), complex)
    for _c, _centre in enumerate(_centres):
        _d = _places - _centre
        _r, _spin = np.abs(_d), np.exp(1j * np.angle(_d)[:, None] * ORDERS)
        for _p, _one in enumerate(_k):
            _sum[_p] += np.where(_one.imag * (_r - BEGIN) < CUTOFF,
                                 (hankel1e(ORDERS, _one * _r[:, None]) * _spin) @ _a[_c, _p] * np.exp(1j * _one * (_r - BEGIN)), 0)
    return _places, _centres, _k, _a, _sum


@pytest.mark.parametrize("device, single, threads, within", [
    ("cpu", False, 1, 1e-12), ("cpu", False, 4, 1e-12), ("opencl", False, 1, 1e-12), ("opencl", True, 1, 1e-4),
    ("cuda", False, 1, 1e-12), ("cuda", True, 1, 1e-4)])
def test_sum(case, device, single, threads, within):
    if device != "cpu" and not CARDS[device]:
        pytest.skip(f"no {device} here")
    _places, _centres, _k, _a, _sum = case
    _got = outgoing(_places, _centres, _k, _a, BEGIN, CUTOFF, device=device, single=single, threads=threads)
    assert (np.abs(_got - _sum).max(axis=1) < within * np.abs(_sum).max(axis=1)).all()


def test_from_very_near_to_very_far():
    _r = np.logspace(-9, 4, 300)
    np.testing.assert_allclose(outgoing(_r, [0], 3., [[0, 1, 0]]), hankel1(0, 3 * _r), rtol=1e-10)
    np.testing.assert_allclose(outgoing(1j * _r, [0], 3., [[0, 0, 1]]), 1j * hankel1(1, 3 * _r), rtol=1e-10)


def test_at_a_centre():
    with pytest.raises(ValueError):
        outgoing([0, 1], [0], 1., [[1]])
    assert np.isclose(outgoing([0, 1], [0], 1., [[1]], closest=1e-3)[0], hankel1(0, 1e-3))


def test_refuses():
    for _k, _a, _more in ((-1j, [[1]], {}), (1., [[1, 2]], {}), (1., [[np.nan]], {}), (1., [[1]], {"device": "tpu"})):
        with pytest.raises(ValueError):
            outgoing([1], [0], _k, _a, **_more)
