"""Pictures without a window or a display (EGL): for a file, a server, a test."""
import numpy as np

from .native import native


def render_field(values, width, height, magnitude=False, scale=None, phase=0.0, colors=()):
    """uint8 (height, width, 3), the top row first, of a real or complex field whose first row is the lowest.

    One phase of the oscillation, or with `magnitude` the size. NaN is drawn as solid. scale: the value that takes the
    end of the palette; None: nearly the largest. colors: r, g, b of nine, from low to high; none: the usual ones."""
    _pixels = native.render_field(_plain(values), width, height, magnitude, scale or 0.0, phase, np.ascontiguousarray(colors, np.float64) if len(colors) else None)
    return np.frombuffer(_pixels, np.uint8).reshape(height, width, 4)[..., :3]


def draw_lines(pixels, lines, span, width=1.6):
    """The same picture with dark lines over it, [n][5] x0, y0, x1, y1, how dark; span: x0, x1, y0, y1 of the picture."""
    _high, _wide = pixels.shape[:2]
    _x0, _x1, _y0, _y1 = span
    _dark = np.zeros((_high, _wide), np.float32)
    for _ax, _ay, _bx, _by, _much in np.asarray(lines, float):
        _p = np.array([(_ax - _x0) / (_x1 - _x0) * _wide, (_y1 - _ay) / (_y1 - _y0) * _high])
        _q = np.array([(_bx - _x0) / (_x1 - _x0) * _wide, (_y1 - _by) / (_y1 - _y0) * _high])
        _low, _top = np.floor(np.minimum(_p, _q) - width - 1).astype(int), np.ceil(np.maximum(_p, _q) + width + 1).astype(int)
        (_i0, _j0), (_i1, _j1) = np.clip(_low, 0, (_wide, _high)), np.clip(_top, 0, (_wide, _high))
        if _i0 >= _i1 or _j0 >= _j1:
            continue
        _x, _y = np.arange(_i0, _i1) + 0.5 - _p[0], np.arange(_j0, _j1)[:, None] + 0.5 - _p[1]
        _d = _q - _p
        _t = np.clip((_x * _d[0] + _y * _d[1]) / max(float(_d @ _d), 1e-12), 0, 1)
        _far = np.hypot(_x - _t * _d[0], _y - _t * _d[1])
        _part = _dark[_j0:_j1, _i0:_i1]
        np.maximum(_part, _much * np.clip(width / 2 + 0.5 - _far, 0, 1), out=_part)
    return (pixels * (1 - _dark[..., None])).astype(np.uint8)


def render_curves(curves, width, height):
    """uint8 (height, width, 4), premultiplied, of the lines of (x, y, name) curves, whose frame fills the picture."""
    _pixels = native.render_curves(plain_curves(curves), width, height)
    return np.frombuffer(_pixels, np.uint8).reshape(height, width, 4)


def _plain(values):
    _values = np.asarray(values)
    return np.ascontiguousarray(_values, _values.dtype if _values.dtype in (np.float32, np.float64, np.complex64, np.complex128)
                                else np.result_type(_values.dtype, np.float64))


def plain_curves(curves):
    return [(np.ascontiguousarray(_x, np.float64), np.ascontiguousarray(_y, np.float64), _name) for _x, _y, _name in curves]
