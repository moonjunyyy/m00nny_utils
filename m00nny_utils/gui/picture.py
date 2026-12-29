"""Pictures without a window or a display (EGL): for a file, a server, a test."""
import numpy as np

from .native import native


def render_field(values, width, height, magnitude=False, scale=None, phase=0.0):
    """uint8 (height, width, 3), the top row first, of a real or complex field whose first row is the lowest.

    One phase of the oscillation, or with `magnitude` the size. NaN is drawn as solid. scale: the value that takes the
    end of the palette; None: nearly the largest."""
    _pixels = native.render_field(_plain(values), width, height, magnitude, scale or 0.0, phase)
    return np.frombuffer(_pixels, np.uint8).reshape(height, width, 4)[..., :3]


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
