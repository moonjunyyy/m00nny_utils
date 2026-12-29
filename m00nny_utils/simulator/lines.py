"""Lines over a picture that follow what it shows: [n][5] x0, y0, x1, y1, how dark, as Simulator.outlines gives them."""
import numpy as np


def contours(values, levels, span, dark=0.5):
    """Where values (rows upward, columns) are each of the levels; nothing beside a place that is no number. span: x0, x1, y0, y1."""
    values = np.asarray(values, float)
    _rows, _columns = values.shape
    _x0, _x1, _y0, _y1 = span
    _j, _i = np.meshgrid(np.arange(_rows - 1), np.arange(_columns - 1), indexing="ij")
    _corners = [values[:-1, :-1], values[:-1, 1:], values[1:, 1:], values[1:, :-1]]     # round a cell
    _at = [(0, 0), (1, 0), (1, 1), (0, 1)]
    _whole, _all = np.isfinite(sum(_corners)), []
    for _level in levels:
        _met = _whole & (np.minimum.reduce(_corners) < _level) & (np.maximum.reduce(_corners) >= _level)
        if not _met.any():
            continue
        _v = [_c[_met] - _level for _c in _corners]
        _px, _py = np.full((4, len(_v[0])), np.nan), np.full((4, len(_v[0])), np.nan)
        for _k in range(4):                     # where each side of the cell is crossed
            _a, _b = _v[_k], _v[(_k + 1) % 4]
            _cross = (_a < 0) != (_b < 0)
            _t = _a[_cross] / (_a[_cross] - _b[_cross])
            (_ax, _ay), (_bx, _by) = _at[_k], _at[(_k + 1) % 4]
            _px[_k, _cross], _py[_k, _cross] = _ax + _t * (_bx - _ax), _ay + _t * (_by - _ay)
        _order = np.argsort(np.isnan(_px), axis=0, kind="stable")
        _px, _py = np.take_along_axis(_px, _order, 0) + _i[_met], np.take_along_axis(_py, _order, 0) + _j[_met]
        for _a, _b in ((0, 1), (2, 3)):         # four crossings are two lines
            _ok = np.isfinite(_px[_b])
            _all.append(np.stack([_px[_a][_ok], _py[_a][_ok], _px[_b][_ok], _py[_b][_ok]], -1))
    if not _all:
        return np.zeros((0, 5))
    _all = (np.concatenate(_all) + 0.5) / [_columns, _rows, _columns, _rows] * [_x1 - _x0, _y1 - _y0, _x1 - _x0, _y1 - _y0] + [_x0, _y0, _x0, _y0]
    return np.concatenate([_all, np.full((len(_all), 1), dark)], 1)


def along(points, dark=1.0):
    """A line through points [n][2]."""
    points = np.asarray(points, float)
    return np.concatenate([points[:-1], points[1:], np.full((len(points) - 1, 1), dark)], 1)


def steps(low, high, count=12):
    """Round numbers between: 1, 2 or 5 times a power of ten apart."""
    if not high > low:
        return np.zeros(0)
    _rough = (high - low) / count
    _ten = 10.0 ** np.floor(np.log10(_rough))
    _step = next(_s * _ten for _s in (1, 2, 5, 10) if _s * _ten >= _rough)
    return np.arange(np.ceil(low / _step), np.floor(high / _step) + 1) * _step
