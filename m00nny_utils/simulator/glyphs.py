"""Small pictures for the panel of a simulator (util.params glyph): strokes in 0 .. 1, y upward: points, or (points, width, filled,
colour). What several programs draw is here; what only one shows, it draws of these."""
import numpy as np

RED, BLUE, GREY = (0.78, 0.30, 0.24), (0.18, 0.44, 0.66), (0.55, 0.55, 0.58)


def ring(x, y, a, b=None, lean=0.0, turn=2 * np.pi, start=0.0):
    _t = np.linspace(start, start + turn, 40)
    _p = np.stack([a * np.cos(_t), (a if b is None else b) * np.sin(_t)], -1)
    _c, _s = np.cos(lean), np.sin(lean)
    return _p @ [[_c, _s], [-_s, _c]] + [x, y]


def arrow(x0, y0, x1, y1, color=None, width=1.6, head=0.12):
    _v = np.array([x1 - x0, y1 - y0], float)
    _v *= head / max(np.hypot(*_v), 1e-9)
    _side = np.array([-_v[1], _v[0]]) * 0.6
    _tip = np.array([x1, y1])
    return [([[x0, y0], [x1, y1]], width, False, color), ([_tip - _v + _side, _tip, _tip - _v - _side], width, False, color)]




def swirl(x, y, size, color, way=1):
    _t = np.linspace(0, 2.6 * np.pi, 50)
    _r = size * (0.15 + 0.85 * _t / _t[-1])
    _p = np.stack([x + way * _r * np.cos(_t), y + _r * np.sin(_t)], -1)
    return [(_p, 1.7, False, color), *arrow(*_p[-3], *_p[-1], color, 1.7, 0.1)[1:]]



def wind(*rows):
    return [_s for _y in rows for _s in arrow(0.02, _y, 0.24, _y, BLUE, 1.4, 0.08)]


def wave(y, color, size=0.09, start=0.0, end=1.0):
    _x = np.linspace(start, end, 40)
    return (np.stack([_x, y + size * np.sin(4 * np.pi * _x)], -1), 1.5, False, color)



def pen():
    return [([[0.2, 0.2], [0.26, 0.38], [0.72, 0.84], [0.84, 0.72], [0.38, 0.26], [0.2, 0.2]], 1.6), ([[0.26, 0.38], [0.38, 0.26]], 1.6)]


def several(count=3, size=0.09, color=None):
    """Bodies in rows."""
    _at = (np.arange(count) + 0.5) / count
    return [(ring(_x, _y, size), 1, True, color) for _x in _at for _y in _at]


def tool(choice):
    if choice == "select":
        return [([[0.3, 0.9], [0.3, 0.2], [0.46, 0.36], [0.56, 0.12], [0.67, 0.17], [0.57, 0.4], [0.78, 0.42], [0.3, 0.9]], 1, True, None)]
    if choice == "line":
        return [([[0.15, 0.25], [0.85, 0.75]], 6)]
    if choice == "circle":
        return [(ring(0.5, 0.5, 0.3), 1, True, None)]
    if choice == "box":
        return [([[0.2, 0.28], [0.8, 0.28], [0.8, 0.72], [0.2, 0.72]], 1, True, None)]
    if choice == "flow":
        return [(ring(0.42, 0.5, 0.34), 1.2, False, GREY), *arrow(0.2, 0.5, 0.9, 0.5, BLUE, 2.4, 0.18)]
    if choice == "heat":
        return [(ring(0.5, 0.5, 0.34), 1, True, (0.95, 0.72, 0.62)), (ring(0.5, 0.5, 0.18), 1, True, RED)]
    return [([[0.22, 0.22], [0.78, 0.78]], 3, False, RED), ([[0.22, 0.78], [0.78, 0.22]], 3, False, RED)]


def command(name):
    """Of the buttons over everything."""
    if name == "new":
        return [([[0.24, 0.1], [0.24, 0.9], [0.6, 0.9], [0.78, 0.72], [0.78, 0.1], [0.24, 0.1]], 1.4), ([[0.6, 0.9], [0.6, 0.72], [0.78, 0.72]], 1.4)]
    if name == "open":
        return [([[0.1, 0.18], [0.1, 0.8], [0.38, 0.8], [0.46, 0.7], [0.84, 0.7], [0.84, 0.56]], 1.4), ([[0.1, 0.18], [0.26, 0.56], [0.96, 0.56], [0.82, 0.18], [0.1, 0.18]], 1.4)]
    if name == "save":
        return [([[0.14, 0.14], [0.14, 0.86], [0.72, 0.86], [0.86, 0.72], [0.86, 0.14], [0.14, 0.14]], 1.4), ([[0.3, 0.14], [0.3, 0.46], [0.7, 0.46], [0.7, 0.14]], 1.4), ([[0.34, 0.86], [0.34, 0.68], [0.62, 0.68], [0.62, 0.86]], 1.4)]
    if name in ("undo", "redo"):
        _p = ring(0.52, 0.42, 0.3, turn=-1.25 * np.pi, start=np.pi)
        _all = [(_p, 1.7), ([[0.06, 0.62], [0.22, 0.42], [0.42, 0.6]], 1.7)]
        return _all if name == "undo" else [(np.asarray(_l, float) * [-1, 1] + [1, 0], _w) for _l, _w in _all]
    if name == "run":
        return [([[0.26, 0.12], [0.26, 0.88], [0.86, 0.5], [0.26, 0.12]], 1, True, (0.18, 0.55, 0.32))]
    if name == "picture":
        return [([[0.1, 0.16], [0.1, 0.84], [0.9, 0.84], [0.9, 0.16], [0.1, 0.16]], 1.4), ([[0.1, 0.3], [0.36, 0.58], [0.54, 0.4], [0.7, 0.56], [0.9, 0.34]], 1.4), (ring(0.66, 0.7, 0.06), 1.2)]
    if name == "table":
        return [([[0.1, 0.16], [0.1, 0.84], [0.9, 0.84], [0.9, 0.16], [0.1, 0.16]], 1.4), ([[0.1, 0.62], [0.9, 0.62]], 1.4), ([[0.1, 0.39], [0.9, 0.39]], 1.0), ([[0.4, 0.16], [0.4, 0.84]], 1.0)]
    if name == "usual":
        return [([[0.1, 0.14], [0.1, 0.86], [0.9, 0.86], [0.9, 0.14], [0.1, 0.14]], 1.4), ([[0.34, 0.14], [0.34, 0.86]], 1.4), ([[0.34, 0.38], [0.9, 0.38]], 1.4)]
    if name == "place":
        return [([[0.1, 0.4], [0.1, 0.12], [0.9, 0.12], [0.9, 0.4]], 1.5), *arrow(0.5, 0.92, 0.5, 0.34, None, 1.7, 0.2)]
    return pen()
