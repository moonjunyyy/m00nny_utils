"""A picture of dots as curves: where its dark parts end, finer than its dots, corners kept, holes too.

    curves = trace("wing.png")                  # each closed: cubic Bezier pieces [n][4][2] in dots, right and down
    save("wing.svg", curves, width, height)
    python -m m00nny_utils.simulator.vectors wing.png wing.svg

The grey of a dot at an edge says how much of it is covered, so the edge is found between the dots; dots that are only black or white are
blurred by half a dot first. An SVG is curves already and is read as it is.
"""
import os
import sys
from functools import lru_cache

import numpy as np

from ..util.words import say
from . import files


def trace(path, near=0.15, corner=50.0):
    """[pieces [n][4][2]] of each outline, holes among them. near: dots that a curve may be off; corner: degrees of a turn that stays sharp."""
    return _traced(os.path.abspath(path), os.path.getmtime(path), near, corner)[0]


def outlines(path, near=0.15, corner=50.0, every=0.75):
    """([(points [n][2], ..), even or odd] of each shape, width, height): right and down, in dots or in the units of an SVG, from 0."""
    if path.lower().endswith(".svg"):
        _found = []
        files._walk(files.ElementTree.parse(path).getroot(), np.eye(3), {"fill": "black", "stroke": "none", "stroke-width": "1", "fill-rule": "nonzero"}, _found)
        if not _found:
            raise ValueError(f"{os.path.basename(path)}: " + say("no shape in it is filled or drawn", "채우거나 그은 도형이 없습니다"))
        _all = np.concatenate([_p for _shape in _found for _p in _shape[0]])
        _low, _side = _all.min(0), np.ptp(_all, axis=0)
        return [([_p - _low for _p in _lines], _parity) for _lines, _parity in _found], float(_side[0]), float(_side[1])
    _curves, _width, _height = _traced(os.path.abspath(path), os.path.getmtime(path), near, corner)
    return [([along(_c, every) for _c in _curves], True)], _width, _height


@lru_cache(32)
def _traced(path, changed, near, corner):
    _ink = files.ink(path)
    _plain = _black_or_white(_ink)
    _loops = [_l for _l in loops(_eased(_ink) if _plain else _ink) if abs(_area(_l)) > 1.0]
    if not _loops:
        raise ValueError(f"{os.path.basename(path)}: " + say("nothing in it is dark; what is dark becomes a wall", "어두운 곳이 없습니다. 어두운 곳이 벽이 됩니다"))
    return [fit(_l, near, corner + 20 * _plain, 1.5 if _plain else 0.0) for _l in _loops], _ink.shape[1], _ink.shape[0]


def _black_or_white(ink):
    """Its edges have no grey."""
    return bool(((ink > 0.02) & (ink < 0.98)).sum() < 0.1 * (np.abs(np.diff(ink, axis=0)) > 0.5).sum())


def _eased(ink):
    """Blurred by half a dot."""
    _w = np.exp(-0.5 * (np.arange(-2, 3) / 0.5) ** 2)
    _w /= _w.sum()
    _p = np.pad(ink, 2)
    _p = sum(_a * np.roll(_p, _i, 0) for _i, _a in zip(range(-2, 3), _w))
    return sum(_a * np.roll(_p, _i, 1) for _i, _a in zip(range(-2, 3), _w))[2:-2, 2:-2]


def _area(p):
    return float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()) / 2


def loops(ink, level=0.5):
    """[[n][2]] right and down in dots: the closed lines where `ink` [height][width], a number at the middle of each dot, is `level`."""
    _v = np.pad(np.asarray(ink, float), 1) - level
    _v[_v == 0] = 1e-12
    _in = _v > 0
    _a, _b, _c, _d = _in[:-1, :-1], _in[:-1, 1:], _in[1:, 1:], _in[1:, :-1]
    _mixed = np.argwhere(~((_a == _b) & (_b == _c) & (_c == _d)))
    _next = {}
    for _y, _x in _mixed.tolist():
        _q = [(_y, _x), (_y, _x + 1), (_y + 1, _x + 1), (_y + 1, _x)]      # round the square
        _s = [bool(_in[_p]) for _p in _q]
        _sides = [(_q[_i], _q[(_i + 1) % 4]) for _i in range(4)]
        _out = [_i for _i in range(4) if _s[_i] and not _s[(_i + 1) % 4]]   # the line leaves the dark there ..
        _back = [_i for _i in range(4) if not _s[_i] and _s[(_i + 1) % 4]]  # .. and comes to it
        if len(_out) == 2 and sum(_v[_p] for _p in _q) < 0:                 # a saddle: the dark corners are apart
            _pairs = [(_i, (_i - 1) % 4) for _i in _out]
        elif len(_out) == 2:
            _pairs = [(_i, (_i + 1) % 4) for _i in _out]
        else:
            _pairs = [(_out[0], _back[0])]
        for _i, _j in _pairs:
            _next[tuple(sorted(_sides[_i]))] = tuple(sorted(_sides[_j]))
    _all = []
    while _next:
        _here = next(iter(_next))
        _line = []
        while _here in _next:
            _line.append(_here)
            _here = _next.pop(_here)
        _p, _q = np.array([_e[0] for _e in _line]), np.array([_e[1] for _e in _line])
        _vp, _vq = _v[_p[:, 0], _p[:, 1]], _v[_q[:, 0], _q[:, 1]]
        _at = _p + (_vp / (_vp - _vq))[:, None] * (_q - _p)
        _all.append(_at[:, ::-1] - 0.5)         # the pad is a dot, and the middle of a dot is half a dot in
    return _all


# ── curves through them (after Schneider, An algorithm for automatically fitting digitized curves, 1990) ──

def fit(points, near=0.15, corner=50.0, ease=0.0):
    """Cubic pieces [n][4][2] once round, each within `near` of the points. ease: how far along the line steps are evened out first."""
    _p = np.asarray(points, float)
    _step = np.hypot(*(np.roll(_p, -1, 0) - _p).T)
    _p = _p[_step > 1e-6]
    _sharp = _corners(_p, corner)
    if not len(_sharp):
        _sharp = np.array([0])
    _p, _sharp = np.roll(_p, -_sharp[0], 0), _sharp - _sharp[0]
    _round = len(_sharp) == 1 and not _corners(_p, corner).size
    _parts = [np.roll(_p, -_a, 0)[:(_b - _a - 1) % len(_p) + 2] for _a, _b in zip(_sharp, [*_sharp[1:], len(_p)])]
    _parts = [np.concatenate([_q, _p[:1]]) if len(_q) == len(_p) else _q for _q in _parts]
    if not _round:
        _parts = _met([_even(_q, ease) for _q in _parts])
    elif ease:
        _q = np.concatenate([_p, _p[:1]])
        _t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(_q, axis=0).T))])
        _m = max(8, int(_t[-1] / 0.5))
        _q = np.stack([np.interp(np.arange(_m) * _t[-1] / _m, _t, _q[:, _i]) for _i in (0, 1)], -1)
        _w = np.exp(-2 * (np.pi * np.arange(_m // 2 + 1) * ease / _t[-1]) ** 2)[:, None]
        _q = np.fft.irfft(np.fft.rfft(_q, axis=0) * _w * (2 - _w), _m, axis=0)      # twice, so that a small circle does not shrink
        _parts = [np.concatenate([_q, _q[:1]])]
    _p = _parts[0]
    _all = []
    for _part in _parts:
        if len(_part) < 2:
            continue
        _first, _last = _toward(_part), _toward(_part[::-1])
        if _round:                              # it goes on through where it was begun
            _through = _unit(_toward(_p) - _toward(_p[::-1]))
            _first, _last = _through, -_through
        _all += _pieces(_part, _first, _last, near, 0.45 if ease else near)
    return np.array(_all)


def _even(p, ease):
    """The same line without its small steps; its ends stay."""
    if not ease or len(p) < 5:
        return p
    _t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    _m = max(4, int(_t[-1] / 0.5))
    _u = np.linspace(0, _t[-1], _m + 1)
    _q = np.stack([np.interp(_u, _t, p[:, _i]) for _i in (0, 1)], -1)
    _n = min(int(3 * ease / 0.5), _m)
    _w = np.exp(-0.5 * (np.arange(-_n, _n + 1) * _t[-1] / _m / ease) ** 2)

    def smooth(q):
        _long = np.concatenate([2 * q[0] - q[_n:0:-1], q, 2 * q[-1] - q[-2:-_n - 2:-1]])     # turned about its ends
        return np.stack([np.convolve(_long[:, _i], _w / _w.sum(), "valid") for _i in (0, 1)], -1)
    _s = smooth(_q)
    return _s + smooth(_q - _s)                 # twice, so that a bend does not shrink


def _met(parts):
    """The dots cut the point of a corner off: its two sides go on until they meet."""
    _parts, _count = [_p.copy() for _p in parts], len(parts)
    for _i in range(_count):
        _a, _b = _parts[_i - 1], _parts[_i]
        _tip = _b[0].copy()
        _near = lambda _p: _p[(np.hypot(*(_p - _tip).T) > 1.0) & (np.hypot(*(_p - _tip).T) < 4.0)]      # noqa: B023, E731
        _p, _q = _near(_a[len(_a) // 2:]), _near(_b[:len(_b) // 2 + 1])
        if min(len(_p), len(_q)) < 2:
            continue
        (_m1, _v1), (_m2, _v2) = ((_s.mean(0), np.linalg.svd(_s - _s.mean(0))[2][0]) for _s in (_p, _q))
        _det = _v1[0] * _v2[1] - _v1[1] * _v2[0]
        if abs(_det) < 0.3:
            continue
        _d = _m2 - _m1
        _x = _m1 + _v1 * (_d[0] * _v2[1] - _d[1] * _v2[0]) / _det
        if np.hypot(*(_x - _tip)) > 1.5:
            continue
        _keep = lambda _p: np.hypot(*(_p - _tip).T) > 1.0                   # noqa: B023, E731
        _parts[_i - 1] = np.concatenate([_a[:-1][_keep(_a[:-1])], [_x]])
        _b = _parts[_i]                         # the same as _a where there is one corner alone
        _parts[_i] = np.concatenate([[_x], _b[1:][_keep(_b[1:]) | (np.arange(1, len(_b)) == len(_b) - 1)]])
    return _parts


def _unit(v):
    return v / max(float(np.hypot(*v)), 1e-12)


def _toward(p, far=4.0):
    """Which way a line begins: to the mean of its points this near."""
    _d = np.hypot(*(p - p[0]).T)
    _n = max(2, int(np.argmax(_d > far)) if (_d > far).any() else len(p))
    return _unit(p[1:_n].mean(0) - p[0])


def _corners(p, degrees, reach=3.0):
    """Where the way there and the way on from it, each `reach` dots long, turn by more: the sharpest of those near each other."""
    _s = np.concatenate([[0], np.cumsum(np.hypot(*(np.roll(p, -1, 0) - p).T))])
    _all, _s = _s[-1], _s[:-1]
    if _all < 4 * reach:
        return np.zeros(0, int)
    _at = lambda _t: np.stack([np.interp(_t % _all, np.append(_s, _all), np.append(p[:, _i], p[0, _i])) for _i in (0, 1)], -1)    # noqa: E731
    _way = lambda _a, _b: _at(_b) - _at(_a)     # noqa: E731
    _to, _on = _way(_s - reach - 0.8, _s - 0.8), _way(_s + 0.8, _s + reach + 0.8)       # not the dots of the corner itself, which are cut
    _turn = np.abs(np.degrees(np.arctan2(_to[:, 0] * _on[:, 1] - _to[:, 1] * _on[:, 0], (_to * _on).sum(1))))
    # a bend that is round turns as much over twice the way; a corner does not
    _wide_to, _wide_on = _way(_s - 2 * reach - 0.8, _s - reach - 0.8), _way(_s + reach + 0.8, _s + 2 * reach + 0.8)
    _wide = np.abs(np.degrees(np.arctan2(_wide_to[:, 0] * _wide_on[:, 1] - _wide_to[:, 1] * _wide_on[:, 0], (_wide_to * _wide_on).sum(1))))
    _found = []
    for _i in np.argsort(-_turn):
        if _turn[_i] < degrees:
            break
        if _wide[_i] > 1.6 * _turn[_i]:
            continue
        if all(min(abs(_s[_i] - _s[_j]), _all - abs(_s[_i] - _s[_j])) > reach for _j in _found):
            _found.append(_i)
    return np.array(sorted(_found), int)


def _pieces(p, first, last, near, straight=0.0):
    _d = _unit(p[-1] - p[0])
    if straight and np.hypot(*(p[-1] - p[0])) > 2 and np.abs((p[:, 0] - p[0, 0]) * _d[1] - (p[:, 1] - p[0, 1]) * _d[0]).max() < straight:
        _far = p[-1] - p[0]                     # straight
        return [np.array([p[0], p[0] + _far / 3, p[0] + 2 * _far / 3, p[-1]])]
    if len(p) == 2:
        _d = np.hypot(*(p[1] - p[0])) / 3
        return [np.array([p[0], p[0] + _d * first, p[1] + _d * last, p[1]])]
    _t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    _t /= _t[-1]
    for _ in range(8):
        _c = _piece(p, _t, first, last)
        _off = np.hypot(*(_on(_c, _t) - p).T)
        _worst = int(_off.argmax())
        if _off[_worst] < near:
            return [_c]
        if _off[_worst] > 16 * near:
            break
        _d1, _d2 = 3 * np.diff(_c, axis=0), 6 * np.diff(_c, 2, axis=0)      # each point to where the curve is nearest to it
        _u = _t[:, None]
        _v = (1 - _u) ** 2 * _d1[0] + 2 * (1 - _u) * _u * _d1[1] + _u**2 * _d1[2]
        _w = (1 - _u) * _d2[0] + _u * _d2[1]
        _r = _on(_c, _t) - p
        _below = (_v**2).sum(1) + (_r * _w).sum(1)
        _t = np.clip(_t - np.where(np.abs(_below) > 1e-12, (_r * _v).sum(1) / np.where(np.abs(_below) > 1e-12, _below, 1), 0), 0, 1)
        _t = np.maximum.accumulate(_t)
    _worst = min(max(_worst, 1), len(p) - 2)
    _middle = _unit(_toward(p[_worst:]) - _toward(p[:_worst + 1][::-1]))
    return _pieces(p[:_worst + 1], first, -_middle, near) + _pieces(p[_worst:], _middle, last, near)


def _on(c, t):
    _u = np.asarray(t)[:, None]
    return (1 - _u) ** 3 * c[0] + 3 * (1 - _u) ** 2 * _u * c[1] + 3 * (1 - _u) * _u**2 * c[2] + _u**3 * c[3]


def _piece(p, t, first, last):
    _b1, _b2 = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t**2
    _a1, _a2 = _b1[:, None] * first, _b2[:, None] * last
    _rest = p - ((1 - t) ** 3 + _b1)[:, None] * p[0] - (t**3 + _b2)[:, None] * p[-1]
    _m = np.array([[(_a1 * _a1).sum(), (_a1 * _a2).sum()], [(_a1 * _a2).sum(), (_a2 * _a2).sum()]])
    _far = float(np.hypot(*(p[-1] - p[0])))
    _det = np.linalg.det(_m)
    _l = np.linalg.solve(_m, [(_a1 * _rest).sum(), (_a2 * _rest).sum()]) if abs(_det) > 1e-12 else np.zeros(2)
    if min(_l) < 1e-3 * _far:
        _l = np.full(2, _far / 3)
    return np.array([p[0], p[0] + _l[0] * first, p[-1] + _l[1] * last, p[-1]])


def along(pieces, every=0.75):
    """[n][2] points on the curve, about so far apart."""
    _all = []
    for _c in pieces:
        _n = max(1, int(np.ceil(np.hypot(*np.diff(_c, axis=0).T).sum() / every)))
        _straight = max(abs(float(np.cross(np.append(_c[_i] - _c[0], 0), np.append(_unit(_c[3] - _c[0]), 0))[2])) for _i in (1, 2)) < 0.02
        _all.append(_on(_c, np.arange(1 if _straight else _n) / (1 if _straight else _n)))
    return np.concatenate(_all)


# ── files ──

def save(path, curves, width, height):
    """An SVG of them: one path, filled where an odd number of them is round it."""
    _n = lambda _p: ",".join(f"{_v:.3f}".rstrip("0").rstrip(".") for _v in _p)     # noqa: E731
    _d = " ".join(f"M{_n(_c[0][0])} " + " ".join("C" + " ".join(_n(_p) for _p in _q[1:]) for _q in _c) + "Z" for _c in curves)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n<path fill-rule="evenodd" d="{_d}"/>\n</svg>\n')


def marks(path, fine=files.FINE):
    """As files.marks, of the curves: dots much finer than those of a small picture, and its width / height."""
    if path.lower().endswith(".svg"):
        return files.marks(path)
    _shapes, _width, _height = outlines(path)
    _lines = _shapes[0][0]
    _scale = max(1.0, fine / max(_width, _height))
    _w, _h = round(_width * _scale), round(_height * _scale)
    _starts = np.cumsum([0] + [len(_p) for _p in _lines[:-1]]).astype(np.int32)
    _points = np.ascontiguousarray(np.concatenate(_lines) * _scale, np.float64)
    return np.frombuffer(files.native.fill(_points, _starts, _w, _h, True), np.uint8).reshape(_h, _w), _width / _height


def main(argv=None):
    _words = list(sys.argv[1:] if argv is None else argv)
    if len(_words) != 2 or not _words[1].lower().endswith(".svg"):
        print(say("usage: python -m m00nny_utils.simulator.vectors picture.png curves.svg", "쓰는 법: python -m m00nny_utils.simulator.vectors 그림.png 곡선.svg"), file=sys.stderr)
        return 2
    try:
        _curves, _width, _height = _traced(os.path.abspath(_words[0]), os.path.getmtime(_words[0]), 0.15, 50.0)
        save(_words[1], _curves, _width, _height)
    except (OSError, ValueError) as _error:
        print(_error, file=sys.stderr)
        return 2
    print(say(f"{len(_curves)} outlines, {sum(map(len, _curves))} curves", f"윤곽 {len(_curves)}개, 곡선 {sum(map(len, _curves))}개"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
