"""What stands there as a script, in the way of the input decks of semiconductor simulators: how long the box is along x and along y, which
material is from where to where, and by its name what is done to it.

    size(x=20, y=15)
    region("post", gold, x=(9.5, 10.5), y=(0, 10))
    region("cup", air, x=(9.7, 10.3), y=(9.7, 10), round=0.1)

x is across, y is up, z (where there is one) is away from the eye. What is written later is there in place of what was. The rest is
Python. A program makes its own Deck: WORDS names its methods that a script may call, NAMES what else it knows.
"""
import dataclasses
import itertools
import math
import os
import sys

import numpy as np

from ..util.words import say
from . import vectors

SCRIPT = "<script>"


class DeckError(ValueError):
    pass


def pair(value, what):
    """(from, to), or a length from 0."""
    _v = (0.0, value) if isinstance(value, (int, float, np.number)) else tuple(value)
    try:
        _a, _b = map(float, _v)
    except (TypeError, ValueError):
        raise DeckError(say(f"{what} is (from, to)", f"{what} 는 (어디부터, 어디까지) 입니다")) from None
    if not _b > _a or not math.isfinite(_b - _a):
        raise DeckError(say(f"{what}: {_b:g} does not come after {_a:g}", f"{what}: 끝 {_b:g} 이(가) 처음 {_a:g} 보다 커야 합니다"))
    return _a, _b


def rounded(points, radius, fine=12):
    """The corners of a closed polygon [n][2] as arcs of that radius, or of less where two are too near for it."""
    _p, _all = np.asarray(points, float), []
    if radius <= 0:
        return _p
    for _a, _b, _c in zip(np.roll(_p, 1, 0), _p, np.roll(_p, -1, 0)):
        _in, _out = _b - _a, _c - _b
        _l, _m = np.hypot(*_in), np.hypot(*_out)
        _in, _out = _in / _l, _out / _m
        _turn = math.atan2(_in[0] * _out[1] - _in[1] * _out[0], _in @ _out)
        if abs(_turn) < 1e-9:
            _all.append(_b[None])
            continue
        _cut = min(radius * abs(math.tan(_turn / 2)), 0.499 * _l, 0.499 * _m)
        _r = _cut / abs(math.tan(_turn / 2))
        _start = _b - _cut * _in
        _middle = _start + math.copysign(_r, _turn) * np.array([-_in[1], _in[0]])
        _t = math.atan2(*(_start - _middle)[::-1]) + np.linspace(0, _turn, max(2, math.ceil(fine * abs(_turn) / (math.pi / 2)) + 1))
        _all.append(_middle + _r * np.stack([np.cos(_t), np.sin(_t)], -1))
    return np.concatenate(_all)


@dataclasses.dataclass
class Region:
    """outlines: closed lines [n][2] in the plane x, y (or x, z when it stands up along y); circle: (middle, radius) in place of them.
    along: from, to in the third direction, or None: all of it. round: the least radius on it. line: of the script; where:
    (line, column, last line, last column) of the call. corners: of a polygon, as they were given. tilted: degrees; plain: bounds() before that."""
    name: str
    material: object
    outlines: list
    circle: tuple = None
    along: tuple = None
    stands: bool = False
    round: float = 0.0
    line: int = 0
    where: tuple = None
    corners: np.ndarray = None
    tilted: float = 0.0
    plain: tuple = None

    def flat(self, a, b):
        """How deep in the outlines places are, below 0 outside."""
        if self.circle:
            (_x, _y), _r = self.circle
            return _r - np.hypot(a - _x, b - _y)
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        _near, _odd = np.full(a.shape, np.inf), np.zeros(a.shape, bool)
        for _p in self.outlines:
            for (_ax, _ay), (_bx, _by) in zip(_p, np.roll(_p, -1, 0)):
                _dx, _dy = _bx - _ax, _by - _ay
                _t = np.clip(((a - _ax) * _dx + (b - _ay) * _dy) / max(_dx * _dx + _dy * _dy, 1e-300), 0, 1)
                np.minimum(_near, (a - _ax - _t * _dx) ** 2 + (b - _ay - _t * _dy) ** 2, out=_near)
                if _ay != _by:
                    _odd ^= ((_ay > b) != (_by > b)) & (a < _ax + (b - _ay) / _dy * _dx)
        return np.where(_odd, 1, -1) * np.sqrt(_near)

    def depth(self, x, y, z=None):
        """The same at places in the box."""
        if self.stands:
            _d, _other = self.flat(x, 0.0 if z is None else z), y
        else:
            _d, _other = self.flat(x, y), z
        if self.along is not None and _other is not None:
            _d = np.minimum(_d, np.minimum(_other - self.along[0], self.along[1] - _other))
        return _d

    def bounds(self):
        """(x0, x1, y0, y1, z0, z1); z None where it goes through."""
        if self.circle:
            (_x, _y), _r = self.circle
            _a = _x - _r, _x + _r, _y - _r, _y + _r
        else:
            _p = np.concatenate(self.outlines)
            _a = _p[:, 0].min(), _p[:, 0].max(), _p[:, 1].min(), _p[:, 1].max()
        _c = self.along or (None, None)
        return tuple(None if _v is None else float(_v) for _v in ((*_a[:2], *_c, *_a[2:]) if self.stands else (*_a, *_c)))

    def lines(self, z=None):
        """Its outline in the picture of x and y: closed lines. z: where it is cut; nothing where it does not reach."""
        if self.stands:
            _t, _half = np.linspace(-1, 1, 3), None
            _x0, _x1 = self.bounds()[:2]
            if z is not None:                   # how wide it is there
                _x = np.linspace(_x0, _x1, 401)
                _in = _x[self.flat(_x, z) >= -1e-9 * (_x1 - _x0)]
                if not len(_in):
                    return []
                _x0, _x1 = _in[0], _in[-1]
                if _x1 - _x0 < 1e-9:
                    return []
            _y0, _y1 = self.along
            return [np.array([[_x0, _y0], [_x1, _y0], [_x1, _y1], [_x0, _y1]])]
        if z is not None and self.along is not None and not self.along[0] <= z <= self.along[1]:
            return []
        return self.outlines if not self.circle else [self.ring()]

    def ring(self, count=96):
        (_x, _y), _r = self.circle
        _t = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return np.stack([_x + _r * np.cos(_t), _y + _r * np.sin(_t)], -1)


def shifted(what, dx, dy=None):
    """A script's own (from, to), length, place or points, moved: what the hand writes where it cannot change a number."""
    if dy is None:
        _a, _b = (0.0, what) if isinstance(what, (int, float)) else what
        return _a + dx, _b + dx
    _p = np.asarray(what, float) + [dx, dy]
    return tuple(_p) if _p.ndim == 1 else _p


class Deck:
    """text: the script. After it has run: sizes {"x": (from, to), ..}, regions, in the order they were written."""
    WORDS = ("size", "region", "circle", "polygon", "cylinder", "drawing", "tilt")
    NAMES = {}
    PLAIN = None                                # the material of what is given none; None: one has to be given
    settings, formulas, items = {}, {}, ()      # what the frame of a simulator asks a scene for

    def __init__(self, text="", folder=".", known=()):
        self.text, self.folder, self.known = text, folder, known
        self.sizes, self.regions, self.settings = {}, [], {}
        _names = {"np": np, "math": math, "pi": math.pi, "sin": math.sin, "cos": math.cos, "sqrt": math.sqrt, "__name__": "__script__", "shifted": shifted, **self.NAMES,
                  **{_w: getattr(self, _w) for _w in self.WORDS}}
        try:
            exec(compile(text, SCRIPT, "exec"), _names)     # the user's own code, as if started with python
            self.done()
        except SyntaxError as _error:
            raise DeckError(say(f"line {_error.lineno}: {_error.msg}", f"{_error.lineno}번째 줄: 문법 오류 ({_error.msg})")) from None
        except Exception as _error:             # noqa: BLE001  whatever the script did is told with its line
            _at, _trace = None, _error.__traceback__
            while _trace:
                if _trace.tb_frame.f_code.co_filename == SCRIPT:
                    _at = _trace.tb_lineno
                _trace = _trace.tb_next
            _what = str(_error) if isinstance(_error, ValueError) else f"{type(_error).__name__}: {_error}"
            raise DeckError((say(f"line {_at}: ", f"{_at}번째 줄: ") if _at else "") + _what) from None

    def done(self):
        """After the last line: what is missing may be said or filled in."""

    # ── what a script says ──

    def size(self, x, y, z=None):
        """The box that is shown and reckoned: a length, or (from, to)."""
        self.sizes = {"x": pair(x, "x"), "y": pair(y, "y")} | ({} if z is None else {"z": pair(z, "z")})

    def region(self, name, material=None, x=None, y=None, z=None, round=0.0):
        """From where to where; what is not said is all of the box. round: the radius of its corners."""
        _x, _y = (pair(_v, _n) if _v is not None else self._whole(_n) for _n, _v in (("x", x), ("y", y)))
        _p = np.array([[_x[0], _y[0]], [_x[1], _y[0]], [_x[1], _y[1]], [_x[0], _y[1]]])
        self._add(name, material, [rounded(_p, round)], z, round=round)

    def circle(self, name, material=None, at=(0, 0), diameter=1.0, z=None):
        if not diameter > 0:
            raise DeckError(say("a diameter is above 0", "지름은 0보다 커야 합니다"))
        self._add(name, material, [], z, circle=((float(at[0]), float(at[1])), float(diameter) / 2), round=float(diameter) / 2)

    def polygon(self, name, material=None, points=(), z=None, round=0.0):
        _p = np.asarray(points, float)
        if _p.ndim != 2 or _p.shape[1] != 2 or len(_p) < 3:
            raise DeckError(say("a polygon has three points (x, y) or more", "다각형에는 점 (x, y) 가 셋 이상 있어야 합니다"))
        self._add(name, material, [rounded(_p, round)], z, round=round, corners=_p)

    def cylinder(self, name, material=None, at=(0, 0), diameter=1.0, y=None):
        """One that stands up: at (x, z), from where to where along y."""
        if not diameter > 0:
            raise DeckError(say("a diameter is above 0", "지름은 0보다 커야 합니다"))
        self._add(name, material, [], pair(y, "y") if y is not None else self._whole("y"), circle=((float(at[0]), float(at[1])), float(diameter) / 2), stands=True)

    def drawing(self, name, material=None, file="", x=None, y=None, z=None):
        """What is dark in a picture, or filled in an SVG, laid from where to where; with x alone it keeps its shape."""
        _path = os.path.join(self.folder, os.path.expanduser(file))
        if not os.path.isfile(_path):
            raise DeckError(say(f"there is no file '{file}'", f"'{file}' 파일이 없습니다"))
        _shapes, _wide, _high = vectors.outlines(_path)
        _x = pair(x, "x") if x is not None else self._whole("x")
        _low = 0.0 if y is None else float(y) if isinstance(y, (int, float)) else pair(y, "y")[0]
        _y = pair(y, "y") if isinstance(y, (tuple, list)) else (_low, _low + (_x[1] - _x[0]) * _high / _wide)
        _all = [np.stack([_x[0] + _l[:, 0] / _wide * (_x[1] - _x[0]), _y[1] - _l[:, 1] / _high * (_y[1] - _y[0])], -1) for _lines, _ in _shapes for _l in _lines]
        self._add(name, material, _all, z)

    def tilt(self, name, degrees):
        """Turns what was put there about its middle, against the clock."""
        for _r in self.named(name):
            if _r.stands or _r.circle:
                raise DeckError(say("what is round is not tilted", "둥근 것은 기울일 수 없습니다"))
            _r.plain, _r.tilted = _r.plain or _r.bounds(), _r.tilted + float(degrees)
            _middle, _a = np.array([_r.plain[0] + _r.plain[1], _r.plain[2] + _r.plain[3]]) / 2, math.radians(degrees)
            _r.outlines = [(_l - _middle) @ np.array([[math.cos(_a), math.sin(_a)], [-math.sin(_a), math.cos(_a)]]) + _middle for _l in _r.outlines]

    def _whole(self, axis):
        if axis not in self.sizes:
            raise DeckError(say(f"size(x=.., y=..) comes first, or say {axis}=(from, to)", f"size(x=.., y=..) 를 먼저 쓰거나 {axis}=(어디부터, 어디까지) 를 줍니다"))
        return self.sizes[axis]

    def _add(self, name, material, outlines, along, **more):
        if not isinstance(name, str):
            raise DeckError(say("first comes a name in quotation marks, then the material", '먼저 따옴표로 이름을, 그다음 재료를 씁니다: region("post", gold, x=(1, 2))'))
        if material is None:
            material = self.PLAIN
        self.regions.append(Region(name, self.made_of(material), outlines, along=None if along is None else pair(along, "z"), line=self.here(), where=self.where(), **more))

    def made_of(self, material):
        """What a script gave as a material."""
        if material is None:
            raise DeckError(say("a material is missing", "재료가 빠졌습니다"))
        return material

    def named(self, name):
        _found = [_r for _r in self.regions if _r.name == name]
        if not _found:
            raise DeckError(say(f"there is no region '{name}'; there are ", f"'{name}' 이라는 영역이 없습니다. 있는 것: ") + ", ".join(dict.fromkeys(_r.name for _r in self.regions)))
        return _found

    @staticmethod
    def here():
        """The line of the script that is being run."""
        _frame = sys._getframe(1)
        while _frame and _frame.f_code.co_filename != SCRIPT:
            _frame = _frame.f_back
        return _frame.f_lineno - 1 if _frame else 0

    @staticmethod
    def where():
        """(line, column, last line, last column) of the call of the script that is being run."""
        _frame = sys._getframe(1)
        while _frame and _frame.f_code.co_filename != SCRIPT:
            _frame = _frame.f_back
        if _frame is None:
            return None
        _line, _last, _column, _end = next(itertools.islice(_frame.f_code.co_positions(), _frame.f_lasti // 2, None))
        return _line, _column, _last, _end

    def things(self):
        """All that stands there and can be taken hold of, the uppermost last."""
        return self.regions

    # ── what is drawn on the picture is a line of the script ──

    def code(self, tool, a, b, material=""):
        """The line that a drag from a to b means: a box, a circle, a line as a thin polygon."""
        _taken, _n = {_r.name for _r in self.regions}, 1
        while f"drawn{_n}" in _taken:
            _n += 1
        _side = self.sizes["x"][1] - self.sizes["x"][0]
        _digits = max(0, 3 - math.floor(math.log10(_side)))
        _s = lambda _v: f"{_v:.{_digits}f}".rstrip("0").rstrip(".") if _digits else f"{_v:.0f}"      # noqa: E731
        _material = f", {material}" if material else ""
        _far = float(np.hypot(*(np.subtract(b, a))))
        if _far < 0.01 * _side:
            return None
        if tool == "box":
            (_x0, _x1), (_y0, _y1) = (sorted((float(a[_i]), float(b[_i]))) for _i in (0, 1))
            _least = 0.005 * _side
            return f'region("drawn{_n}"{_material}, x=({_s(_x0)}, {_s(max(_x1, _x0 + _least))}), y=({_s(_y0)}, {_s(max(_y1, _y0 + _least))}))'
        if tool == "circle":
            return f'circle("drawn{_n}"{_material}, at=({_s(a[0])}, {_s(a[1])}), diameter={_s(2 * _far)})'
        if tool == "line":
            _d = np.subtract(b, a) / _far * 0.01 * _side
            _p = [a + [-_d[1], _d[0]], a + [_d[1], -_d[0]], b + [_d[1], -_d[0]], b + [-_d[1], _d[0]]]
            return f'polygon("drawn{_n}"{_material}, points=[{", ".join(f"({_s(_x)}, {_s(_y)})" for _x, _y in _p)}])'
        return None

    def at(self, x, y, *_):
        """The line of the script that put what is at this place, if it stands there alone and not in a loop; None: none."""
        for _r in reversed(self.regions):
            if _r.depth(np.array([float(x)]), np.array([float(y)]))[0] > 0:
                _line = self.text.splitlines()[_r.line]
                return _r.line if _line[:1] not in (" ", "\t", "") and _line.split("#")[0].rstrip().endswith(")") and sum(_o.line == _r.line for _o in self.regions) == 1 else None
        return None
