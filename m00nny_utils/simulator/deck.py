"""What stands there as a script, in the way of the input decks of semiconductor simulators: how long the box is along x and along y, which
material is from where to where, and by its name what is done to it.

    size(x=20, y=15)
    region("post", gold, x=(9.5, 10.5), y=(0, 10))
    region("cup", air, x=(9.7, 10.3), y=(9.7, 10), round=0.1)

x is across, y is up, z (where there is one) is away from the eye. What is written later is there in place of what was. The rest is
Python. A program makes its own Deck: WORDS names its methods that a script may call, NAMES what else it knows.
"""
import dataclasses
import functools
import itertools
import math
import os
import sys

import numpy as np

from ..util import devices
from ..util.words import say
from . import vectors
from .action import Action
from .help import Help
from .look import rest
from .modules import Library, text_of
from .sweep import Sweep, Wanted, through
from .parts import living

SCRIPT = "<script>"


class DeckError(ValueError):
    """at: (the path of the file, or None for the script itself; the line, from 0), where that is known."""
    at = None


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

    def moved(self, dx, dy):
        """It, over there: along x and y, or x and z where it stands up."""
        self.outlines = [_l + np.array([dx, dy]) for _l in self.outlines]
        self.circle = self.circle and ((self.circle[0][0] + dx, self.circle[0][1] + dy), self.circle[1])
        self.corners = None if self.corners is None else self.corners + np.array([dx, dy])
        self.plain = self.plain and (self.plain[0] + dx, self.plain[1] + dx, self.plain[2] + dy, self.plain[3] + dy, *self.plain[4:])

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
    WORDS = ("size", "region", "circle", "polygon", "cylinder", "drawing", "tilt", "place", "sweep", "measure", "view", "compute")
    FIRST = "size(x=20, y=15)"                  # the line that every script has
    NAMES = {}
    HELP = {"compute": Help('compute(precision="‹double›")', say("With how many digits it is solved, and where. What is not said is as in the preferences.", "어떤 정밀도로 어디서 풀지. 안 적은 것은 설정을 따릅니다."),
                            precision=say('"single" (32 bits), "double" (64 bits), or "auto": what each solver is right with', '"single"(32비트), "double"(64비트), "auto" 는 풀이마다 맞는 것'), device='"cpu", "cuda", "mps", "opencl"')}
    PLAIN = None                                # the material of what is given none; None: one has to be given
    ALSO = {"size": "box domain width height area 크기 영역 계산 상자 폭 높이", "region": "rectangle block wall slab obstacle electrode rect 사각형 네모 벽 장애물 판 전극 기둥 물체",
            "circle": "ball disc hole round cylinder 원 공 구멍 동그라미 원기둥", "polygon": "triangle wing shape points airfoil 다각형 삼각형 날개 모양 꼭짓점", "cylinder": "post pillar rod 원기둥 기둥 막대 3차원",
            "drawing": "picture image svg bitmap import logo 그림 이미지 도면 불러오기 비트맵", "tilt": "rotate turn angle 회전 돌리기 기울이기 각도", "place": "import include module file 불러오기 모듈 파일 넣기",
            "sweep": "parameter scan vary graph 변수 훑기 바꿔가며 그래프", "measure": "plot graph output probe value 재기 측정 그래프 값 결과", "compute": "precision device gpu cuda mps metal opencl single double float 정밀도 장치 그래픽카드 단정밀도 배정밀도 계산", "view": "color colour palette plot show display theme 색 색상 보기 그림 화면 표시 눈금"}
    settings, formulas, items = {}, {}, ()      # what the frame of a simulator asks a scene for

    def __init__(self, text="", folder=".", known=(), values=None):
        """values: {name of a sweep: which of its values it has this time}."""
        self.text, self.folder, self.known, self.values = text, folder, known, dict(values or {})
        self.sizes, self.regions, self.settings, self.actions, self.sweeps, self.wanted, self.look, self.reckoned = {}, [], {}, [], [], [], {}, {}
        _names = {"np": np, "math": math, "pi": math.pi, "sin": math.sin, "cos": math.cos, "sqrt": math.sqrt, "__name__": "__script__", "shifted": shifted, **self.NAMES,
                  **{_w: getattr(self, _w) for _w in self.WORDS}}
        self.library = Library(folder, {**_names, "size": self._size_of_a_part})
        self.given = frozenset(_names)          # what every script knows
        self.names = _names | {"__builtins__": self.library.builtins()}         # after it has run: what the script made, too
        try:
            exec(compile(living(text), SCRIPT, "exec"), self.names)     # the user's own code, as if started with python
            self.done()
        except SyntaxError as _error:
            raise self._told(say(f"{_error.msg}", f"문법 오류 ({_error.msg})"), _error.filename, _error.lineno) from None
        except Exception as _error:             # noqa: BLE001  whatever the script did is told with its line
            _file, _line, _trace = None, None, _error.__traceback__
            while _trace:
                _of = _trace.tb_frame.f_code.co_filename
                if _of == SCRIPT or _of in self.library.used:
                    _file, _line = _of, _trace.tb_lineno
                _trace = _trace.tb_next
            raise self._told(str(_error) if isinstance(_error, ValueError) else f"{type(_error).__name__}: {_error}", _file, _line) from None

    @staticmethod
    def _told(what, file, line):
        """An error with the place that it is of."""
        _name = "" if file in (None, SCRIPT) else os.path.basename(file) + " "
        _made = DeckError((say(f"{_name}line {line}: ", f"{_name}{line}번째 줄: ") if line else "") + what)
        _made.at = (None if file in (None, SCRIPT) else file, line - 1) if line else None
        return _made

    def done(self):
        """After the last line: what is missing may be said or filled in."""

    # ── what a script says ──

    def _size_of_a_part(self, x, y=None, z=None):
        """In a script that another one uses: only where that one has said none yet."""
        if not self.sizes:
            self.size(x, y, z) if y is not None or z is not None else self.size(x, x)

    def place(self, file, at=(0, 0)):
        """Another script, as if it stood here, all of it moved by (dx, dy)."""
        _path = os.path.join(self.folder, os.path.expanduser(file))
        _path += "" if _path.endswith(".py") else ".py"
        _text = text_of(_path)
        if _text is None:
            raise DeckError(say(f"there is no file '{file}'", f"'{file}' 파일이 없습니다"))
        if self.library.used.count(os.path.abspath(_path)) > 200:
            raise DeckError(say(f"'{file}' places itself", f"'{file}' 이(가) 자기를 다시 부릅니다"))
        _before = {id(_r) for _r in self.things()}
        self.library.run(os.path.abspath(_path), _text)
        for _r in self.things():
            if id(_r) not in _before:
                _r.moved(*map(float, at))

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

    def action(self, name, part=None, key="", turn=None, move=None, over=50.0, about=None, at=None):
        """A part that moves when its key is pressed, and back at the next press. For the programs that go on in time: they have it among their WORDS."""
        _parts = (name,) if part is None else (part,) if isinstance(part, str) else tuple(part)
        for _p in _parts:
            self.named(_p)
        if turn is None and move is None:
            raise DeckError(say('say how it moves: action("flap", key="f", turn=-30) or move=(5, 0)', '어떻게 움직일지 적습니다: action("flap", key="f", turn=-30) 또는 move=(5, 0)'))
        _key = str(key).lower()
        if _key and (len(_key) > 8 or any(_a.key == _key for _a in self.actions)):
            raise DeckError(say(f"the key '{key}' is taken, or is no key: one letter or a digit, F2 .. F12", f"'{key}' 키는 이미 쓰였거나 키가 아닙니다. 글자나 숫자 하나, 또는 F2 ~ F12"))
        if not over > 0:
            raise DeckError(say("over is how long it takes, above 0", "over 는 걸리는 시간이고 0보다 커야 합니다"))
        self.actions.append(Action(str(name), _parts, _key, turn, move, float(over), None if about is None else (float(about[0]), float(about[1])), None if at is None else float(at)))

    def sweep(self, name, start, stop=None, count=9, log=False, unit=""):
        """A number that goes through its values for a graph (sweep.py); here it is the one that is looked at."""
        if any(_s.name == name for _s in self.sweeps):
            raise DeckError(say(f"there is a sweep '{name}' already", f"'{name}' sweep 이 이미 있습니다"))
        _all = through(start, stop, count, log)
        _now = min(_all, key=lambda _v: abs(_v - self.values.get(name, _all[0])))
        self.sweeps.append(Sweep(str(name), _all, unit, _now))
        return int(_now) if all(_v == int(_v) for _v in _all) else _now         # range(..) takes no 3.0

    def measure(self, *what, unit=""):
        """What is drawn against the sweep: names the program knows, or a name of one's own and a function."""
        if len(what) == 2 and callable(what[1]):
            self.wanted.append(Wanted(str(what[0]), what[1], unit))
        elif what and all(isinstance(_w, str) for _w in what):
            self.wanted += [Wanted(_w, None, unit) for _w in what]
        else:
            raise DeckError(say('as in: measure("charge") or measure("tip", lambda s: s.field(3, 10), unit="V/µm")', '이렇게 씁니다: measure("charge") 또는 measure("끝", lambda s: s.field(3, 10), unit="V/µm")'))

    def view(self, show=None, **more):
        """What the picture shows, and how: the settings of the results by their names (look.py)."""
        self.look |= ({} if show is None else {"show": show}) | more
        self.look_line = sys._getframe(1).f_lineno - 1

    def compute(self, precision=None, device=None):
        """With which numbers it is reckoned, and where; what is not said is as in the preferences."""
        for _what, _value, _all in (("precision", precision, devices.PRECISIONS), ("device", device, devices.DEVICES)):
            if _value is not None and _value not in _all:
                raise DeckError(say(f"{_what}: one of ", f"{_what} 은(는) 이 중 하나입니다: ") + ", ".join(f'"{_a}"' for _a in _all))
        self.reckoned = {_k: _v for _k, _v in (("precision", precision), ("device", device)) if _v is not None}

    @functools.cached_property
    def rest(self):
        """What is reckoned depends on this alone, and not on what view(..) says or how the script is laid out."""
        return rest(self.text)

    def at_values(self, values):
        """The same script with other values of its sweeps."""
        return type(self)(self.text, self.folder, self.known, values)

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

    # ── what an editor says of the words ──

    HELP = {
        "size": Help("size(x=‹20›, y=‹15›)", say("How large the box is that is reckoned.", "계산할 상자의 크기."),
                     x=say("a length, or (from, to)", "길이, 또는 (어디부터, 어디까지)"), y=say("the same, upward", "같은 꼴, 위쪽"), z=say("where it is given it is three-dimensional", "주면 3차원")),
        "region": Help('region("‹name›", ‹material›, x=(‹0›, ‹1›), y=(‹0›, ‹1›))', say("A box of a material, from where to where. What is later lies over what is earlier.", "네모난 영역. 나중에 쓴 것이 앞의 것을 덮습니다."),
                       name=say("a name in quotation marks", "따옴표로 이름"), material=say("what it is of", "재료"), x=say("(from, to); left out: all of it", "(어디부터, 어디까지). 빼면 끝까지"), y=say("(from, to)", "(어디부터, 어디까지)"),
                       z=say("(from, to), away from the eye", "(어디부터, 어디까지), 안쪽"), round=say("the radius of its corners", "모서리의 반지름")),
        "circle": Help('circle("‹name›", ‹material›, at=(‹0›, ‹0›), diameter=‹1›)', say("A round one.", "둥근 것."), name=say("a name in quotation marks", "따옴표로 이름"), material=say("what it is of", "재료"),
                       at=say("(x, y) of its middle", "가운데 (x, y)"), diameter=say("across", "지름"), z=say("(from, to)", "(어디부터, 어디까지)")),
        "polygon": Help('polygon("‹name›", ‹material›, [(‹0›, ‹0›), (‹2›, ‹0›), (‹1›, ‹2›)])', say("Of three corners or more.", "꼭짓점 셋 이상의 다각형."), name=say("a name in quotation marks", "따옴표로 이름"), material=say("what it is of", "재료"),
                        points="[(x, y), ..]", z=say("(from, to)", "(어디부터, 어디까지)"), round=say("the radius of its corners", "모서리의 반지름")),
        "cylinder": Help('cylinder("‹name›", ‹material›, at=(‹0›, ‹0›), diameter=‹1›, y=(‹0›, ‹10›))', say("A post that stands up; size needs z.", "세운 기둥. size 에 z 가 있어야 합니다."), name=say("a name in quotation marks", "따옴표로 이름"),
                         material=say("what it is of", "재료"), at=say("(x, z) of its middle", "가운데 (x, z)"), diameter=say("across", "지름"), y=say("(from, to), upward", "(어디부터, 어디까지), 위쪽")),
        "drawing": Help('drawing("‹name›", ‹material›, "‹file.svg›", x=(‹0›, ‹10›))', say("The shape of a picture or an SVG.", "그림이나 SVG 의 형상."), name=say("a name in quotation marks", "따옴표로 이름"), material=say("what it is of", "재료"),
                        file=say("a PNG or an SVG beside the script", "스크립트 옆의 PNG 나 SVG"), x=say("(from, to)", "(어디부터, 어디까지)"), y=say("where its lowest is, or (from, to)", "아래 끝의 자리, 또는 (어디부터, 어디까지)"), z=say("(from, to)", "(어디부터, 어디까지)")),
        "tilt": Help('tilt("‹name›", ‹15›)', say("Turns what stands there about its middle.", "놓인 것을 가운데 둘레로 기울입니다."), name=say("which", "무엇을"), degrees=say("against the clock", "도, 반시계 방향")),
        "place": Help('place("‹file.py›", at=(‹0›, ‹0›))', say("Another script, put here and moved.", "다른 스크립트를 통째로 이 자리에 옮겨 놓습니다."), file=say("a .py beside this one", "옆에 있는 .py"), at=say("(dx, dy): how far it is moved", "(dx, dy): 옮길 만큼")),
        "sweep": Help('sweep("‹height›", ‹2›, ‹10›, ‹9›)', say("A number that goes through its values: the graph shows what comes of each.", "값을 바꿔 가며 계산하고 결과를 그래프로 그립니다. 그림은 그 가운데 하나입니다."), name=say("what the axis is called", "축에 적힐 이름"),
                      start=say("from, or a list of the values", "어디부터, 또는 값의 목록 [2, 4, 8]"), stop=say("to", "어디까지"), count=say("how many", "몇 개"), log=say("True: in equal ratios", "True: 같은 비율로"), unit=say("of the axis", "축의 단위")),
        "measure": Help('measure("‹name›", lambda s: ‹s.field(3, 10)›, unit="‹V/µm›")', say("What is drawn against the sweep.", "sweep 에 대해 그릴 값."), what=say("a name the program knows, or one of your own and a function", "프로그램이 아는 이름, 또는 내 이름과 함수"), unit=say("of what is measured", "잰 값의 단위")),
        "action": Help('action("‹name›", "‹part›", key="‹f›", turn=‹-30›, over=‹80›)', say("Moves a part at a key, and back at the next press.", "키를 누르면 부품이 움직이고, 다시 누르면 돌아옵니다."), name=say("what its button is called", "단추에 적힐 이름"),
                       part=say("a region, or [several]", "움직일 영역, 또는 [여럿]"), key=say('one letter, such as "f"', '글자 하나, 예: "f"'), turn=say("degrees, against the clock; or a function of the time", "도, 반시계 방향. 시간의 함수도 됩니다"),
                       move=say("(dx, dy); or a function of the time", "(dx, dy). 시간의 함수도 됩니다"), over=say("how long it takes", "걸리는 시간"), about=say("(x, y) of the hinge; left out: its middle", "경첩의 (x, y). 빼면 가운데"), at=say("when it begins by itself", "저절로 시작하는 때")),
    }

    @classmethod
    def tell(cls, name):
        """What one of NAMES is, in a few words."""
        return ""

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
