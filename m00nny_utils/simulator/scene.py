"""What stands in the picture of a simulator and what it is told, as a text of a line each:

    wall circle at 2 3.1 size 0.8
    wall picture "wing.png" at 50% 50% size 2 turn -8
    wall where abs(y - 3) > 1.5
    tau 0.1

A program makes its own Scene of this one: it says which words place a shape (SHAPED), which lines are formulas (FORMULAS), and
reads what else a line may begin with (other). A line that begins with the name of a setting sets it.
"""
import ast
import dataclasses
import math
import os
import re
import shlex

import numpy as np

from ..util.words import say
from . import files, vectors

FLAT = ("circle", "ball", "box", "line", "polygon", "picture", "drawing", "model", "where")
NUMBERS = {"at": 3, "size": 3, "turn": 1, "from": 3, "to": 3, "width": 1, "points": None}
PLACES = ("at", "from", "to", "points")         # of these a per cent is of the way across; of the rest, of the width
_FUNCTIONS = {_n: getattr(np, _n) for _n in ("sin", "cos", "tan", "exp", "log", "sqrt", "abs", "tanh", "sinh", "cosh", "floor", "sign")} | {
    "min": np.minimum, "max": np.maximum, "atan2": np.arctan2, "hypot": np.hypot}


class SceneError(ValueError):
    pass


@dataclasses.dataclass
class Item:
    """A line that puts something somewhere. given: what follows the shape, by its word. lead: the numbers before the shape."""
    kind: str
    shape: str = ""
    line: int = 0
    given: dict = dataclasses.field(default_factory=dict)
    lead: tuple = ()
    outside: bool = False

    def moves(self):
        return "moving" in self.given or ("turning" in self.given and self.shape not in ("circle", "ball"))


class Scene:
    """text: the lines. folder: where the files it names are looked for. settings: name -> value of what the lines set; known: the
    names they may set and the type of each. items: what stands there. formulas: name -> formula of `name = ..`."""
    LOW, SIDE, PERIODIC = 0.0, 1.0, False       # of the picture along each axis; periodic: what leaves on one side is there on the other
    SHAPED = ("wall",)                          # what may be followed by a shape
    FORMULAS = ()                               # names of lines `name = formula of x, y, z`
    WORDS = {}                                  # more that may follow a shape, as in NUMBERS
    LINES = ""                                  # what else a line may begin with, for who mistypes

    def __init__(self, text="", folder=".", known=()):
        self.text, self.folder = text, folder
        self.items, self.settings, self.formulas = [], {}, {}
        self.numbers = {**NUMBERS, **self.WORDS}
        self._known, self._bodies, self._shares = dict(known), {}, {}
        for _i, _line in enumerate(text.splitlines()):
            try:
                self._read(_i, _line)
            except SceneError as _error:
                raise SceneError(say(f"line {_i + 1}: ", f"{_i + 1}번째 줄: ") + str(_error)) from None

    # ── what a program adds ──

    def lead(self, item, numbers):
        """The numbers between the kind and the shape."""
        if numbers:
            raise SceneError(say(f"after {item.kind} comes a shape: ", f"{item.kind} 다음에는 모양이 옵니다: ") + ", ".join(FLAT))

    def given(self, item):
        """An item is read: what it still lacks may be said here."""

    def other(self, head, rest, number):
        """A line that places no shape and sets nothing; true when it is known."""
        return False

    # ── reading ──

    def _read(self, number, line):
        line = re.sub(r"(^|\s)#.*$", "", line).strip()
        if not line:
            return
        _equals = re.fullmatch(r"(\w+)\s*=\s*(.+)", line)
        if _equals and _equals[1] in self.FORMULAS:
            self.formulas[_equals[1]] = Formula(_equals[2])
            return
        _where = None
        if re.search(r"\bwhere\b", line):
            line, _, _where = line.partition("where")
            line, _where = line + "where", Formula(_where)
        try:
            _words = shlex.split(line)
        except ValueError:
            raise SceneError(say("a quotation mark is left open", "따옴표가 닫히지 않았습니다")) from None
        _head, _rest = _words[0].lower(), _words[1:]
        if _head in self.SHAPED and (_head not in self._known or any(_w in FLAT for _w in _rest)):
            self.items.append(self._item(number, _head, _rest, _where))
        elif self.other(_head, _rest, number):
            pass
        elif _head in self._known:
            if len(_rest) != 1:
                raise SceneError(say(f"{_head} takes one value", f"{_head} 에는 값 하나를 줍니다"))
            _type = self._known[_head]
            try:
                self.settings[_head] = _rest[0].lower() in ("yes", "on", "true", "1") if _type is bool else _type(_rest[0])
            except ValueError:
                raise SceneError(say(f"{_head}: {_rest[0]} is no value of it", f"{_head}: {_rest[0]} 은(는) 쓸 수 없는 값입니다")) from None
        else:
            _begins = ", ".join(_w for _w in (*self.SHAPED, self.LINES, *(f"{_f} =" for _f in self.FORMULAS)) if _w)
            raise SceneError(say(f"'{_words[0]}' is not known; a line begins with {_begins}, or a setting",
                                 f"'{_words[0]}' 은(는) 모르는 말입니다. 줄은 {_begins}, 또는 설정 이름으로 시작합니다"))

    def _item(self, number, kind, words, where):
        _item = Item(kind, line=number)
        _lead = []
        while words and words[0] not in FLAT and words[0] != "outside" and words[0] not in self.numbers:
            _lead.append(self._number(words.pop(0)))
        self.lead(_item, _lead)
        if words and words[0] == "outside":
            _item.outside = True
            words.pop(0)
        if not words or words[0] not in FLAT:
            raise SceneError(say("a shape is missing: ", "모양이 빠졌습니다: ") + ", ".join(FLAT))
        _item.shape = words.pop(0)
        _given = _item.given
        if _item.shape == "where":
            _given["where"] = where
        if _item.shape in ("picture", "model"):
            _given["file"] = self._file(words.pop(0) if words else "")
        if _item.shape == "drawing":
            if words and words[0] not in ("front", "side", "top"):
                _given["views"] = {"sheet": self._file(words.pop(0))}
            else:
                _given["views"] = {}
                while words and words[0] in ("front", "side", "top"):
                    _view = words.pop(0)
                    _given["views"][_view] = self._file(words.pop(0) if words else "")
        while words:
            _name = words.pop(0)
            if _name not in self.numbers:
                raise SceneError(say(f"'{_name}' is not known here; what may follow: ", f"여기서 '{_name}' 은(는) 모르는 말입니다. 올 수 있는 말: ") + ", ".join(self.numbers))
            _v = []
            while words and words[0] not in self.numbers and (self.numbers[_name] is None or len(_v) < self.numbers[_name]):
                _v += [self._number(_n, _name in PLACES) for _n in words.pop(0).replace(",", " ").split()]
            if not _v:
                raise SceneError(say(f"{_name} is followed by a number", f"{_name} 다음에는 수가 옵니다"))
            _given[_name] = _v[0] if self.numbers[_name] == 1 else _v
        _needs = {"line": ("from", "to"), "polygon": ("points",), "where": ()}.get(_item.shape, ("at", "size"))
        for _name in _needs:
            if _name not in _given:
                raise SceneError(say(f"a {_item.shape} needs {_name}", f"{_item.shape} 에는 {_name} 이(가) 있어야 합니다"))
        if any(_s <= 0 for _s in _given.get("size", ())) or _given.get("width", 1) <= 0:
            raise SceneError(say("a size is above 0", "크기는 0보다 커야 합니다"))
        if _item.shape == "polygon" and (len(_given["points"]) < 6 or len(_given["points"]) % 2):
            raise SceneError(say("a polygon has three points or more: points 1,1 2,1 1.5,2", "다각형에는 점이 셋 이상 있어야 합니다: points 1,1 2,1 1.5,2"))
        self.given(_item)
        return _item

    def _number(self, word, place=False):
        try:
            _v = float(word[:-1]) / 100 * self.SIDE + (self.LOW if place else 0) if word.endswith("%") else float(word)
            if math.isfinite(_v):
                return _v
        except ValueError:
            pass
        raise SceneError(say(f"'{word}' is no number", f"'{word}' 은(는) 수가 아닙니다"))

    def _file(self, name):
        _path = os.path.join(self.folder, os.path.expanduser(name))
        if not name or not os.path.isfile(_path):
            raise SceneError(say(f"there is no file '{name}'", f"'{name}' 파일이 없습니다"))
        return _path

    # ── what it makes ──

    def moves(self):
        return any(_i.moves() for _i in self.items)

    def at(self, x, y, time=0.0):
        """The number of the line whose shape is at this place, the last one written first; None: none."""
        _place = [np.array([float(x)]), np.array([float(y)])]
        for _item in reversed(self.items):
            if _item.shape and self._inside(_item, _place, time)[0]:
                return _item.line
        return None

    def share(self, item, places, time):
        """How much of each place lies in it, a little spread; of what stands still it is known after the first time."""
        _moves, _d = item.moves(), len(places)
        if not _moves and (item.line, places[0].shape) in self._shares:
            return self._shares[item.line, places[0].shape]
        _fine = (2 if _moves else 3) if _d == 2 else (1 if _moves else 2)       # probes along each side of a place
        _cell, _sum = self.SIDE / places[0].shape[0], 0.0
        _steps = (np.arange(_fine) + 0.5) / _fine - 0.5
        for _off in np.stack(np.meshgrid(*(_steps,) * _d, indexing="ij"), -1).reshape(-1, _d):
            _sum = _sum + self._inside(item, [_x + _o * _cell for _x, _o in zip(places, _off)], time)
        _sum = smooth(_sum / _fine**_d)
        if not _moves:
            self._shares[item.line, places[0].shape] = _sum
        return _sum

    def outline(self, item, fine=256):
        """[n][2] round what an item is, turned as it is and about its middle, for who needs a line and not places."""
        _g = item.given
        if item.shape == "polygon":
            _p = np.array(_g["points"]).reshape(-1, 2)
            _a = math.radians(_g.get("turn", 0))
            return (_p - (_p.min(0) + _p.max(0)) / 2) @ [[math.cos(_a), math.sin(_a)], [-math.sin(_a), math.cos(_a)]]
        if item.shape == "picture":             # its own curves, not dots of dots
            _shapes, _wide, _high = vectors.outlines(_g["file"])
            _p = max((_l for _lines, _ in _shapes for _l in _lines), key=lambda _l: abs((_l[:, 0] * np.roll(_l[:, 1], -1) - np.roll(_l[:, 0], -1) * _l[:, 1]).sum()))
            _s = _g["size"]
            _w, _h = _s[0], _s[1] if len(_s) > 1 else _s[0] * _high / _wide
            _p = np.stack([(_p[:, 0] / _wide - 0.5) * _w, (0.5 - _p[:, 1] / _high) * _h], -1)
            _a = math.radians(_g.get("turn", 0))
            return _p @ [[math.cos(_a), math.sin(_a)], [-math.sin(_a), math.cos(_a)]]
        if "size" in _g:
            _half = 0.5 * np.hypot(*(_g["size"][:2] if len(_g["size"]) > 1 else _g["size"] * 2)) if item.shape not in ("picture", "model", "drawing") else 1.5 * max(_g["size"][:2])
        elif "from" in _g:
            _half = 0.5 * (np.hypot(*(np.array(_g["to"][:2]) - _g["from"][:2])) + _g.get("width", 0.2))
        else:
            _half = 0.5 * self.SIDE
        _middle = self.middle(item)
        _x = (np.arange(fine) + 0.5) / fine * 2.1 * _half - 1.05 * _half
        _in = self._inside(item, np.meshgrid(_x + _middle[0], _x + _middle[1], indexing="ij"), 0.0)
        _p = files.outline(np.ascontiguousarray(_in.T, np.uint8))
        return (_p / fine * 2.1 - 1.05) * _half

    def middle(self, item):
        """Where its middle is."""
        _zero = [np.zeros(1), np.zeros(1)]
        return tuple(-float(_p[0]) for _p in self._from_centre(item, _zero, 0.0))

    def _from_centre(self, item, places, time):
        _g, _middle = item.given, self.LOW + self.SIDE / 2
        if "at" in _g:
            _c = along(_g["at"], 3, _middle)
        elif "from" in _g:
            _c = (np.array(along(_g["from"], 3, _middle)) + along(_g["to"], 3, _middle)) / 2
        elif "points" in _g:
            _p = np.array(_g["points"]).reshape(-1, 2)
            _c = (*(_p.min(0) + _p.max(0)) / 2, _middle)
        else:
            _c = (_middle,) * 3
        _m = along(_g.get("moving", ()), 3)
        _p = [_x - _a - _v * time for _x, _a, _v in zip(places, _c, _m)]
        return [(_x + self.SIDE / 2) % self.SIDE - self.SIDE / 2 for _x in _p] if self.PERIODIC else _p

    def _inside(self, item, places, time):
        _g, _shape, _middle = item.given, item.shape, self.LOW + self.SIDE / 2
        if _shape == "where":
            _in = np.broadcast_to(_g["where"](places), places[0].shape).astype(bool)
            return ~_in if item.outside else _in
        _p = self._from_centre(item, places, time)
        _angle = math.radians(_g.get("turn", 0)) + _g.get("turning", 0) * time
        if _angle:
            _c, _s = math.cos(_angle), math.sin(_angle)
            _p[0], _p[1] = _c * _p[0] + _s * _p[1], _c * _p[1] - _s * _p[0]
        _size = list(_g.get("size", ()))
        if _shape in ("circle", "ball", "box"):
            _w = _size[0]
            _h = _size[1] if len(_size) > 1 else _w
            _deep = _size[2] if len(_size) > 2 else _w if _shape == "ball" else None
            _q = [2 * _p[0] / _w, 2 * _p[1] / _h] + ([2 * _p[2] / _deep] if len(_p) == 3 and _deep else [])
            if _shape == "box":
                _in = np.all([np.abs(_a) < 1 for _a in _q], axis=0)
            elif _shape == "circle" and len(_q) == 3:
                _in = (_q[0] ** 2 + _q[1] ** 2 < 1) & (np.abs(_q[2]) < 1)
            else:
                _in = sum(_a**2 for _a in _q) < 1
        elif _shape == "line":
            _half = (np.array(along(_g["to"], len(_p), _middle)) - along(_g["from"], len(_p), _middle)) / 2
            _t = np.clip(sum(_a * _b for _a, _b in zip(_p, _half)) / max((_half**2).sum(), 1e-12), -1, 1)
            _in = sum((_a - _t * _b) ** 2 for _a, _b in zip(_p, _half)) < (_g.get("width", 0.2) / 2) ** 2
        elif _shape == "polygon":
            _in = _polygon(_p, np.array(_g["points"]).reshape(-1, 2))
        else:
            _in = self._body(item, _p, _size, places)
        return ~_in if item.outside else _in

    def _body(self, item, p, size, places):
        """Inside a picture or a body from a file, laid so that its width is size[0]."""
        _cells = places[0].shape[0] if places[0].ndim > 1 else 64
        _fine = int(min(256, max(48, 4 * size[0] / self.SIDE * _cells)))
        _g = item.given
        _key = (item.shape, _g.get("file"), tuple(sorted(_g.get("views", {}).items())), _fine if item.shape != "picture" else 0)
        if _key not in self._bodies:
            if item.shape == "picture":
                _marks, _wide = vectors.marks(_g["file"])        # smooth, however few dots it has
                self._bodies[_key] = _marks[::-1].T, np.array([1.0, 1 / _wide])
            else:
                self._bodies[_key] = files.body(_g["file"], _fine) if item.shape == "model" else files.views(_g["views"], _fine)
        _in, _sides = self._bodies[_key]
        _size = [_given if _i < len(size) else size[0] * (_sides[_i] if _i < len(_sides) else 0) for _i, _given in enumerate((*size, 0, 0, 0)[:3])]
        _at, _all = [], True
        for _i, _n in enumerate(_in.shape):
            _x = (p[_i] / _size[_i] if _i < len(p) else 0.0) + 0.5     # a body in a flat box is cut through its middle
            _all = _all & (_x >= 0) & (_x < 1)
            _at.append(np.clip((_x * _n).astype(int) if isinstance(_x, np.ndarray) else int(_x * _n), 0, _n - 1))
        if _in.ndim == 2 and len(p) == 3 and _size[2]:
            _all = _all & (np.abs(p[2]) < _size[2] / 2)
        return _in[tuple(_at)].astype(bool) & _all


class Formula:
    """A formula of x, y, z that can do nothing but reckon."""

    def __init__(self, text):
        self.text = text.strip()
        try:
            self._tree = ast.parse(self.text.replace("^", "**"), mode="eval").body
            self([np.ones(1)] * 3)
        except SceneError:
            raise
        except (SyntaxError, ValueError, TypeError, ArithmeticError):
            raise SceneError(say(f"'{self.text}' cannot be read as a formula", f"'{self.text}' 을(를) 식으로 읽을 수 없습니다")) from None

    def __call__(self, places):
        with np.errstate(all="ignore"):
            _v = self._of(self._tree, dict(zip("xyz", places)) | {"pi": np.pi, "e": np.e})
        return np.asarray(_v) if np.ndim(_v) else np.full(places[0].shape, _v)

    def _of(self, node, names):
        _all = lambda *_nodes: [self._of(_n, names) for _n in _nodes]    # noqa: E731
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _TWO:
            return _TWO[type(node.op)](*_all(node.left, node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -self._of(node.operand, names) if isinstance(node.op, ast.USub) else self._of(node.operand, names)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return np.logical_not(self._of(node.operand, names))
        if isinstance(node, ast.BoolOp):
            return (np.logical_and if isinstance(node.op, ast.And) else np.logical_or).reduce(np.broadcast_arrays(*_all(*node.values)))
        if isinstance(node, ast.Compare) and all(type(_o) in _COMPARED for _o in node.ops):
            _v = _all(node.left, *node.comparators)
            return np.logical_and.reduce(np.broadcast_arrays(*[_COMPARED[type(_o)](_a, _b) for _o, _a, _b in zip(node.ops, _v, _v[1:])]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
            return _FUNCTIONS[node.func.id](*_all(*node.args))
        _name = node.id if isinstance(node, ast.Name) else getattr(getattr(node, "func", None), "id", None)
        if _name:
            raise SceneError(say(f"'{_name}' is not known in a formula", f"식에서 '{_name}' 은(는) 모르는 이름입니다"))
        raise ValueError


_TWO = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power, ast.Mod: np.mod}
_COMPARED = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}


def along(given, count, rest=0.0):
    """As many numbers as there are directions: what is not given is `rest`."""
    return tuple(given[_i] if _i < len(given) else rest for _i in range(count))


def smooth(a):
    """Spread over the next places, so that an edge is no step to a sum of waves."""
    for _axis in range(a.ndim):
        a = 0.5 * a + 0.25 * (np.roll(a, 1, _axis) + np.roll(a, -1, _axis))
    return a


def _polygon(p, points):
    points = points - (points.min(0) + points.max(0)) / 2
    _in = np.zeros(p[0].shape, bool)
    for _a, _b in zip(points, np.roll(points, -1, 0)):
        if _a[1] != _b[1]:
            _in ^= ((_a[1] > p[1]) != (_b[1] > p[1])) & (p[0] < _a[0] + (p[1] - _a[1]) / (_b[1] - _a[1]) * (_b[0] - _a[0]))
    return _in
