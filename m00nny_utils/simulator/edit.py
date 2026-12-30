"""What a hand does to the picture of a deck, done to its script: a thing is moved, made larger, turned, copied, taken away, and the numbers of
the call that put it there change. The script stays as it was written: `5*i - 10` moved by 2 is `5*i - 8`, so things that a loop has put
there move together, as do those of one function.

    e = Editor(deck)
    text = e.move(region, 2, 0)
"""
import ast
import inspect
import math

import numpy as np

from ..util.words import say
from .deck import DeckError

# where the arguments are, that a call may have by their place
ARGUMENTS = {"region": ("name", "material", "x", "y", "z", "round"), "circle": ("name", "material", "at", "diameter", "z"), "polygon": ("name", "material", "points", "z", "round"),
             "cylinder": ("name", "material", "at", "diameter", "y"), "drawing": ("name", "material", "file", "x", "y", "z"), "heater": ("name", "kelvin", "x", "y", "z", "at", "diameter", "round"),
             "place": ("file", "at")}


class Editor:
    """deck: one that has run. Each act gives the new text. step: what numbers are rounded to; None: by the size of the box.
    above: the hand is on x and z, seen from above; what is called y in an act is z then."""

    def __init__(self, deck, step=None, above=False):
        self.deck, self.text, self.above = deck, deck.text, above
        self._bytes = [_l.encode() for _l in self.text.splitlines(keepends=True)]
        self._begins = np.concatenate([[0], np.cumsum([len(_l) for _l in self._bytes])]).astype(int)
        self.tree = ast.parse(self.text)
        for _parent in ast.walk(self.tree):
            for _child in ast.iter_child_nodes(_parent):
                _child.parent = _parent
        _side = deck.sizes["x"][1] - deck.sizes["x"][0] if deck.sizes else 1.0
        self.digits = max(0, 3 - math.floor(math.log10(_side))) if step is None else max(0, -math.floor(math.log10(step) + 1e-9))
        self._changes = []

    # ── the script ──

    def _span(self, node):
        return int(self._begins[node.lineno - 1]) + node.col_offset, int(self._begins[node.end_lineno - 1]) + node.end_col_offset

    def source(self, node):
        _a, _b = self._span(node)
        return b"".join(self._bytes)[_a:_b].decode()

    def put(self, node, text):
        self._changes.append((*self._span(node), text))

    def _insert(self, at, text):
        self._changes.append((at, at, text))

    def done(self):
        _all = b"".join(self._bytes)
        for _a, _b, _new in sorted(self._changes, key=lambda _c: _c[:2], reverse=True):
            _all = _all[:_a] + _new.encode() + _all[_b:]
        self._changes = []
        return _all.decode()

    def number(self, value):
        _t = f"{value:.{self.digits}f}"
        _t = _t.rstrip("0").rstrip(".") if "." in _t else _t
        return "0" if _t in ("-0", "") else _t

    def call_of(self, region):
        """The call that put it there."""
        for _node in ast.walk(self.tree):
            if isinstance(_node, ast.Call) and (_node.lineno, _node.col_offset, _node.end_lineno, _node.end_col_offset) == region.where:
                _word = _node.func.id if isinstance(_node.func, ast.Name) else ""
                if _word not in ARGUMENTS and (_own := self._own(_node.func)):
                    _word = _own
                if _word in ARGUMENTS and not any(isinstance(_a, ast.Starred) for _a in _node.args) and all(_k.arg for _k in _node.keywords):
                    return _word, _node
        raise DeckError(say(f"'{region.name}' was not put there by a plain call: change it in the script", f"'{region.name}' 은(는) 바로 적은 호출이 아니라서 스크립트에서 고쳐야 합니다"))

    def _own(self, func):
        """A word of the user's own that has a place to be put at: def ring(at=(0, 0), ..). It can be moved, and what its arguments are is learnt."""
        _f = eval(compile(ast.Expression(func), "<script>", "eval"), dict(self.deck.names)) if isinstance(func, (ast.Name, ast.Attribute)) else None       # a name, looked up as the script does
        if not inspect.isfunction(_f):
            return None
        _parameters = inspect.signature(_f).parameters
        if "at" not in _parameters:
            raise DeckError(say(f"{_f.__name__}(..) put it there: give it an argument at=(0, 0) that says where, and it can be moved here", f"{_f.__name__}(..) 이 놓은 것입니다. 그 함수에 자리를 정하는 at=(0, 0) 인자를 두면 여기서 옮길 수 있습니다"))
        ARGUMENTS[_word := "own " + _f.__name__] = tuple(_parameters)
        self.usual = _parameters["at"].default
        return _word

    def argument(self, word, call, name):
        for _k in call.keywords:
            if _k.arg == name:
                return _k.value
        _names = ARGUMENTS[word]
        if word == "polygon" and len(call.args) > 1 and not any(_k.arg == "points" for _k in call.keywords) and self.deck.PLAIN is not None and len(call.args) == 2:
            _names = ("name", "points")
        _i = _names.index(name) if name in _names else len(call.args)
        return call.args[_i] if _i < len(call.args) else None

    def _give(self, call, name, text):
        """An argument that was not there."""
        _end = self._span(call)[1] - 1
        _before = b"".join(self._bytes)[:_end].rstrip()
        self._insert(_end, ("" if _before.endswith((b",", b"(")) else ", ") + f"{name}={text}")

    @staticmethod
    def value(node):
        """Of a plain number, or None."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            _v = Editor.value(node.operand)
            return None if _v is None else -_v if isinstance(node.op, ast.USub) else _v
        return None

    def add(self, node, by):
        """This much more, whatever it was."""
        if self.number(by) == "0":
            return
        self.put(node, self._more(node, by))

    def _more(self, node, by):
        _v = self.value(node)
        if _v is not None:
            return self.number(_v + by)
        _left, _tail = self.source(node), by
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) and self.value(node.right) is not None:
            _left, _tail = self.source(node.left), by + (1 if isinstance(node.op, ast.Add) else -1) * self.value(node.right)
        elif not isinstance(node, (ast.BinOp, ast.Name, ast.Call, ast.Attribute, ast.Subscript, ast.UnaryOp)):
            _left = f"({_left})"
        _n = self.number(abs(_tail))
        return _left if _n == "0" else f"{_left} {'+' if _tail > 0 else '-'} {_n}"

    @staticmethod
    def _plain(word):
        if word == "place" or word.startswith("own "):
            raise DeckError(say("it is of another script or of a word of your own: it can be moved here, the rest is changed there", "다른 스크립트나 직접 만든 함수에서 나온 것입니다. 여기서는 옮기기만 되고, 나머지는 그쪽에서 고칩니다"))

    # ── acts ──

    def move(self, region, dx, dy):
        _word, _call = self.call_of(region)
        _get = lambda _n: self.argument(_word, _call, _n)       # noqa: E731
        if _word == "place" or _word.startswith("own "):
            _at = _get("at")
            if _at is None:
                _x, _y = self.usual if _word != "place" and isinstance(self.usual, (tuple, list)) else (0, 0)
                self._give(_call, "at", f"({self.number(_x + dx)}, {self.number(_y + dy)})")
            else:
                self._place(_call, _at, region, dx, dy)
            return self.done()
        if self.above:
            if _word == "cylinder":
                self._place(_call, _get("at"), region, dx, dy)
                return self.done()
            self._pair(_call, "z", _get("z"), region.along, dy, dy, missing=False)
            dy = 0.0
        if _word == "polygon":
            self._points(_get("points"), dx, dy)
        elif _get("at") is not None or _word == "circle":
            self._place(_call, _get("at"), region, dx, 0.0 if _word == "cylinder" else dy)
            if _word == "cylinder":
                self._pair(_call, "y", _get("y"), region.along, dy, dy, missing=False)
        elif _word == "cylinder":
            self._place(_call, None, region, dx, 0.0)
            self._pair(_call, "y", _get("y"), region.along, dy, dy, missing=False)
        else:
            _b = region.plain or region.bounds()
            self._pair(_call, "x", _get("x"), _b[:2], dx, dx, missing=False)
            if _word == "drawing":
                _y = _get("y")
                if _y is None:
                    self._give(_call, "y", self.number(_b[2] + dy))
                elif isinstance(_y, (ast.Tuple, ast.List)):
                    self._pair(_call, "y", _y, _b[2:4], dy, dy)
                else:
                    self.add(_y, dy)            # a number: where its lowest is
            else:
                self._pair(_call, "y", _get("y"), _b[2:4], dy, dy, missing=False)
        return self.done()

    def stretch(self, region, sides, dx, dy):
        """sides: of "left", "right", "bottom", "top", that go with the hand; what is round grows about its middle."""
        _word, _call = self.call_of(region)
        self._plain(_word)
        _get = lambda _n: self.argument(_word, _call, _n)       # noqa: E731
        _way = {"left": -dx, "right": dx, "bottom": -dy, "top": dy}
        if self.above and _word != "cylinder":
            self._pair(_call, "z", _get("z"), region.along or self.deck.sizes["z"], dy if "bottom" in sides else 0.0, dy if "top" in sides else 0.0)
            sides = [_s for _s in sides if _s in ("left", "right")]
            if not sides:
                return self.done()
        if _word in ("circle", "cylinder") or (_word == "heater" and _get("at") is not None):
            _by = 2 * max((_way[_s] for _s in sides if _word != "cylinder" or self.above or _s in ("left", "right")), key=abs, default=0.0)
            _d = 2 * region.circle[1]
            if _d + _by <= 0:
                raise DeckError(say("a diameter is above 0", "지름은 0보다 커야 합니다"))
            if _by and _get("diameter") is None:
                self._give(_call, "diameter", self.number(_d + _by))
            elif _by:
                self.add(_get("diameter"), _by)
            if _word == "cylinder" and not self.above:
                self._pair(_call, "y", _get("y"), region.along, dy if "bottom" in sides else 0.0, dy if "top" in sides else 0.0)
            return self.done()
        _a = math.radians(region.tilted)
        if _a:                                  # the hand's way along the sides as they lie, and the far side stays where it is
            dx, dy = math.cos(_a) * dx + math.sin(_a) * dy, math.cos(_a) * dy - math.sin(_a) * dx
        _x0, _x1 = (dx if "left" in sides else 0.0), (dx if "right" in sides else 0.0)
        _y0, _y1 = (dy if "bottom" in sides else 0.0), (dy if "top" in sides else 0.0)
        if _a:
            _mx, _my = (_x0 + _x1) / 2, (_y0 + _y1) / 2
            _sx, _sy = math.cos(_a) * _mx - math.sin(_a) * _my - _mx, math.sin(_a) * _mx + math.cos(_a) * _my - _my
            _x0, _x1, _y0, _y1 = _x0 + _sx, _x1 + _sx, _y0 + _sy, _y1 + _sy
        _b = region.plain or region.bounds()
        if _word == "polygon":
            _kx, _ky = (max(_hi - _lo + _e - _s, 1e-9) / max(_hi - _lo, 1e-9) for _lo, _hi, _s, _e in ((*_b[:2], _x0, _x1), (*_b[2:4], _y0, _y1)))
            self._scale(_get("points"), _b[0], _kx, _b[0] + _x0, _b[2], _ky, _b[2] + _y0)
            return self.done()
        self._pair(_call, "x", _get("x"), _b[:2], _x0, _x1)
        if _word == "drawing" and not isinstance(_get("y"), (ast.Tuple, ast.List)):
            if _y0 or _y1:                      # it had kept its shape, and now has a height of its own
                _new = f"({self.number(_b[2] + _y0)}, {self.number(_b[3] + _y1)})"
                self._give(_call, "y", _new) if _get("y") is None else self.put(_get("y"), _new)
        else:
            self._pair(_call, "y", _get("y"), _b[2:4], _y0, _y1)
        return self.done()

    def corner(self, region, index, dx, dy):
        """One point of a polygon."""
        _word, _call = self.call_of(region)
        self._plain(_word)
        _points = self.argument(_word, _call, "points")
        if not isinstance(_points, (ast.List, ast.Tuple)) or not all(isinstance(_p, (ast.List, ast.Tuple)) and len(_p.elts) == 2 for _p in _points.elts):
            raise DeckError(say("its points are not written one by one", "점을 하나씩 적은 다각형이 아닙니다"))
        _a = math.radians(region.tilted)
        if _a:
            dx, dy = math.cos(_a) * dx + math.sin(_a) * dy, math.cos(_a) * dy - math.sin(_a) * dx
        self.add(_points.elts[index].elts[0], dx)
        self.add(_points.elts[index].elts[1], dy)
        return self.done()

    def turn(self, region, degrees):
        """This much more, against the clock."""
        _word, _call = self.call_of(region)
        self._plain(_word)
        if region.circle:
            raise DeckError(say("what is round is not tilted", "둥근 것은 기울일 수 없습니다"))
        _name, _statement = call_name(_call), self._statement(_call)
        for _node in ast.walk(self.tree):
            if isinstance(_node, ast.Call) and isinstance(_node.func, ast.Name) and _node.func.id == "tilt" and _node.args and ast.dump(_node.args[0]) == ast.dump(_name):
                _by = _node.args[1] if len(_node.args) > 1 else next(_k.value for _k in _node.keywords if _k.arg == "degrees")
                _digits, self.digits = self.digits, 1
                self.add(_by, degrees)
                self.digits = _digits
                return self.done()
        _indent = " " * _statement.col_offset
        self._after(_statement, f"{_indent}tilt({self.source(_name)}, {degrees:.1f})".replace(".0)", ")") + "\n")
        return self.done()

    def delete(self, region):
        """It, and what is said of its name alone."""
        _, _call = self.call_of(region)
        _gone = {id(_s): _s for _s in self._about(region, _call)}
        while True:                             # a loop with nothing left in it goes too
            _more = [_p for _s in _gone.values() if isinstance(_p := _s.parent, (ast.For, ast.If, ast.While, ast.With, ast.FunctionDef)) and id(_p) not in _gone
                     and all(id(_c) in _gone for _c in _p.body) and not getattr(_p, "orelse", None)]
            if not _more:
                break
            _gone |= {id(_p): _p for _p in _more}
        for _s in _gone.values():
            if id(_s.parent) not in _gone:
                _a, _b = int(self._begins[_s.lineno - 1]), int(self._begins[_s.end_lineno])
                self._changes.append((_a, _b, ""))
        return self.done()

    def copy(self, region, dx, dy):
        """(new text, the name of the copy): beside it, with the same said of it."""
        _, _call = self.call_of(region)
        _name = call_name(_call)
        if not isinstance(_name, ast.Constant):
            raise DeckError(say("it is one of a loop: change how often the loop runs", "반복문으로 놓은 것입니다. 반복 횟수를 고쳐 늘리십시오"))
        _taken, _n = {_r.name for _r in self.deck.things()}, 2
        _stem = _name.value.rstrip("0123456789") or _name.value
        while f"{_stem}{_n}" in _taken:
            _n += 1
        _new, _all = f"{_stem}{_n}", self._about(region, _call)
        _moved = Editor(self.deck, above=self.above).move(region, dx, dy).splitlines()
        _lines, _own = self.text.splitlines(), self._statement(_call)
        _put = {}
        for _s in _all:
            _source = _moved if _s is _own else _lines
            _put[id(_s)] = "\n".join(_source[_s.lineno - 1:_s.end_lineno]).replace(f'"{_name.value}"', f'"{_new}"').replace(f"'{_name.value}'", f"'{_new}'") + "\n"
        for _s in _all:
            self._after(_s, _put[id(_s)])
        return self.done(), _new

    # ── what they are made of ──

    def _after(self, statement, text):
        _at = int(self._begins[statement.end_lineno])
        self._insert(_at, text if b"".join(self._bytes)[:_at].endswith(b"\n") else "\n" + text)

    @staticmethod
    def _statement(node):
        while not isinstance(node, ast.stmt):
            node = node.parent
        return node

    def _about(self, region, call):
        """The statement of the call, and those that say something of the same name, if no other call gives it."""
        _own, _name = self._statement(call), call_name(call)
        if not isinstance(_own, ast.Expr) or _own.value is not call:
            raise DeckError(say("it is part of a longer line: change it in the script", "한 줄에 다른 것과 섞여 있어 스크립트에서 고쳐야 합니다"))
        _same = [_c for _c in ast.walk(self.tree) if isinstance(_c, ast.Call) and _c.args and isinstance(_c.func, ast.Name) and ast.dump(_c.args[0]) == ast.dump(_name)
                 and isinstance(_c.parent, ast.Expr)]
        if any(_c is not call and _c.func.id in ARGUMENTS for _c in _same):
            return [_own]
        return [_c.parent for _c in _same]

    def _pair(self, call, name, node, now, first, last, missing=True):
        """(from, to), each this much more. now: what they are. missing: whether one that is not said (all of the box) is to be."""
        if self.number(first) == "0" and self.number(last) == "0":
            return
        if node is None:
            if missing:
                self._give(call, name, f"({self.number(now[0] + first)}, {self.number(now[1] + last)})")
        elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2:
            self.add(node.elts[0], first)
            self.add(node.elts[1], last)
        elif self.value(node) is not None:
            self.put(node, f"({self.number(now[0] + first)}, {self.number(now[1] + last)})")
        elif first == last:
            self.put(node, self._shifted(node, first))
        else:
            self.put(node, f"({self.number(now[0] + first)}, {self.number(now[1] + last)})")

    def _shifted(self, node, dx, dy=None):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "shifted" and all(self.value(_a) is not None for _a in node.args[1:]):
            _by = [self.value(_a) + _d for _a, _d in zip(node.args[1:], (dx, dy or 0.0))]
            node = node.args[0]
        else:
            _by = [dx] if dy is None else [dx, dy]
        return f"shifted({self.source(node)}, {', '.join(map(self.number, _by))})"

    def _place(self, call, node, region, dx, dy):
        if node is None:
            _x, _y = region.circle[0]
            self._give(call, "at", f"({self.number(_x + dx)}, {self.number(_y + dy)})")
        elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2:
            self.add(node.elts[0], dx)
            self.add(node.elts[1], dy)
        else:
            self.put(node, self._shifted(node, dx, dy))

    def _points(self, node, dx, dy):
        _all = [node.elt] if isinstance(node, (ast.ListComp, ast.GeneratorExp)) else node.elts if isinstance(node, (ast.List, ast.Tuple)) else [None]
        if all(isinstance(_p, (ast.Tuple, ast.List)) and len(_p.elts) == 2 for _p in _all):
            for _p in _all:
                self.add(_p.elts[0], dx)
                self.add(_p.elts[1], dy)
        else:
            self.put(node, self._shifted(node, dx, dy))

    def _scale(self, node, x, kx, to_x, y, ky, to_y):
        if not isinstance(node, (ast.List, ast.Tuple)) or not all(isinstance(_p, (ast.List, ast.Tuple)) and len(_p.elts) == 2 and all(self.value(_v) is not None for _v in _p.elts) for _p in node.elts):
            raise DeckError(say("its points are not written as numbers", "점을 숫자로 적은 다각형이 아닙니다"))
        for _p in node.elts:
            for _v, _from, _k, _to in zip(_p.elts, (x, y), (kx, ky), (to_x, to_y)):
                self.put(_v, self.number(_to + (self.value(_v) - _from) * _k))


def call_name(call):
    """The node of the name it gives."""
    return next((_k.value for _k in call.keywords if _k.arg == "name"), None) or call.args[0]


def shifted(what, dx, dy=None):
    """A script's own (from, to), length, place or points, moved."""
    if dy is None:
        _a, _b = (0.0, what) if isinstance(what, (int, float)) else what
        return _a + dx, _b + dx
    _p = np.asarray(what, float) + [dx, dy]
    return tuple(_p) if _p.ndim == 1 else _p


# ── what can be taken hold of ──

def seen(region, z=None, above=None, through=(0.0, 1.0)):
    """Its closed lines in the picture: of x and y, cut at z, or from above of x and z, cut at the height `above`; through: what it takes of z
    when it does not say."""
    if above is None:
        return region.lines(z)
    if region.stands:
        _in = region.along is None or region.along[0] <= above <= region.along[1]
        return [] if not _in else [region.ring()] if region.circle else region.outlines
    _x0, _x1 = region.bounds()[:2]
    _x = np.linspace(_x0, _x1, 401)
    _x = _x[region.flat(_x, above) >= -1e-9 * (_x1 - _x0)]
    if len(_x) < 2:
        return []
    _z0, _z1 = region.along or through
    return [np.array([[_x[0], _z0], [_x[-1], _z0], [_x[-1], _z1], [_x[0], _z1]])]


def handles(region, z=None, above=None, through=(0.0, 1.0)):
    """[(what it does, x, y)]: ("stretch", sides), ("corner", index), ("turn",)."""
    if region.stands or region.circle or above is not None:
        _p = seen(region, z, above, through)
        if not _p:
            return []
        _x0, _y0, _x1, _y1 = _p[0][:, 0].min(), _p[0][:, 1].min(), _p[0][:, 0].max(), _p[0][:, 1].max()
        _mx, _my = (_x0 + _x1) / 2, (_y0 + _y1) / 2
        return [(("stretch", (_s,)), *_at) for _s, _at in (("left", (_x0, _my)), ("right", (_x1, _my)), ("bottom", (_mx, _y0)), ("top", (_mx, _y1)))]
    _x0, _x1, _y0, _y1 = (region.plain or region.bounds())[:4]
    _mx, _my, _a = (_x0 + _x1) / 2, (_y0 + _y1) / 2, math.radians(region.tilted)

    def at(x, y):
        return _mx + math.cos(_a) * (x - _mx) - math.sin(_a) * (y - _my), _my + math.sin(_a) * (x - _mx) + math.cos(_a) * (y - _my)
    _all = [(("corner", _i), *at(*_p)) for _i, _p in enumerate(region.corners)] if region.corners is not None else []
    for _sides, _x, _y in ((("left", "bottom"), _x0, _y0), (("right", "bottom"), _x1, _y0), (("right", "top"), _x1, _y1), (("left", "top"), _x0, _y1),
                           (("left",), _x0, _my), (("right",), _x1, _my), (("bottom",), _mx, _y0), (("top",), _mx, _y1)):
        if not _all or region.corners is None:
            _all.append((("stretch", _sides), *at(_x, _y)))
    return [*_all, (("turn",), *at(_mx, _y1 + 0.12 * max(_x1 - _x0, _y1 - _y0)))]
