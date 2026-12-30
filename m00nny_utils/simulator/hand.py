"""The hand on the picture of a deck: it takes hold of a thing, moves, stretches or turns it, and the script changes (edit.py). What is held stands
out in the script, and the line that the cursor is on in the picture."""
import math

import numpy as np

from ..util.words import keys, say
from .edit import Editor, handles, seen

NEAR, SNAP = 0.016, 0.009                       # of the wider side of the picture: how near a handle is to be hit; how near an edge draws
KEPT = 200                                      # texts to go back to
KEYS = keys(say("drag: move · handles: size, points, turn · Shift: straight, 15° · Alt: no snapping · arrows · Ctrl+D copy · Delete · Ctrl+Z",
           "끌기: 이동 · 손잡이: 크기, 점, 돌리기 · Shift: 곧게, 15° · Alt: 붙지 않게 · 화살표 · Ctrl+D 복제 · Delete · Ctrl+Z"))


class Hand:
    """window: the program (program.py)."""

    def __init__(self, window):
        self.window, self.held, self._grip, self._start, self._deck, self._new = window, None, None, None, None, None
        self.past, self.later, self._guides, self._back = [], [], [], False

    # ── what is held ──

    @property
    def scene(self):
        return self.window.scene

    @property
    def busy(self):
        return self._grip is not None

    def level(self):
        return self.window.simulator.level(self.scene, self.window.settings)

    def above(self):
        return self.window.simulator.above(self.scene, self.window.settings)

    def _editor(self):
        return Editor(self.scene, above=self.above() is not None)

    def _view(self, deck=None):
        """How handles() and seen() are asked."""
        return self.level(), self.above(), (deck or self.scene).sizes.get("z", (0.0, 1.0))

    def _bounds(self, thing):
        """Of a thing in the picture."""
        _b = thing.bounds()
        return _b[:4] if self.above() is None else (*_b[:2], *(self.scene.sizes["z"] if _b[4] is None else _b[4:6]))

    def thing(self, deck=None):
        """The one that is held: (its name, which of that name)."""
        if self.held is None or (deck or self.scene) is None:
            return None
        _of = [_r for _r in (deck or self.scene).things() if _r.name == self.held[0]]
        return _of[self.held[1]] if self.held[1] < len(_of) else None

    def hold(self, thing, mark=True):
        self.held = None if thing is None else (thing.name, [_r for _r in self.scene.things() if _r.name == thing.name].index(thing))
        if mark:
            self.window.mark("scene", *((-1, -1) if thing is None or thing.where is None else (thing.where[0] - 1, thing.where[2] - 1)))
        if thing is not None and self.window.model is not None:
            self.window.model.held(thing.where)
        self.draw()

    def at(self, x, y):
        """The uppermost thing at a place."""
        _z, _up = self.level(), self.above()
        _p = (np.array([x]), np.array([y]), None if _z is None else np.array([_z])) if _up is None else (np.array([x]), np.array([_up]), np.array([y]))
        return next((_r for _r in reversed(self.scene.things()) if _r.depth(*_p)[0] > 0), None)

    def reach(self):
        _x0, _x1, _y0, _y1 = self.window._seen
        return max(_x1 - _x0, _y1 - _y0)

    # ── the button ──

    def pointed(self, stage, x, y):
        if stage == "begin":
            self.window.taken()                 # what was typed and not taken yet counts first
            if self.scene is None or not self.scene.sizes:
                return False
            self._start, self._grip, self._new, self._deck = np.array([x, y]), None, None, None
            _held = self.thing()
            if _held is not None:
                _near = min(handles(_held, *self._view()), key=lambda _h: math.hypot(_h[1] - x, _h[2] - y), default=None)
                if _near is not None and math.hypot(_near[1] - x, _near[2] - y) < NEAR * self.reach():
                    self._grip = _near[0]
            if self._grip is None:
                self.hold(self.at(x, y))
                self._grip = None if self.held is None else ("move",)
            return self.held is not None
        if self._grip is None:
            return False
        if stage == "move":
            self.drag(np.array([x, y]))
            return True
        _new, self._grip, self._deck, self._guides = self._new, None, None, []
        if _new is None:
            self.draw()
            return False
        self.take(_new)
        return True

    def drag(self, to):
        _by, _keys = to - self._start, self.window.held()
        if np.hypot(*_by) < 0.004 * self.reach():
            self._new = self._deck = None
            return self.draw()
        try:
            self._new = self.act(self._grip, _by, to, _keys)
            self._deck = self.window.simulator.Scene(self._new, self.scene.folder, self.scene.known)
        except (ValueError, ArithmeticError, OSError) as _error:
            self._new = self._deck = None
            self.window.status(str(_error))
            return self.draw()
        self.window.status(self.said())
        self.draw()

    def act(self, grip, by, to=None, keys=""):
        """The text after it."""
        _thing, _edit = self.thing(), self._editor()
        if grip[0] == "turn":
            _b = _thing.plain or _thing.bounds()
            _middle = np.array([_b[0] + _b[1], _b[2] + _b[3]]) / 2
            _a, _c = self._start - _middle, to - _middle
            _turn = math.degrees(math.atan2(_a[0] * _c[1] - _a[1] * _c[0], _a @ _c))
            _step = 15 if "shift" in keys else 1
            return _edit.turn(_thing, _step * round((_turn + _thing.tilted) / _step) - _thing.tilted)
        if "shift" in keys and grip[0] != "stretch":
            by = np.where(np.abs(by) == np.abs(by).max(), by, 0.0)
        by = self.drawn_to(_thing, grip, by, "alt" in keys)
        if grip[0] == "move":
            return _edit.move(_thing, *by)
        if grip[0] == "corner":
            return _edit.corner(_thing, grip[1], *by)
        return _edit.stretch(_thing, grip[1], *by)

    def neat(self):
        """A step of 1, 2 or 5 that the eye can just tell."""
        _v = self.reach() / 400
        _ten = 10.0 ** math.floor(math.log10(_v))
        return next(_n * _ten for _n in (1, 2, 5, 10) if _n * _ten >= _v * 0.999)

    def drawn_to(self, thing, grip, by, free):
        """The way, so that an edge meets an edge of something else that is near, or is of round numbers."""
        _step, self._guides = self.neat(), []
        _out = np.round(by / _step) * _step
        if free or thing.tilted or grip[0] == "corner":
            return _out
        _own = self._bounds(thing)
        _others = [self._bounds(_r) for _r in self.scene.things() if _r.where != thing.where]
        for _i, _sides in ((0, ("left", "right")), (1, ("bottom", "top"))):
            if not by[_i]:
                continue
            _a, _b = _own[2 * _i:2 * _i + 2]
            _mine = [_a, _b, (_a + _b) / 2] if grip[0] == "move" else [_v for _v, _s in zip((_a, _b), _sides) if _s in grip[1]]
            _there = [*self.scene.sizes["xy"[_i] if self.above() is None else "xz"[_i]], *(_v for _o in _others for _v in (*_o[2 * _i:2 * _i + 2], (_o[2 * _i] + _o[2 * _i + 1]) / 2))]
            _best = min(((_t - _m - by[_i], _t) for _m in _mine for _t in _there), key=lambda _d: abs(_d[0]), default=None)
            if _best is not None and abs(_best[0]) < SNAP * self.reach():
                _out[_i] = by[_i] + _best[0]
                self._guides.append((_i, _best[1]))
        return _out

    def said(self):
        """The line of the script as it will be."""
        _t = self.thing(self._deck) if self._deck is not None else None
        return "" if _t is None or _t.where is None else " ".join(_l.strip() for _l in self._new.splitlines()[_t.where[0] - 1:_t.where[2]])

    def take(self, text):
        """A new text, and the same thing in hand."""
        self.window.write(text)
        self.hold(self.thing())

    # ── keys, and the cursor of the script ──

    def key(self, name):
        if name in ("ctrl+z", "ctrl+shift+z", "ctrl+y"):
            _from, _to = (self.past, self.later) if name == "ctrl+z" else (self.later, self.past)
            if not _from:
                return True
            _to.append(self.window.settings.scene)
            _text = _from.pop()
            self._back = True                   # this change is not one to go back from
            self.window.write(_text)
            self._back = False
            self.hold(self.thing())
            return True
        _thing = self.thing()
        if _thing is None:
            return False
        try:
            if name in ("Delete", "BackSpace"):
                _new, self.held = self._editor().delete(_thing), None
                self.take(_new)
            elif name == "ctrl+d":
                _new, _name = self._editor().copy(_thing, *(0.03 * self.reach() // self.neat() * self.neat(),) * 2)
                self.held = _name, 0
                self.take(_new)
            elif name == "Escape":
                self.hold(None)
            elif name.split("+")[-1] in ("Left", "Right", "Up", "Down"):
                _way = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, 1), "Down": (0, -1)}[name.split("+")[-1]]
                self.take(self._editor().move(_thing, *(np.array(_way) * self.neat() * (10 if "shift" in name else 1))))
            else:
                return False
        except ValueError as _error:
            self.window.status(str(_error))
        return True

    def left(self, text):
        """The script was this before it became another."""
        if not self._back:
            self.past = [*self.past[-KEPT:], text]
            self.later = []

    def line(self, number):
        """The user's cursor is on this line."""
        if self.scene is None or self.window.text("scene") != self.window.settings.scene:
            return
        _there = [_r for _r in self.scene.things() if _r.where and _r.where[0] - 1 <= number < _r.where[2]]
        if _there and (self.thing() is None or self.thing().where != _there[0].where):
            self.hold(_there[0])

    # ── what is drawn ──

    def draw(self):
        """Round what is held, its handles, and lines where it meets something."""
        _deck = self._deck or self.scene
        _thing = self.thing(_deck)
        if _thing is None or not self.window.simulator.editable(self.scene, self.window.settings):
            self.window.sketch(None)
            return
        _rows, _view, _s = [], self._view(_deck), 0.006 * self.reach()
        for _r in _deck.things():
            if _r is _thing or (_r.where == _thing.where and _r.where is not None):
                for _p in seen(_r, *_view):
                    _p = np.concatenate([_p, _p[:1]])
                    _rows.append(np.concatenate([_p[:-1], _p[1:], np.full((len(_p) - 1, 1), 1.0 if _r is _thing else 0.6)], -1))
        for _what, _x, _y in handles(_thing, *_view):
            if _what[0] == "turn":
                _t = np.linspace(0, 2 * np.pi, 13)
                _p = np.stack([_x + _s * np.cos(_t), _y + _s * np.sin(_t)], -1)
            else:
                _p = np.array([[_x - _s, _y - _s], [_x + _s, _y - _s], [_x + _s, _y + _s], [_x - _s, _y + _s], [_x - _s, _y - _s]])
            for _k in (1.0, 0.5):               # a frame in a frame: it reads as a solid mark
                _q = [_x, _y] + _k * (_p - [_x, _y])
                _rows.append(np.concatenate([_q[:-1], _q[1:], np.ones((len(_q) - 1, 1))], -1))
        _x0, _x1, _y0, _y1 = self.window._seen
        for _way, _at in self._guides if self._deck is not None else ():
            _rows.append(np.array([[_at, _y0, _at, _y1, 0.8]] if _way == 0 else [[_x0, _at, _x1, _at, 0.8]]))
        self.window.sketch(np.concatenate(_rows))

