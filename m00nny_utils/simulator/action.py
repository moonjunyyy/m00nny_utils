"""What moves when it is told to: a part that turns about its hinge or goes from here to there, in so much time, at a key, at a button or by itself
at a time. A program that goes on in time asks a Motion where its part is.

    action("flap", key="f", turn=-30, about=(53.5, 49.5), over=80)
"""
import math
from typing import NamedTuple

from ..util.words import say


class Action(NamedTuple):
    name: str
    parts: tuple                                # names of regions
    key: str                                    # "" : none
    turn: object                                # degrees, or a function of the time since it began
    move: object                                # (dx, dy), or such a function
    over: float
    about: tuple                                # or None: the middle of the part
    at: float                                   # or None


class Motion:
    """One action as it goes: share is how far it is on its way, 0 .. 1. A second push sends it back from where it is."""

    def __init__(self, action, unit=1.0, length="µm"):
        """unit: how much of the time of the program is 1 of the action's; length: what its lengths are called."""
        self.action, self.over = action, max(action.over * unit, 1e-9)
        self.free = callable(action.turn) or callable(action.move)      # it goes on for as long as it is on
        self.unit, self.length, self.on = unit, length, False
        self._from, self._since = 0.0, None     # the share it had when it was pushed, and when that was
        self._ran, self._begun = 0.0, None
        self.asked = False                      # by a button: taken at the next step, by the thread that reckons
        self.due = None if action.at is None else action.at * unit

    def push(self):
        self.asked = not self.asked

    def step(self, time):
        """What was asked for begins now."""
        if self.due is not None and time >= self.due - 1e-12:
            self.due, self.asked = None, not self.asked
        if self.asked:
            self.asked = False
            if self.free:
                self._ran, self._begun = self.ran(time), None if self.on else time
            else:
                self._from, self._since = self.share(time), time
            self.on = not self.on

    def ran(self, time):
        return self._ran + (0.0 if self._begun is None else time - self._begun)

    def share(self, time):
        if self._since is None:
            return self._from
        _to = 1.0 if self.on else 0.0
        _long = self.over * max(abs(_to - self._from), 1e-9)
        _t = min(max((time - self._since) / _long, 0.0), 1.0)
        return self._from + (_to - self._from) * (1 - math.cos(math.pi * _t)) / 2

    def moving(self, time):
        """Whether it is on its way at this time, or about to be."""
        if self.asked:
            return True
        if self.free:
            return self.on
        return self._since is not None and time < self._since + self.over * max(abs((1.0 if self.on else 0.0) - self._from), 1e-9)

    def pose(self, time):
        """(degrees, dx, dy) from where the script has it."""
        _a = self.action
        if self.free:
            _t = self.ran(time) / self.unit
            _turn = _a.turn(_t) if callable(_a.turn) else (_a.turn or 0.0)
            _move = _a.move(_t) if callable(_a.move) else (_a.move or (0.0, 0.0))
            return float(_turn), float(_move[0]), float(_move[1])
        _s = self.share(time) + 0.0             # no -0
        _dx, _dy = _a.move or (0.0, 0.0)
        return _s * (_a.turn or 0.0) + 0.0, _s * _dx + 0.0, _s * _dy + 0.0

    def rate(self, time):
        """The same a time of the program: how fast."""
        _h = 1e-3 * (self.over if not self.free else self.unit)
        _b, _c = self.pose(time - _h), self.pose(time + _h)
        return tuple((_y - _x) / (2 * _h) for _x, _y in zip(_b, _c)) if self.moving(time) else (0.0, 0.0, 0.0)

    def said(self, time):
        """Where it is now, in words."""
        _turn, _dx, _dy = self.pose(time)
        return " ".join(_w for _w in (f"{_turn:+.1f}°" if self.action.turn is not None else "", f"({_dx:+.1f}, {_dy:+.1f}) {self.length}" if self.action.move is not None else "") if _w)


def label(action, motion=None, time=0.0):
    """Of its button."""
    _key = f"[{action.key.upper()}]  " if action.key else ""
    if motion is None:
        return _key + action.name
    _state = say("moving", "움직이는 중") if motion.moving(time) else ""
    return "  ".join(_w for _w in (_key + action.name, motion.said(time), _state) if _w)
