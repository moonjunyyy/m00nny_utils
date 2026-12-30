"""A window of a field, curves under it and a panel of controls made from a dataclass of settings (util.params).

The window, its drawing and its workers are C++ (csrc/). Here the settings are read out of the dataclass and put back.

    class Program(Window):
        def changed(self, names):                       # the user set these; self.settings has them already
            self.submit("field", self.solve)            # beside the window; a newer request replaces an older one
        def solve(self):
            ...
            if not self.cancelled():
                self.field(values)                      # from any thread
    Program(Settings(), "Title").run()
"""
import dataclasses

import numpy as np

from ..util.params import describe
from .native import native
from .picture import _plain, plain_curves

# legend(title, low, middle, high, unit), span(x0, x1, y0, y1, ruler, unit, per), scale(value), axes(x, y), summary(group, text), step(group) and
# ask_file(title) are the C++ window's own.
_KINDS = {bool: "switch", int: "integer", float: "real"}


class Window(native.Window):
    """Every method but run may be called from any thread; see csrc/window.h."""

    def __new__(cls, *_, **__):
        return super().__new__(cls)

    def __init__(self, settings, title, x_label="", y_label="", width=1180, height=860, groups=(), panel=0, desk=False, panes=(), outline=False):
        """groups: (name, title, text) of the steps of the panel, which is then on the left; a setting says its group (util.params).
        desk: with menus, and panes that can be put elsewhere; panes: (name, what it is called) each.
        outline: in place of the panel a tree of what the simulation is made of, with the settings of what is chosen in it (tree, form), and a log."""
        self._desk = desk
        self.settings = settings
        self._infos = {_p.name: _p for _p in describe(settings)}
        super().__init__(title, [self._control(_p) for _p in self._infos.values()], width, height, x_label, y_label,
                         self._changed, self.picked, self.pointed, self.filed, list(groups), panel, self.event, desk, list(panes), outline)
        for _p in self._infos.values():
            if _p.tiles:
                for _i, _choice in enumerate(_p.choices):
                    self.glyph(_p.name, _i, _strokes(_p.glyph(_choice)))
        self._follow(self._infos)

    # what a program fills in; both are called by the window's thread and should return soon

    def changed(self, names):
        """The user has set these settings."""

    def picked(self, x):
        """The user points at this x of the curves."""

    def pointed(self, stage, x, y):
        """The button is pressed on the field ("begin"), moved ("move") or let go ("end") at x, y of its span."""

    def filed(self, path):
        """A file was dropped on the window, or chosen after ask_file."""

    def event(self, kind, name, number):
        """"key": one was pressed on the field (name: "delete", "ctrl+shift+z", ..); "cursor": the user's is on this line of a text control
        (name). True: it was for something."""
        return False

    def pressed(self, name):
        """A button of the panel (param(False, button=True))."""

    def segments(self, rows):
        """Lines over the field: x, y, x, y, how dark (0 .. 1) each."""
        super().segments(np.ascontiguousarray(rows, np.float32).reshape(-1, 5))

    def field(self, values):
        super().field(_plain(values))

    def curves(self, curves):
        """(x, y, name) each."""
        super().curves(plain_curves(curves))

    def set(self, name, value, tell=False):
        """Set a control from the program. tell: as if the user had, so that `changed` is called."""
        _info = self._infos[name]
        if not tell:
            self.settings = dataclasses.replace(self.settings, **{name: value})
            self._follow([name])
        super().set(name, self._kind(_info), self._to_control(_info, value), tell)

    @staticmethod
    def strokes(glyph):
        """A glyph as the window takes it."""
        return _strokes(glyph)

    def _follow(self, names):
        """The glyphs beside these controls, as their values are now."""
        for _p in (self._infos[_name] for _name in names):
            if _p.glyph is not None and not _p.tiles:
                self.glyph(_p.name, -1, _strokes(_p.glyph(getattr(self.settings, _p.name))))

    @staticmethod
    def _kind(info):
        return "button" if info.button else "lines" if info.lines else "choice" if info.choices is not None else _KINDS.get(info.type, "text")

    @staticmethod
    def _to_control(info, value):
        return list(info.choices).index(value) if info.choices is not None else value if info.type in _KINDS else str(value)

    def _control(self, info):
        return (info.name, info.label, info.help, self._kind(info), self._to_control(info, info.default), info.low, info.high,
                info.step, [str(_c) for _c in info.names or info.choices or ()], info.log, info.tiles, info.more,
                info.glyph is not None and not info.tiles, info.unit, self.group_of(info))

    def group_of(self, info):
        """Of a setting: where its control is; "tools" is beside the picture, "hidden" nowhere."""
        return info.group

    def _changed(self, changes):
        for _name in [_n for _n in changes if self._infos[_n].button]:
            del changes[_name]
            self.pressed(_name)
        _values = {_name: self._infos[_name].choices[_value] if self._infos[_name].choices is not None
                   else self._infos[_name].type(_value) for _name, _value in changes.items()}
        _values = {_name: _value for _name, _value in _values.items() if getattr(self.settings, _name) != _value}
        if _values:
            self.settings = dataclasses.replace(self.settings, **_values)
            self._follow(_values)
            self.changed(list(_values))


def _strokes(glyph):
    """(points, width, fill, color) each, of what a glyph gave: points alone, or with what is not the usual."""
    _all = []
    for _one in glyph:
        _points, _width, _fill, _color = (*_one, *(1.5, False, None)[len(_one) - 1:]) if isinstance(_one, tuple) else (_one, 1.5, False, None)
        _all.append((np.ascontiguousarray(_points, np.float32).reshape(-1, 2), float(_width), bool(_fill), _color))
    return _all
