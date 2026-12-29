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

from ..util.params import describe
from .native import native
from .picture import _plain, plain_curves

_KINDS = {bool: "switch", int: "integer", float: "real"}


class Window(native.Window):
    """Every method but run may be called from any thread; see csrc/window.h."""

    def __new__(cls, *_, **__):
        return super().__new__(cls)

    def __init__(self, settings, title, x_label="", y_label="", width=1180, height=860):
        self.settings = settings
        self._infos = {_p.name: _p for _p in describe(settings)}
        super().__init__(title, [self._control(_p) for _p in self._infos.values()], width, height, x_label, y_label,
                         self._changed, self.picked)

    # what a program fills in; both are called by the window's thread and should return soon

    def changed(self, names):
        """The user has set these settings."""

    def picked(self, x):
        """The user points at this x of the curves."""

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
        super().set(name, self._kind(_info), self._to_control(_info, value), tell)

    @staticmethod
    def _kind(info):
        return "choice" if info.choices is not None else _KINDS.get(info.type, "text")

    @staticmethod
    def _to_control(info, value):
        return list(info.choices).index(value) if info.choices is not None else value if info.type in _KINDS else str(value)

    def _control(self, info):
        return (info.name, info.label, info.help, self._kind(info), self._to_control(info, info.default), info.low, info.high,
                info.step, [str(_c) for _c in info.choices or ()])

    def _changed(self, changes):
        _values = {_name: self._infos[_name].choices[_value] if self._infos[_name].choices is not None
                   else self._infos[_name].type(_value) for _name, _value in changes.items()}
        _values = {_name: _value for _name, _value in _values.items() if getattr(self.settings, _name) != _value}
        if _values:
            self.settings = dataclasses.replace(self.settings, **_values)
            self.changed(list(_values))
