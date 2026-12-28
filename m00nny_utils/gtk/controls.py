"""A panel of controls made from a dataclass of settings (util.params): a slider for a number with limits, a spin
button for one without, a list for choices, a switch for a bool, a line of text for the rest."""
import dataclasses

import gi
gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from ..util.params import describe  # noqa: E402


class ControlPanel(Gtk.Box):
    """on_change(settings, name) is called `delay` ms after the last change. names: which settings, in what order."""

    def __init__(self, settings, on_change=None, names=None, delay=60):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.settings, self.on_change, self.delay = settings, on_change, delay
        self._set, self._rows, self._pending, self._quiet = {}, {}, None, False
        _all = {_p.name: _p for _p in describe(settings)}
        for _name in names or _all:
            _info = _all[_name]
            _widget, self._set[_name] = self._control(_info)
            _label = Gtk.Label(label=_info.label, xalign=0, hexpand=True, mnemonic_widget=_widget)
            _inline = _info.type is bool
            _row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL if _inline else Gtk.Orientation.VERTICAL, spacing=2)
            _row.set_tooltip_text(_info.help or None)
            _row.append(_label)
            _row.append(_widget)
            self._rows[_name] = _row
            self.append(_row)

    def _control(self, info):
        _name = info.name
        if info.type is bool:
            _widget = Gtk.Switch(active=info.default, valign=Gtk.Align.CENTER)
            _widget.connect("notify::active", lambda _w, _p: self._changed(_name, _w.get_active()))
            return _widget, _widget.set_active
        if info.choices is not None:
            _choices = list(info.choices)
            _widget = Gtk.DropDown.new_from_strings([str(_c) for _c in _choices])
            _widget.set_selected(_choices.index(info.default))
            _widget.connect("notify::selected", lambda _w, _p: self._changed(_name, _choices[_w.get_selected()]))
            return _widget, lambda _v: _widget.set_selected(_choices.index(_v))
        if info.type in (int, float):
            _step = info.step or (1 if info.type is int else 0.01)
            _digits = 0 if info.type is int else max(0, len(f"{_step:.10f}".rstrip("0").split(".")[1]))
            if info.low is not None and info.high is not None:
                _widget = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, info.low, info.high, _step)
                _widget.set_draw_value(True)
                _widget.set_value_pos(Gtk.PositionType.RIGHT)
            else:
                _widget = Gtk.SpinButton.new_with_range(
                    -1e9 if info.low is None else info.low, 1e9 if info.high is None else info.high, _step)
            _widget.set_digits(_digits)
            _widget.set_value(info.default)
            _widget.connect("value-changed", lambda _w: self._changed(_name, info.type(round(_w.get_value(), _digits))))
            return _widget, _widget.set_value
        _widget = Gtk.Entry(text=str(info.default))
        _widget.connect("activate", lambda _w: self._changed(_name, info.type(_w.get_text())))
        return _widget, lambda _v: _widget.set_text(str(_v))

    def set(self, name, value):
        """Set a control from the program; on_change is not called for it."""
        self._quiet = True
        try:
            self._set[name](value)
        finally:
            self._quiet = False
        self.settings = dataclasses.replace(self.settings, **{name: value})

    def show_only(self, names):
        """Hide the settings that mean nothing at the moment."""
        for _name, _row in self._rows.items():
            _row.set_visible(_name in names)

    def _changed(self, name, value):
        if self._quiet or getattr(self.settings, name) == value:
            return
        self.settings = dataclasses.replace(self.settings, **{name: value})
        if self._pending is not None:
            GLib.source_remove(self._pending)
        self._pending = GLib.timeout_add(self.delay, self._tell, name)

    def _tell(self, name):
        self._pending = None
        if self.on_change:
            self.on_change(self.settings, name)
        return False
