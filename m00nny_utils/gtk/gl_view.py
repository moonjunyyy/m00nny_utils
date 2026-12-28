"""A GTK 4 widget that shows any view of gl/ (an object with realize, unrealize and draw(width, height, phase))."""
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402


class GLView(Gtk.GLArea):
    """period: seconds of one turn of the phase; None or 0 holds it still. on_error(message) hears of a failure once."""

    def __init__(self, view, period=None, on_error=None):
        super().__init__(hexpand=True, vexpand=True)
        self.view, self.on_error = view, on_error
        self.phase = 0.0
        self._period, self._last, self._tick, self._failed = None, None, None, False
        self.connect("realize", self._on_realize)
        self.connect("unrealize", self._on_unrealize)
        self.connect("render", self._on_render)
        self.set_period(period)

    def set_period(self, period):
        self._period = period or None
        if self._period and self._tick is None:
            self._last = None
            self._tick = self.add_tick_callback(self._on_tick)
        elif not self._period and self._tick is not None:
            self.remove_tick_callback(self._tick)
            self._tick = None

    def _on_tick(self, _widget, clock):
        _now = clock.get_frame_time() * 1e-6
        if self._last is not None:
            self.phase = (self.phase + 6.283185307179586 * (_now - self._last) / self._period) % 6.283185307179586
        self._last = _now
        self.queue_render()
        return True

    def _fail(self, error):
        if not self._failed and self.on_error:
            self.on_error(str(error))
        self._failed = True

    def _on_realize(self, _area):
        self.make_current()
        if self.get_error():
            self._fail(self.get_error().message)
            return
        try:
            self.view.realize()
        except (RuntimeError, ImportError, AttributeError) as _error:
            self._fail(_error)

    def _on_unrealize(self, _area):
        self.make_current()
        if not self.get_error():
            self.view.unrealize()

    def _on_render(self, _area, _context):
        if self._failed:
            return True
        _scale = self.get_scale_factor()
        try:
            self.view.draw(self.get_width() * _scale, self.get_height() * _scale, phase=self.phase)
        except (RuntimeError, ValueError) as _error:
            self._fail(_error)
        return True
