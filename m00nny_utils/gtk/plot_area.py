"""A widget that shows a util.plot.Plot, and says which x is pointed at."""
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from ..util.plot import Plot, draw_plot, limits  # noqa: E402


class PlotArea(Gtk.DrawingArea):
    """on_pick(x) is called with the x under the pointer, on a click or a drag."""

    def __init__(self, plot=None, on_pick=None, height=180):
        super().__init__(hexpand=True, content_height=height)
        self.plot, self.on_pick, self._axis = plot or Plot(), on_pick, None
        self.set_draw_func(self._draw)
        if on_pick:
            self.set_cursor_from_name("crosshair")
            _drag = Gtk.GestureDrag()
            _drag.connect("drag-begin", lambda _g, _x, _y: self._pick(_x))
            _drag.connect("drag-update", lambda _g, _x, _y: self._pick(_g.get_start_point()[1] + _x))
            self.add_controller(_drag)

    def set(self, **changes):
        for _name, _value in changes.items():
            setattr(self.plot, _name, _value)
        self.queue_draw()

    def _draw(self, _area, cr, width, height):
        _color = self.get_color()
        self._axis = draw_plot(cr, width, height, self.plot, ink=(_color.red, _color.green, _color.blue))

    def _pick(self, x):
        if self._axis is None:
            return
        _left, _right = self._axis
        _x0, _x1, *_ = limits(self.plot)
        self.on_pick(_x0 + min(max((x - _left) / (_right - _left), 0.0), 1.0) * (_x1 - _x0))
