"""Curves against one axis, drawn with cairo: into any cairo context (gtk.plot_area shows it in a window) or a file."""
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cairo

COLORS = ((0.12, 0.31, 0.47), (0.55, 0.18, 0.02), (0.20, 0.45, 0.20))


@dataclass
class Plot:
    """curves: (x, y) pairs or (x, y, name). marker: an x to mark. y_low: the least the y axis starts at."""
    curves: Sequence = field(default_factory=list)
    x_label: str = ""
    y_label: str = ""
    marker: Optional[float] = None
    y_low: Optional[float] = 0.0


def ticks(low, high, count=5):
    """Round numbers between low and high, about `count` of them."""
    if not high > low:
        return [low]
    _raw = (high - low) / count
    _power = 10.0 ** math.floor(math.log10(_raw))
    _step = min((_m * _power for _m in (1, 2, 2.5, 5, 10)), key=lambda _s: abs(_s - _raw))
    _first = math.ceil(low / _step - 1e-9)
    return [_i * _step for _i in range(_first, math.floor(high / _step + 1e-9) + 1)]


def limits(plot):
    _x = [float(_v) for _c in plot.curves for _v in _c[0]]
    _y = [float(_v) for _c in plot.curves for _v in _c[1] if math.isfinite(_v)]
    _low = min(_y) if plot.y_low is None else plot.y_low
    _high = max(_y)
    return min(_x), max(_x), _low, _high + 0.06 * ((_high - _low) or 1.0)


def draw_plot(cr, width, height, plot, ink=(0.15, 0.15, 0.15), size=12.0):
    """Draw the plot into a cairo context; returns the (left, right) pixels of its x axis, or None when it is empty."""
    if not any(len(_c[0]) for _c in plot.curves):
        return None
    cr.set_font_size(size)
    _x0, _x1, _y0, _y1 = limits(plot)
    _names = [_c[2] for _c in plot.curves if len(_c) > 2]
    _y_ticks = [(_t, f"{_t:g}") for _t in ticks(_y0, _y1, 4)]
    _left = 14 + size * 1.5 + max(cr.text_extents(_s).width for _, _s in _y_ticks)
    _right, _top, _bottom = width - 16, 10 + (size * 1.5 if _names else 0), height - size * 3.4
    _px = lambda _v: _left + (_v - _x0) / ((_x1 - _x0) or 1.0) * (_right - _left)  # noqa: E731
    _py = lambda _v: _bottom - (_v - _y0) / ((_y1 - _y0) or 1.0) * (_bottom - _top)  # noqa: E731
    cr.set_line_width(1)
    for _t, _s in _y_ticks:
        cr.set_source_rgba(*ink, 0.12)
        cr.move_to(_left, _py(_t)), cr.line_to(_right, _py(_t)), cr.stroke()
        cr.set_source_rgb(*ink)
        cr.move_to(_left - 6 - cr.text_extents(_s).width, _py(_t) + size * 0.35), cr.show_text(_s)
    for _t in ticks(_x0, _x1, 6):
        _s = f"{_t:g}"
        cr.move_to(_px(_t) - cr.text_extents(_s).width / 2, _bottom + size * 1.3), cr.show_text(_s)
    cr.move_to(_left, _top), cr.line_to(_left, _bottom), cr.line_to(_right, _bottom), cr.stroke()
    cr.move_to((_left + _right - cr.text_extents(plot.x_label).width) / 2, height - size * 0.6), cr.show_text(plot.x_label)
    cr.save()
    cr.translate(size, (_top + _bottom + cr.text_extents(plot.y_label).width) / 2), cr.rotate(-math.pi / 2)
    cr.move_to(0, 0), cr.show_text(plot.y_label)
    cr.restore()
    if plot.marker is not None and _x0 <= plot.marker <= _x1:
        cr.set_source_rgba(*ink, 0.6)
        cr.move_to(_px(plot.marker), _top), cr.line_to(_px(plot.marker), _bottom), cr.stroke()
    _at = _left
    for _i, _curve in enumerate(plot.curves):
        cr.set_source_rgb(*COLORS[_i % len(COLORS)])
        cr.set_dash([6, 3] if _i % 2 else [])
        cr.set_line_width(1.8)
        _pen = False
        for _x, _y in zip(_curve[0], _curve[1]):
            if not math.isfinite(_y):
                _pen = False
                continue
            (cr.line_to if _pen else cr.move_to)(_px(float(_x)), _py(float(_y)))
            _pen = True
        cr.stroke()
        if len(_curve) > 2:
            cr.move_to(_at, size), cr.line_to(_at + 22, size), cr.stroke()
            cr.set_source_rgb(*ink)
            cr.move_to(_at + 28, size * 1.3), cr.show_text(_curve[2])
            _at += 44 + cr.text_extents(_curve[2]).width
    cr.set_dash([])
    return _left, _right


def save_plot(plot, path, width=800, height=300):
    _surface = cairo.ImageSurface(cairo.FORMAT_RGB24, width, height)
    _cr = cairo.Context(_surface)
    _cr.set_source_rgb(1, 1, 1), _cr.paint()
    draw_plot(_cr, width, height, plot, size=13.0)
    _surface.write_to_png(path)
