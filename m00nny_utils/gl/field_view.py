"""A view of a real or complex field on a grid: one phase of its oscillation, or its size. NaN is drawn as solid."""
import numpy as np

from .context import OffscreenContext
from .loader import gl
from .objects import Framebuffer, Program, Texture

PALETTE_SIZE = 5
# low .. high, sRGB: the first about a neutral middle for a signed value, the second from light to dark for a size
DIVERGING = ((0.02, 0.19, 0.38), (0.26, 0.58, 0.76), (0.97, 0.97, 0.97), (0.84, 0.38, 0.30), (0.40, 0.00, 0.12))
SEQUENTIAL = ((0.99, 0.98, 0.94), (0.99, 0.80, 0.54), (0.93, 0.45, 0.32), (0.60, 0.16, 0.42), (0.17, 0.05, 0.27))

_FRAGMENT = """
in vec2 uv;
out vec4 color;
uniform sampler2D field;    // real part, imaginary part, 1 where the field is defined
uniform vec2 box_low, box_high;
uniform vec3 palette[PALETTE_SIZE];
uniform vec3 solid, background;
uniform float scale, phase;
uniform int magnitude;

vec3 at(ivec2 p) { return texelFetch(field, clamp(p, ivec2(0), textureSize(field, 0) - 1), 0).rgb; }

void main() {
    vec2 q = (uv - box_low) / (box_high - box_low);
    if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) { color = vec4(background, 1.0); return; }
    vec2 p = q * vec2(textureSize(field, 0)) - 0.5;
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec3 v = mix(mix(at(i), at(i + ivec2(1, 0)), f.x), mix(at(i + ivec2(0, 1)), at(i + ivec2(1, 1)), f.x), f.y);
    vec2 z = v.xy / max(v.z, 1e-6);
    float s = magnitude != 0 ? length(z) / scale : 0.5 + 0.5 * (z.x * cos(phase) + z.y * sin(phase)) / scale;
    s = clamp(s, 0.0, 1.0) * float(PALETTE_SIZE - 1);
    int k = min(int(s), PALETTE_SIZE - 2);
    vec3 shade = mix(palette[k], palette[k + 1], s - float(k));
    color = vec4(mix(solid, shade, smoothstep(0.35, 0.65, v.z)), 1.0);
}
"""


class FieldView:
    """set(values) at any time, from the thread that draws; draw(width, height, phase) with a context current.

    phase: the angle of exp(-i phase) the complex values have turned by. magnitude: draw |values| instead.
    scale: the value that takes the end of the palette; None: the `quantile` of |values|."""

    def __init__(self, magnitude=False, scale=None, quantile=0.995, solid=(0.25, 0.25, 0.27), background=(1, 1, 1),
                 diverging=DIVERGING, sequential=SEQUENTIAL):
        self.magnitude, self.scale, self.quantile = magnitude, scale, quantile
        self.solid, self.background = solid, background
        self.diverging, self.sequential = diverging, sequential
        self._values = self._program = self._texture = None
        self._stale = False
        self._auto_scale = 1.0

    @property
    def values(self):
        return self._values

    def set(self, values):
        """values: (rows, columns), real or complex, the first row lowest."""
        self._values = np.asarray(values)
        _size = np.abs(self._values[np.isfinite(self._values)])
        self._auto_scale = float(np.quantile(_size, self.quantile)) if _size.size else 1.0
        self._stale = True

    def realize(self):
        """Make the OpenGL objects in the current context (again, when the view has moved to another one)."""
        self._program = Program(_FRAGMENT.replace("PALETTE_SIZE", str(PALETTE_SIZE)))
        self._texture = Texture()
        self._stale = self._values is not None

    def unrealize(self):
        if self._program is not None:
            self._program.delete()
            self._texture.delete()
        self._program = self._texture = None

    def box(self, width, height):
        """The part of the viewport the field takes, (left, bottom, right, top) of 0..1: its shape is kept."""
        if self._values is None:
            return 0.0, 0.0, 1.0, 1.0
        _ratio = (self._values.shape[1] / self._values.shape[0]) / (width / height)
        _w, _h = min(1.0, _ratio), min(1.0, 1.0 / _ratio)
        return (1 - _w) / 2, (1 - _h) / 2, (1 + _w) / 2, (1 + _h) / 2

    def draw(self, width, height, phase=0.0):
        if self._program is None:
            self.realize()
        gl.ClearColor(*self.background, 1.0)
        gl.Clear(gl.COLOR_BUFFER_BIT)
        if self._values is None:
            return
        if self._stale:
            _defined = np.isfinite(self._values)
            _filled = np.where(_defined, self._values, 0)
            self._texture.update(np.stack([_filled.real, _filled.imag, _defined], axis=-1))
            self._stale = False
        _left, _bottom, _right, _top = self.box(width, height)
        self._program.draw(textures={"field": self._texture}, box_low=(_left, _bottom), box_high=(_right, _top),
                           palette=self.sequential if self.magnitude else self.diverging,
                           solid=self.solid, background=self.background, scale=float(self.scale or self._auto_scale or 1.0),
                           phase=float(phase), magnitude=bool(self.magnitude))
        gl.check("FieldView.draw")


def render(view, width, height, **kwargs):
    """The picture (height, width, 3) a view draws, without a window: for a file or a test."""
    _context = OffscreenContext()
    try:
        with _context:
            _picture = Framebuffer(width, height)
            with _picture:
                view.draw(width, height, **kwargs)
                _pixels = _picture.read()
            view.unrealize()
            _picture.delete()
        return _pixels
    finally:
        _context.close()
