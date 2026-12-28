"""The OpenGL objects a drawing needs, each made in the context that is current: Program, Texture, Framebuffer."""
import ctypes
from ctypes import c_char_p, c_int, c_uint

import numpy as np

from .loader import gl

# one triangle over the whole viewport; `uv` runs 0..1 across it, from the lower left corner
FULLSCREEN_VERTEX = """
out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    uv = p;
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
"""


def _one(generate):
    _id = c_uint()
    generate(1, ctypes.byref(_id))
    return _id.value


class Program:
    """A shader program. The sources carry no #version: the one of the current context (GL or ES) is put before them."""

    def __init__(self, fragment, vertex=FULLSCREEN_VERTEX):
        _es, _major, _minor = gl.version()
        _head = ("#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n" if _es
                 else "#version 330 core\n")
        self.id = gl.CreateProgram()
        _shaders = []
        for _kind, _source in ((gl.VERTEX_SHADER, vertex), (gl.FRAGMENT_SHADER, fragment)):
            _shader = gl.CreateShader(_kind)
            _text = c_char_p((_head + _source).encode())
            gl.ShaderSource(_shader, 1, ctypes.byref(_text), None)
            gl.CompileShader(_shader)
            self._demand(_shader, gl.GetShaderiv, gl.COMPILE_STATUS, gl.GetShaderInfoLog)
            gl.AttachShader(self.id, _shader)
            _shaders.append(_shader)
        gl.LinkProgram(self.id)
        self._demand(self.id, gl.GetProgramiv, gl.LINK_STATUS, gl.GetProgramInfoLog)
        for _shader in _shaders:
            gl.DeleteShader(_shader)
        self._vertices = _one(gl.GenVertexArrays)
        self._locations = {}

    @staticmethod
    def _demand(target, get, status, get_log):
        _ok, _length = c_int(), c_int()
        get(target, status, ctypes.byref(_ok))
        if not _ok.value:
            get(target, gl.INFO_LOG_LENGTH, ctypes.byref(_length))
            _log = ctypes.create_string_buffer(max(_length.value, 1))
            get_log(target, len(_log), None, _log)
            raise RuntimeError("shader: " + _log.value.decode(errors="replace"))

    def _location(self, name):
        if name not in self._locations:
            self._locations[name] = gl.GetUniformLocation(self.id, name.encode())
        return self._locations[name]

    def draw(self, vertices=3, textures=None, **uniforms):
        """Draw the triangles with these uniforms: an int or bool, a float, a vector of 2 to 4, or an array of these."""
        gl.UseProgram(self.id)
        for _unit, (_name, _texture) in enumerate((textures or {}).items()):
            gl.ActiveTexture(gl.TEXTURE0 + _unit)
            gl.BindTexture(gl.TEXTURE_2D, _texture.id)
            gl.Uniform1i(self._location(_name), _unit)
        for _name, _value in uniforms.items():
            if isinstance(_value, (bool, int, np.integer)):
                gl.Uniform1i(self._location(_name), int(_value))
                continue
            _array = np.ascontiguousarray(np.atleast_1d(np.asarray(_value, np.float32)))
            _width = 1 if _array.ndim == 1 and _array.size == 1 else _array.shape[-1]
            {1: gl.Uniform1fv, 2: gl.Uniform2fv, 3: gl.Uniform3fv, 4: gl.Uniform4fv}[_width](
                self._location(_name), _array.size // _width, _array.ctypes.data)
        gl.BindVertexArray(self._vertices)
        gl.DrawArrays(gl.TRIANGLES, 0, vertices)
        gl.BindVertexArray(0)

    def delete(self):
        gl.DeleteProgram(self.id)
        gl.DeleteVertexArrays(1, ctypes.byref(c_uint(self._vertices)))


class Texture:
    """A 2D texture of an array (height, width[, 1..4]) of float32; its first row is the lowest.

    It is not filtered (ES 3.0 cannot filter 32-bit floats): a shader that wants in-between values mixes texels."""

    _FORMATS = {1: (gl.R32F, gl.RED), 2: (gl.RG32F, gl.RG), 3: (gl.RGB32F, gl.RGB), 4: (gl.RGBA32F, gl.RGBA)}

    def __init__(self, array=None):
        self.id = _one(gl.GenTextures)
        self.width = self.height = 0
        gl.BindTexture(gl.TEXTURE_2D, self.id)
        for _name, _value in ((gl.TEXTURE_MIN_FILTER, gl.NEAREST), (gl.TEXTURE_MAG_FILTER, gl.NEAREST),
                              (gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE), (gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)):
            gl.TexParameteri(gl.TEXTURE_2D, _name, _value)
        if array is not None:
            self.update(array)

    def update(self, array):
        _array = np.ascontiguousarray(np.asarray(array, np.float32))
        if _array.ndim == 2:
            _array = _array[..., None]
        self.height, self.width, _channels = _array.shape
        _limit = c_int()
        gl.GetIntegerv(gl.MAX_TEXTURE_SIZE, ctypes.byref(_limit))
        if max(self.width, self.height) > _limit.value:
            raise ValueError(f"a texture of {self.width} x {self.height} is over the driver's limit of {_limit.value}")
        _internal, _format = self._FORMATS[_channels]
        gl.BindTexture(gl.TEXTURE_2D, self.id)
        gl.PixelStorei(gl.UNPACK_ALIGNMENT, 4)
        gl.TexImage2D(gl.TEXTURE_2D, 0, _internal, self.width, self.height, 0, _format, gl.FLOAT, _array.ctypes.data)
        gl.check("Texture.update")

    def delete(self):
        gl.DeleteTextures(1, ctypes.byref(c_uint(self.id)))


class Framebuffer:
    """A picture to draw into: `with Framebuffer(w, h) as fb: view.draw(w, h); pixels = fb.read()`."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self._texture = _one(gl.GenTextures)
        gl.BindTexture(gl.TEXTURE_2D, self._texture)
        gl.TexImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, None)
        gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
        self.id = _one(gl.GenFramebuffers)
        gl.BindFramebuffer(gl.FRAMEBUFFER, self.id)
        gl.FramebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, self._texture, 0)
        if gl.CheckFramebufferStatus(gl.FRAMEBUFFER) != gl.FRAMEBUFFER_COMPLETE:
            raise RuntimeError("the framebuffer is not complete")

    def __enter__(self):
        gl.BindFramebuffer(gl.FRAMEBUFFER, self.id)
        gl.Viewport(0, 0, self.width, self.height)
        return self

    def __exit__(self, *_):
        gl.BindFramebuffer(gl.FRAMEBUFFER, 0)

    def read(self):
        """The picture as uint8 (height, width, 3), the top row first."""
        _pixels = np.empty((self.height, self.width, 4), np.uint8)
        gl.PixelStorei(gl.PACK_ALIGNMENT, 4)
        gl.ReadPixels(0, 0, self.width, self.height, gl.RGBA, gl.UNSIGNED_BYTE, _pixels.ctypes.data)
        gl.check("Framebuffer.read")
        return _pixels[::-1, :, :3].copy()

    def delete(self):
        gl.DeleteFramebuffers(1, ctypes.byref(c_uint(self.id)))
        gl.DeleteTextures(1, ctypes.byref(c_uint(self._texture)))
