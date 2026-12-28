"""OpenGL (3.3 core or ES 3.0) through ctypes: no binding package is needed, only the driver's own library.

A function is looked up when it is first called, in whatever context is current then (EGL's off-screen one of
gl.context, or a GTK GLArea): `from m00nny_utils.gl.loader import gl; gl.ClearColor(0, 0, 0, 1)`.
"""
import ctypes
import ctypes.util
import sys
from ctypes import c_char_p, c_float, c_int, c_ssize_t, c_ubyte, c_uint, c_void_p

_TYPES = {"i": c_int, "u": c_uint, "f": c_float, "s": c_ssize_t, "b": c_ubyte, "p": c_void_p, "z": c_char_p, "": None}

# name: (result, arguments), a letter each of _TYPES
_SIGNATURES = {
    "GetError": ("u", ""), "GetString": ("z", "u"), "GetIntegerv": ("", "up"),
    "ClearColor": ("", "ffff"), "Clear": ("", "u"), "Viewport": ("", "iiii"), "Enable": ("", "u"), "Disable": ("", "u"),
    "CreateShader": ("u", "u"), "ShaderSource": ("", "uipp"), "CompileShader": ("", "u"), "DeleteShader": ("", "u"),
    "GetShaderiv": ("", "uup"), "GetShaderInfoLog": ("", "uipp"),
    "CreateProgram": ("u", ""), "AttachShader": ("", "uu"), "LinkProgram": ("", "u"), "UseProgram": ("", "u"),
    "DeleteProgram": ("", "u"), "GetProgramiv": ("", "uup"), "GetProgramInfoLog": ("", "uipp"),
    "GetUniformLocation": ("i", "uz"), "Uniform1i": ("", "ii"),
    "Uniform1fv": ("", "iip"), "Uniform2fv": ("", "iip"), "Uniform3fv": ("", "iip"), "Uniform4fv": ("", "iip"),
    "GenVertexArrays": ("", "ip"), "BindVertexArray": ("", "u"), "DeleteVertexArrays": ("", "ip"),
    "DrawArrays": ("", "uii"),
    "GenTextures": ("", "ip"), "BindTexture": ("", "uu"), "DeleteTextures": ("", "ip"), "ActiveTexture": ("", "u"),
    "TexParameteri": ("", "uui"), "TexImage2D": ("", "uiiiiiuup"), "PixelStorei": ("", "ui"),
    "GenFramebuffers": ("", "ip"), "BindFramebuffer": ("", "uu"), "DeleteFramebuffers": ("", "ip"),
    "FramebufferTexture2D": ("", "uuuui"), "CheckFramebufferStatus": ("u", "u"),
    "ReadPixels": ("", "iiiiuup"), "Finish": ("", ""),
}


class GL:
    COLOR_BUFFER_BIT = 0x4000
    TRIANGLES = 4
    VENDOR, RENDERER, VERSION = 0x1F00, 0x1F01, 0x1F02
    MAX_TEXTURE_SIZE = 0x0D33
    UNPACK_ALIGNMENT, PACK_ALIGNMENT = 0x0CF5, 0x0D05
    FRAGMENT_SHADER, VERTEX_SHADER = 0x8B30, 0x8B31
    COMPILE_STATUS, LINK_STATUS, INFO_LOG_LENGTH = 0x8B81, 0x8B82, 0x8B84
    TEXTURE_2D, TEXTURE0 = 0x0DE1, 0x84C0
    TEXTURE_MAG_FILTER, TEXTURE_MIN_FILTER, TEXTURE_WRAP_S, TEXTURE_WRAP_T = 0x2800, 0x2801, 0x2802, 0x2803
    NEAREST, CLAMP_TO_EDGE = 0x2600, 0x812F
    FRAMEBUFFER, COLOR_ATTACHMENT0, FRAMEBUFFER_COMPLETE = 0x8D40, 0x8CE0, 0x8CD5
    UNSIGNED_BYTE, FLOAT = 0x1401, 0x1406
    RED, RG, RGB, RGBA = 0x1903, 0x8227, 0x1907, 0x1908
    R32F, RG32F, RGB32F, RGBA32F, RGBA8 = 0x822E, 0x8230, 0x8815, 0x8814, 0x8058

    def __init__(self):
        self._libraries = None

    def _address(self, name):
        if self._libraries is None:
            _names = (["/System/Library/Frameworks/OpenGL.framework/OpenGL"] if sys.platform == "darwin"
                      else ["libEGL.so.1", "libGL.so.1", "libGLESv2.so.2"])
            self._libraries = []
            for _name in _names:
                try:
                    self._libraries.append(ctypes.CDLL(_name))
                except OSError:
                    pass
            if not self._libraries:
                raise ImportError(f"no OpenGL library was found (looked for {', '.join(_names)})")
        for _library in self._libraries:
            if hasattr(_library, "eglGetProcAddress"):
                _library.eglGetProcAddress.restype = c_void_p
                _library.eglGetProcAddress.argtypes = [c_char_p]
                _address = _library.eglGetProcAddress(name.encode())
                if _address:
                    return _address
            if hasattr(_library, name):
                return ctypes.cast(getattr(_library, name), c_void_p).value
        raise AttributeError(f"the OpenGL driver has no {name}")

    def __getattr__(self, name):
        if name not in _SIGNATURES:
            raise AttributeError(f"{name}: not in the table of gl.loader; add its signature there")
        _result, _arguments = _SIGNATURES[name]
        _function = ctypes.CFUNCTYPE(_TYPES[_result], *[_TYPES[_a] for _a in _arguments])(self._address("gl" + name))
        setattr(self, name, _function)
        return _function

    def version(self):
        """(is it OpenGL ES, major, minor) of the current context."""
        _text = (self.GetString(self.VERSION) or b"").decode()
        if not _text:
            raise RuntimeError("no OpenGL context is current")
        _es = _text.startswith("OpenGL ES")
        _number = _text.removeprefix("OpenGL ES").split()[0].split(".")
        return _es, int(_number[0]), int(_number[1])

    def check(self, what):
        _error = self.GetError()
        if _error:
            raise RuntimeError(f"OpenGL error 0x{_error:04x} in {what}")


gl = GL()
