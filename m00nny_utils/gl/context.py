"""An OpenGL context without a window or a display (EGL), to draw to a picture on a server or in a test."""
import ctypes
from ctypes import c_char_p, c_int, c_uint, c_void_p

_SURFACELESS_PLATFORM = 0x31DD
_OPENGL_API, _OPENGL_ES_API = 0x30A2, 0x30A0
_OPENGL_BIT, _OPENGL_ES3_BIT = 0x0008, 0x0040
_RENDERABLE_TYPE, _SURFACE_TYPE, _NONE = 0x3040, 0x3033, 0x3038
_MAJOR, _MINOR, _PROFILE_MASK, _CORE_PROFILE = 0x3098, 0x30FB, 0x30FD, 0x1


class OffscreenContext:
    """`with OffscreenContext(): ...`: a context is current inside. Desktop GL 3.3 first, then ES 3.0."""

    def __init__(self):
        _egl = self._egl = ctypes.CDLL("libEGL.so.1")
        for _name, _result, _arguments in (
                ("eglGetProcAddress", c_void_p, [c_char_p]), ("eglGetDisplay", c_void_p, [c_void_p]),
                ("eglInitialize", c_uint, [c_void_p, c_void_p, c_void_p]), ("eglBindAPI", c_uint, [c_uint]),
                ("eglChooseConfig", c_uint, [c_void_p, c_void_p, c_void_p, c_int, c_void_p]),
                ("eglCreateContext", c_void_p, [c_void_p, c_void_p, c_void_p, c_void_p]),
                ("eglMakeCurrent", c_uint, [c_void_p] * 4), ("eglDestroyContext", c_uint, [c_void_p] * 2),
                ("eglGetError", c_int, [])):
            _function = getattr(_egl, _name)
            _function.restype, _function.argtypes = _result, _arguments
        self._display = self._open_display()
        self._context = self._create()

    def _open_display(self):
        _candidates = []
        _address = self._egl.eglGetProcAddress(b"eglGetPlatformDisplayEXT")
        if _address:
            _get = ctypes.CFUNCTYPE(c_void_p, c_uint, c_void_p, c_void_p)(_address)
            _candidates.append(lambda: _get(_SURFACELESS_PLATFORM, None, None))
        _candidates.append(lambda: self._egl.eglGetDisplay(None))
        for _candidate in _candidates:
            _display = _candidate()
            if _display and self._egl.eglInitialize(_display, None, None):
                return _display
        raise RuntimeError(f"EGL gives no display (error 0x{self._egl.eglGetError():04x})")

    def _create(self):
        for _api, _bit, _attributes in (
                (_OPENGL_API, _OPENGL_BIT, (_MAJOR, 3, _MINOR, 3, _PROFILE_MASK, _CORE_PROFILE, _NONE)),
                (_OPENGL_ES_API, _OPENGL_ES3_BIT, (_MAJOR, 3, _MINOR, 0, _NONE))):
            if not self._egl.eglBindAPI(_api):
                continue
            _config, _count = c_void_p(), c_int()
            _wanted = (c_int * 5)(_RENDERABLE_TYPE, _bit, _SURFACE_TYPE, 0, _NONE)
            if not self._egl.eglChooseConfig(self._display, _wanted, ctypes.byref(_config), 1, ctypes.byref(_count)) \
                    or not _count.value:
                continue
            _context = self._egl.eglCreateContext(self._display, _config, None, (c_int * len(_attributes))(*_attributes))
            if _context:
                self._api = _api
                return _context
        raise RuntimeError(f"EGL gives neither OpenGL 3.3 nor ES 3.0 (error 0x{self._egl.eglGetError():04x})")

    def __enter__(self):
        self._egl.eglBindAPI(self._api)
        if not self._egl.eglMakeCurrent(self._display, None, None, self._context):
            raise RuntimeError(f"the off-screen context cannot be made current (error 0x{self._egl.eglGetError():04x})")
        return self

    def __exit__(self, *_):
        self._egl.eglMakeCurrent(self._display, None, None, None)

    def close(self):
        if self._context:
            self._egl.eglDestroyContext(self._display, self._context)
            self._context = None
