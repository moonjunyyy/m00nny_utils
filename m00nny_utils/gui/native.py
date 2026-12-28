"""The compiled part of gui (csrc/), built when it is first imported and again when its source, Python or GTK changes.

`from m00nny_utils.gui.native import native`. Needs a C++20 compiler and CMake; for windows, GTK 4's development package.
LIBM00NNY_FORCE_REBUILD=1 builds anew, LIBM00NNY_DEBUG=1 builds without optimization, as for the rest of the library.
"""
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from ..util.signdir import get_file_hash

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOURCES = ("CMakeLists.txt", "csrc", os.path.join("..", "csrc", "common"))


def _gtk():
    """The version of the GTK 4 that can be built against, or None."""
    try:
        _found = subprocess.run(["pkg-config", "--modversion", "gtk4"], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return _found.stdout.strip() if _found.returncode == 0 else None


def _hashes():
    _files = []
    for _source in _SOURCES:
        _path = os.path.join(_HERE, _source)
        _files += [_path] if os.path.isfile(_path) else [os.path.join(_path, _f) for _f in os.listdir(_path) if not _f.startswith(".")]
    return {os.path.relpath(_f, _HERE): get_file_hash(_f) for _f in sorted(_files)}


def _build(library, debug):
    for _tool in ("cmake", os.environ.get("CXX", "c++")):
        if not shutil.which(_tool):
            raise ImportError(f"m00nny_utils.gui is built when first imported, and that needs {_tool}")
    print("m00nny_utils.gui: building (once) ..", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix="m00nny_gui_") as _folder:
        for _command in (["cmake", "-S", _HERE, "-B", _folder, f"-DPYTHON_INCLUDE={sysconfig.get_path('include')}",
                          f"-DCMAKE_BUILD_TYPE={'Debug' if debug else 'Release'}"],
                         ["cmake", "--build", _folder, "--parallel", str(max(1, (os.cpu_count() or 1) // 4))]):
            _run = subprocess.run(_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if _run.returncode:
                raise ImportError(f"m00nny_utils.gui could not be built: {' '.join(_command)}\n{_run.stdout[-4000:]}")
        # in place in one step: another process may have the old one loaded
        shutil.copy2(os.path.join(_folder, "_gui.so"), library + ".new")
        os.replace(library + ".new", library)


def _load():
    _debug = os.environ.get("LIBM00NNY_DEBUG", "0") == "1"
    # a folder for each Python and system: the tree may be shared between machines
    _folder = os.path.join(_HERE, "debug" if _debug else "release", sysconfig.get_config_var("SOABI"))
    os.makedirs(_folder, exist_ok=True)
    _library, _info = os.path.join(_folder, "_gui.so"), os.path.join(_folder, "build_info.json")
    _now = {"gtk": _gtk(), "files": _hashes()}
    with open(os.path.join(_folder, "lock"), "w") as _lock:
        fcntl.flock(_lock, fcntl.LOCK_EX)
        try:
            with open(_info) as f:
                _same = json.load(f) == _now and os.path.isfile(_library)
        except (OSError, ValueError):
            _same = False
        if not _same or os.environ.get("LIBM00NNY_FORCE_REBUILD", "0") == "1":
            _build(_library, _debug)
            with open(_info, "w") as f:
                json.dump(_now, f, indent=2)
    _spec = importlib.util.spec_from_file_location("m00nny_utils.gui._gui", _library)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    return _module


native = _load()
