"""Extension modules built on the machine that uses them: at the first import, and again when what they are built from changes.

A module is a folder with a CMakeLists.txt of its own whose target is named as the module and takes PYTHON_INCLUDE
(gui/, media/, blocks/, waves/). It needs a C++20 compiler and CMake. LIBM00NNY_FORCE_REBUILD=1 builds anew, LIBM00NNY_DEBUG=1 builds
without optimization, as for the rest of the library.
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

from .signdir import get_file_hash


_SOURCES = ("CMakeLists.txt", "csrc", os.path.join("..", "csrc", "common"))
DEVICE_SOURCES = (*_SOURCES, os.path.join("..", "device"))      # of an extension that also works on a card


def load_extension(folder, name, sources=_SOURCES, **depends):
    """The module `name` of the package folder `folder`. depends: what else a build rests on, by name (a version, a flag)."""
    _debug = os.environ.get("LIBM00NNY_DEBUG", "0") == "1"
    # a folder for each Python and system: the tree may be shared between machines
    _place = os.path.join(folder, "debug" if _debug else "release", sysconfig.get_config_var("SOABI"))
    os.makedirs(_place, exist_ok=True)
    _library, _info = os.path.join(_place, name + ".so"), os.path.join(_place, "build_info.json")
    _now = {**depends, "files": _hashes(folder, sources)}
    with open(os.path.join(_place, "lock"), "w") as _lock:
        fcntl.flock(_lock, fcntl.LOCK_EX)
        try:
            with open(_info) as f:
                _same = json.load(f) == _now and os.path.isfile(_library)
        except (OSError, ValueError):
            _same = False
        if not _same or os.environ.get("LIBM00NNY_FORCE_REBUILD", "0") == "1":
            _build(folder, name, _library, _debug)
            with open(_info, "w") as f:
                json.dump(_now, f, indent=2)
    _spec = importlib.util.spec_from_file_location(f"m00nny_utils.{os.path.basename(folder)}.{name}", _library)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    return _module


def _hashes(folder, sources):
    _files = []
    for _source in sources:
        _path = os.path.join(folder, _source)
        _files += [_path] if os.path.isfile(_path) else [os.path.join(_path, _f) for _f in os.listdir(_path) if not _f.startswith(".")]
    return {os.path.relpath(_f, folder): get_file_hash(_f) for _f in sorted(_files)}


def _build(folder, name, library, debug):
    _what = f"m00nny_utils.{os.path.basename(folder)}"
    for _tool in ("cmake", os.environ.get("CXX", "c++")):
        if not shutil.which(_tool):
            raise ImportError(f"{_what} is built when first imported, and that needs {_tool}")
    print(f"{_what}: building (once) ..", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix="m00nny_build_") as _work:
        for _command in (["cmake", "-S", folder, "-B", _work, f"-DPYTHON_INCLUDE={sysconfig.get_path('include')}",
                          f"-DCMAKE_BUILD_TYPE={'Debug' if debug else 'Release'}"],
                         ["cmake", "--build", _work, "--parallel", str(max(1, (os.cpu_count() or 1) // 4))]):
            _run = subprocess.run(_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if _run.returncode:
                raise ImportError(f"{_what} could not be built: {' '.join(_command)}\n{_run.stdout[-4000:]}")
        # in place in one step: another process may have the old one loaded
        shutil.copy2(os.path.join(_work, name + ".so"), library + ".new")
        os.replace(library + ".new", library)
