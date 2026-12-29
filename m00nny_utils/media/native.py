"""The compiled part of the media files (csrc/): `from m00nny_utils.media.native import native`. It is built on the system's
FFmpeg libraries; see util/native_build.py for the rest."""
import os
import subprocess

from ..util.native_build import load_extension

_LIBRARIES = ("libavformat", "libavcodec", "libavfilter", "libavutil")


def _ffmpeg():
    """The versions of the FFmpeg libraries that can be built against."""
    try:
        _found = subprocess.run(["pkg-config", "--modversion", *_LIBRARIES], capture_output=True, text=True)
    except FileNotFoundError:
        _found = None
    if _found is None or _found.returncode:
        raise ImportError(
            "m00nny_utils: the media files are decoded by the system's FFmpeg libraries (5.1 or later), and pkg-config does not "
            "find their development packages: apt install pkg-config libavformat-dev libavfilter-dev; "
            "dnf install ffmpeg-free-devel; brew install pkgconf ffmpeg")
    return _found.stdout.split()


native = load_extension(os.path.dirname(os.path.abspath(__file__)), "_media", ffmpeg=_ffmpeg())
