"""The compiled part of gui (csrc/): `from m00nny_utils.gui.native import native`. For windows it needs GTK 4's development
package; see util/native_build.py for the rest."""
import os
import subprocess

from ..util.native_build import load_extension


def _gtk():
    """The version of the GTK 4 that can be built against, or None."""
    try:
        _found = subprocess.run(["pkg-config", "--modversion", "gtk4"], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return _found.stdout.strip() if _found.returncode == 0 else None


native = load_extension(os.path.dirname(os.path.abspath(__file__)), "_gui", gtk=_gtk())
