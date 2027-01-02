"""The kernels as a Mac is given them, and how it is told of them. Where there is no Mac, by what stands for it (fake_metal.cpp): that compiles the very text, and runs it on the processor."""
import os
import platform
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAC = sys.platform == "darwin"
needs_metal = pytest.mark.skipif(not _MAC and (platform.machine() != "x86_64" or shutil.which("g++") is None), reason="no Mac, and nothing that stands for it")
WAVES = """
import numpy as np
from m00nny_utils.util import devices
from m00nny_utils.waves.outgoing import outgoing
assert devices.found()["mps"][0], devices.found()["mps"][1]
_random = np.random.default_rng(1)
_z = lambda _size, *_shape: _random.uniform(-_size, _size, _shape) + 1j * _random.uniform(-_size, _size, _shape)
_places, _centres, _k = 20 + _z(9, 300), _z(3, 7), np.array([4.1, 2 + .01j, .3 + 1j])
_a = _z(1, 7, 3, 9)
_one, _two = outgoing(_places, _centres, _k, _a, .2, 14, device="cpu"), outgoing(_places, _centres, _k, _a, .2, 14, device="mps", single=True)
assert np.abs(_one - _two).max() < 1e-4 * np.abs(_one).max() and np.abs(_one).max() > 0
try:
    devices.choose("it", device="mps", precision="double")
except ValueError as _error:
    assert "64" in str(_error) or "배정밀도" in str(_error)
else:
    raise AssertionError("it has no 64-bit numbers")
print("as the processor")
"""


@pytest.fixture(scope="session")
def metal(tmp_path_factory):
    """What a program needs in its environment to find it."""
    if _MAC:
        return {}
    _to = str(tmp_path_factory.mktemp("metal") / "fake.so")
    subprocess.run(["g++", "-std=c++20", "-O1", "-fPIC", "-shared", os.path.join(_HERE, "fake_metal.cpp"), "-o", _to, "-ldl"], check=True)
    return {"LIBM00NNY_METAL": _to}


@needs_metal
def test_it_does_what_the_processor_does(metal):
    _said = subprocess.run([sys.executable, "-c", WAVES], env=os.environ | metal, capture_output=True, text=True)
    assert "as the processor" in _said.stdout, _said.stderr


def test_every_pointer_says_what_it_points_into():
    from m00nny_utils.blocks.native import native as blocks
    from m00nny_utils.waves.native import native as waves
    for _text in (blocks.metal_text(), waves.metal_text()):
        for _line in _text.splitlines():
            if _line.lstrip().startswith(("#", "//")):
                continue
            for _found in re.finditer(r"(\w+\s+)?(const\s+)?\b(REAL|BITS|int|long|short)\s*\*", _line):
                assert (_found[1] or "").strip() in ("GLOBAL", "thread"), _line
        for _head in re.findall(r"kernel void \w+\(.*?\)\s*\n\{", _text, re.S):
            _numbers = [int(_n) for _n in re.findall(r"\[\[buffer\((\d+)\)\]\]", _head)]
            assert _numbers == list(range(len(_numbers))) and len(_numbers) < 31 and "double" not in _head
