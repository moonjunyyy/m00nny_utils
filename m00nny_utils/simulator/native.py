"""The compiled part of simulator (csrc/): `from m00nny_utils.simulator.native import native`."""
import os

from ..util.native_build import DEVICE_SOURCES, load_extension

native = load_extension(os.path.dirname(os.path.abspath(__file__)), "_solid", DEVICE_SOURCES)
