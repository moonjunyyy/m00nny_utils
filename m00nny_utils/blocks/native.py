"""The compiled part of blocks (csrc/): `from m00nny_utils.blocks.native import native`. OpenCL and CUDA are looked for when
they are asked for, not when it is built."""
import os

from ..util.native_build import DEVICE_SOURCES, load_extension

native = load_extension(os.path.dirname(os.path.abspath(__file__)), "_blocks", DEVICE_SOURCES)
