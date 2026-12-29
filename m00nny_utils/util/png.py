"""A PNG file from an array, with the standard library alone."""
import struct
import zlib

import numpy as np


def save_png(path, pixels):
    """pixels: uint8, (height, width, 3) or (height, width), the top row first."""
    _pixels = np.ascontiguousarray(pixels)
    if _pixels.dtype != np.uint8 or not (_pixels.ndim == 2 or (_pixels.ndim == 3 and _pixels.shape[2] == 3)):
        raise ValueError(f"save_png takes uint8 of (h, w, 3) or (h, w), not {_pixels.dtype} of {_pixels.shape}")
    _height, _width = _pixels.shape[:2]
    _rows = np.zeros((_height, 1 + _pixels.size // _height), np.uint8)
    _rows[:, 1:] = _pixels.reshape(_height, -1)
    _chunk = lambda _kind, _data: (struct.pack(">I", len(_data)) + _kind + _data  # noqa: E731
                                   + struct.pack(">I", zlib.crc32(_kind + _data)))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", struct.pack(">IIBBBBB", _width, _height, 8, 2 if _pixels.ndim == 3 else 0, 0, 0, 0))
                + _chunk(b"IDAT", zlib.compress(_rows.tobytes(), 6)) + _chunk(b"IEND", b""))
