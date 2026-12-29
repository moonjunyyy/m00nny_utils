"""Shapes out of files: a picture (PNG, and what the system's FFmpeg reads), an SVG, a body of triangles (STL, OBJ), a drawing
of a body in views. Each becomes marks: bytes [height][width], the top row first, or [x][y][z], 1 where it is solid."""
import math
import os
import re
import struct
import xml.etree.ElementTree as ElementTree
import zlib

import numpy as np

from .native import native
from ..util.words import say

PICTURES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff")
BODIES = (".stl", ".obj")
FINE = 1024                                     # pixels along the longer side of an SVG


def marks(path):
    """The dark parts of a picture (what is transparent is nothing), or the filled parts of an SVG: bytes, and width / height."""
    if path.lower().endswith(".svg"):
        return svg(path)
    _dark = _darkness(path)
    if not _dark.any():
        raise ValueError(f"{os.path.basename(path)}: " + say("nothing in it is dark; what is dark becomes a wall", "어두운 곳이 없습니다. 어두운 곳이 벽이 됩니다"))
    return _dark, _dark.shape[1] / _dark.shape[0]


def _darkness(path):
    return np.ascontiguousarray(ink(path) > 0.5, np.uint8)


def ink(path):
    """How dark each dot of a picture is, 0 .. 1 [height][width]; what is transparent is nothing."""
    try:
        _pixels = png(path)
    except _NotOurs:
        from ..util.imagefile import Image
        _pixels = np.asarray(Image(path)[:])
    _pixels = _pixels.astype(float) / 255
    _light = _pixels[..., :3].mean(-1)
    if _pixels.shape[-1] == 4:
        _light = 1 - (1 - _light) * _pixels[..., 3]
    return 1 - _light


class _NotOurs(Exception):
    pass


def png(path):
    """uint8 [height][width][3 or 4] of a PNG, with the standard library alone (8 bits or fewer, not interlaced)."""
    with open(path, "rb") as f:
        _data = f.read()
    if _data[:8] != b"\x89PNG\r\n\x1a\n":
        raise _NotOurs
    _at, _packed, _palette, _clear = 8, [], None, None
    while _at + 8 <= len(_data):
        _size, _kind = struct.unpack(">I4s", _data[_at:_at + 8])
        _part = _data[_at + 8:_at + 8 + _size]
        _at += 12 + _size
        if _kind == b"IHDR":
            _width, _height, _bits, _color, _, _, _laced = struct.unpack(">IIBBBBB", _part)
            if _bits > 8 or _laced:
                raise _NotOurs
        elif _kind == b"PLTE":
            _palette = np.frombuffer(_part, np.uint8).reshape(-1, 3)
        elif _kind == b"tRNS":
            _clear = np.frombuffer(_part, np.uint8)
        elif _kind == b"IDAT":
            _packed.append(_part)
    _step = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[_color]
    _raw = np.frombuffer(zlib.decompress(b"".join(_packed)), np.uint8).reshape(_height, -1)
    _rows, _before = np.empty((_height, _raw.shape[1] - 1), np.uint8), np.zeros(_raw.shape[1] - 1, np.uint8)
    for _y in range(_height):
        _way, _row = _raw[_y, 0], _raw[_y, 1:]
        if _way == 1:
            _row = np.cumsum(_row.reshape(-1, _step), axis=0, dtype=np.uint8).ravel()
        elif _way == 2:
            _row = _row + _before
        elif _way in (3, 4):
            _row = _filtered(_way, _row.tobytes(), _before.tobytes(), _step)
        _rows[_y] = _before = _row
    if _bits < 8:                               # several dots in a byte
        _rows = np.unpackbits(_rows, axis=1).reshape(_height, -1, _bits)[:, :_width] @ (1 << np.arange(_bits)[::-1])
        _rows = (_rows if _color == 3 else _rows * 255 // ((1 << _bits) - 1)).astype(np.uint8)
    _rows = _rows.reshape(_height, _width, _step)
    if _color == 3:
        _all = np.full((len(_palette), 4), 255, np.uint8)
        _all[:, :3] = _palette
        if _clear is not None:
            _all[:len(_clear), 3] = _clear
        return _all[_rows[..., 0]]
    return {1: lambda: np.repeat(_rows, 3, -1), 2: lambda: _rows[..., [0, 0, 0, 1]]}.get(_step, lambda: _rows)()


def _filtered(way, row, before, step):
    _out = bytearray(row)
    for _i in range(len(_out)):
        _left, _up = _out[_i - step] if _i >= step else 0, before[_i]
        if way == 3:
            _guess = (_left + _up) // 2
        else:
            _corner = before[_i - step] if _i >= step else 0
            _p = _left + _up - _corner
            _guess = min((_left, _up, _corner), key=lambda _c: abs(_p - _c))
        _out[_i] = (_out[_i] + _guess) & 255
    return np.frombuffer(bytes(_out), np.uint8)


# ── SVG ──

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def svg(path):
    """What an SVG fills, and lines of its own width; words, pictures and masks in it are passed over."""
    _found = []
    _walk(ElementTree.parse(path).getroot(), np.eye(3), {"fill": "black", "stroke": "none", "stroke-width": "1", "fill-rule": "nonzero"}, _found)
    if not _found:
        raise ValueError(f"{os.path.basename(path)}: " + say("no shape in it is filled or drawn", "채우거나 그은 도형이 없습니다"))
    _all = np.concatenate([_p for _shape in _found for _p in _shape[0]])
    _low, _high = _all.min(0), _all.max(0)
    _scale = FINE / max(*(_high - _low), 1e-12)
    _width, _height = (max(1, math.ceil(_s)) for _s in (_high - _low) * _scale)
    _marks = np.zeros((_height, _width), np.uint8)
    for _outlines, _parity in _found:
        _starts = np.cumsum([0] + [len(_p) for _p in _outlines[:-1]]).astype(np.int32)
        _points = np.ascontiguousarray((np.concatenate(_outlines) - _low) * _scale, np.float64)
        _marks |= np.frombuffer(native.fill(_points, _starts, _width, _height, _parity), np.uint8).reshape(_height, _width)
    return _marks, _width / _height


def _walk(node, matrix, style, found):
    _kind = node.tag.rsplit("}", 1)[-1] if isinstance(node.tag, str) else ""
    if _kind in ("defs", "clipPath", "mask", "symbol", "marker", "pattern", "metadata"):
        return
    _style = {**style, **{_k: node.get(_k) for _k in style if node.get(_k)}}
    for _pair in (node.get("style") or "").split(";"):
        _name, _, _value = _pair.partition(":")
        if _name.strip() in style:
            _style[_name.strip()] = _value.strip()
    if "none" in ((node.get("display") or ""), re.sub(r".*display\s*:\s*(\w+).*", r"\1", node.get("style") or "")):
        return
    _matrix = matrix @ _transform(node.get("transform"))
    _lines = _outlines(_kind, node)
    if _lines:
        _place = lambda _p: _p @ _matrix[:2, :2].T + _matrix[:2, 2]     # noqa: E731
        if _style["fill"] not in ("none", "transparent") and _kind != "line":
            found.append(([_place(_p) for _p, _ in _lines if len(_p) > 2] or [_place(_lines[0][0])], _style["fill-rule"] == "evenodd"))
        if _style["stroke"] not in ("none", "transparent"):
            _half = float(re.match(_NUMBER, _style["stroke-width"]).group()) / 2 if re.match(_NUMBER, _style["stroke-width"]) else 0.5
            for _p, _closed in _lines:
                _ends = zip(_p, np.roll(_p, -1, 0) if _closed else _p[1:])
                found += [([_place(_band(_a, _b, _half))], False) for _a, _b in _ends]
    for _child in node:
        _walk(_child, _matrix, _style, found)


def _band(a, b, half):
    """A line with round ends, as an outline."""
    _angle = math.atan2(b[1] - a[1], b[0] - a[0])
    _turn = np.linspace(math.pi / 2, 3 * math.pi / 2, 9) + _angle
    _round = half * np.stack([np.cos(_turn), np.sin(_turn)], -1)
    return np.concatenate([a + _round, b - _round])


def _transform(text):
    _all = np.eye(3)
    for _name, _inside in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        _v = [float(_n) for _n in re.findall(_NUMBER, _inside)]
        _m = np.eye(3)
        if _name == "matrix":
            _m[:2] = np.array(_v).reshape(3, 2).T
        elif _name == "translate":
            _m[:2, 2] = _v[0], _v[1] if len(_v) > 1 else 0
        elif _name == "scale":
            _m[0, 0], _m[1, 1] = _v[0], _v[1] if len(_v) > 1 else _v[0]
        elif _name == "rotate":
            _c, _s = math.cos(math.radians(_v[0])), math.sin(math.radians(_v[0]))
            _m[:2, :2] = [[_c, -_s], [_s, _c]]
            if len(_v) == 3:
                _m[:2, 2] = np.array(_v[1:]) - _m[:2, :2] @ _v[1:]
        elif _name in ("skewX", "skewY"):
            _m[(0, 1) if _name == "skewX" else (1, 0)] = math.tan(math.radians(_v[0]))
        _all = _all @ _m
    return _all


def _outlines(kind, node):
    """(points, closed) each."""
    _get = lambda _n: float(re.match(_NUMBER, node.get(_n)).group()) if node.get(_n) else 0.0      # noqa: E731
    if kind == "rect":
        _x, _y, _w, _h = (_get(_n) for _n in ("x", "y", "width", "height"))
        return [(np.array([[_x, _y], [_x + _w, _y], [_x + _w, _y + _h], [_x, _y + _h]]), True)] if _w and _h else []
    if kind in ("circle", "ellipse"):
        _rx, _ry = (_get("r"),) * 2 if kind == "circle" else (_get("rx"), _get("ry"))
        _a = np.linspace(0, 2 * math.pi, 97)[:-1]
        return [(np.stack([_get("cx") + _rx * np.cos(_a), _get("cy") + _ry * np.sin(_a)], -1), True)] if _rx and _ry else []
    if kind == "line":
        return [(np.array([[_get("x1"), _get("y1")], [_get("x2"), _get("y2")]]), False)]
    if kind in ("polygon", "polyline"):
        _p = [float(_n) for _n in re.findall(_NUMBER, node.get("points") or "")]
        return [(np.array(_p[:len(_p) // 2 * 2]).reshape(-1, 2), kind == "polygon")] if len(_p) >= 4 else []
    return _path(node.get("d") or "") if kind == "path" else []


def _path(text):
    _tokens = re.findall(r"[MmZzLlHhVvCcSsQqTtAa]|" + _NUMBER, text)
    _all, _line, _i, _way = [], [], 0, ""
    _here = _start = _bend = np.zeros(2)

    def _end(closed):
        nonlocal _line
        if len(_line) > 1:
            _all.append((np.array(_line), closed))
        _line = []

    while _i < len(_tokens):
        if _tokens[_i].isalpha():
            _way, _i = _tokens[_i], _i + 1
            if _way in "Zz":
                _end(True)
                _here, _bend = _start, _start
                _line = [_here]
                continue
        elif not _way or _way in "Zz":
            break
        _need = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}[_way.upper()]
        if _way in "Aa":                        # the two flags of an arc may stand without a space
            _v, _rest = [], _tokens[_i:]
            while len(_v) < 7 and _rest:
                _one = _rest.pop(0)
                if len(_v) in (3, 4) and len(_one) > 1:
                    _rest.insert(0, _one[1:])
                    _one = _one[0]
                _v.append(float(_one))
            _tokens[_i:] = [""] * 7 + _rest
        else:
            _v = [float(_t) for _t in _tokens[_i:_i + _need]]
        if len(_v) < _need:
            break
        _i += _need
        _from = _here if _way.islower() else np.zeros(2)
        _kind = _way.upper()
        if _kind == "M":
            _end(False)
            _here = _start = _bend = _from + _v
            _line, _way = [_here], "l" if _way == "m" else "L"
            continue
        if _kind in "LHV":
            _next = {"L": lambda: _from + _v, "H": lambda: np.array([_from[0] + _v[0], _here[1]]), "V": lambda: np.array([_here[0], _from[1] + _v[0]])}[_kind]()
            _line.append(_next)
            _here = _bend = _next
        elif _kind == "A":
            _next = _from + _v[5:]
            _line += _arc(_here, _next, *_v[:5])
            _here = _bend = _next
        else:
            _p = [_from + _v[_k:_k + 2] for _k in range(0, _need, 2)]
            if _kind in "ST":
                _p.insert(0, 2 * _here - _bend)
            if _kind in "QT":
                _bend = _p[0]
                _p = [_here + 2 / 3 * (_p[0] - _here), _p[1] + 2 / 3 * (_p[0] - _p[1]), _p[1]]
            else:
                _bend = _p[1]
            _t = np.linspace(0, 1, 25)[1:, None]
            _line += list((1 - _t) ** 3 * _here + 3 * (1 - _t) ** 2 * _t * _p[0] + 3 * (1 - _t) * _t**2 * _p[1] + _t**3 * _p[2])
            _here = _p[2]
    _end(False)
    return _all


def _arc(a, b, rx, ry, lean, large, sweep):
    rx, ry = abs(rx), abs(ry)
    if not rx or not ry or np.allclose(a, b):
        return [b]
    _c, _s = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    _turn = np.array([[_c, _s], [-_s, _c]])
    _x, _y = _turn @ (a - b) / 2
    _over = math.sqrt(max(1.0, (_x / rx) ** 2 + (_y / ry) ** 2))
    rx, ry = rx * _over, ry * _over
    _f = math.sqrt(max(0.0, (rx * ry) ** 2 / ((rx * _y) ** 2 + (ry * _x) ** 2) - 1)) * (-1 if bool(large) == bool(sweep) else 1)
    _m = np.array([_f * rx * _y / ry, -_f * ry * _x / rx])
    _from, _to = (math.atan2((_k * _y - _m[1]) / ry, (_k * _x - _m[0]) / rx) for _k in (1, -1))
    _way = (_to - _from) % (2 * math.pi) - (0 if sweep else 2 * math.pi)
    _t = _from + _way * np.linspace(0, 1, max(3, math.ceil(abs(_way) / 0.1)))[1:]
    return list(np.stack([_m[0] + rx * np.cos(_t), _m[1] + ry * np.sin(_t)], -1) @ _turn + (a + b) / 2)


# ── bodies ──

def triangles(path):
    """[n][3][3] of an STL (of numbers or of words) or an OBJ."""
    with open(path, "rb") as f:
        _data = f.read()
    if path.lower().endswith(".obj"):
        _points, _faces = [], []
        for _line in _data.decode("utf-8", "replace").splitlines():
            _part = _line.split()
            if _part[:1] == ["v"]:
                _points.append([float(_n) for _n in _part[1:4]])
            elif _part[:1] == ["f"]:
                _at = [int(_p.split("/")[0]) for _p in _part[1:]]
                _at = [_a - 1 if _a > 0 else len(_points) + _a for _a in _at]
                _faces += [[_at[0], _at[_k], _at[_k + 1]] for _k in range(1, len(_at) - 1)]
        _all = np.array(_points, float).reshape(-1, 3)[np.array(_faces, int).reshape(-1, 3)]
    else:
        _count = struct.unpack("<I", _data[80:84])[0] if len(_data) >= 84 else -1
        if len(_data) == 84 + 50 * _count:
            _all = np.frombuffer(_data, np.dtype([("n", "<3f4"), ("p", "<9f4"), ("a", "<u2")]), _count, 84)["p"].reshape(-1, 3, 3).astype(float)
        else:
            _all = np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", _data), "S32").astype(float).reshape(-1, 3, 3)
    if not len(_all):
        raise ValueError(f"{os.path.basename(path)}: " + say("no triangles in it", "삼각형이 없습니다"))
    return _all


def body(path, fine):
    """bytes [x][y][z] of what is inside, y upward (files have z upward: it becomes y, and their y goes away from the viewer),
    and the sides in shares of x. fine: places along the longest side."""
    _t = triangles(path)
    _t = np.stack([_t[..., 0], _t[..., 2], -_t[..., 1]], -1)
    _low, _side = _t.min((0, 1)), np.maximum(np.ptp(_t, axis=(0, 1)), 1e-12)
    _n = [max(1, math.ceil(fine * _s / _side.max())) for _s in _side]
    _in = np.frombuffer(native.voxels(np.ascontiguousarray((_t - _low) / _side), *_n), np.uint8).reshape(_n)
    if not _in.any():
        raise ValueError(f"{os.path.basename(path)}: " + say("the surface does not close, so nothing is inside it", "면이 닫혀 있지 않아 속이 없습니다"))
    return _in, _side / _side[0]


# ── drawings ──

def views(paths, fine):
    """bytes [x][y][z] of the body whose silhouettes are those of a drawing, and its sides in shares of x.

    paths: front, and side and top or either: files of a view each; or `sheet`: one with the views in their usual places, the
    top view over the front and the right side beside it (third angle). A view may be filled or an outline."""
    _views = _sheet(paths["sheet"]) if "sheet" in paths else {_k: _trimmed(_silhouette(_p)) for _k, _p in paths.items()}
    if "front" not in _views or len(_views) < 2:
        raise ValueError(say("a drawing needs its front and one more view (side or top)", "투사도에는 정면과 하나 더(측면이나 윗면)가 있어야 합니다"))
    _front = _views["front"]
    _w, _h = 1.0, _front.shape[0] / _front.shape[1]
    _depths = [_views["side"].shape[1] / _views["side"].shape[0] * _h] if "side" in _views else []
    _depths += [_views["top"].shape[0] / _views["top"].shape[1] * _w] if "top" in _views else []
    if len(_depths) == 2 and abs(_depths[0] / _depths[1] - 1) > 0.15:
        raise ValueError(say(f"the side and the top do not agree how deep it is ({_depths[0]:.2g} and {_depths[1]:.2g} of its width)",
                             f"측면과 윗면의 깊이가 서로 다릅니다(너비의 {_depths[0]:.2g}배와 {_depths[1]:.2g}배)"))
    _sides = np.array([_w, _h, _depths[0]])
    _x, _y, _z = (np.arange(max(1, math.ceil(fine * _s / _sides.max()))) for _s in _sides)
    _x, _y, _z = ((_a + 0.5) / len(_a) for _a in (_x, _y, _z))
    _at = lambda _v, _down, _right: _v[np.minimum((_down * _v.shape[0]).astype(int), _v.shape[0] - 1)[:, None],      # noqa: E731
                                      np.minimum((_right * _v.shape[1]).astype(int), _v.shape[1] - 1)[None]].astype(bool)
    _in = _at(_front, 1 - _y, _x).T[:, :, None]                                 # z is toward the viewer of the front
    if "side" in _views:
        _in = _in & _at(_views["side"], 1 - _y, 1 - _z)[None]                   # from the right: what is near the viewer is left
    if "top" in _views:
        _in = _in & _at(_views["top"], _z, _x).T[:, None, :]                    # from above: what is near the viewer is below
    return np.ascontiguousarray(np.broadcast_to(_in, (len(_x), len(_y), len(_z))), np.uint8), _sides


def _silhouette(path):
    _marks = np.pad(marks(path)[0], 1)
    return np.frombuffer(native.shut(np.ascontiguousarray(_marks)), np.uint8).reshape(_marks.shape)


def _trimmed(marks):
    _down, _right = np.flatnonzero(marks.any(1)), np.flatnonzero(marks.any(0))
    return marks[_down[0]:_down[-1] + 1, _right[0]:_right[-1] + 1]


def outline(marks):
    """[n][2] (right, down in pixels) once round the largest of what is marked, with it on one side: the middles of the edges of its pixels."""
    _m = np.pad(np.asarray(marks) > 0, 1).astype(np.int8)
    _next = {}
    _down = np.argwhere(np.diff(_m, axis=1) != 0)       # an edge between two pixels of a row runs down or up, of a column left or right
    for _y, _x in _down:
        _a, _b = (_x, _y - 1), (_x, _y)
        _next.setdefault(_a if _m[_y, _x + 1] == 0 else _b, []).append(_b if _m[_y, _x + 1] == 0 else _a)
    for _y, _x in np.argwhere(np.diff(_m, axis=0) != 0):
        _a, _b = (_x - 1, _y), (_x, _y)
        _next.setdefault(_a if _m[_y, _x] == 0 else _b, []).append(_b if _m[_y, _x] == 0 else _a)
    _best, _most = None, 0.0
    while _next:
        _here = _start = next(iter(_next))
        _line = []
        while _here in _next:
            _line.append(_here)
            _to = _next[_here].pop()
            if not _next[_here]:
                del _next[_here]
            _here = _to
            if _here == _start:
                break
        _p = np.array(_line, float)
        _area = abs((_p[:, 0] * np.roll(_p[:, 1], -1) - np.roll(_p[:, 0], -1) * _p[:, 1]).sum()) / 2
        if _area > _most:
            _best, _most = _p, _area
    if _best is None:
        raise ValueError(say("nothing is there to go round", "둘레를 그을 것이 없습니다"))
    return 0.5 * (_best + np.roll(_best, -1, 0))


def _bands(some):
    """(first, last + 1) of each run of True."""
    _edge = np.flatnonzero(np.diff(np.concatenate([[0], some.astype(np.int8), [0]])))
    return list(zip(_edge[::2], _edge[1::2]))


def _sheet(path):
    _all = _silhouette(path)
    _rows = sorted(sorted(_bands(_all.any(1)), key=lambda _b: _b[0] - _b[1])[:2])
    _front_row = _all[slice(*_rows[-1])]
    _columns = sorted(sorted(_bands(_front_row.any(0)), key=lambda _b: _b[0] - _b[1])[:2])
    _views = {"front": _trimmed(_front_row[:, slice(*_columns[0])])}
    if len(_columns) == 2:
        _views["side"] = _trimmed(_front_row[:, slice(*_columns[1])])
    if len(_rows) == 2:
        _top = _all[slice(*_rows[0])][:, :_columns[0][1] + (_columns[1][0] - _columns[0][1]) // 2 if len(_columns) == 2 else None]
        if _top.any():
            _views["top"] = _trimmed(_top)
    return _views
