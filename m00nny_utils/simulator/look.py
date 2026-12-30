"""How a result is looked at: the colours of the picture, what a script says of it (view), and whether the screen is dark.

    view("spin", colors="viridis", most=200, names=False)

is what the settings of the results are, written in the script; a setting that is changed in the window is changed there too.
"""
import ast
import functools
import subprocess
import sys

import numpy as np

from ..util.params import describe, param
from ..util.words import say
from .help import Help
from .parts import living

_HEX = {                                        # from low to high, at equal distances
    "blue-red": "053061 4393c3 f7f7f7 d6604d 67001f", "viridis": "440154 472d7b 3b528b 2c728e 21918c 28ae80 5ec962 addc30 fde725",
    "inferno": "000004 210c4a 57106e 8a226a bc3754 e45a31 f98e09 f9cb35 fcffa4", "cividis": "00224e 123570 3b496c 575d6d 707173 8a8678 a59c74 c3b369 e1cc55 fee838",
    "turbo": "30123b 4662d7 36aaf9 1ae4b6 72fe5e c8ef34 faba39 f66b19 ca2a04 7a0403", "gray": "000000 ffffff", "gray-r": "ffffff 000000"}
COLORS = ("auto", *_HEX)


@functools.cache
def palette(name):
    """[27] r, g, b of nine colours, as the window takes them; none for "auto": those of the theme."""
    if name not in _HEX:
        return np.zeros(0)
    _all = np.array([[int(_h[_i:_i + 2], 16) / 255 for _i in (0, 2, 4)] for _h in _HEX[name].split()])
    return np.ascontiguousarray(np.stack([np.interp(np.linspace(0, 1, 9), np.linspace(0, 1, len(_all)), _all[:, _i]) for _i in range(3)], -1).ravel())


# ── two settings that every simulator may have among those of its results ──

def colors():
    return param("auto", choices=COLORS, names=[say("as the theme", "테마에 맞게"), say("blue - red", "파랑 - 빨강"), "viridis", "inferno", "cividis", "turbo", say("black - white", "검정 - 하양"), say("white - black", "하양 - 검정")],
                 group="result", label=say("Colours", "색"), help="Of the picture, from low to high")


def most():
    return param(0.0, low=0.0, group="result", label=say("End of the colours", "색 눈금의 끝"), help="The value that has the last colour, in the unit of the bar; 0: found from the picture")


# ── what a script says of it ──

def said(settings, looks):
    """The settings that view(..) may name: [Parameter], `show` first."""
    _all = [_p for _p in describe(settings) if _p.name in looks and _p.name != "tool" and not _p.button]
    return sorted(_all, key=lambda _p: _p.name != "show")


def checked(look, settings, looks):
    """What a script gives them, as they are kept."""
    _of, _all = {_p.name: _p for _p in said(settings, looks)}, {}
    for _n, _v in look.items():
        if _n not in _of:
            raise ValueError(say(f"view(..) knows no {_n}: {', '.join(_of)}", f"view(..) 에 {_n} 은(는) 없습니다: {', '.join(_of)}"))
        _p = _of[_n]
        if _p.choices is not None and _v not in _p.choices:
            raise ValueError(say(f"{_n} is one of {', '.join(map(str, _p.choices))}", f"{_n} 은(는) {', '.join(map(str, _p.choices))} 가운데 하나입니다"))
        try:
            _all[_n] = _v if _p.choices is not None else bool(_v) if _p.type is bool else _p.type(_v)
        except (TypeError, ValueError):
            raise ValueError(say(f"{_n}: {_v!r} cannot be read", f"{_n}: {_v!r} 을(를) 읽을 수 없습니다")) from None
    return _all


def help_of(settings, looks):
    """What the editor says of view(..)."""
    _all = said(settings, looks)
    if not _all:
        return None
    _told = {_p.name: _p.label + (": " + ", ".join(f'"{_c}"' for _c in _p.choices) if _p.choices is not None and _p.type is str else "") for _p in _all}
    return Help(f'view("‹{_all[0].default}›"' + (', colors="‹auto›"' if "colors" in _told else "") + ")",
                say("What the picture shows and its colours: the settings of the results, kept in the script.", "그림에 무엇을 어떤 색으로 볼지. 결과 설정과 같은 것을 스크립트에 적어 둡니다."), **_told)


def _is_view(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "view"


def rest(text):
    """The script without what it says of the looks, its comments and how it is laid out: what is reckoned depends on this alone."""
    try:
        _tree = ast.parse(living(text))
    except SyntaxError:
        return text
    _tree.body = [_n for _n in _tree.body if not _is_view(_n)]
    return ast.dump(_tree)


def written(editor, name, value, usual, first):
    """The new text of an editor's script (edit.py), with this setting in its view(..). None: it says so already. first: whether a view(..) that is not
    there is written."""
    _source = '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"' if isinstance(value, str) else repr(value)
    _all = [_n.value for _n in editor.tree.body if _is_view(_n)]
    if not _all:
        if not first or value == usual:
            return None
        _line = f"view({_source})\n" if name == "show" else f"view({name}={_source})\n"
        return editor.text + ("" if not editor.text or editor.text.endswith("\n") else "\n") + _line
    _call = _all[-1]
    _there = next((_k.value for _k in _call.keywords if _k.arg == name), _call.args[0] if name == "show" and _call.args else None)
    if _there is None:
        if not first or value == usual:
            return None
        if name == "show" or not _call.args and not _call.keywords:
            _at = editor._span(_call.func)[1] + 1
            editor._changes.append((_at, _at, (_source if name == "show" else f"{name}={_source}") + (", " if _call.args or _call.keywords else "")))
        else:
            editor._give(_call, name, _source)
    elif isinstance(_there, ast.Constant) and _there.value == value:
        return None
    else:
        editor.put(_there, _source)
    return editor.done()


# ── the screen ──

def system_dark():
    """Whether the user has this machine dark."""
    _ask = (["defaults", "read", "-g", "AppleInterfaceStyle"], "dark") if sys.platform == "darwin" else (["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"], "prefer-dark")
    try:
        return _ask[1] in subprocess.run(_ask[0], capture_output=True, text=True, timeout=2).stdout.lower()
    except (OSError, subprocess.SubprocessError):
        return False
