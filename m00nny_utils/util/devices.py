"""Where a solver does its work: on the processor, or, where that is chosen, on a card by CUDA, OpenCL or Metal ("mps", a Mac's; 32-bit numbers alone), in 64-bit numbers or 32-bit ones. The solver says
what it can and is told where to go; nothing that calls it has to know.

    on = choose("light in space", usual="single", able=("single",))
    native.light(.., on.device, on.single)

What is wanted comes, the first that is said, from the call, from `want` (the menu of a program), from M00NNY_DEVICE and M00NNY_PRECISION, and is the
processor else. A card that is not there, or has not the digits that were asked for, is said, with why; a solver that has no kernels for it stays on the processor.
"""
import functools
import os
import sys
from typing import NamedTuple

from .words import say

DEVICES, PRECISIONS = ("cpu", "cuda", "mps", "opencl"), ("auto", "double", "single")
CALLED = {"cuda": "CUDA", "mps": "Metal", "opencl": "OpenCL"}


class On(NamedTuple):
    device: str
    single: bool
    name: str = ""                              # of the card

    def __str__(self):
        _digits = say("32-bit numbers", "단정밀도") if self.single else say("64-bit numbers", "배정밀도")
        return f"{self.device if self.device == 'cpu' else CALLED[self.device] + ' ' + self.name}, {_digits}"


_wanted = {"device": None, "precision": None}
_told = {}                                      # solver -> where it was the last time
listener = None                                 # told(line) is called when a solver goes elsewhere than before


@functools.cache
def found():
    """{kind: (name, why there is none, whether it is a graphics card, whether it has 64-bit numbers)}"""
    try:
        from ..waves.native import native
        return {_kind: tuple(_more) for _kind, *_more in native.devices()}
    except (ImportError, RuntimeError) as _error:
        return {_kind: ("", str(_error), False, False) for _kind in CALLED}


def places():
    """[(what `want` takes, how a menu calls it)]: the processor, and the cards that there are."""
    return [("cpu", say("The processor", "CPU")),
            *((_k, f"{CALLED[_k]}: {_name}") for _k, (_name, *_) in found().items() if _name)]


def missing():
    """[(how a menu calls it, why it is not here)], of those that this computer could have: Metal is a Mac's, and CUDA is no longer."""
    _never = "cuda" if sys.platform == "darwin" else "mps"
    return [(CALLED[_k], _why) for _k, (_name, _why, *_) in found().items() if not _name and _k != _never]


def digits():
    return [("auto", say("What each solver is right with", "풀이마다 알아서")), ("double", say("64 bits", "배정밀도 (64비트)")), ("single", say("32 bits", "단정밀도 (32비트)"))]


def want(device=None, precision=None):
    """What the user of a program has chosen; None: nothing."""
    _wanted["device"], _wanted["precision"] = _one_of(device, DEVICES), _one_of(precision, PRECISIONS)


def _one_of(value, all):
    if value is not None and value not in all:
        raise ValueError(f"'{value}': " + ", ".join(all))
    return value


def choose(solver, able=("double", "single"), usual="double", single_is_right=True, device=None, precision=None, cpu=("double",)):
    """able: the numbers that its kernels can be made with; () where it has none. usual: what it takes where nothing is asked; single_is_right: whether 32 bits
    are known to be enough, where a card has no others. cpu: the numbers that the processor's own way has."""
    _device = _one_of(device or _wanted["device"] or os.environ.get("M00NNY_DEVICE") or "cpu", DEVICES)
    _precision = _one_of(precision or _wanted["precision"] or os.environ.get("M00NNY_PRECISION") or "auto", PRECISIONS)
    _on, _why = None, ""
    if _device != "cpu":
        _name, _no, _, _doubles = found().get(_device, ("", "", False, False))
        if not _name:
            raise ValueError(f"{_device}: {_no}")
        if _precision == "double" and not _doubles and able:
            raise ValueError(f"{_device}: " + say(f"{_name} has no 64-bit numbers", f"{_name} 에는 배정밀도가 없습니다"))
        _digits = _precision if _precision in able else usual if usual in able and (usual == "single" or _doubles) else "single" if "single" in able and single_is_right else None
        if _digits is not None and (_digits == "single" or _doubles):
            _on = On(_device, _digits == "single", _name)
        else:
            _why = say("it has no kernels for a card", "카드에서 도는 커널이 없습니다") if not able else say(f"it needs 64-bit numbers, and {_name} has none", f"배정밀도라야 하는데 {_name} 에는 없습니다")
    if _on is None:
        _on = On("cpu", (_precision if _precision in cpu else usual if usual in cpu else cpu[0]) == "single")
    tell(solver, _on, _why, bool(_why) or _precision == "double" and _on.single)
    return _on


def tell(solver, on, why="", other=False):
    """Where it is now; `listener` hears of it when that is news. other: it has not the numbers that were asked for."""
    if _told.get(solver) != on:
        _before, _told[solver] = _told.get(solver), on
        if listener is not None and (_before is not None or other or on.device != "cpu"):
            listener(f"{solver}: {on}" + (f" ({why})" if why else ""))



if __name__ == "__main__":                      # python -m m00nny_utils.util.devices: what there is here
    for _kind, (_name, _why, _card, _doubles) in found().items():
        print(f"{_kind:8}{_name or '-':32}{_why or ('32, 64 bits' if _doubles else '32 bits')}")
