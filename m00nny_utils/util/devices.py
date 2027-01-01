"""Where a solver does its work: on the processor, or on a card by CUDA or OpenCL, in 64-bit numbers or 32-bit ones. The solver says what it can and how
much there is to do, and is told where to go; nothing that calls it has to know.

    on = choose("light in space", cells, least=200_000, usual="single", able=("single",))
    native.light(.., on.device, on.single)

What is wanted comes, the first that is said, from the call, from `want` (the menu of a program), from M00NNY_DEVICE and M00NNY_PRECISION, and is "auto"
else: a card, if there is one that can and the work is large enough to be worth the way there, and the numbers that the solver is known to be right in.
What cannot be is said, with why; no one is given fewer digits than were asked for.
"""
import functools
import os
from typing import NamedTuple

from .words import say

DEVICES, PRECISIONS = ("auto", "cpu", "cuda", "opencl"), ("auto", "double", "single")


class On(NamedTuple):
    device: str
    single: bool
    name: str = ""                              # of the card

    def __str__(self):
        _digits = say("32-bit numbers", "단정밀도") if self.single else say("64-bit numbers", "배정밀도")
        return f"{self.device if self.device == 'cpu' else {'cuda': 'CUDA', 'opencl': 'OpenCL'}[self.device] + ' ' + self.name}, {_digits}"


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
        return {_kind: ("", str(_error), False, False) for _kind in ("opencl", "cuda")}


def places():
    """[(what `want` takes, how a menu calls it)]: itself, the processor, and the cards that there are."""
    return [("auto", say("Where it is fastest", "알아서")), ("cpu", say("The processor", "CPU")),
            *((_k, f"{ {'cuda': 'CUDA', 'opencl': 'OpenCL'}[_k]}: {_name}") for _k, (_name, *_) in found().items() if _name)]


def digits():
    return [("auto", say("What each solver is right with", "풀이마다 알아서")), ("double", say("64 bits", "배정밀도 (64비트)")), ("single", say("32 bits", "단정밀도 (32비트)"))]


def want(device=None, precision=None):
    """What the user of a program has chosen; None or "auto": nothing."""
    _wanted["device"], _wanted["precision"] = (None if _v in (None, "auto") else _v for _v in (_one_of(device, DEVICES), _one_of(precision, PRECISIONS)))


def _one_of(value, all):
    if value is not None and value not in all:
        raise ValueError(f"'{value}': " + ", ".join(all))
    return value


def choose(solver, size, least=0, able=("double", "single"), usual="double", single_is_right=True, device=None, precision=None, cpu=("double",)):
    """size, least: how much there is to do, and from how much on a card is worth it. able: the numbers that its kernels can be made with; () where it has
    none. usual: what it takes where nothing is asked; single_is_right: whether 32 bits are known to be enough, where a card has no others. cpu: the
    numbers that the processor's own way has."""
    _device = _one_of(device or _wanted["device"] or os.environ.get("M00NNY_DEVICE") or "auto", DEVICES)
    _precision = _one_of(precision or _wanted["precision"] or os.environ.get("M00NNY_PRECISION") or "auto", PRECISIONS)
    _cpu = On("cpu", ((_precision if _precision in cpu else None) or (usual if usual in cpu else cpu[0])) == "single")

    def on(kind):
        """(On, None) or (None, why not)."""
        _name, _why, _, _doubles = found().get(kind, ("", "", False, False))
        if not _name:
            return None, _why
        if not able:
            return None, say(f"{solver} has no kernels for a card yet", f"{solver}: 카드에서 도는 커널이 아직 없습니다")
        if _precision != "auto":
            if _precision not in able:
                return None, say(f"{solver} is done on a card with other numbers than {_precision}", f"{solver}: 카드에서는 {_precision} 으로 풀지 않습니다")
            if _precision == "double" and not _doubles:
                return None, say(f"{_name} has no 64-bit numbers", f"{_name} 에는 배정밀도가 없습니다")
            return On(kind, _precision == "single", _name), None
        if usual in able and (usual == "single" or _doubles):
            return On(kind, usual == "single", _name), None
        if "single" in able and single_is_right:
            return On(kind, True, _name), None
        return None, say(f"{_name} has no 64-bit numbers, and {solver} is not known to be right without them", f"{_name} 에는 배정밀도가 없고, {solver} 은(는) 단정밀도로 맞는지 확인되지 않았습니다")

    if _device == "auto":
        _on = next((_o for _kind in ("cuda", "opencl") if size >= least and found().get(_kind, ("", "", False))[2] and (_o := on(_kind)[0])), _cpu)
    elif _device == "cpu" or not able:          # a solver without kernels stays where it is, whatever was asked of all of them
        _on = _cpu
    else:
        _on, _why = on(_device)
        if _on is None:
            raise ValueError(f"{_device}: {_why}")
    tell(solver, _on, other=_precision == "double" and _on.single)
    return _on


def tell(solver, on, why="", other=False):
    """Where it is now; `listener` hears of it when that is news. other: it has not the numbers that were asked for."""
    if _told.get(solver) != on:
        _before, _told[solver] = _told.get(solver), on
        if listener is not None and (_before is not None or other or on.device != "cpu"):
            listener(f"{solver}: {on}" + (f" ({why})" if why else ""))


def run(solver, on, work, asked=None):
    """work(on), and on the processor where a card that nobody asked for has no room for it."""
    try:
        return work(on)
    except RuntimeError as _error:
        if on.device == "cpu" or (asked or _wanted["device"] or os.environ.get("M00NNY_DEVICE") or "auto") != "auto" or not any(_w in str(_error) for _w in ("MemAlloc", "OUT_OF_MEMORY", "(-4)", "(-5)", "(-61)", "CreateBuffer")):
            raise
        _cpu = On("cpu", on.single)
        tell(solver, _cpu, say("the card has no room for it", "카드의 메모리가 모자랍니다"))
        return work(_cpu)
