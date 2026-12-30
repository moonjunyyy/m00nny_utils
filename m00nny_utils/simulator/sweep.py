"""A number of a script goes through its values, and what comes of it is a graph.

    high = sweep("height", 2, 10, 9)                    # the picture has the first; the graph all of them
    gap = sweep("gap", [1, 2, 4])                       # a second one: a line for each of its values
    measure("charge")                                   # of what the program knows (Simulator.MEASURES), or of one's own:
    measure("at the tip", lambda s: s.field(3, high), unit="V/µm")

The script is run again with each value, what it makes is reckoned to its end, and measured. A value that cannot be reckoned leaves a gap.
"""
import itertools
import math
from typing import Any, NamedTuple

import numpy as np

from ..util.units import prefixed
from ..util.words import say

MOST = 400                                      # how many runs one graph may ask for


class Sweep(NamedTuple):
    name: str
    values: tuple
    unit: str
    now: float                                  # which of them the script has this time


class Wanted(NamedTuple):
    name: str
    how: Any                                    # a function of the program's probe, or None: the name is one of MEASURES
    unit: str


class Measure(NamedTuple):
    """lines: {name: value}. plain: the unit takes a prefix (pC, mN/m) where the numbers ask for one."""
    title: str
    unit: str
    lines: dict
    plain: bool = False


class Swept(NamedTuple):
    curves: list                                # [(x, y, name), ..]
    axes: tuple
    done: int
    count: int


def through(start, stop=None, count=9, log=False):
    """The values of a sweep: a list of them, or from, to and how many."""
    if stop is None:
        _all = tuple(float(_v) for _v in (start if np.iterable(start) else (start,)))
    elif log:
        if not start * stop > 0:
            raise ValueError(say("with log=True both ends are above 0", "log=True 이면 두 끝이 모두 0보다 커야 합니다"))
        _all = tuple(float(_v) for _v in np.geomspace(start, stop, int(count)))
    else:
        _all = tuple(float(_v) for _v in np.linspace(start, stop, int(count)))
    if len(_all) < 2:
        raise ValueError(say('a sweep has two values or more: sweep("height", 2, 10, 9) or sweep("height", [2, 4, 8])', '값이 둘 이상이어야 합니다: sweep("높이", 2, 10, 9) 또는 sweep("높이", [2, 4, 8])'))
    return _all


def collect(simulator, settings, scene, cancelled=lambda: False):
    """Yields the Swept after each run: the graph as far as it is known."""
    _sweeps = scene.sweeps
    if len(_sweeps) > 2:
        raise ValueError(say("a graph has room for two sweeps: one along it, and a line for each value of the other", "sweep 은 둘까지입니다: 하나는 가로축, 하나는 값마다 선 하나"))
    _x, *_others = _sweeps
    _runs = [_o[::-1] for _o in itertools.product(*(_s.values for _s in _others), _x.values)]          # (value along the graph, value of the line)
    if len(_runs) > MOST:
        raise ValueError(say(f"{len(_runs)} runs are too many for one graph: {MOST} at most", f"{len(_runs)}번은 너무 많습니다. {MOST}번까지입니다"))
    _wanted = scene.wanted or [Wanted(_k, None, "") for _k in simulator.usual(scene)]
    for _w in _wanted:
        if _w.how is None and _w.name not in simulator.MEASURES:
            raise ValueError(say(f"'{_w.name}' is not measured here; there are ", f"'{_w.name}' 은(는) 재는 것이 아닙니다. 있는 것: ") + ", ".join(simulator.MEASURES) + say('; or give a function: measure("mine", lambda s: ..)', '. 또는 함수를 줍니다: measure("내 것", lambda s: ..)'))
    _found, _kinds, _failed = {}, {}, []
    for _i, _run in enumerate(_runs):
        if cancelled():
            return
        try:
            _deck = scene.at_values({_s.name: _v for _s, _v in zip(_sweeps, _run)})
            _state = simulator.settled(settings, _deck, cancelled)
            if cancelled():
                return
            _all = _measured(simulator, _state, settings, _deck, _wanted)
        except simulator.ERRORS as _error:
            _failed.append(str(_error))
            if len(_failed) == len(_runs):
                raise ValueError(_failed[0]) from _error
            _all = {}
        for _key, _m in _all.items():
            _kinds.setdefault(_key, _m)
            for _name, _v in _m.lines.items():
                _found.setdefault((_key, _run[1:], _name), {})[_run[0]] = float(_v)
        yield _drawn(_x, _others, _found, _kinds, _i + 1, len(_runs), _failed)


def _measured(simulator, state, settings, deck, wanted):
    _keys = [_w.name for _w in wanted if _w.how is None]
    _known, _all = simulator.measures(state, settings, _keys) if _keys else {}, {}
    for _w in deck.wanted or wanted:                    # those of the deck of this run: a function may use its numbers
        if _w.how is None:
            if _w.name not in _known:
                raise ValueError(say(f"there is nothing of '{_w.name}' in this script", f"이 스크립트에는 '{_w.name}' 에 해당하는 것이 없습니다"))
            _all[_w.name] = _known[_w.name]
        else:
            _v = _w.how(simulator.probe(state))
            _all[_w.name] = Measure(_w.name, _w.unit, _v if isinstance(_v, dict) else {_w.name: _v})
    return _all


def _drawn(along, others, found, kinds, done, count, failed):
    _units = {_m.unit for _m in kinds.values()}
    _curves, _shared = [], len(_units) == 1
    _most = {_k: max((abs(_v) for (_of, _, _), _p in found.items() if _of == _k for _v in _p.values() if math.isfinite(_v)), default=0.0) for _k in kinds}
    if _shared:                                         # one axis, one scale
        _most = dict.fromkeys(kinds, max(_most.values(), default=0.0))
    _unit = {_k: _m.unit for _k, _m in kinds.items()}
    _scale = dict.fromkeys(kinds, 1.0)
    for _k, _m in kinds.items():
        if _m.plain and _most[_k] > 0:
            _v, _unit[_k] = prefixed(_most[_k], _m.unit)
            _scale[_k] = _v / _most[_k]
    for (_k, _run, _name), _points in found.items():
        _x = [_v for _v in along.values if _v in _points]
        _y = np.array([_points[_v] for _v in _x]) * _scale[_k]
        _words = _name + "".join(f"  {_o.name} {_v:.4g}{_o.unit and ' ' + _o.unit}" for _o, _v in zip(others, _run))
        if not _shared:                                 # each against its own farthest value, which is said
            _far = float(np.nanmax(np.abs(_y))) or 1.0
            _y, _words = _y / _far, f"{_words}  (1 = {_far:.3g}{_unit[_k] and ' ' + _unit[_k]})"
        if len(_x) == 1:                                # a line has two ends
            _x, _y = _x * 2, np.repeat(_y, 2)
        _curves.append((np.array(_x), _y, _words))
    _k = next(iter(kinds), None)
    _title = "" if _k is None else " · ".join(dict.fromkeys(_m.title for _m in kinds.values())) + (f" ({_unit[_k]})" if _shared and _unit[_k] else "" if _shared else say(" (each against its largest)", " (각각 가장 큰 값에 대해)"))
    _told = f"   {done} / {count}" if done < count else ""
    if failed:
        _told += say(f"   {len(failed)} not reckoned: {failed[0]}", f"   {len(failed)}개는 풀리지 않음: {failed[0]}")
    return Swept(_curves, (along.name + (f" ({along.unit})" if along.unit else "") + _told, _title), done, count)
