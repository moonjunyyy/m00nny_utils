"""A simulator: one layout and one way of working for programs that compute what a scene does and show it.

In the middle the picture, its colours named by a bar with their unit, and under it curves. On the left the steps (GROUPS), in the order that
simulation tools have: what to begin with, shape, material, what is put on, how it is solved, what is seen; each says under its name what it is
set to, and the settings of the one that is chosen are below. Over the picture: what to look at. The pointer reads the place and the value. The text always
says what is there: what is drawn on the picture, a file dropped on it and an example are lines of it, and a slider whose setting a
line names changes that line. The same settings are arguments of a command line, which writes files without a window.

A program is a Simulator of its own:

    class Waves(Simulator):
        NAME, TITLE = "waves", "Waves"
        EXAMPLES = {"one": Example("one", "size 2\\n", glyph)}
        VIEWS = {"height": View("height", "How high", "low", "", "high")}
        Settings = ...                                      # a dataclass: controls(..) and what is its own
        def play(self, settings, scene, before): ...        # yields a state each time there is something new to see
        def picture(self, state, settings, fine): ...
    if __name__ == "__main__":
        sys.exit(Waves().main())
"""
import argparse
import csv
import dataclasses
import os
import re
import sys
import time
from typing import Any, NamedTuple

import numpy as np

from ..util import devices
from ..util.params import add_arguments, describe, from_namespace, param  # noqa: F401
from ..util.words import keys, say
from . import files, glyphs
from .modules import text_of
from .scene import Scene
from .sweep import collect
from . import look as looks
from .action import label
from .desk import PANES, PLACES, Desk
from .look import colors, most  # noqa: F401
from .hand import KEYS, Hand
from .model import Model
from .tracers import Tracers

NOTHING = np.zeros((0, 5))


class View(NamedTuple):
    """Something to look at. title: over the picture. low, middle, high: words at the bar. size: from 0 up, else both ways from 0.
    unit: of the numbers; empty where they have none."""
    name: str
    title: str
    low: str = ""
    middle: str = ""
    high: str = ""
    size: bool = False
    glyph: Any = None
    unit: str = ""


class Example(NamedTuple):
    name: str
    text: str
    glyph: Any = None


class Tool(NamedTuple):
    name: str
    glyph: Any = None


# ── the settings that every simulator has; a program puts them among its own, in the order of the panel ──

def begin_with(examples):
    return param("own", choices=tuple(examples), names=[_e.name for _e in examples.values()], tiles=True,
                 glyph=lambda _c: (examples[_c].glyph or glyphs.pen()), label=say("Begin with", "시작"), group="begin", help="A scene to begin with")


def look_at(views, first=None):
    return param(first or next(iter(views)), choices=tuple(views), names=[_v.name for _v in views.values()], tiles=True,
                 glyph=lambda _c: (views[_c].glyph or glyphs.pen()), label=say("Look at", "보기"), group="bar", help="What the colours are: " + "; ".join(f"{_n}: {_v.title}" for _n, _v in views.items()))


def draw_with(tools):
    return param(next(iter(tools)), choices=tuple(tools), names=[_t.name for _t in tools.values()], tiles=True,
                 glyph=lambda _c: (tools[_c].glyph or glyphs.tool(_c)), label=say("A drag on the picture puts", "그림 위를 끌면 놓이는 것"), group="scene", help="What a drag on the picture puts there")


def pause():
    return param(False, button=True, group="bar", label=say("Pause", "멈춤 / 계속"))


def again():
    return param(False, button=True, group="bar", label=say("Again", "처음부터"))


def file():
    return param(False, button=True, label=say("File ..", "파일 .."), group="begin", help="A scene, a picture, an SVG, an STL or an OBJ; or drop it on the window")


def save():
    return param(False, button=True, label=say("Save", "저장"), group="begin", help="Writes the text beside where the program was started, under a name that is not taken")


def script():
    """In place of scene(), for a program whose Scene reads a script (SCRIPT = True)."""
    return param("", lines=True, names=[keys(say("Run  (Ctrl+Enter)", "실행  (Ctrl+Enter)"))], label=say("Script", "스크립트"), group="script", help="What stands there and what is put on, as code: a file, or the text itself")


def scene():
    return param("", lines=True, names=[keys(say("Apply  (Ctrl+Enter)", "적용  (Ctrl+Enter)"))], label=say("Scene, as a text", "장면 글"), group="scene",
                 help="What stands there and how it is: a file, or the text itself (see the readme)")


def of(settings, name, **more):
    """A setting of another dataclass, as the panel has it."""
    _p = next(_p for _p in describe(settings) if _p.name == name)
    return param(_p.default, **{_k: getattr(_p, _k) for _k in ("low", "high", "step", "choices", "help", "label", "unit", "group")} | more)


class Simulator:
    """What a program says of itself. Its settings are a dataclass with `example`, `show` and `scene`, and, where it has them,
    `tool`, `pause`, `again`, `file`."""
    NAME = TITLE = DESCRIPTION = X_LABEL = Y_LABEL = ""
    GROUPS = {}                                 # the steps of the panel: name -> (title, a sentence); none: one panel
    EXAMPLES, VIEWS, FIRST = {}, {}, None       # FIRST: the example of a window that was given no scene
    TOOLS = {"line": Tool(say("line", "선")), "circle": Tool(say("ball", "공")), "box": Tool(say("box", "상자")), "erase": Tool(say("erase", "지우기"))}
    Settings = None
    Scene = Scene
    where = {}                                  # where its solvers work, as the command line said: {"device": .., "precision": ..}
    LOOKS = frozenset({"show", "tool"})         # settings that change what is seen, not what is computed
    FRESH = frozenset()                         # that ask for another beginning; after the others it goes on from where it is
    RESET = frozenset()                         # that an example begins with as they were at first, where it does not name them
    UNTRACED = frozenset()                      # that `trace` does not depend on
    SCRIPT = ""                                 # how a file of it ends, where the scene is a script: no setting is a line of it
    TREE = False                                # in place of the panel: what the script is made of, as a tree with the settings of what is chosen (model.py)
    PANEL = 0                                   # how wide the steps are at first; 0: as usual
    TURN = 0.0                                  # seconds of a turn of the phase, of complex pictures
    SIZE = (1260, 960)

    # ── what it computes ──

    def play(self, settings, scene, before):
        """Yields (state, time that has passed) whenever there is something new to see; before: the last state, or None to begin anew.
        It is left when the user changes something; an error of the kinds in ERRORS is told and kept in sight."""
        raise NotImplementedError

    def trace(self, settings, scene, cancelled):
        """Curves that come beside the picture and take longer: yields [(x, y, name), ..], each time all of them. None: curves() has them."""
        return None

    # ── the tree (model.py), where TREE is ──

    WORD_NAMES = {}                             # word -> what it is called
    NAMED, KEYED, NEEDED = frozenset(), frozenset(), frozenset()        # words whose first argument is a name; whose first is written with its name; that a script cannot be without

    def tree(self, scene):
        """[Branch] in the order in which a simulation is set up."""
        return []

    def fields(self, word, scene):
        """[Field] of a word: its arguments."""
        return []

    def positions(self, word, call):
        """The names of its arguments in their order; call: of the script, or None."""
        import inspect
        return [_n for _n in inspect.signature(getattr(self.Scene, word)).parameters][1:]

    def needs(self, word, scene):
        """{argument: source} of what a call has to have when it is added for the sake of another argument."""
        return {}

    def fresh(self, word, scene, name):
        """The line that puts a new one there."""
        return re.sub("[‹›]", "", self.Scene.HELP[word].line)

    def unit_of(self, unit, scene):
        """How a unit of a field is called."""
        return unit

    def part_of_fixed(self, word, call):
        """Whether a call of one of the fixed (such as a side of the box) is of a part of it, so that there may be several."""
        return False

    def part_title(self, title, editor, call):
        return title

    def side_note(self, scene, first):
        return ""

    def remarks(self, settings, scene):
        """[(a sentence, whether it is a warning)] for the log when a script is taken."""
        return []

    # ── what a sweep of the script draws (sweep.py), where the scene is a deck and `graph` has the choice "sweep" ──

    MEASURES = {}                               # name -> what it is, of what measures() can say

    def usual(self, scene):
        """What is measured where the script does not say."""
        return tuple(self.MEASURES)[:1]

    def settled(self, settings, scene, cancelled):
        """The state that is measured."""
        _state = None
        for _state, _ in self.play(settings, scene, None):
            if cancelled():
                break
        return _state

    def measures(self, state, settings, names):
        """{name: Measure} of those that this state has."""
        return {}

    def probe(self, state):
        """What a function of the script is given to measure with."""
        return state

    ERRORS = (FloatingPointError, ValueError, RuntimeError, OSError)

    # ── what is shown of a state ──

    def picture(self, state, settings, fine):
        """[rows upward][columns], real or complex, not a number where it is solid. fine: one of fineness()."""
        raise NotImplementedError

    def fineness(self, settings):
        """What picture() is asked for, one after another."""
        return (1,)

    def view(self, state, settings):
        """The View as it is for this state; the scale of the colours too, where the picture shall not choose it: (view, scale or None)."""
        return self.VIEWS[settings.show], None

    def curves(self, state, settings):
        """[(x, y, name), ..], or None when trace() gives them."""
        return None

    def report(self, state, settings):
        return ""

    def flow(self, state, settings):
        """(velocity [2][x][y], solid [x][y] or None) that carries specks over the picture, or None."""
        return None

    def specks(self, segments, state):
        """Their trails [n][5] in the lengths of the picture, where these are not those of Scene.LOW and SIDE."""
        return segments

    def outlines(self, state, settings):
        """Lines that stay over the picture, such as round what stands in it: [n][5] x0, y0, x1, y1, how dark (0 .. 1), or None."""
        return None

    def span(self, state, settings):
        """x0, x1, y0, y1 of the picture."""
        _s = self.Scene
        return (_s.LOW, _s.LOW + _s.SIDE) * 2

    def unit(self, state, settings):
        """Of the lengths along the picture: (unit, how many of it are a length of 1); no unit where they have none."""
        return "", 1.0

    def axes(self, settings):
        """What is said along the curves."""
        return self.X_LABEL, self.Y_LABEL

    def clicked(self, state, settings, x, y):
        """The settings {name: value} that a click on the picture means."""
        return {}

    def dragged(self, tool, a, b, settings):
        """The settings {name: value} that a drag with a tool means, where it is no line of the scene."""
        return {}

    def level(self, scene, settings):
        """Where a deck of three dimensions is cut, or None."""
        return None

    def above(self, scene, settings):
        """The height a deck of three dimensions is cut at, where its picture is x and z from above, or None."""
        return None

    def editable(self, scene, settings):
        """Whether the picture is the plane of the script, so that a hand may move what is in it."""
        return True

    def labels(self, state, settings):
        """[(x, y, words), ..] over the picture, such as the names of what stands there."""
        return []

    def summary(self, group, infos, settings):
        """What a step says of itself under its title; infos: its settings that count now."""
        _said = []
        for _p in infos:
            _v = getattr(settings, _p.name)
            if _p.lines and _v.strip():
                _count = len(_v.strip().splitlines())
                _said.append(say(f"{_count} line(s)", f"글 {_count}줄"))
            if _p.button or _p.lines or _p.name == "tool" or _v in ("", False) or (_p.more and _v == type(settings).__dataclass_fields__[_p.name].default):
                continue
            _v = (_p.names or _p.choices)[list(_p.choices).index(_v)] if _p.choices is not None else f"{_v:g}" if isinstance(_v, (int, float)) and not isinstance(_v, bool) else _v
            _said.append(_p.label if _v is True else f"{_v}" if _p.tiles else f"{_p.label} {_v}" + (f" {_p.unit}" if _p.unit else ""))
        return " · ".join(_said[:4])

    def marker(self, settings):
        """An x of the curves that is marked, or None."""
        return None

    def picked(self, x, settings):
        """The settings {name: value} that a click on the curves at x means."""
        return {}

    def relevant(self, settings):
        """The names of the settings that count for the present choice, or None: all."""
        return None

    # ── what is drawn ──

    def drawn(self, tool, a, b, settings):
        """The line of the scene that a drag from a to b with a tool means, or None. Lengths of less than a hundredth of the picture are clicks."""
        _n = lambda *_v: " ".join(f"{_x:.2f}" for _x in _v)     # noqa: E731
        _far = float(np.hypot(*(b - a)))
        if _far < 0.015 * self.Scene.SIDE:
            return None
        return {"line": f"wall line from {_n(*a)} to {_n(*b)} width {_n(0.032 * self.Scene.SIDE)}",
                "circle": f"wall circle at {_n(*a)} size {_n(2 * _far)}",
                "box": f"wall box at {_n(*(a + b) / 2)} size {_n(*np.maximum(np.abs(b - a), 0.015 * self.Scene.SIDE))}"}.get(tool)

    def code(self, tool, a, b, scene):
        """The line of the script, where the scene is one, that a drag means, or None."""
        return None

    def pressed(self, name):
        """The settings {name: value} that a button of the program's own means."""
        return {}

    def erased(self, scene, state, settings, x, y):
        """The number of the line that a click with the eraser takes away, or None."""
        return scene.at(x, y, getattr(state, "time", 0.0))

    def sketched(self, tool, a, b):
        """The outline of it while the button is held: points, or None."""
        if tool == "box":
            return np.array([a, [b[0], a[1]], b, [a[0], b[1]], a])
        if tool in ("circle", "heat"):
            _t = np.linspace(0, 2 * np.pi, 41)
            return a + np.hypot(*(b - a)) * np.stack([np.cos(_t), np.sin(_t)], -1)
        return None if tool == "erase" else np.array([a, b])

    def line_for(self, path):
        """The line a file becomes, or None when it is a scene itself."""
        _name, _end = os.path.abspath(path), os.path.splitext(path)[1].lower()
        if _end in files.BODIES:
            return f'wall model "{_name}" at 50% 50% size 35%'
        if _end in files.PICTURES or _end == ".svg":
            return f'wall picture "{_name}" at 50% 50% size 35%'
        return None

    # ── files, without a window ──

    def finish(self, settings, scene, seen=lambda state: None):
        """The last state, as play() leaves it when nobody interferes."""
        _state = None
        for _state, _ in self.play(settings, scene, None):
            seen(_state)
        return _state

    def table(self, state, settings, scene):
        """(names, rows) that --table writes: the curves, by default."""
        _curves = self.curves(state, settings)
        if _curves is None:
            for _curves in self.trace(settings, scene, lambda: False):
                pass
        return [self.X_LABEL, *(_c[2] for _c in _curves)], list(zip(_curves[0][0], *(_c[1] for _c in _curves)))

    def write_picture(self, state, settings, path, pixels):
        """What the window shows, as a PNG; the view it is of."""
        from ..gui.picture import draw_lines, render_field
        from ..util.png import save_png
        _view, _scale = self.view(state, settings)
        _picture = self.picture(state, settings, self.fineness(settings)[-1])
        _tall, _across = np.shape(_picture)
        _drawn = render_field(_picture, round(pixels * min(1, _across / _tall)), round(pixels * min(1, _tall / _across)), _view.size, getattr(settings, "most", 0.0) or _scale, colors=looks.palette(getattr(settings, "colors", "auto")))
        _lines = self.outlines(state, settings)
        save_png(path, _drawn if _lines is None else draw_lines(_drawn, _lines, self.span(state, settings)))
        return _view

    def write_table(self, state, settings, scene, path, swept=None):
        _names, _rows = self.table(state, settings, scene) if swept is None else self._table_of(swept)
        with open(path, "w", newline="") as f:
            _out = csv.writer(f)
            _out.writerow(_names)
            _out.writerows(_rows)

    @staticmethod
    def _table_of(swept):
        _x = sorted({float(_v) for _c in swept.curves for _v in _c[0]})
        _of = [dict(zip(map(float, _c[0]), _c[1])) for _c in swept.curves]
        return [swept.axes[0], *(f"{_c[2]} [{swept.axes[1]}]" for _c in swept.curves)], [(_v, *(_o.get(_v, "") for _o in _of)) for _v in _x]

    # ── what moves when it is told to (action.py) ──

    def push(self, state, scene, name):
        """The user pressed the key or the button of an action of the scene."""

    def motion(self, state, name):
        """(its Motion, the time) or None."""
        return None

    def pushed(self, state, name):
        _m = self.motion(state, name)
        return bool(_m and (_m[0].on or _m[0].asked))

    # ── what it does not need to say again ──

    def lacking(self, settings, scene):
        """(the word that the script has to have for what is looked at, what to say, an example that has it) or None."""
        return None

    def read(self, text):
        """The text of a scene as it is written now, of one that may be from an earlier version."""
        return text

    def scene_of(self, settings, folder=None, values=None):
        """The settings with what the scene says of them, and the scene: its text, the file it is in, or the example's.
        folder: where the files it names are, when the setting is the text itself."""
        _text, _folder = settings.scene or self.EXAMPLES[settings.example].text, folder or "."
        if folder is None and "\n" not in _text and os.path.isfile(_text):
            _folder = os.path.dirname(os.path.abspath(_text))
            with open(_text, encoding="utf-8") as f:
                _text = f.read()
        _text = self.read(_text)
        _own = {"example", "scene", "tool", *self.LOOKS}
        _infos = {_p.name: _p for _p in describe(settings) if not _p.button and _p.name not in _own}
        _scene = self.Scene(_text, _folder, {_n: _p.type for _n, _p in _infos.items()}, **({"values": values} if values and hasattr(self.Scene, "sweep") else {}))
        if getattr(_scene, "look", None):
            try:
                _scene.look = looks.checked(_scene.look, settings, self.LOOKS)
            except ValueError as _error:
                raise _scene._told(str(_error), None, _scene.look_line + 1) from None
            settings = dataclasses.replace(settings, **_scene.look)
        return dataclasses.replace(settings, **{_n: _infos[_n].check(_v) for _n, _v in _scene.settings.items()}), _scene

    def main(self, argv=None):
        """The command line: a window, or with --picture / --table files and no window."""
        _parser = argparse.ArgumentParser(prog=self.NAME, description=self.DESCRIPTION, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        _parser.add_argument("--picture", metavar="PNG", help="write the picture at the end to this file, without a window")
        _parser.add_argument("--table", metavar="CSV", help="write the curves to this file, without a window")
        _parser.add_argument("--pixels", type=int, default=800, help="width and height of the picture")
        _parser.add_argument("--device", choices=devices.DEVICES, default=None, help="where the solvers work, those that have kernels for a card")
        _parser.add_argument("--digits", choices=devices.PRECISIONS, default=None, help="of their numbers; auto: what each is known to be right with")
        add_arguments(_parser, self.Settings)
        _arguments = _parser.parse_args(argv)
        try:
            _settings = from_namespace(self.Settings, _arguments)
            self.where = {"device": _arguments.device, "precision": _arguments.digits}
            devices.want(**self.where)
            if not (_arguments.picture or _arguments.table):
                self.window(_settings).run()
                return 0
            _settings, _scene = self.scene_of(_settings)
            devices.want(**{_k: _v or getattr(_scene, "reckoned", {}).get(_k) for _k, _v in self.where.items()})
            _state = self.finish(_settings, _scene)
            if _arguments.picture:
                _view = self.write_picture(_state, _settings, _arguments.picture, _arguments.pixels)
                print(": ".join(_w for _w in (_view.title + (f" ({_view.unit})" if _view.unit else ""), " .. ".join(_w for _w in (_view.low, _view.high) if _w)) if _w))
            if _arguments.table:
                _swept = None
                for _swept in collect(self, _settings, _scene) if getattr(_scene, "sweeps", ()) else ():
                    print(f"{_swept.done} / {_swept.count}", file=sys.stderr)
                self.write_table(_state, _settings, _scene, _arguments.table, _swept)
            print(self.report(_state, _settings))
        except KeyboardInterrupt:
            return 130
        except (*self.ERRORS, ImportError) as _error:
            print(f"{self.NAME}: {_error}", file=sys.stderr)
            return 2
        return 0

    def window(self, settings):
        return program()(self, settings)


_program = None


def program():
    """The class of the window; made when first asked for, so that nothing else wants GTK."""
    global _program
    if _program is None:
        from ..gui.window import Window
        _program = type("Program", (_Program, Window), {})
    return _program


class _Program:
    def __init__(self, simulator, settings):
        self.simulator = _sim = simulator
        _own = settings.example == "own"        # nothing was asked for: what was open the last time is
        if settings.example == "own" and not settings.scene and _sim.FIRST:
            settings = dataclasses.replace(settings, example=_sim.FIRST)
        super().__init__(settings, _sim.TITLE, x_label=_sim.X_LABEL, y_label=_sim.Y_LABEL, width=_sim.SIZE[0], height=_sim.SIZE[1],
                         groups=[(_n, _title, _text) for _n, (_title, _text) in _sim.GROUPS.items()], panel=340 if _sim.TREE else max(_sim.PANEL + 100, 440), desk=True, panes=[*PANES, *PLACES, ("menu", say("Where this pane is", "이 판의 자리"))], outline=_sim.TREE)
        self.state, self.paused, self.scene = None, False, None
        self._tracers, self._scale, self._from, self._folder, self._wrong, self._sketch, self._told, self._outlines, self._seen = None, {}, None, ".", "", None, "", None, (0.0, 1.0, 0.0, 1.0)
        self.hand = Hand(self) if _sim.SCRIPT and hasattr(_sim.Scene, "things") else None
        self.model = Model(self) if _sim.TREE else None
        self._noted, self._remarks, self.kept = None, [], set()
        self.desk = Desk(self)
        self._shown_actions, self.values, self._swept, self._sweep_of, self._graph = None, {}, None, None, None
        devices.listener = self._elsewhere
        _back = self.desk.begin()
        if settings.scene and "\n" not in settings.scene and os.path.isfile(settings.scene):
            self.desk.open(settings.scene)
        elif settings.scene:
            self.changed(["scene"])
        elif _back and _own:
            self.take(self.desk.files[self.desk.main].text, fresh=True)
        elif _back:
            self.desk.menu("example:" + settings.example)
        else:
            self.changed(["example"])

    def group_of(self, info):
        if info.name in ("example", "file", "save"):
            return "hidden"
        _group = "tools" if info.name == "tool" else super().group_of(info)
        return "hidden" if self.simulator.TREE and _group not in ("tools", "bar") and not info.lines else _group       # there the form of the tree has it

    def run(self):
        super().run()
        self.desk.keep()

    # ── what the user does ──

    def changed(self, names):
        _names, _s, _sim = set(names), self.settings, self.simulator
        if "example" in _names and (_s.example != "own" or _sim.RESET):
            for _name in _sim.RESET:
                if getattr(_s, _name) != self._infos[_name].default:
                    self.set(_name, self._infos[_name].default)
            return self.write(_sim.EXAMPLES[_s.example].text, fresh=True, own=False)
        if "scene" in _names:
            return self.write(_s.scene)
        self._arrange()
        if self.model is not None:
            self.model.form()
        if "show" in _names:
            for _k in _sim.VIEWS:
                self.tick(f"show:{_k}", _k == _s.show)
        if _names <= _sim.LOOKS:
            if "show" in _names and getattr(_s, "most", 0.0) and "most" not in _names:         # of another quantity
                self.set("most", 0.0)
                _names.add("most")
            _first, self.kept = _names & self.kept, set()
            self.looked(_first, True)
            self.looked(_names - _first)
            self.submit("look", self.look)
            return self._lacking() if "show" in _names else None
        _text = _s.scene
        for _name in _names - _sim.LOOKS if not _sim.SCRIPT else ():       # the line that names a setting says what the slider says
            _text = re.sub(rf"(?m)^(\s*{_name}\s+)(?!.*\b(?:at|where|outside|points|from)\b)\S+", lambda _m: _m[1] + str(getattr(_s, _name)), _text)     # noqa: B023
        if _text != _s.scene:
            self._put(_text)
        self.go(bool(_names & _sim.FRESH), _names)

    def looked(self, names, first=False):
        """What was set in the window is written into view(..) of the script, where it says that; first: also where it does not yet."""
        if self.model is None or not hasattr(self.scene, "look"):
            return
        for _name in sorted(names - {"tool"}, key=lambda _n: _n != "show"):
            if self.desk.files[self.desk.main].text != self.settings.scene:
                return                          # something is being written there
            _text = self.model.look(_name, getattr(self.settings, _name), self._infos[_name].default, first)
            if _text is not None:
                self.write(_text)

    def _lacking(self):
        _is = None if self.scene is None else self.simulator.lacking(self.settings, self.scene)
        if _is is not None:
            _word, _said, _example = _is
            self.lack = _word, _example
            self.question("lack", _said, say(f"The script says nothing of it yet. {_word}(..) does.", f"아직 스크립트에 없습니다. {_word}(..) 로 적습니다."),
                          [say(f"Add {_word}(..)", f"{_word}(..) 넣기"), say("Open the example: ", "예제 열기: ") + self.simulator.EXAMPLES[_example].name, say("Not now", "나중에")])

    def take(self, text, fresh=False):
        """The text of the main file counts now."""
        self.write(text, fresh)

    def write(self, text, fresh=False, own=True):
        """The scene is this text now."""
        self._folder = self.desk.here
        _before, _sim = self.scene, self.simulator
        text = _sim.read(text)
        if self.hand is not None and _before is not None and _before.text != text:
            self.hand.left(_before.text)
        self._put(text)
        try:
            _settings, _scene = _sim.scene_of(dataclasses.replace(self.settings, scene=text or "\n"), self._folder, self.values)
        except (ValueError, OSError) as _error:
            self._wrong = str(_error)           # it goes on as it was, and this stays in sight
            self.desk.wrong(self._wrong, getattr(_error, "at", None))
            self.desk.told()
            self.note(self._wrong, True)
            return self.status(self._wrong)
        self._wrong = ""
        if self.desk.help:
            self.desk.help.deck = _scene
        self.desk.wrong("", None)
        self.desk.told()
        if own and self.settings.example != "own":
            self.set("example", "own")
        for _name in _scene.settings:
            if getattr(self.settings, _name) != getattr(_settings, _name):
                fresh |= _name in _sim.FRESH
                self.set(_name, getattr(_settings, _name))
        self.scene = _scene
        self.desk.where()                       # the script may say it
        if _sim.TREE and (_before is None or _before.text != _scene.text):
            _said, self._remarks = self._remarks, _sim.remarks(_settings, _scene)
            for _line, _is in self._remarks:
                if (_line, _is) not in _said:   # what goes on being so is not said again
                    self.note(_line, _is)
        _was = getattr(_before, "look", {})
        for _name, _value in getattr(_scene, "look", {}).items():
            if (_name not in _was or _was[_name] != _value) and getattr(self.settings, _name) != _value:
                self.set(_name, _value)
        for _name in set(_was) - set(getattr(_scene, "look", {})):
            self.set(_name, self._infos[_name].default)
        if "show" in _was or "show" in getattr(_scene, "look", {}):
            for _k in _sim.VIEWS:
                self.tick(f"show:{_k}", _k == self.settings.show)
        if "graph" not in getattr(_scene, "look", {}):
            self._graph_of(_before)
        if self.hand is not None and self.hand.thing() is None:
            self.hand.hold(None)
        self._arrange()
        if self.model is not None:
            self.model.refresh()
        if not fresh and self.state is not None and hasattr(_scene, "look") and _before is not None and _before.text != _scene.text and _before.rest == _scene.rest and not _scene.library.used:
            return self.submit("look", self.look)           # what is reckoned is the same
        self.go(fresh or _before is None or self.begins(_before) != self.begins(_scene))

    def _put(self, text):
        """The text of the main file, here and in the window."""
        self.settings = dataclasses.replace(self.settings, scene=text)
        self.desk.put(self.desk.main, text)

    def _graph_of(self, before):
        """A script that begins to sweep shows the graph of it, and gives the other one back when it does not any more."""
        if "graph" not in self._infos or "sweep" not in self._infos["graph"].choices:
            return
        _is, _was, _now = bool(self.scene.sweeps), bool(before is not None and before.sweeps), self.settings.graph
        if _is and not _was and _now != "sweep":
            self._graph = _now
            self.set("graph", "sweep")
        elif _was and not _is and _now == "sweep":
            self.set("graph", self._graph or self._infos["graph"].default)

    @property
    def sweeping(self):
        """The graph is that of the sweep."""
        return getattr(self.settings, "graph", None) == "sweep"

    def _sweep(self):
        """Begins the runs anew where the script, what it uses or a setting is another."""
        _scene, _settings = self.scene, self.settings
        if not getattr(_scene, "sweeps", ()):
            self._sweep_of = self._swept = None
            return self.submit("sweep", lambda: None)
        _of = (getattr(_scene, "rest", _scene.text), tuple((_p, text_of(_p)) for _p in _scene.library.used), tuple(getattr(_settings, _n) for _n in self._infos if _n not in self.simulator.LOOKS and _n not in ("scene", "example")))
        if _of == self._sweep_of:
            return
        self._sweep_of, self._swept = _of, None

        def run():
            for _swept in collect(self.simulator, _settings, _scene, self.cancelled):
                self._swept = _swept
                if self.sweeping:
                    self._draw_sweep()
        self.submit("sweep", lambda: self._guarded(run))

    def _draw_sweep(self):
        _s, _sweeps = self._swept, getattr(self.scene, "sweeps", ())
        if _s is not None:
            self.axes(*_s.axes)
            self.curves(_s.curves)
            self.marker(_sweeps[0].now if _sweeps else None)
            return
        self.axes("", "")
        self.marker(None)
        self.curves([(np.linspace(0, 1, 2), np.zeros(2), say("being reckoned ..", "계산하는 중 ..") if _sweeps else say('the script has no sweep: high = sweep("height", 2, 10, 9)', '스크립트에 sweep 이 없습니다: h = sweep("높이", 2, 10, 9)'))])

    @staticmethod
    def begins(scene):
        """What a scene says of the beginning alone: when it changes, everything begins again."""
        return getattr(scene, "start", None), {_k: _v.text for _k, _v in scene.formulas.items()}

    def pressed(self, name):
        if name == "pause":
            self.paused = not self.paused
        elif name == "again":
            self.paused = False
            self.go(True)
        elif name in ("file", "save"):
            self.desk.menu({"file": "open"}.get(name, name))
        else:
            _new = self.simulator.pressed(name)
            for _name, _value in _new.items():
                self.set(_name, _value)
            if _new:
                self.changed(list(_new))

    def filed(self, path):
        if self.desk.chosen(path):
            return
        _line = self.simulator.line_for(path)
        if _line is not None:
            return self.add(_line)
        self.desk.open(path)

    def picked(self, x):
        if self.sweeping:                       # the picture of the value that is pointed at
            _s = next(iter(getattr(self.scene, "sweeps", ())), None)
            if _s is not None:
                _v = min(_s.values, key=lambda _v: abs(_v - x))
                if _v != _s.now:
                    self.values[_s.name] = _v
                    self.write(self.settings.scene, own=False)
            return
        _new = self.simulator.picked(x, self.settings)
        for _name, _value in _new.items():
            self.set(_name, _value)
        if _new:
            self.changed(list(_new))

    def event(self, kind, name, number):
        if kind == "cursor":
            if self.hand is not None and name in (self.desk.main, "scene"):
                self.hand.line(number)
                if self.model is not None:
                    self.model.line(number)
            return True
        if self.model is not None and self.scene is not None and kind in ("node", "add", "remove", "field"):
            return self.model.event(kind, name)
        if kind == "answer" and name == "lack":
            _word, _example = self.lack
            if number == 0:
                self.model._place(_word)
            elif number == 1:
                self.desk.menu("example:" + _example)
            return True
        if kind == "action":
            return self.act_on(name)
        if kind in ("picture", "table"):
            return self.written(kind, name)
        if kind != "key":
            return self.desk.event(kind, name, number)
        if self.hand is not None and self.hand.key(name):
            return True
        if name == "ctrl+Return":
            return self.desk.run()
        return any(self.act_on(_a.name) for _a in getattr(self.scene, "actions", ()) if _a.key and _a.key == name.lower())

    def act_on(self, name):
        """The action of that name begins, or goes back."""
        if self.scene is None or all(_a.name != name for _a in getattr(self.scene, "actions", ())):
            return False
        self.paused = False
        self.simulator.push(self.state, self.scene, name)
        self.actions()
        return True

    def actions(self):
        """Their buttons, with where each is now."""
        _all = [(_a.name, label(_a, *(self.simulator.motion(self.state, _a.name) or ())), self.simulator.pushed(self.state, _a.name)) for _a in getattr(self.scene, "actions", ())]
        if _all != self._shown_actions:
            self._shown_actions = _all
            super().actions(_all)

    def written(self, kind, path):
        """The picture or the curves, as they are now, into a file."""
        _state, _s, _sim = self.state, self.settings, self.simulator
        if _state is None:
            self.status(say("There is nothing to write yet", "아직 내보낼 것이 없습니다"))
        elif kind == "picture":
            _sim.write_picture(_state, _s, path if path.lower().endswith(".png") else path + ".png", 1600)
            self.status(say(f"Written: {path}", f"내보냄: {path}"))
        else:
            _sim.write_table(_state, _s, self.scene, (path if path.lower().endswith(".csv") else path + ".csv"), self._swept if self.sweeping else None)
            self.status(say(f"Written: {path}", f"내보냄: {path}"))
        return True

    def taken(self):
        """What the user typed in the script and has not run yet is run now."""
        _text = self.text("scene")
        if _text and _text != self.settings.scene:         # empty: the window does not have it yet
            self.write(_text)

    def sketch(self, rows):
        """Lines of the hand over the picture."""
        self._sketch = rows
        self._lines()

    def pointed(self, stage, x, y):
        if self.hand is not None and self.scene is not None and not self.simulator.editable(self.scene, self.settings):
            return
        if self.hand is not None and getattr(self.settings, "tool", None) != "select" and stage == "begin":
            self.hand.hold(None)
        if self.hand is not None and getattr(self.settings, "tool", None) == "select":
            if stage == "begin":
                self._from = x, y
            _did = self.hand.pointed(stage, x, y)
            if stage != "end" or _did or self.scene is None:
                return
            _new = self.simulator.clicked(self.state, self.settings, x, y)
            for _name, _value in _new.items():
                self.set(_name, _value)
            return self.changed(list(_new)) if _new else self.status(KEYS) if self.hand.held else None
        if stage == "begin":
            self._from = x, y
        if self._from is None or self.scene is None:
            return
        _a, _b, _tool = np.array(self._from), np.array([x, y]), getattr(self.settings, "tool", None)
        if stage != "end":
            _p = None if _tool is None else self.simulator.sketched(_tool, _a, _b)
            self._sketch = NOTHING if _p is None else np.concatenate([_p[:-1], _p[1:], np.ones((len(_p) - 1, 1))], -1)
            return self._lines()
        self._from, self._sketch = None, None
        self._lines()
        if _tool == "erase" and self.hand is not None:
            _thing = self.hand.at(x, y)
            if _thing is not None:
                self.hand.held = None
                self.hand.hold(_thing)
                self.hand.key("Delete")
            return
        if _tool == "erase":
            _at = self.simulator.erased(self.scene, self.state, self.settings, x, y)
            if _at is not None:
                _lines = self.scene.text.splitlines()
                del _lines[_at]
                self.write("\n".join(_lines) + "\n")
            return
        if np.hypot(*(_b - _a)) < 0.01 * abs(np.subtract(*self._seen[:2])):
            _new = self.simulator.clicked(self.state, self.settings, x, y)
            for _name, _value in _new.items():
                self.set(_name, _value)
            if _new:
                return self.changed(list(_new))
        else:
            _new = {} if _tool is None else self.simulator.dragged(_tool, _a, _b, self.settings)
            for _name, _value in _new.items():
                self.set(_name, _value)
            if _new:
                return self.changed(list(_new))
        _line = None if _tool is None else self.simulator.code(_tool, _a, _b, self.scene) if self.simulator.SCRIPT else self.simulator.drawn(_tool, _a, _b, self.settings)
        if _line:
            self.add(_line)

    def add(self, line):
        """One more line; one that sets something takes the place of the line that did."""
        _text, _head = self.settings.scene, line.split()[0]
        if self.scene is not None and _head in self.scene.settings:
            _lines = _text.splitlines()
            _at = max((_i for _i, _l in enumerate(_lines) if _l.split()[:1] == [_head] and len(_l.split("#")[0].split()) == 2), default=None)
            if _at is not None:
                _lines[_at] = line
                return self.write("\n".join(_lines) + "\n")
        self.write(_text + ("" if not _text or _text.endswith("\n") else "\n") + line + "\n")

    # ── beside the window ──

    def _arrange(self):
        """What of the panel counts now, and what is marked."""
        _shown = self.simulator.relevant(self.settings)
        if _shown is not None:
            self.show_only(list(_shown))
        for _group in self.simulator.GROUPS:
            self.summary(_group, self.simulator.summary(_group, [_p for _n, _p in self._infos.items() if _p.group == _group and (_shown is None or _n in _shown)], self.settings))
        if self.sweeping:
            return self._draw_sweep()
        self.axes(*self.simulator.axes(self.settings))
        _x = self.simulator.marker(self.settings)
        if _x is not None or "graph" in self._infos:
            self.marker(_x)

    def go(self, fresh, names=None):
        _settings, _scene, _sim = self.settings, self.scene, self.simulator
        self.submit("run", lambda: self._guarded(lambda: self._play(_settings, _scene, fresh)))
        self._sweep()
        if type(_sim).trace is not Simulator.trace and (names is None or set(names) - _sim.UNTRACED):
            self.submit("trace", lambda: self._guarded(lambda: self._trace(_settings, _scene)))

    def _guarded(self, work):
        try:
            work()
        except self.simulator.ERRORS as _error:
            if not self.cancelled():
                self.note(str(_error), True)
                self.status(str(_error))

    def _play(self, settings, scene, fresh):
        if fresh or self.state is None:
            self.state, self._scale, self._tracers = None, {}, None
        _run = self.simulator.play(settings, scene, self.state)
        for _state, _passed in _run:
            self.state = _state
            self.look(_passed)
            while self.paused and not self.cancelled():
                time.sleep(0.05)
            if self.cancelled():
                return
        if self.state is not None:
            self.note(say("Done. ", "끝. ") + self.simulator.report(self.state, settings))

    def again(self):
        """What is there is reckoned on, by what the solvers now choose."""
        if self.scene is not None and not self._wrong:
            self.go(False)

    def _elsewhere(self, line):
        """A solver works on another device, or with other numbers, than before."""
        self.note(line) if self.model is not None else self.status(line)

    def note(self, line, wrong=False):
        """A line of the log; the same one is not said twice in a row."""
        if self.model is not None and line and line != self._noted:
            self._noted = line
            self.log(line, wrong)

    def _trace(self, settings, scene):
        for _curves in self.simulator.trace(settings, scene, self.cancelled):
            if self.cancelled():
                return
            self.curves(_curves)

    def look(self, passed=0.0):
        """Shows what there is now; specks move on by the time that has passed."""
        _state, _sim, _settings = self.state, self.simulator, self.settings
        if _state is None:
            return
        for _fine in _sim.fineness(_settings):
            _p = np.asarray(_sim.picture(_state, _settings, _fine))
            _view, _scale = _sim.view(_state, _settings)
            if _scale is None and not np.iscomplexobj(_p):
                _there = np.abs(_p[np.isfinite(_p)])
                _most = float(np.quantile(_there, 0.995)) if _there.size else 0.0
                _scale = self._scale[_view.name] = max(_most, 0.98 * self._scale.get(_view.name, 0.0), 1e-6)       # not another one at each picture
            self.legend(_view.title, _view.low, _view.middle, _view.high, _view.unit)
            self._seen = _sim.span(_state, _settings)
            self.span(*self._seen, True, *_sim.unit(_state, _settings))
            self.magnitude(_view.size)
            self.turning(_sim.TURN if np.iscomplexobj(_p) and not _view.size and getattr(_settings, "moving", True) else 0)
            self.palette(looks.palette(getattr(_settings, "colors", "auto")))
            self.scale(getattr(_settings, "most", 0.0) or _scale or 0.0)
            self.field(_p)
            if self.cancelled():
                return
        self._outlines = _sim.outlines(_state, _settings)
        self.labels(_sim.labels(_state, _settings))
        _flow = _sim.flow(_state, _settings)
        if _flow is not None and passed:
            if self._tracers is None:
                self._tracers = Tracers(_sim.Scene.LOW, _sim.Scene.SIDE)
            self._tracers.move(*_flow, passed)
        self._lines()
        self.actions()
        _curves = None if self.sweeping else _sim.curves(_state, _settings)
        if _curves is not None:
            self.curves(_curves)
        if self.hand is None or not self.hand.busy:             # while something is dragged the line says how the script will read
            self.status(self._wrong or _sim.report(_state, _settings))
        if self.hand is not None and self.hand.held is not None and not self.hand.busy:
            self.hand.draw()                    # the part that is seen may be another

    def _lines(self):
        _specks = None if self._tracers is None or self.state is None else self.simulator.specks(self._tracers.segments(), self.state)
        _all = [_l for _l in (self._outlines, _specks, self._sketch) if _l is not None]
        self.segments(np.concatenate(_all) if _all else NOTHING)
