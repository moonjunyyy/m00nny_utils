"""What a script is made of, as the tree of a simulator, and the settings of what is chosen in it.

Each branch is a step of setting a simulation up, in the order of simulation tools. Under it are the calls of the script that belong to it, and the
settings of a call are its arguments: one that is written in a field is written into the script, one that is emptied is taken out, a call that is
not there yet is added. So the form and the script are the same thing twice. What is no plain number stays as it is written there (`w + 1`).

A program says what its branches are (Simulator.tree) and what the arguments of its words are (Simulator.fields).
"""
import ast
import re
from typing import Any, Callable, NamedTuple

from ..util import devices
from ..util.words import say
from . import look as looks
from .edit import Editor
from .parts import living


class Field(NamedTuple):
    """An argument of a word. kind: number, text, choice, switch, pair (two numbers). quoted: it is written in quotation marks. unit: as it is said, or a key of
    Simulator.unit_names. usual: what counts where it is not written, or a function of the scene that says it. words: before each part of a pair."""
    name: str
    label: str
    kind: str = "number"
    unit: str = ""
    usual: Any = ""
    choices: Any = ()                           # or a function of the scene
    names: tuple = ()
    words: tuple = ()
    quoted: bool = False
    help: str = ""
    alone: bool = False                         # of a pair: the first may stand alone


class Branch(NamedTuple):
    """once: its word is there one time, and the branch has the settings itself. fixed: ((first argument, title), ..), that are there whether they are written or
    not. params: settings of the window in place of words. note: a function of the scene. told: [(label, value, unit)] of the scene, to be read."""
    name: str
    title: str
    words: tuple = ()
    once: bool = False
    fixed: tuple = ()
    params: tuple = ()
    text: str = ""
    note: Callable = None
    told: Callable = None
    things: bool = False                        # what stands there and is of no word of its own (a loop, a function, another script) is listed here


class Node(NamedTuple):
    name: str
    title: str
    depth: int
    branch: Branch
    word: str = ""
    call: Any = None
    first: str = None                           # the first argument, of one that is fixed
    thing: Any = None


FROM_TO = ("", "~")
XY = ("x", "y")
COMPUTE = Branch("compute", say("Computing", "계산"), ("compute",), True, note=lambda _s: ", ".join(({**dict(devices.digits()), **dict(devices.places())}.get(_v, _v)) for _v in _s.reckoned.values()) or say("as in the preferences", "설정대로"))


def compute():
    """The fields of compute(..)."""
    return [Field("precision", say("Precision", "정밀도"), "choice", usual="", choices=["", *devices.PRECISIONS], names=(say("as in the preferences", "설정대로"), *(_l for _, _l in devices.digits())), quoted=True),
            Field("device", say("Device", "장치"), "choice", usual="", choices=["", *devices.DEVICES], names=(say("as in the preferences", "설정대로"), "CPU", "CUDA", "OpenCL"), quoted=True)]


class Model:
    """window: the program (program.py)."""

    def __init__(self, window):
        self.window, self.sim, self.chosen, self.nodes, self.editor, self._quiet = window, window.simulator, "", [], None, False
        self._bare = None

    # ── what there is ──

    def scene(self):
        """The scene; of a script that says nothing yet, one of a box alone: what the fields and what is added go by."""
        _scene = self.window.scene
        if not self._empty():
            return _scene
        if self._bare is None:
            self._bare = self.sim.Scene(self._first(), _scene.folder)
        return self._bare

    def _empty(self):
        return not self.window.scene.text.strip()

    def _first(self):
        """The line that every script has."""
        return self.sim.Scene.FIRST + "\n"

    def _read(self):
        _scene = self.window.scene
        if _scene is None:
            return False
        try:
            self.editor = Editor(_scene)
            self.editor.living = ast.parse(living(_scene.text))
        except SyntaxError:
            return False
        _calls = {}
        for _n in ast.walk(self.editor.living):
            if isinstance(_n, ast.Call) and isinstance(_n.func, ast.Name) and _n.func.id in self.sim.Scene.WORDS:
                _calls.setdefault(_n.func.id, []).append(_n)
        for _all in _calls.values():
            _all.sort(key=lambda _n: (_n.lineno, _n.col_offset))
        self.nodes, _found = [], set()
        for _b in self.sim.tree(_scene):
            _own = [(_w, _i, _c) for _w in _b.words for _i, _c in enumerate(_calls.get(_w, []))]
            if _b.once:
                self.nodes.append(Node(_b.name, _b.title, 0, _b, _b.words[0], _own[-1][2] if _own else None))
                continue
            self.nodes.append(Node(_b.name, _b.title, 0, _b))
            _fixed = dict(_b.fixed)
            _said, _more = {}, []
            for _w, _i, _c in sorted(_own, key=lambda _o: (_o[2].lineno, _o[2].col_offset)):
                _first = _c.args[0].value if _c.args and isinstance(_c.args[0], ast.Constant) else None
                if _fixed and _first in _fixed and not self.sim.part_of_fixed(_w, _c):
                    _said[_first] = _c
                    continue
                if _fixed:
                    _more.append((_first, Node(f"{_w}:{_i}", self.sim.part_title(_fixed.get(_first, _first), self.editor, _c), 2 if _first in _fixed else 1, _b, _w, _c)))
                    continue
                self.nodes.append(Node(f"{_w}:{_i}", self._title(_w, _c), 1, _b, _w, _c))
                _found.add(self._where(_c))
            for _first, _title in _b.fixed:
                self.nodes.append(Node(f"{_b.words[0]}@{_first}", _title, 1, _b, _b.words[0], _said.get(_first), _first))
                self.nodes += [_n for _of, _n in _more if _of == _first]
            self.nodes += [_n for _of, _n in _more if _of not in _fixed]
            if _b.things:
                _others = {}
                for _r in _scene.things():
                    if _r.where not in _found and not any(_r.where == self._where(_c) for _all in _calls.values() for _c in _all):
                        _others.setdefault(_r.where, []).append(_r)
                for _i, _all in enumerate(_others.values()):
                    self.nodes.append(Node(f"thing:{_i}", _all[0].name + (f" .. {_all[-1].name}" if len(_all) > 1 else ""), 1, _b, "", None, None, _all[0]))
        return True

    @staticmethod
    def _where(call):
        return call.lineno, call.col_offset, call.end_lineno, call.end_col_offset

    def _title(self, word, call):
        _n = call.args[0] if call.args else None
        _is = self.sim.WORD_NAMES.get(word, word)
        return f"{_n.value}" if isinstance(_n, ast.Constant) and isinstance(_n.value, str) and word in self.sim.NAMED else f"{_is} {self.editor.source(_n)}" if _n is not None and word in self.sim.NAMED else _is

    def node(self, name=None):
        return next((_n for _n in self.nodes if _n.name == (self.chosen if name is None else name)), None)

    def refresh(self):
        """The tree and the form as the script is now."""
        if not self._read():
            return
        if self.node() is None:
            self.chosen = next((_n.name for _n in self.nodes if _n.branch.words), "")
        _all, _scene, _empty = [], self.scene(), self._empty()
        for _n in self.nodes:
            _add = [(_w, self.sim.WORD_NAMES.get(_w, _w)) for _w in _n.branch.words] if _n.depth == 0 and not _n.branch.once and not _n.branch.fixed else [(_n.branch.words[0] + "@" + _n.first, say("A part of this side", "이 변의 구간"))] if _n.first is not None else []
            _all.append((_n.name, _n.title, "" if _empty else self._note(_n, _scene), _n.depth, False, _add))
        self.window.tree(_all, self.chosen)
        self.form()

    def _note(self, node, scene):
        if node.branch.note is not None and node.depth == 0:
            return node.branch.note(scene)
        if node.thing is not None:
            return say(f"line {node.thing.where[0]}", f"{node.thing.where[0]}번째 줄") if node.thing.where else ""
        if not node.word or (node.call is None and node.first is None):
            return ""
        if node.first is not None:
            return self.sim.side_note(scene, node.first)
        _said = []
        for _f in self.sim.fields(node.word, scene):
            _values = [_v for _v in self._values(node, _f, scene)[0].split("\n") if _v]
            if _f.name == "name" and node.branch.once is False and node.word in self.sim.NAMED or not _values or _f.kind == "switch" or self._argument(node, _f.name) is None:
                continue
            _v = _values[0]
            if _f.kind == "choice" and _f.names and not callable(_f.choices) and _v in _f.choices:
                _v = _f.names[list(_f.choices).index(_v)]
            _v = " ~ ".join(_values) if _f.words == FROM_TO else ", ".join(_values) if len(_values) > 1 else _v
            if len(_v) < 24:
                _said.append(_v + (f" {self.sim.unit_of(_f.unit, scene)}" if _f.unit else ""))
        return " · ".join(_said[:3])

    # ── the form ──

    def _argument(self, node, name):
        """The node of the tree of the script, or None."""
        if node.call is None:
            return None
        for _k in node.call.keywords:
            if _k.arg == name:
                return _k.value
        _names = [_f for _f in self.sim.positions(node.word, node.call)]
        _i = _names.index(name) if name in _names else len(node.call.args)
        return node.call.args[_i] if _i < len(node.call.args) else None

    def _values(self, node, field, scene):
        """(what stands in the field, whether it is an expression of another kind than the field is for)."""
        _n = self._argument(node, field.name)
        _usual = field.usual(scene) if callable(field.usual) else field.usual
        if _n is None:
            return ("1" if _usual else "0") if field.kind == "switch" else _usual if field.kind == "choice" else node.first if field.name == node.first else "", False
        _source = self.editor.source
        if field.kind == "pair":
            if isinstance(_n, (ast.Tuple, ast.List)) and len(_n.elts) == 2:
                return "\n".join(_source(_e) for _e in _n.elts), False
            if not isinstance(_n, (ast.Constant, ast.UnaryOp, ast.BinOp)):
                return _source(_n), True
            return ("0\n" + _source(_n) if field.words == FROM_TO else _source(_n) + "\n"), False        # a length is from 0
        if field.kind == "switch":
            return ("1" if _n.value else "0", False) if isinstance(_n, ast.Constant) else (_source(_n), True)
        if field.quoted:
            return (_n.value, False) if isinstance(_n, ast.Constant) and isinstance(_n.value, str) else (_source(_n), True)
        return _source(_n), False

    def form(self):
        _n, _scene = self.node(), self.scene() if self.window.scene is not None else None
        if _n is None:
            return self.window.form("", "", [])
        _all, _b = [], _n.branch
        if _n.word:
            for _f in self.sim.fields(_n.word, _scene):
                if _f.name == self.sim.positions(_n.word, None)[0] and _b.fixed or _n.first is not None and _f.name == "along":
                    continue
                _value, _other = self._values(_n, _f, _scene)
                _choices = list(_f.choices(_scene) if callable(_f.choices) else _f.choices)
                _kind = "text" if _other else "number" if _f.kind == "pair" else _f.kind
                if _other:
                    _f = _f._replace(kind="text", words=())
                if _kind == "choice" and _value and _value not in _choices:
                    _choices.append(_value)
                _names = [*_f.names, *_choices[len(_f.names):]] if _kind == "choice" else list(_f.words) if _f.kind == "pair" else []
                _usual = _f.usual(_scene) if callable(_f.usual) else _f.usual
                _all.append((_f.name, _f.label, _kind, str(_value), "" if _kind in ("switch", "choice") else str(_usual), self.sim.unit_of(_f.unit, _scene), _f.help, [str(_c) for _c in _choices], [str(_w) for _w in _names]))
            if _n.call is None and _n.first is not None:
                _all.append((f"+{_n.word}@{_n.first}", say("Add a part of this side", "이 변에 구간 추가"), "button", "", "", "", "", [], []))
            if _n.call is not None and (not _b.once or _b.words[0] not in self.sim.NEEDED):
                if _n.first is not None:
                    _all.append((f"+{_n.word}@{_n.first}", say("Add a part of this side", "이 변에 구간 추가"), "button", "", "", "", "", [], []))
                _all.append(("!remove", say("Take it away", "지우기") if not _b.once else say("As it was at first", "처음 값으로"), "button", "", "", "", "", [], []))
        elif _n.thing is not None:
            _all.append(("", say("Where it is from", "만든 곳"), "said", say(f"line {_n.thing.where[0]} of the script: a loop, a function or another file. It is changed there, or moved on the picture.", f"스크립트 {_n.thing.where[0]}번째 줄(반복문, 함수, 또는 다른 파일). 거기서 고치거나 그림에서 옮깁니다.") if _n.thing.where else "", "", "", "", [], []))
        _fit = self.sim.relevant(self.window.settings) if _b.params and _n.depth == 0 else None         # None: all of them
        for _name in _b.params if _n.depth == 0 else ():
            _p = self.window._infos.get(_name)
            if _p is None or _fit is not None and _name not in _fit:
                continue
            _v = getattr(self.window.settings, _name)
            if _name == "most" and not _v:
                _all.append(("=most", _p.label, "number", "", say("found", "자동"), "", _p.help or "", [], []))
                continue
            _all.append(("=" + _name, _p.label, "choice" if _p.choices is not None else "switch" if _p.type is bool else "number", ("1" if _v else "0") if _p.type is bool else str(_v), "", _p.unit or "", _p.help or "",
                         [str(_c) for _c in _p.choices or ()], [str(_c) for _c in _p.names or ()] if _p.choices is not None else []))
        if _b.told is not None and _n.depth == 0 and not self._empty():
            _all += [("", _label, "said", _value, "", _unit, "", [], []) for _label, _value, _unit in _b.told(_scene)]
        if _n.depth == 0 and not _n.word and _b.words and not _b.fixed:
            _all += [("+" + _w, say("Add: ", "추가: ") + self.sim.WORD_NAMES.get(_w, _w), "button", "", "", "", "", [], []) for _w in _b.words]
        if _b.name == "help" and _n.depth == 0 and self.window.desk.help is not None:           # each word, to be put there
            _help = self.window.desk.help.help
            _said = say("A click puts it into the script, to be changed there or here. In the script, type what you want and what does it is offered.", "누르면 스크립트에 들어갑니다. 스크립트에서 하고 싶은 것을 적어도 맞는 말이 나옵니다.")
            _all += [("+" + _w, f"{_w}\n{_help[_w].text}", "button", "", "", "", re.sub("[‹›]", "", _help[_w].line), [], []) for _w in self.window.desk.help.words if _w in _help and _w != "size"] + [("", _b.text, "prose", "", "", "", "", [], [])]
        else:
            _said = _b.text if _n.depth == 0 and _b.text else None
        _of = self.window.desk.help.help.get(_n.word) if self.window.desk.help is not None else None
        self.window.form(_n.title if _n.depth == 0 or not _n.word else f"{self.sim.WORD_NAMES.get(_n.word, _n.word)}  {_n.title}" if self.sim.WORD_NAMES.get(_n.word, _n.word) not in _n.title else _n.title,
                         _said or (_of.text if _of else ""), _all)

    # ── what the user does ──

    def event(self, kind, name):
        if kind == "node":
            self.choose(name)
        elif kind == "add":
            self._place(name)
        elif kind == "remove":
            self._do(lambda: self.remove(name))
        elif kind == "field":
            _name, *_values = name.split("\n")
            if _name == "!remove":
                self._do(lambda: self.remove(self.chosen))
            elif _name.startswith("+"):
                self._place(_name[1:])
            elif _name.startswith("="):
                _p = self.window._infos[_name[1:]]
                self.window.kept |= {_p.name} & self.sim.LOOKS         # what is set here goes into the script
                self.window.set(_p.name, _values[0] == "1" if _p.type is bool else next(_c for _c in _p.choices if str(_c) == _values[0]) if _p.choices is not None else _p.type(_values[0] or _p.default), tell=True)
                self.form()
            else:
                self._do(lambda: self.write(_name, _values))
        else:
            return False
        return True

    def _place(self, word):
        """What was put there is held on the picture too, to be moved to where it goes."""
        if word == "place":                     # another script: which one is asked for
            return self.window.desk.menu("place")
        if word == "drawing":                   # comes as a file that is dropped on the window does
            return self.window.ask_file(say("A picture or an SVG", "그림이나 SVG"))
        if self._do(lambda: self.add(word)) and self.window.scene is not None and self.node() is not None:
            self.choose(self.chosen)

    def _do(self, act):
        """What was typed in the script and has not run yet counts first; what the script would not take is not written."""
        self.window.taken()
        self._read()
        try:
            _text = act()
            if _text is None:
                return
            self.window.simulator.Scene(_text, self.window.scene.folder, self.window.scene.known)
        except (ValueError, ArithmeticError, OSError) as _error:
            self.window.note(str(_error), True)
            self.window.status(str(_error))
            return self.form()                  # as it was
        self.window.write(_text)
        return True

    def choose(self, name, show=True):
        self.chosen = name
        _n, _hand = self.node(), self.window.hand
        if _n is not None and show:
            _where = self._where(_n.call) if _n.call is not None else _n.thing.where if _n.thing is not None else None
            _thing = next((_r for _r in self.window.scene.things() if _r.where == _where), None) if _where else None
            self._quiet = True
            if _hand is not None:
                _hand.hold(_thing)
            if _thing is None and _where:
                self.window.mark("scene", _where[0] - 1, _where[2] - 1)
            self._quiet = False
        self.refresh()

    def held(self, where):
        """Something of the script is chosen elsewhere: on the picture, or by the cursor."""
        if self._quiet or not where:
            return
        _n = next((_n for _n in self.nodes if (self._where(_n.call) if _n.call is not None else _n.thing.where if _n.thing is not None else None) == where), None)
        if _n is not None and _n.name != self.chosen:
            self.chosen = _n.name
            self.refresh()

    def line(self, number):
        """The cursor of the script is on this line."""
        if self.window.scene is None or self.window.text("scene") != self.window.settings.scene:
            return
        for _n in self.nodes:
            if _n.call is not None and _n.call.lineno - 1 <= number < _n.call.end_lineno:
                return self.held(self._where(_n.call))

    # ── the script after it ──

    def look(self, name, value, usual, first):
        """The new text with a setting of the results in its view(..), or None (look.py)."""
        if not self._read() or self._empty():
            return None
        return looks.written(self.editor, name, value, usual, first)

    @staticmethod
    def _expression(text):
        try:
            ast.parse(text, mode="eval")
        except SyntaxError:
            raise ValueError(say(f"'{text}' cannot be read: a number, or an expression of the script", f"'{text}' 을(를) 읽을 수 없습니다. 숫자나 스크립트의 식을 적습니다")) from None
        return text

    def write(self, name, values):
        """The new text, with an argument as it is in the form now."""
        _n, _e = self.node(), self.editor
        _f = next(_f for _f in self.sim.fields(_n.word, self.scene()) if _f.name == name)
        _there, _values = self._argument(_n, name), [_v.strip() for _v in values]
        if _f.kind == "pair":
            if len(_values) == 1:               # an expression
                _values.append("")
            elif any(_values) and not all(_values) and not (_f.alone and _values[0]):
                self.window.status(say("The other of the two is missing", "나머지 한 칸도 적어야 합니다"))
                return None
            _new = "" if not any(_values) else f"({', '.join(map(self._expression, _values))})" if all(_values) else self._expression(_values[0])
            if _f.words == FROM_TO and _values[0] == "0" and all(_values) and _there is not None and not isinstance(_there, (ast.Tuple, ast.List)):
                _new = _values[1]
        elif _f.kind == "switch":
            _new = "True" if _values[0] == "1" else "False"
        elif _f.quoted and _values[0] and (_there is None or isinstance(_there, ast.Constant)):
            _new = '"' + _values[0].replace("\\", "\\\\").replace('"', '\\"') + '"'
        else:
            _new = self._expression(_values[0]) if _values[0] else ""
        if _n.call is None:
            return self._insert(_n.word, self._line(_n, name, _new)) if _new else None
        if _new and _there is not None:
            _e.put(_there, _new)
        elif _new:
            _e._give(_n.call, name, _new)
        elif _there is not None:
            self._take(_n.call, _there, _f)
        else:
            return None
        return _e.done()

    def _line(self, node, name, value):
        """A call that was not there, with one argument."""
        _names, _needs = self.sim.positions(node.word, None), self.sim.needs(node.word, self.scene())
        _all = dict(_needs) | {name: value}
        if node.first is not None:
            return f'{node.word}("{node.first}", ' + ", ".join(f"{_k}={_v}" if _k != _names[1] else _v for _k, _v in sorted(_all.items(), key=lambda _a: _names.index(_a[0]))) + ")"
        return f"{node.word}(" + ", ".join(_v if _k == _names[0] and node.word not in self.sim.KEYED else f"{_k}={_v}" for _k, _v in sorted(_all.items(), key=lambda _a: _names.index(_a[0]))) + ")"

    def _take(self, call, there, field):
        """An argument is taken out."""
        _e = self.editor
        _all = sorted([*((_a, _a) for _a in call.args), *((_k, _k.value) for _k in call.keywords)], key=lambda _a: (_a[0].lineno, _a[0].col_offset))
        _i = next(_i for _i, (_, _v) in enumerate(_all) if _v is there)
        if there in call.args and (_i < len(call.args) - 1 or _i == 0 and len(_all) == 1):
            raise ValueError(say(f"{field.label} cannot be left empty", f"{field.label} 은(는) 비워 둘 수 없습니다"))
        _a = _e._span(_all[_i - 1][0])[1] if _i else _e._span(_all[_i][0])[0]
        _b = _e._span(_all[_i][0])[1] if _i or len(_all) == 1 else _e._span(_all[_i + 1][0])[0]
        _e._changes.append((_a, _b, ""))

    def _insert(self, word, line):
        """The line comes after what belongs before it in the tree."""
        if self._empty():
            return self.window.scene.text.rstrip() + (self._first() if word != "size" else "") + line + "\n"
        _tree, _e, _before = self.editor.tree, self.editor, set()
        for _b in self.sim.tree(self.window.scene):
            _before |= set(_b.words)
            if word in _b.words:
                break
        _after = None
        for _s in _tree.body:
            if any(isinstance(_c, ast.Call) and isinstance(_c.func, ast.Name) and _c.func.id in _before for _c in ast.walk(_s)):
                _after = _s
        if _after is not None:
            _e._after(_after, line + "\n")
        else:
            _e._insert(int(_e._begins[_tree.body[0].lineno - 1]) if _tree.body else int(_e._begins[-1]), line + "\n")
        return _e.done()

    def add(self, word):
        word, _, _first = word.partition("@")
        _taken = {_r.name for _r in self.window.scene.things()} | {_a.name for _a in getattr(self.window.scene, "actions", ())}
        _n = 1
        while f"{word}{_n}" in _taken:
            _n += 1
        _text = self._insert(word, self.sim.fresh(word, self.scene(), _first or f"{word}{_n}"))
        _calls = lambda _t: [ast.dump(_c) for _c in sorted((_c for _c in ast.walk(ast.parse(living(_t))) if isinstance(_c, ast.Call) and isinstance(_c.func, ast.Name) and _c.func.id == word), key=lambda _c: (_c.lineno, _c.col_offset))]     # noqa: E731
        _was, _is = _calls(self.window.scene.text), _calls(_text)
        self.chosen = f"{word}:{next((_i for _i, _c in enumerate(_is) if _i >= len(_was) or _c != _was[_i]), 0)}"
        return _text

    def remove(self, name):
        _n = self.node(name)
        if _n is None or _n.call is None:
            return None
        if _n.branch.once and _n.word in self.sim.NEEDED:
            return None
        _thing = next((_r for _r in self.window.scene.things() if _r.where == self._where(_n.call)), None)
        self.chosen = _n.branch.name if _n.first is None else _n.name
        if _thing is not None:
            return self.editor.delete(_thing)
        _call = next(_c for _c in ast.walk(self.editor.tree) if isinstance(_c, ast.Call) and self._where(_c) == self._where(_n.call))
        _s = Editor._statement(_call)
        if not isinstance(_s, ast.Expr) or _s.value is not _call or not isinstance(_s.parent, ast.Module):
            raise ValueError(say("it is part of something longer: change it in the script", "다른 것과 묶여 있어 스크립트에서 고쳐야 합니다"))
        self.editor._changes.append((int(self.editor._begins[_s.lineno - 1]), int(self.editor._begins[_s.end_lineno]), ""))
        return self.editor.done()
