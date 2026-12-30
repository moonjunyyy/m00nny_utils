"""What an editor can say of a script while it is written: which words may stand where the cursor is, and what the arguments of a call are. A deck
says of its words what they are for (HELP, tell); the rest is read from how they are defined and from what the script has made so far.
"""
import inspect
import keyword
import os
import re
from html import escape

from ..util.words import say
from . import modules, parts

PYTHON = {
    "for": ("for ‹i› in range(‹3›):\n    ", say("several times", "여러 번")),
    "if": ("if ‹i % 2›:\n    ", say("only when", "이럴 때만")),
    "def": ("def ‹ring›(at=(0, 0)):\n    ", say("a word of your own", "직접 만드는 말")),
    "import": ("from ‹posts› import ‹ring›", say("from another script of the folder", "폴더의 다른 스크립트에서")),
    "part": ("# %% ‹name›\n", say("a part, that can be folded and turned off", "접고 끌 수 있는 조각")),
}
WORD = re.compile(r"[^\W\d]\w*$")


class Help:
    """Of one word: a line of it, with what is to be filled in between ‹ and ›; a sentence; and what its arguments are."""

    def __init__(self, line, text, **arguments):
        self.line, self.text, self.arguments = line, text, arguments


class Place:
    """Where a cursor is: prefix, the word that is being written; quoted, whether in quotation marks (what is before, back to them, is prefix then);
    call, the name of the innermost call it is in, or ""; index, of the argument; keyword, its name if that is written; given, the names that are;
    owner, what is before a dot; line, what is before the cursor on its line."""

    def __init__(self, text, at):
        self.call, self.index, self.keyword, self.given, self.quoted, self.owner, self.comment = "", 0, "", [], "", "", False
        _open, _i = [], 0                       # [name, index, given, where the argument begins]
        while _i < at:
            _c = text[_i]
            if _c == "#":
                _end = text.find("\n", _i)
                if _end < 0 or _end >= at:
                    self.comment = True
                    break
                _i = _end
            elif _c in "\"'":
                _j = _i + 1
                while _j < len(text) and text[_j] not in (_c, "\n"):
                    _j += 2 if text[_j] == "\\" else 1
                if _j >= at:
                    self.quoted = _c
                    self.prefix = text[_i + 1:at]
                    break
                _i = _j
            elif _c in "([{":
                _m = re.search(r"[\w.]+$", text[:_i])
                _name = _m[0] if _c == "(" and _m and not keyword.iskeyword(_m[0]) else ""
                if re.search(r"\bdef\s+$", text[:_m.start()] if _m else ""):
                    _name = ""
                _open.append([_name, 0, [], _i + 1])
            elif _c in ")]}" and _open:
                _open.pop()
            elif _c == "," and _open:
                _open[-1][2].append(text[_open[-1][3]:_i])
                _open[-1][1] += 1
                _open[-1][3] = _i + 1
            elif _c == "\n" and not _open:
                pass
            _i += 1
        if not self.quoted:
            _m = WORD.search(text[:at])
            self.prefix = _m[0] if _m else ""
            _before = text[:at - len(self.prefix)]
            if _before.endswith("."):
                _m = re.search(r"[\w.]+$", _before[:-1])
                self.owner = _m[0] if _m else ""
        self.deep = len(_open)
        for _name, _index, _given, _start in reversed(_open):           # (0, 1) within region(.., x=(0, 1)): that call
            if _name:
                self.call, self.index = _name, _index
                _now = text[_start:at]
                _m = re.match(r"\s*(\w+)\s*=(?!=)", _now)
                self.keyword = _m[1] if _m else ""
                self.given = [_g[1] for _t in _given if (_g := re.match(r"\s*(\w+)\s*=(?!=)", _t))]
                break
        self.line = text[text.rfind("\n", 0, at) + 1:at]
        self.inner = bool(_open) and not _open[-1][0]


class Assistant:
    """scene: the class of the scripts. deck: the last one that ran, for what it has made."""

    def __init__(self, scene):
        self.scene, self.deck = scene, None
        self.help = {}
        for _c in reversed(scene.__mro__):
            self.help |= vars(_c).get("HELP", {})
        self.also = {}                          # what else people call them
        for _c in reversed(scene.__mro__):
            for _n, _t in vars(_c).get("ALSO", {}).items():
                self.also[_n] = self.also.get(_n, "") + " " + _t
        self.words = [_w for _w in scene.WORDS]
        self.names = [_n for _n in scene.NAMES]

    # ── what is known of a name ──

    def _object(self, name):
        _names = self.deck.names if self.deck is not None else {}
        _first, *_rest = name.split(".")
        _o = _names.get(_first)
        for _r in _rest:
            _o = getattr(_o, _r, None)
        return _o

    def arguments(self, name):
        """[(name, usual or empty)] of a call, or None."""
        _f = getattr(self.scene, name) if name in self.words else self._object(name)
        try:
            _all = list(inspect.signature(_f).parameters.values())
        except (TypeError, ValueError):
            return None
        _all = _all[1:] if name in self.words else _all
        if name in self.words and any(_p.kind is _p.VAR_KEYWORD for _p in _all):       # view(..): the program says what there is
            return [(_a, inspect.Parameter.empty) for _a in self.help[name].arguments] if name in self.help else None
        return [(_p.name, _p.default) for _p in _all if _p.kind is not _p.VAR_POSITIONAL]

    def argument(self, place):
        """The name of the one that the cursor is in."""
        if place.keyword:
            return place.keyword
        _all = self.arguments(place.call) or []
        return _all[place.index][0] if place.index < len(_all) else ""

    def made(self, text):
        """What the script itself has given a name, as far as it is written: [(name, what)]."""
        _all = {}
        for _m in re.finditer(r"(?m)^\s*(?:def\s+(\w+)\s*(\([^)]*\))|(?:for\s+)?([\w, ]+?)\s*(?:=(?!=)|\bin\b)|(?:from\s+[\w.]+\s+)?import\s+([\w, ]+))", text):
            if _m[1]:
                _all[_m[1]] = _m[2]
            for _n in re.split(r"[,\s]+", (_m[3] or _m[4] or "").strip()):
                if _n.isidentifier() and not keyword.iskeyword(_n) and _n not in _all:
                    _all[_n] = say("of this script", "이 스크립트에서")
        return list(_all.items())

    def regions(self, text):
        _all = [] if self.deck is None else [_r.name for _r in self.deck.things()]
        return list(dict.fromkeys(_all + re.findall(r"""(?m)^\s*(?:region|circle|polygon|cylinder|drawing|heater)\(\s*["']([^"'{]+)["']""", parts.living(text))))

    # ── what is offered ──

    def offers(self, text, at, folder=".", asked=False):
        """(from where, [(label, what is put in, what it is, more of it)]). asked: by the user; else only where something was begun."""
        _p = Place(text, at)
        if _p.comment:
            return at, []
        if _p.quoted:
            return self._in_quotes(_p, text, at, folder)
        _begin, _word = at - len(_p.prefix), _p.prefix.lower()
        _import = re.match(r"\s*(?:from\s+([\w.]*)|import\s+([\w.]*))$", _p.line)
        if _import:
            _all = [(_n, _n, _n + ".py", "") for _n in modules.beside(folder)]
            return _begin, self._near(_all, _word)
        _from = re.match(r"\s*from\s+([\w.]+)\s+import\s+(?:\w+\s*,\s*)*\w*$", _p.line)
        if _from:
            _t = modules.text_of(os.path.join(folder, *_from[1].split(".")) + ".py")
            return _begin, self._near([(_n, _n, _w, "") for _n, _w in (self.made(_t) if _t else [])], _word)
        if not asked and not _word:
            return at, []
        if _p.owner:
            _o = self._object(_p.owner)
            _hidden = set(self.words) | set(self.names)
            _all = [] if _o is None else [(_n, _n, "", (inspect.getdoc(getattr(_o, _n, None)) or "").split("\n")[0][:160]) for _n in dir(_o) if not _n.startswith("_") and _n not in _hidden]
            return _begin, self._near(_all, _word)
        _all = []
        _own = [(_n, _n, _w, "") for _n, _w in self.made(text[:at - len(_p.prefix)])]
        if _p.call and not _p.inner:
            _name, _of = self.argument(_p), self.help.get(_p.call)
            if not _p.keyword:
                _text = lambda _a: _of.arguments.get(_a, "") if _of else ""      # noqa: E731
                _all += [(_a + "=", f"{_a}={self._usual(_p.call, _a, _d)}", _text(_a), "") for _i, (_a, _d) in enumerate(self.arguments(_p.call) or []) if _a not in _p.given and _i >= _p.index]
            if _name in ("material", "gas") or not _p.keyword:
                _known = [(_n, _n, self.scene.tell(_n), "") for _n in self.names if self.scene.tell(_n) or not callable(self.scene.NAMES[_n])]
                _all = _known + _all if _name in ("material", "gas") else _all + _known
            _all += _own
        elif _p.deep:
            _all += _own
        elif not _p.line[:len(_p.line) - len(_p.prefix)].strip():
            _all += [(_w, self.help[_w].line if _w in self.help else f"{_w}(‹›)", self.help[_w].text if _w in self.help else "", self._more(_w)) for _w in self.words]
            return _begin, self._near(_all + [(_n, _n + ("(‹›)" if _w.startswith("(") else ""), _w, "") for _n, _w in self.made(text)]
                                      + [("# %%" if _w == "part" else _w, _l, _t, "") for _w, (_l, _t) in PYTHON.items()], _word, () if _p.prefix in self.words else self.meant(_word))
        else:
            _all += _own + [(_n, _n, self.scene.tell(_n), "") for _n in self.names] + [(_n, _n, "", "") for _n in ("range", "sin", "cos", "sqrt", "pi", "np", "len", "enumerate")]
        return _begin, self._near(_all, _word)

    def _in_quotes(self, place, text, at, folder):
        _name, _begin = self.argument(place), at - len(place.prefix)
        _of = self.help.get(place.call)
        if _name == "file":
            _base = os.path.join(folder, os.path.dirname(place.prefix))
            _ends = (".py",) if place.call == "place" else (".svg", ".png")
            try:
                _there = sorted(os.listdir(_base))
            except OSError:
                _there = []
            _all = [(_n, os.path.join(os.path.dirname(place.prefix), _n), "", "") for _n in _there if _n.endswith(_ends)]
            return _begin, self._near(_all, os.path.basename(place.prefix).lower())
        _choices = re.findall(r'"([\w-]+)"', _of.arguments.get(_name, "")) if _of else []
        if _choices:
            return _begin, self._near([(_c, _c, "", "") for _c in _choices], place.prefix.lower())
        if _name in ("name", "part", "inside") and place.call not in ("region", "circle", "polygon", "cylinder", "drawing", "heater") and not (place.call == "action" and _name == "name"):
            _sides = getattr(self.scene, "SIDES", ()) if place.call == "contact" else ()
            return _begin, self._near([(_r, _r, say("a region", "영역"), "") for _r in self.regions(text)] + [(_s, _s, say("a side of the box", "상자의 변"), "") for _s in _sides], place.prefix.lower())
        return at, []

    def _usual(self, call, argument, default):
        """What stands after `argument=` in the line that shows how the word is used, else what it is when it is not given."""
        _line = self.help[call].line if call in self.help else ""
        _at = _line.find(argument + "=")
        if _at < 0:
            return "‹›" if default is inspect.Parameter.empty or default is None else f"‹{default!r}›"
        _i = _start = _at + len(argument) + 1
        _deep = 0
        while _i < len(_line) and not (_deep == 0 and _line[_i] in ",)"):
            _deep += (_line[_i] in "([") - (_line[_i] in ")]")
            _i += 1
        return _line[_start:_i]

    def _more(self, word):
        return re.sub("[‹›]", "", self.help[word].line) if word in self.help else ""

    def meant(self, word):
        """The words of the script that a word of anyone's own may mean: "wall", "바람"."""
        _w = word.lower()
        if len(_w) < (2 if _w.isascii() else 1):
            return []
        return [_n for _n in self.words if any(_t.startswith(_w) for _t in re.split(r"[\s,.:;()/·]+", (self.also.get(_n, "") + " " + (self.help[_n].text if _n in self.help else "")).lower()))]

    @staticmethod
    def _near(all, word, meant=()):
        """What begins so, then what has it within, then what is meant by it; not what is written already."""
        _first = [_o for _o in all if _o[0].lower().startswith(word)]
        _then = [_o for _o in all if word and word in _o[0].lower() and _o not in _first]
        _of = {_o[0]: _o for _o in all}
        _all = list(dict.fromkeys(_first + _then + [_of[_m] for _m in meant if _m in _of]))
        return [] if len(_all) == 1 and _all[0][1] == word else _all[:60]

    # ── what is said under it ──

    def hint(self, text, at):
        """What the call is that the cursor is in, the argument in bold; in Pango's markup."""
        _p = Place(text, at)
        _mark = parts.HEAD.match(_p.line) if _p.line.startswith("#") else None
        if _mark:
            return say("A part of the script: a click on the triangle folds it, the tick beside its name turns it off.", "스크립트의 조각입니다. 세모를 누르면 접히고, 목록의 체크로 끕니다.")
        _word = _p.prefix + (re.match(r"\w*", text[at:])[0] if not _p.quoted else "")
        _all = self.arguments(_p.call) if _p.call else None
        if _all is None:
            if _word in self.help and not _p.quoted:
                return self._line(_word, "")
            if _word in self.names and self.scene.tell(_word):
                return f"<b>{escape(_word)}</b>  {escape(self.scene.tell(_word))}"
            return ""
        _now = self.argument(_p)
        if _word in self.names and self.scene.tell(_word):
            return f"{self._line(_p.call, _now)}\n<b>{escape(_word)}</b>  {escape(self.scene.tell(_word))}"
        return self._line(_p.call, _now)

    def _line(self, name, now):
        _of = self.help.get(name)
        _args = []
        for _a, _d in self.arguments(name) or []:
            _t = escape(_a) + ("" if _d is inspect.Parameter.empty or _d is None else "=" + escape(repr(_d)))
            _args.append(f"<b><u>{_t}</u></b>" if _a == now else _t)
        _said = [f"<tt>{escape(name)}({', '.join(_args)})</tt>"]
        if _of and now and _of.arguments.get(now):
            _said.append(f"<b>{escape(now)}</b>: {escape(_of.arguments[now])}")
        elif _of:
            _said.append(escape(_of.text))
        return "\n".join(_said)
