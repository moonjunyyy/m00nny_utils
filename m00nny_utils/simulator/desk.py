"""What is round the picture and the script of a simulator: the files that are open, those of the folder, the parts of a script, the menus, and what
is kept from one time to the next (where the panes are, what was open, what was written and not saved).

One of the open files is the one that is reckoned (main); what it imports from its folder is taken from the other tabs, saved or not.
"""
import json
import os
import re
import time

from ..util import devices
from ..util.words import keys, say
from . import glyphs, look, modules, parts
from .action import label
from .help import Assistant

STATE = "M00NNY_STATE"                          # the folder of what is kept; empty: nothing is
RECENT = 10
PANES = [("model", say("Model", "모델")), ("script", say("Script", "스크립트")), ("settings", say("Settings", "설정")), ("picture", say("Picture", "그림")), ("curves", say("Curves", "곡선")), ("log", say("Log", "기록"))]
PLACES = [("left", say("To the left", "왼쪽으로")), ("right", say("To the right", "오른쪽으로")), ("above", say("Above", "위로")), ("below", say("Below", "아래로")), ("middle", say("Behind the picture", "그림과 겹치게")),
          ("sub", say("A window within this one", "창 안의 작은 창으로")), ("float", say("A window of its own", "따로 뜬 창으로")), ("away", say("Put away", "감추기"))]
USUAL = {"words": True, "letters": 10.5, "side": True, "live": False, "theme": "system", "face": "", "script face": "", "vim": False, "device": "auto", "precision": "auto"}
THEMES = [("system", say("As the system", "시스템 설정대로")), ("light", say("Light", "밝게")), ("dark", say("Dark", "어둡게"))]


class File:
    """path: None as long as it was never saved. text: as it reads now; saved: as the file does; wrong: the lines that are."""

    def __init__(self, title, text, path=None):
        self.title, self.text, self.path, self.saved, self.warned = title, text, path, text if path else "", False

    @property
    def changed(self):
        return self.text != self.saved if self.path else bool(self.text.strip()) and self.text != self.saved


def _place():
    _set = os.environ.get(STATE)
    return _set if _set is not None else os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "m00nny")


class Desk:
    """window: the program (program.py). Everything here is called by the window's thread, but for watch()."""

    def __init__(self, window):
        self.window, self.sim = window, window.simulator
        self.end = self.sim.SCRIPT or ".txt"
        self.files, self.main, self.shown, self.folder, self.count = {"": File(self._new_title(1), "")}, "", "", os.getcwd(), 1
        self.recent, self.set, self.asked, self._layout, self._usual_layout = [], dict(USUAL), {}, "", ""
        self.help = Assistant(self.sim.Scene) if self.sim.SCRIPT and hasattr(self.sim.Scene, "WORDS") and hasattr(self.sim.Scene, "HELP") else None
        if self.help and "view" in self.help.words:
            _view = look.help_of(window.settings, self.sim.LOOKS)
            if _view is None:
                self.help.words.remove("view")
            else:
                self.help.help["view"] = _view
        self._kept, self._there, self._ready = None, [], False
        self._which = "panes of the tree" if self.sim.TREE else "panes"        # panes that were put about for the other window say nothing of this one

    @staticmethod
    def _new_title(n):
        return say("untitled", "새 스크립트") + (f" {n}" if n > 1 else "")

    # ── what is kept ──

    def _file(self):
        _p = _place()
        return os.path.join(_p, self.sim.NAME + "-" + type(self.sim).__name__ + ".json") if _p else None

    def begin(self, fresh=False):
        """Puts everything where it was. True: files are open that were so the last time."""
        _w, _back = self.window, False
        _w.say([("files", say("Files", "파일")), ("parts", say("Parts", "조각")), ("new_file_tip", say("A new file", "새 파일")), ("new_part_tip", say("A new part at the cursor", "커서 자리에 새 조각")), ("find", say("Find", "찾기")),
                ("put", say("Put in its place", "바꿀 말")), ("replace", say("Replace", "바꾸기")), ("replace_all", say("All", "모두"))])
        _w.tools([(_n, _l, keys(_h), _w.strokes(glyphs.command(_n))) if _n else None for _n, _l, _h in (
            ("new", say("New", "새로"), say("A new script  Ctrl+N", "새 스크립트  Ctrl+N")), ("open", say("Open", "열기"), say("Open a file  Ctrl+O", "파일 열기  Ctrl+O")), ("save", say("Save", "저장"), say("Save  Ctrl+S", "저장  Ctrl+S")),
            ("", "", ""), ("undo", say("Undo", "되돌리기"), "Ctrl+Z"), ("redo", say("Redo", "다시"), "Ctrl+Shift+Z"), ("", "", ""), ("run", say("Run", "실행"), say("Reckon it  Ctrl+Enter", "계산하기  Ctrl+Enter")), ("", "", ""),
            *([("picture", say("Picture", "그림 저장"), say("Write the picture as a PNG", "그림을 PNG 로 내보내기")), ("table", say("Table", "표 저장"), say("Write the curves as a CSV", "곡선을 CSV 로 내보내기")), ("usual", say("Panes", "처음 배치"), say("The panes as at first", "판을 처음 자리로")), ("", "", "")] if self.sim.TREE else []))])
        if self.help:
            _w.words([*self.help.words, *self.help.names])
        _path = self._file()
        try:
            with open(_path or "", encoding="utf-8") as f:
                _kept = json.load(f)
        except (OSError, ValueError):
            _kept = {}
        self.recent = [_p for _p in _kept.get("recent", []) if os.path.isfile(_p)][:RECENT]
        self.set |= {_k: _v for _k, _v in _kept.get("set", {}).items() if _k in USUAL and (type(_v) is type(USUAL[_k]) or type(USUAL[_k]) is float and type(_v) is int)}
        self._layout = _kept.get(self._which, "")
        if self.sim.TREE:                       # what a simulation is made of is there when it begins, wherever it was put
            self._layout = re.sub(r"\b(model|script|settings)=away", r"\1=home", self._layout)
        if self._layout:
            _w.arrange(self._layout)
        if os.path.isdir(_kept.get("folder", "")):
            self.folder = _kept["folder"]
        for _f in _kept.get("files", []):
            _p, _text = _f.get("path"), _f.get("text")
            _now = modules.text_of(_p) if _p else None
            if _p and _now is None and _text is None:
                continue
            _key = self._add(_f.get("title") or os.path.basename(_p or ""), _now if _text is None else _text, _p if _now is not None else None)
            if _f.get("main"):
                self.main = _key
            if _f.get("shown"):
                self.shown = _key
            _back = True
        if _back:
            self._close("")
            self.main = self.main if self.main in self.files else next(iter(self.files))
            self.show(self.shown if self.shown in self.files else self.main)
        self.where()
        _w.letters(self.set["words"], self.set["letters"])
        self.dress()
        self.set["vim"] and _w.act("vim on")
        _w.side(self.set["side"] and self.help is not None)
        self._ready = True
        self.menus()
        self.told()
        self.listed()
        _w.submit("files", self.watch)
        return _back

    def keep(self):
        """Writes it down, if anything is another than it was."""
        _path = self._file()
        if not _path or not self._ready:
            return
        _now = {"recent": self.recent, "set": self.set, self._which: self._layout, "folder": self.folder,
                "files": [{"path": _f.path, "title": _f.title, "text": _f.text if _f.changed or not _f.path else None, "main": _k == self.main, "shown": _k == self.shown}
                          for _k, _f in self.files.items() if _f.path or _f.text.strip()]}
        if _now == self._kept:
            return
        try:
            os.makedirs(os.path.dirname(_path), exist_ok=True)
            with open(_path + ".new", "w", encoding="utf-8") as f:
                json.dump(_now, f, ensure_ascii=False)
            os.replace(_path + ".new", _path)
            self._kept = _now
        except OSError as _error:
            self.window.status(str(_error))

    def where(self):
        """Tells the solvers what was chosen in the menu, or, before that, on the command line."""
        self.set |= {_k: _v for _k, _v in self.window.simulator.where.items() if _v}
        devices.want(self.set["device"], self.set["precision"])

    def dress(self):
        """The theme and the letters of the window."""
        _dark = self.set["theme"] == "dark" or self.set["theme"] == "system" and look.system_dark()
        self.window.dress(_dark, self.set["face"], self.set["script face"])

    # ── files ──

    def _add(self, title, text, path=None):
        """A file more; its key."""
        _key = os.path.abspath(path) if path else f"new {time.time_ns()}"
        self.files[_key] = File(title, text, os.path.abspath(path) if path else None)
        self.window.open(_key, title, text)
        self._opened()
        return _key

    def _close(self, key):
        if len(self.files) < 2:
            return
        del self.files[key]
        self.window.close(key)
        if self.main == key:
            self.main = next(iter(self.files))
        if self.shown == key:
            self.show(self.main)
        self._opened()

    def _opened(self):
        """What scripts import is read from here."""
        modules.opened.clear()
        modules.opened.update({_f.path: _f.text for _f in self.files.values() if _f.path})

    def show(self, key):
        self._at = 0 if self.shown != key else self._at
        self.shown = key
        self.window.show(key)
        self.hint()

    @property
    def here(self):
        """The folder that the main script is in."""
        _p = self.files[self.main].path
        return os.path.dirname(_p) if _p else self.folder

    def is_main(self, text):
        """Whether a text is one to be reckoned, and not one that others use."""
        return not self.help or bool(re.search(r"(?m)^size\s*\(", parts.living(text)))

    def open(self, path, run=True):
        """A file, in a tab of its own."""
        _path = os.path.abspath(path)
        if _path not in self.files:
            _text = modules.text_of(_path)
            if _text is None:
                return self.window.status(say(f"'{path}' is no text that can be read", f"'{path}' 은(는) 읽을 수 있는 글이 아닙니다"))
            _first = self.files.get("") or next(iter(self.files.values()))
            _blank = next((_k for _k, _f in self.files.items() if not _f.path and self._untouched(_f)), None)
            self._add(os.path.basename(_path), _text, _path)
            if _blank is not None and len(self.files) > 1 and _first:
                self._close(_blank)
        self.recent = [_path, *(_p for _p in self.recent if _p != _path)][:RECENT]
        self.show(_path)
        self.folder = os.path.dirname(_path)
        self.menus()
        if run and self.is_main(self.files[_path].text):
            self.main = _path
            self.window.take(self.files[_path].text, fresh=True)
        self.told()
        self.listed()

    def _untouched(self, file):
        return not file.text.strip() or any(file.text == self.sim.read(_e.text) for _e in self.sim.EXAMPLES.values())

    def new(self, title=None, text="", run=False):
        self.count += 1
        _blank = next((_k for _k, _f in self.files.items() if not _f.path and self._untouched(_f)), None) if text else None
        _key = self._add(title or self._new_title(self.count), text)
        if _blank is not None:
            self._close(_blank)
        self.show(_key)
        if run:
            self.main = _key
            self.window.take(text, fresh=True)
        self.told()
        self.listed()

    def save(self, key=None, path=None):
        """True when it is done; else the user is asked where."""
        _key = self.shown if key is None else key
        _f = self.files[_key]
        if path is None and _f.path is None:
            self.asked["save"] = _key
            self.window.ask("save", say("Save as", "다른 이름으로 저장"), os.path.join(self.folder, re.sub(r"\W+", "_", _f.title) + self.end))
            return False
        _path = os.path.abspath(path or _f.path)
        if not os.path.splitext(_path)[1]:
            _path += self.end
        if path is None and not _f.warned and modules.text_of_disk(_path) not in (None, _f.saved, _f.text):
            _f.warned = True
            self.window.status(say(f"{_f.title} was changed by another program too. Save once more to write over it.", f"{_f.title} 이(가) 밖에서도 바뀌었습니다. 한 번 더 저장하면 덮어씁니다."))
            return False
        with open(_path, "w", encoding="utf-8") as f:
            f.write(_f.text)
        _f.saved, _f.warned = _f.text, False
        if _path != _f.path:                    # it is another file now
            _was = {"main": self.main == _key, "shown": self.shown == _key}
            if _path in self.files:
                self._close(_path)
            self._add(os.path.basename(_path), _f.text, _path)
            self.main, self.shown = _path if _was["main"] else self.main, _path if _was["shown"] else self.shown
            self.window.show(self.shown)
            self._close(_key)
            self.folder = os.path.dirname(_path)
        self.recent = [_path, *(_p for _p in self.recent if _p != _path)][:RECENT]
        self._opened()
        self.menus()
        self.told()
        self.listed()
        self.window.status(say(f"Saved: {_path}", f"저장함: {_path}"))
        return True

    def close(self, key):
        """A tab; what was never saved is asked for first."""
        _f = self.files.get(key)
        if _f is None:
            return
        if _f.changed and not (not _f.path and self._untouched(_f)):
            self.asked["close"] = key
            return self.window.question("close", say(f"Save {_f.title} before it is closed?", f"{_f.title} 을(를) 닫기 전에 저장할까요?"), say("What is not saved is lost.", "저장하지 않은 것은 사라집니다."),
                                        [say("Save", "저장"), say("Do not save", "저장 안 함"), say("Cancel", "취소")])
        self._gone(key)

    def _gone(self, key):
        _main = key == self.main
        if len(self.files) == 1:
            self.new()
        self._close(key)
        if _main:
            self.window.take(self.files[self.main].text, fresh=True)
        self.told()
        self.listed()

    def watch(self):
        """Beside the window: a file that another editor saves is read again; where it was changed here too, that stays. The theme follows the system."""
        _turn, _dark = 0, None
        while not self.window.cancelled():
            time.sleep(0.4)
            _turn += 1
            if _turn % 10 == 0 and self.set["theme"] == "system":
                _now = look.system_dark()
                if _dark is not None and _now != _dark:
                    self.dress()
                _dark = _now
            for _key, _f in list(self.files.items()):
                if not _f.path:
                    continue
                _now = modules.text_of_disk(_f.path)
                if _now is None or _now in (_f.saved, _f.text):
                    if _now is not None and _now == _f.text != _f.saved:
                        _f.saved = _now
                    continue
                if _f.changed:
                    continue                    # told when it is saved
                _f.saved = _f.text = _now
                modules.opened[_f.path] = _now
                if _key == self.main:
                    self.window.set("scene", _now, tell=True)
                else:
                    self.window.write_file(_key, _now)
                    self.window.set("scene", self.files[self.main].text, tell=True)

    # ── what is written ──

    def heard(self, key):
        """The text of a file, as the window has it now."""
        _f = self.files.get(key)
        if _f is not None:
            _f.text = self.window.read(key)
            if _f.path:
                modules.opened[_f.path] = _f.text
        return _f

    def put(self, key, text):
        """Another text for a file, from here."""
        self.files[key].text = text
        if self.files[key].path:
            modules.opened[self.files[key].path] = text
        self.window.write_file(key, text)

    def told(self):
        """The tabs, and the lists beside the script."""
        for _k, _f in self.files.items():
            self.window.title(_k, _f.title, _f.changed and not (not _f.path and self._untouched(_f)), _k == self.main)
        _f = self.files[self.shown]
        self.window.parts([(_p.title or say("(no name)", "(이름 없음)"), "", say(f"lines {_p.line + 1} to {_p.end}", f"{_p.line + 1} ~ {_p.end}번째 줄"), _p.on, False) for _p in parts.parts(_f.text)] if self.help else [])
        self.keep()

    def listed(self):
        try:
            _all = sorted(_n for _n in os.listdir(self.folder) if _n.endswith(self.end) and not _n.startswith("."))
        except OSError:
            _all = []
        self._there = _all
        self.window.files([(_n, os.path.join(self.folder, _n), os.path.join(self.folder, _n), True, os.path.join(self.folder, _n) in self.files) for _n in _all[:300]])

    def check(self):
        """What is wrong with the main script as it is written, without reckoning it."""
        _main = self.files[self.main]
        try:
            _deck = self.sim.Scene(self.sim.read(_main.text), self.here, self.window.scene.known if self.window.scene is not None else ())
            self.help.deck, _wrong, _at = _deck, "", None
        except ValueError as _error:
            _wrong, _at = str(_error), getattr(_error, "at", None)
        if not _main.text.strip():
            _wrong, _at = "", None
        self.wrong(_wrong, _at)
        return not _wrong

    def wrong(self, text, at):
        _of = self.main if at is None or at[0] is None else at[0]
        self._wrong, self._wrong_of = text, _of if _of in self.files else None
        for _k in self.files:
            _is = at is not None and (_k == self.main if at[0] is None else _k == at[0])
            self.window.problems(_k, [(at[1], text)] if _is else [])
        self.hint()

    _wrong, _wrong_of, _at = "", None, 0

    def hint(self):
        if not self.help:
            return
        _text = self.files[self.shown].text
        self.window.hint(self.help.hint(_text, min(self._at, len(_text))) or self.empty_hint(_text),
                         f"{self.files[self._wrong_of].title}: {self._wrong}" if self._wrong and self._wrong_of not in (None, self.shown) and self.files[self._wrong_of].title not in self._wrong else self._wrong)

    def empty_hint(self, text):
        return keys(say(f"Type what you want in words of your own (wall, {self._for('wind', 'voltage')}), or Ctrl+Space for all there is.",
                        f"쓰고 싶은 것을 그냥 적어 보십시오 (벽, {self._for('바람', '전압')}). Ctrl+Space 는 쓸 수 있는 말 전부."))

    def _for(self, wind, other):
        return wind if "wind" in self.help.words else other

    # ── what the window tells ──

    def event(self, kind, name, number):
        """True: it was for this."""
        _w = self.window
        if kind in ("typed", "caret", "ask"):
            _f = self.heard(name)
            if _f is None or not self.help:
                return True
            self._at = number
            if kind != "caret":
                _from, _all = self.help.offers(_f.text, number, self.here, kind == "ask")
                _w.offer(_from, _all)
            self.hint()
            return True
        if kind == "edited":
            self.heard(name)
            if self.help and self.check() and self.set["live"]:
                _w.take(self.files[self.main].text)
            self.told()
            return True
        if kind == "run":
            return self.run(name)
        if kind in ("face", "script face"):
            self.set[kind] = name
            self.dress()
            self.menus()
            self.keep()
            return True
        if kind == "vim":
            self.vim(name)
            return True
        if kind == "tab":
            self.show(name)
            self._at = 0
            self.told()
            self.hint()
            return True
        if kind == "close":
            self.close(name)
            return True
        if kind == "path":
            self.open(name, run=False)
            return True
        if kind == "part":
            self.part(name, number)
            return True
        if kind == "layout":
            self._layout = _w.layout()
            self.menus()
            self.keep()
            return True
        if kind == "save":
            _key = self.asked.pop("save", self.shown)
            if _key == "part":
                self.apart(self.asked.pop("which"), name)
            elif _key in self.files and self.save(_key, name) and self.asked.pop("then", None) == "close":
                self._gone(os.path.abspath(name if os.path.splitext(name)[1] else name + self.end))
            return True
        if kind == "folder":
            self.folder = name
            self.listed()
            self.keep()
            return True
        if kind == "answer" and name == "close":
            _key = self.asked.pop("close", None)
            if _key in self.files and number == 1:
                self._gone(_key)
            elif _key in self.files and number == 0:
                self.asked["then"] = "close"
                if self.save(_key):
                    self.asked.pop("then", None)
                    self._gone(_key)
            return True
        if kind == "menu":
            self.menu(name)
            return True
        return False

    def run(self, key=None):
        """The script that is looked at, or, where that is one that others use, the main one."""
        _key = self.shown if key is None else key
        for _k in self.files:
            self.heard(_k)
        if _key != self.main and self.is_main(self.files[_key].text):
            self.main = _key
        self.window.take(self.files[self.main].text)
        self.told()
        return True

    def vim(self, line):
        """A command of vim that is not about the text itself."""
        _what, _, _of = line.strip().partition(" ")
        _all, _bang = _what.rstrip("!"), _what.endswith("!")
        if _all in ("w", "write", "wq", "x", "wa", "wqa", "xa"):
            if _all in ("wa", "wqa", "xa"):
                self.menu("save_all")
            elif _of:
                self.heard(self.shown)
                self.save(self.shown, os.path.join(self.here, os.path.expanduser(_of.strip())))
            else:
                self.menu("save")
            if _all in ("wq", "x") and not self.files[self.shown].changed:
                self.close(self.shown)
            elif _all in ("wqa", "xa"):
                self.menu("quit")
        elif _all in ("q", "quit", "bd", "close"):
            self._gone(self.shown) if _bang else self.close(self.shown)
        elif _all in ("qa", "qall"):
            self.menu("quit")
        elif _all in ("e", "edit", "tabe", "tabnew"):
            self.open(os.path.join(self.here, os.path.expanduser(_of.strip())), run=False) if _of else self.menu("open") if _all[0] == "e" else self.new()
        elif _all in ("r", "run", "make", "mak"):
            self.run()
        elif _all in ("bn", "bnext", "tabn", "bp", "tabp", "bprevious"):
            _keys = list(self.files)
            self.show(_keys[(_keys.index(self.shown) + (1 if "n" in _all else -1)) % len(_keys)])
            self.told()
        elif _all not in ("noh", "nohlsearch", ""):
            self.window.status(say(f"No such command here: {line}", f"여기에는 없는 명령입니다: {line}"))

    def part(self, what, which):
        _f = self.heard(self.shown)
        if what in ("on", "off"):
            self.put(self.shown, parts.switched(_f.text, which, what == "on"))
            self.told()
            self.check() and self.run(self.main)
        elif what == "go":
            self.window.point(self.shown, parts.parts(_f.text)[which].line, 0)
        elif what == "new_part":
            self.window.act("put:# %% ‹" + say("name", "이름") + "›\n")
        elif what == "new_file":
            self.new()

    def part_here(self):
        """The number of the part that the cursor is in, or None."""
        _f = self.heard(self.shown)
        _line = _f.text.count("\n", 0, self._at)
        return next((_i for _i, _p in enumerate(parts.parts(_f.text)) if _p.line <= _line < _p.end), None)

    def apart(self, which, path):
        """A part of the script goes into a file, and is imported from there."""
        _name = os.path.splitext(os.path.basename(path))[0]
        if not _name.isidentifier():
            return self.window.status(say(f"'{_name}' cannot be imported: letters, digits and _ alone, a letter first", f"'{_name}' 은(는) import 할 수 없는 이름입니다. 글자, 숫자, _ 만 쓰고 글자로 시작합니다"))
        _f, _path = self.files[self.shown], os.path.join(os.path.dirname(path), _name + ".py")
        _known = getattr(self.window.scene, "given", ())
        try:
            _stays, _goes = parts.apart(_f.text, which, _name, _known)
        except SyntaxError as _error:
            return self.window.status(str(_error))
        with open(_path, "w", encoding="utf-8") as f:
            f.write(_goes)
        if os.path.dirname(os.path.abspath(_path)) != self.here:
            self.window.status(say("It is not in the folder of the script: save the script there too, so that it is found.", "스크립트와 다른 폴더입니다. 스크립트도 그 폴더에 저장해야 찾을 수 있습니다."))
            self.folder = os.path.dirname(os.path.abspath(_path)) if not _f.path else self.folder
        self.put(self.shown, _stays)
        self.listed()
        self.told()
        if self.check():
            self.run()
            self.window.status(say(f"Written: {_path}. The script imports it.", f"내보냄: {_path}. 스크립트가 import 합니다."))

    # ── menus ──

    def menus(self):
        _w, _s = self.window, self.sim
        _tick = lambda _on: 1 if _on else 0     # noqa: E731
        _at = dict(_p.split("=") for _p in _w.layout().split(";") if "=" in _p) if self._ready else {}
        _script = self.help is not None
        _file = [("new", say("New", "새로 만들기"), "<Control>n"), ("open", say("Open ..", "열기 .."), "<Control>o"), ("folder", say("Open a folder ..", "폴더 열기 .."), "<Control><Shift>o"),
                 *([(say("Recent", "최근 파일"), [("recent:" + _p, os.path.basename(_p) + "   " + os.path.dirname(_p)) for _p in self.recent])] if self.recent else []), None,
                 ("save", say("Save", "저장"), "<Control>s"), ("save_as", say("Save as ..", "다른 이름으로 저장 .."), "<Control><Shift>s"), ("save_all", say("Save all", "모두 저장")), None,
                 *([("place", say("Put another script here ..", "다른 스크립트를 이 자리에 불러 넣기 ..")), ("apart", say("Make the part at the cursor a file ..", "커서가 있는 조각을 파일로 내보내기 ..")), None] if _script else []),
                 ("picture", say("Write the picture as a PNG ..", "그림을 PNG 로 내보내기 ..")), ("table", say("Write the curves as a CSV ..", "곡선을 CSV 로 내보내기 ..")), None,
                 ("close", say("Close the tab", "탭 닫기"), "<Control>w"), ("quit", say("Quit", "끝내기"), "<Control>q")]
        _edit = [("undo", say("Undo", "되돌리기"), "~<Control>z"), ("redo", say("Redo", "다시 하기"), "~<Control><Shift>z"), None, ("cut", say("Cut", "잘라내기"), "~<Control>x"), ("copy", say("Copy", "복사"), "~<Control>c"),
                 ("paste", say("Paste", "붙여넣기"), "~<Control>v"), ("all", say("Select all", "모두 선택"), "~<Control>a"), None, ("find", say("Find and replace", "찾기 · 바꾸기"), "<Control>f"),
                 ("comment", say("Comment", "주석으로 / 주석 풀기"), "~<Control>slash"), *([("set:vim", say("Vim keys", "Vim 키"), "", _tick(self.set["vim"]))] if _script else []), ("fold", say("Fold the parts", "조각 모두 접기")), ("unfold", say("Unfold the parts", "조각 모두 펴기"))]
        _panes = [(_name, [*((f"pane:{_n}:{_to}", _l, "", _tick(_at.get(_n) == _to)) for _to, _l in PLACES)]) for _n, _name in PANES if _n in _at]
        _view = [*((f"show:{_k}", _v.name, "", _tick(getattr(_w.settings, "show", None) == _k)) for _k, _v in _s.VIEWS.items()), None,
                 *_panes, ("usual", say("The panes as at first", "처음 배치로")), None,
                 *([("set:side", say("Files and parts", "파일 · 조각 목록"), "<Control>b", _tick(self.set["side"]))] if _script else []), ("set:words", say("Names under the buttons", "단추 이름 보이기"), "", _tick(self.set["words"])),
                 None, (say("Theme", "테마"), [(f"theme:{_k}", _l, "", _tick(self.set["theme"] == _k)) for _k, _l in THEMES]),
                 (say("Font", "글꼴"), [("face", (say("Of the window: ", "화면: ") + (self.set["face"] or say("usual", "기본"))) + " .."), ("script_face", (say("Of the script: ", "스크립트: ") + (self.set["script face"] or say("usual", "기본"))) + " .."), None,
                                       ("faces", say("The usual ones", "기본으로"))]),
                 ("larger", say("Larger letters", "글자 크게"), "<Control>plus"), ("smaller", say("Smaller letters", "글자 작게"), "<Control>minus")]
        _run = [("run", say("Run", "실행"), "F5"), *([("set:live", say("Run while I write", "쓰는 대로 실행"), "", _tick(self.set["live"]))] if _script else []),
                *(("press:" + _p.name, _p.label) for _p in _w._infos.values() if _p.button and _p.group == "bar"), None,
                (say("Reckon on", "계산하는 곳"), [(f"device:{_k}", _l, "", _tick(self.set["device"] == _k)) for _k, _l in devices.places()]),
                (say("Digits", "정밀도"), [(f"precision:{_k}", _l, "", _tick(self.set["precision"] == _k)) for _k, _l in devices.digits()])]
        _all = [(say("File", "파일"), _file), (say("Edit", "편집"), _edit), (say("View", "보기"), _view)]
        if _script:
            _all.append((say("Insert", "넣기"), [*((f"put:{_n}", f"{_n}   {self.help.help[_n].text}") for _n in self.help.words if _n in self.help.help), None,
                                                  (say("Materials and names", "재료와 이름"), [(f"name:{_n}", f"{_n}   {_s.Scene.tell(_n)}") for _n in self.help.names if not _n.startswith("_")] or [None]), None,
                                                  *((f"py:{_n}", f"{_n if _n != 'part' else '# %%'}   {_t}") for _n, (_, _t) in _PYTHON.items())]))
        _all += [(say("Run", "실행"), _run), (say("Examples", "예제"), [(f"example:{_k}", _e.name) for _k, _e in _s.EXAMPLES.items() if _e.text])]
        _all.append((say("Help", "도움말"), [*([("words", say("The words", "쓰는 말"), "F1")] if "words" in _s.GROUPS else []), ("keys", say("Keys", "단축키"))]))
        _w.menus(_all)

    def menu(self, name):
        _w, (_what, _, _of) = self.window, name.partition(":")
        if _what == "new":
            self.new()
        elif _what == "open":
            _w.ask_file(say("Open", "열기"))
        elif _what == "folder":
            _w.ask("folder", say("A folder of scripts", "스크립트 폴더"), self.folder)
        elif _what == "recent":
            self.open(_of)
        elif _what in ("save", "save_as", "save_all"):
            for _k in list(self.files) if _what == "save_all" else [self.shown]:
                self.heard(_k)
                if _what == "save_as":
                    self.asked["save"] = _k
                    _w.ask("save", say("Save as", "다른 이름으로 저장"), self.files[_k].path or os.path.join(self.folder, "script" + self.end))
                elif self.files[_k].changed or _what == "save":
                    if not self.save(_k):
                        break
        elif _what == "place":
            self.asked["file"] = "place"
            _w.ask_file(say("A script to put here", "불러 넣을 스크립트"))
        elif _what == "apart":
            _which = self.part_here()
            if _which is None:
                return _w.status(say('Put the cursor into a part first: one begins with a line "# %% name".', '먼저 조각 안에 커서를 두십시오. 조각은 "# %% 이름" 줄로 시작합니다.'))
            self.asked |= {"save": "part", "which": _which}
            _title = re.sub(r"\W+", "_", parts.parts(self.files[self.shown].text)[_which].title) or "part"
            _w.ask("save", say("Write this part as", "이 조각을 내보낼 파일"), os.path.join(self.here, _title + ".py"))
        elif _what in ("picture", "table"):
            self.asked["save"] = _what
            _w.ask(_what, say("Write as", "내보낼 파일"), os.path.join(self.folder, self.sim.NAME + (".png" if _what == "picture" else ".csv")))
        elif _what == "close":
            self.close(self.shown)
        elif _what == "quit":
            _w.quit()
        elif _what == "words":
            _w.step("words")
            if _w.model is not None:
                _w.model.choose("help")
            "settings=away" in _w.layout() and _w.arrange("settings=home")
        elif _what == "keys":
            _w.question("keys", say("Keys", "단축키"), KEYS, [say("Close", "닫기")])
        elif _what == "show":
            _w.set("show", _of, tell=True)
        elif _what == "pane":
            _pane, _to = _of.split(":")
            _w.arrange(f"{_pane}={_to}")
        elif _what == "usual":
            _w.arrange("#tree=first")
        elif _what == "theme":
            self.set["theme"] = _of
            for _k, _ in THEMES:
                _w.tick("theme:" + _k, _k == _of)
            self.dress()
            self.keep()
        elif _what in ("device", "precision"):  # the solvers find it out for themselves, and what is there is reckoned on there
            self.set[_what] = _of
            self.window.simulator.where = {}    # from here on the menu counts
            for _k, _ in devices.places() if _what == "device" else devices.digits():
                _w.tick(f"{_what}:{_k}", _k == _of)
            self.where()
            self.keep()
            _w.again()
        elif _what in ("face", "script_face"):
            _kind = _what.replace("_", " ")
            _w.ask(_kind, say("Font of the window", "화면 글꼴") if _what == "face" else say("Font of the script", "스크립트 글꼴"), self.set[_kind])
        elif _what == "faces":
            self.set |= {"face": "", "script face": ""}
            self.dress()
            self.menus()
            self.keep()
        elif _what == "set":
            self.set[_of] = not self.set[_of]
            _w.tick(name, self.set[_of])
            if _of == "vim":
                _w.act("vim on" if self.set[_of] else "vim off")
            _w.side(self.set["side"] and self.help is not None)
            _w.letters(self.set["words"], self.set["letters"])
            self.keep()
        elif _what in ("larger", "smaller"):
            self.set["letters"] = min(max(self.set["letters"] + (1 if _what == "larger" else -1), 7), 28)
            _w.letters(self.set["words"], self.set["letters"])
            self.keep()
        elif _what == "press":
            _w.pressed(_of)
        elif _what == "run":
            self.run()
        elif _what == "example":
            _e = self.sim.EXAMPLES[_of]
            self.new(_e.name, self.sim.read(_e.text), run=True)
        elif _what == "put":
            _w.act("put:" + self.help.help[_of].line)
        elif _what == "name":
            _w.act("name:" + _of)
        elif _what == "py":
            _w.act("put:" + _PYTHON[_of][0])
        else:                                   # undo, redo, cut, ..
            _w.act(_what)

    def chosen(self, path):
        """A file that was asked for, or dropped on the window. True: it was for a line of the script."""
        if self.asked.pop("file", None) == "place":
            _p = os.path.relpath(path, self.here) if self.files[self.main].path or os.path.dirname(path) == self.here else path
            self.window.act(f'put:place("{_p}", at=(‹0›, ‹0›))')
            return True
        return False


from .help import PYTHON as _PYTHON              # noqa: E402

KEYS = keys(say("""Ctrl+Enter, F5   run
Ctrl+Space   what can stand here
Tab   the next place to fill in, or indent
Ctrl+/   comment
Ctrl+F   find and replace
Ctrl+D   the line again (script), a copy (picture)
Alt+Up, Alt+Down   move the line
Ctrl+B   the list of files and parts
Ctrl+S, Ctrl+O, Ctrl+N, Ctrl+W   save, open, new, close
Edit > Vim keys: h j k l, w b e, d c y with motions and text objects, v V, . u / n, :w :q :make (run) :%s
On the picture: arrows, Delete, Ctrl+Z, and the keys of the actions
Panes: draw one by its title to a side of another, or onto its middle; ▣ a window within this one, ↗ one of its own, × away (View brings it back)""", """Ctrl+Enter, F5   실행
Ctrl+Space   여기에 쓸 수 있는 말
Tab   다음 채울 자리, 또는 들여쓰기
Ctrl+/   주석
Ctrl+F   찾기 · 바꾸기
Ctrl+D   줄 복제(스크립트), 물체 복제(그림)
Alt+위, Alt+아래   줄 옮기기
Ctrl+B   파일 · 조각 목록
Ctrl+S, Ctrl+O, Ctrl+N, Ctrl+W   저장, 열기, 새로, 닫기
편집 > Vim 키: h j k l, w b e, d c y 와 이동·텍스트 객체, v V, . u / n, :w :q :make(실행) :%s
그림에서: 화살표, Delete, Ctrl+Z, 그리고 action 에 정한 키
판: 제목을 끌어 다른 판의 가장자리에 놓으면 그쪽에 나란히, 가운데에 놓으면 겹쳐집니다. ▣ 창 안의 작은 창, ↗ 따로 뜬 창, × 감추기 (보기 메뉴에서 다시 켭니다)"""))
