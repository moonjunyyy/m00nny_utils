"""The preferences: a window of its own with the pages at the left, for what is of this computer and its user and not of a script."""
from ..util import devices
from ..util.words import say

THEMES = [("system", say("As the system", "시스템 설정대로")), ("light", say("Light", "밝게")), ("dark", say("Dark", "어둡게"))]
PAGES = [("compute", say("Computing", "계산")), ("look", say("Appearance", "화면")), ("editor", say("Script editor", "스크립트 편집기")), ("panes", say("Panes", "창 배치"))]
SAID = {"compute": say("What a script says with compute(..) comes before this.", "스크립트에 compute(..) 로 적은 것이 있으면 그쪽을 따릅니다."),
        "panes": say("A pane is drawn by its title to a side of another, or onto its middle. Its menu (▾) has the same, a window of its own, and putting it away.",
                     "판은 제목을 끌어 다른 판의 옆이나 가운데에 놓습니다. 제목줄의 ▾ 에서 자리를 고르거나, 따로 띄우거나, 감출 수 있습니다.")}


class Preferences:
    """desk: where they are kept (desk.py). Called by the window's thread."""

    def __init__(self, desk):
        self.desk, self.page = desk, "compute"

    def show(self, open=True):
        """Opens it, or, without `open`, brings it up to date where it is open."""
        _title = dict(PAGES)[self.page]
        self.desk.window.sheet(say("Preferences", "설정"), [(_k, _l, "", 0, False, []) for _k, _l in PAGES], self.page, _title, SAID.get(self.page, ""), getattr(self, "_" + self.page)(), open)

    def event(self, kind, name):
        if kind == "node":
            self.page = name
            return self.show()
        _name, _, _value = name.partition("\n")
        _d, _w, _is = self.desk, self.desk.window, self.desk.set
        if _name == "panes":
            return _d.menu("usual")
        if _name in ("face", "script face"):
            return _w.ask(_name, say("Font of the window", "화면 글꼴") if _name == "face" else say("Font of the script", "스크립트 글꼴"), _is[_name])
        if _name == "faces":
            _is |= {"face": "", "script face": ""}
        elif _name == "letters":
            try:
                _is["letters"] = min(max(float(_value), 7.0), 28.0)
            except ValueError:
                return self.show(False)         # as it was
        else:
            _is[_name] = _value == "1" if isinstance(_is[_name], bool) else _value
        if _name in ("device", "precision"):
            _w.simulator.where = {}             # from here on this counts, and not what the command line said
        _d.apply(_name)
        self.show(False)

    # ── the pages: (name, label, kind, value, usual, unit, help, choices, what they are called) ──

    def _choice(self, name, label, all, help=""):
        return name, label, "choice", self.desk.set[name], "", "", help, [_k for _k, _ in all], [_l for _, _l in all]

    def _switch(self, name, label, help=""):
        return name, label, "switch", "1" if self.desk.set[name] else "0", "", "", help, [], []

    @staticmethod
    def _said(label, text):
        return "", label, "said", text, "", "", "", [], []

    def _compute(self):
        _all = [self._choice("device", say("Device", "장치"), devices.places()), self._choice("precision", say("Precision", "정밀도"), devices.digits(), say("A solver that has other numbers alone says so in the log.", "풀이가 그 정밀도로 풀지 못하면 기록에 남깁니다."))]
        _none = [(_k, _why) for _k, (_name, _why, *_) in devices.found().items() if not _name]
        _all += [self._said({"cuda": "CUDA", "opencl": "OpenCL"}[_k], say("not here: ", "쓸 수 없음: ") + _why) for _k, _why in _none]
        _own = getattr(self.desk.window.scene, "reckoned", {})
        if _own:
            _all.append(self._said(say("This script says", "지금 스크립트"), ", ".join({**dict(devices.places()), **dict(devices.digits())}.get(_v, _v) for _v in _own.values())))
        return _all

    def _look(self):
        _face = self.desk.set["face"] or say("usual", "기본")
        return [self._choice("theme", say("Theme", "테마"), THEMES), self._switch("labels", say("Names at the buttons", "단추에 이름")),
                ("face", say("Font: ", "글꼴: ") + _face + " ..", "button", "", "", "", "", [], [])]

    def _editor(self):
        _face = self.desk.set["script face"] or say("usual", "기본")
        return [self._switch("live", say("Run while I write", "쓰는 대로 실행")), self._switch("vim", say("Vim keys", "Vim 키")), self._switch("lists", say("Files and parts", "파일 · 조각 목록")),
                ("letters", say("Letters", "글자 크기"), "number", f"{self.desk.set['letters']:g}", "", "pt", "", [], []),
                ("script face", say("Font: ", "글꼴: ") + _face + " ..", "button", "", "", "", "", [], []), ("faces", say("The usual fonts", "글꼴을 기본으로"), "button", "", "", "", "", [], [])]

    def _panes(self):
        return [("panes", say("The panes as at first", "처음 배치로"), "button", "", "", "", "", [], [])]
