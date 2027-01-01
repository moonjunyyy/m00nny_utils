"""The files and the parts of a script, what an editor offers, and the window round them."""
import json
import os
import re
import subprocess
import sys

import pytest

from m00nny_utils.simulator import modules, parts
from m00nny_utils.simulator.action import Action, Motion
from m00nny_utils.simulator.deck import Deck, DeckError
from m00nny_utils.simulator.edit import Editor
from m00nny_utils.simulator.help import Assistant
from m00nny_utils.simulator.trial import NoDisplay, display, on, use


class Words(Deck):
    WORDS = (*Deck.WORDS, "action")
    NAMES = {"gold": "gold", "oxide": "oxide"}

    @classmethod
    def tell(cls, name):
        return {"gold": "a metal", "oxide": "a glass"}.get(name, "")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "posts.py").write_text("from sizes import wide\ndef two(at=(0, 0)):\n    for i in (0, 1):\n        circle(f'c{i}', gold, at=(at[0] + i*wide, at[1]), diameter=0.5)\n")
    (tmp_path / "sizes.py").write_text("wide = 2\n")
    (tmp_path / "block.py").write_text("size(9, 9)\nregion('block', oxide, x=(0, 1), y=(0, 1))\n")
    yield str(tmp_path)
    modules.opened.clear()


USES = 'size(x=20, y=15)\nfrom posts import two\ntwo(at=(3, 3))\nplace("block", at=(4, 1))\n'


def test_scripts_use_each_other(folder):
    d = Words(USES, folder)
    assert [(r.name, r.bounds()[0]) for r in d.regions] == [("c0", 2.75), ("c1", 4.75), ("block", 4.0)] and d.sizes["x"] == (0, 20)
    modules.opened[os.path.join(folder, "sizes.py")] = "wide = 5\n"         # as it is being written, saved or not
    assert Words(USES, folder).regions[1].bounds()[0] == 7.75
    modules.opened[os.path.join(folder, "sizes.py")] = "wide = 5\nx = 1/0\n"
    with pytest.raises(DeckError, match="sizes.py.*2") as told:
        Words(USES, folder)
    assert told.value.at == (os.path.join(folder, "sizes.py"), 1)
    assert Words("import math\nsize(math.floor(3.5), 1)").sizes["x"] == (0, 3)


def test_what_a_word_of_ones_own_puts_there_is_moved_by_its_place(folder):
    d = Words(USES, folder)
    assert Editor(d).move(d.regions[0], 1, 0).splitlines()[2] == "two(at=(4, 3))"
    assert Editor(d).move(d.regions[2], 1, 2).splitlines()[3] == 'place("block", at=(5, 3))'
    with pytest.raises(DeckError):
        Editor(d).stretch(d.regions[0], ("left",), 1, 0)


SCRIPT = 'size(5, 5)\nw = 2\n# %% posts\nh = w + 1\nregion("post", gold, x=(0, w), y=(0, h))\n# %% [off] cap\nregion("cap", oxide, y=(h, 5))\n# %% rest\nregion("rest", oxide, y=(h, h + 1))\n'


def test_parts_are_left_out_and_come_back():
    assert [(p.title, p.on, p.line, p.end) for p in parts.parts(SCRIPT)] == [("posts", True, 2, 5), ("cap", False, 5, 7), ("rest", True, 7, 9)]
    assert [r.name for r in Words(SCRIPT).regions] == ["post", "rest"]
    assert [r.name for r in Words(parts.switched(SCRIPT, 1, True)).regions] == ["post", "cap", "rest"]
    assert parts.switched(parts.switched(SCRIPT, 1, True), 1, False) == SCRIPT


def test_a_part_becomes_a_file(tmp_path):
    before = Words(SCRIPT)
    stays, goes = parts.apart(SCRIPT, 0, "posts", before.given)
    (tmp_path / "posts.py").write_text(goes)
    after = Words(stays, str(tmp_path))
    assert [(r.name, r.bounds()) for r in after.regions] == [(r.name, r.bounds()) for r in before.regions]
    assert "def posts(w):" in goes and "h = posts(w)" in stays


@pytest.mark.parametrize("text,offered", [("reg", "region"), ('region("a", go', "gold"), ('region("a", gold, x=(1, 2), r', "round="), ('tilt("', "bar"), ("two(", "at="), ("ran", None), ("x = ran", "range"), ("np.lins", "linspace"),
                                          ("from ", "posts"), ("from posts import t", "two"), ('place("', "block.py")])
def test_what_may_stand_there(text, offered, folder):
    helps, begun = Assistant(Words), USES + 'region("bar", gold, x=(1, 2))\n'
    helps.deck = Words(begun, folder)
    _, all_ = helps.offers(begun + text, len(begun + text), folder, asked=True)
    assert offered in [o[0] for o in all_] if offered else not all_


def test_the_argument_that_is_being_written_is_said():
    helps = Assistant(Words)
    text = 'region("a", gold, x=(1, 2), round='
    assert "<b><u>round=0.0</u></b>" in helps.hint(text, len(text)) and "<b><u>x</u></b>" in helps.hint(text, text.index("(1") + 2)


def test_a_motion_goes_and_comes_back():
    m = Motion(Action("flap", ("flap",), "f", -30.0, (2.0, 0.0), 10.0, (0.0, 0.0), None))
    assert m.pose(5) == (0, 0, 0) and not m.moving(5)
    m.push()
    m.step(5.0)
    assert m.moving(6) and m.pose(10) == pytest.approx((-15, 1, 0)) and m.pose(15) == pytest.approx((-30, 2, 0)) and not m.moving(15)
    h = 1e-4
    assert m.rate(8)[0] == pytest.approx((m.pose(8 + h)[0] - m.pose(8 - h)[0]) / (2 * h), rel=1e-3)
    m.push()
    m.step(20.0)
    assert m.pose(30) == pytest.approx((0, 0, 0))
    m = Motion(Action("a", ("a",), "", lambda t: 3 * t, None, 10.0, None, 4.0), unit=2.0)
    m.step(7.9)
    assert not m.on
    m.step(8.0)
    assert m.pose(12.0)[0] == pytest.approx(6)


def test_the_window_keeps_what_is_open(tmp_path, folder):
    try:
        with display() as number:
            for turn in "12":
                done = subprocess.run([sys.executable, os.path.abspath(__file__), folder, turn], env=on(number) | {"M00NNY_STATE": str(tmp_path / "state")}, capture_output=True, text=True, timeout=120)
                assert done.returncode == 0, done.stdout + done.stderr
                bad = [line for line in done.stderr.splitlines() if ("CRITICAL" in line or "WARNING" in line or "Traceback" in line) and "session bus" not in line and "frame_timings" not in line]
                assert not bad, bad
    except NoDisplay as error:
        pytest.skip(str(error))
    kept = json.loads(next((tmp_path / "state").iterdir()).read_text())
    assert len(kept["files"]) == 3 and "curves=right" in kept["places"]


def test_a_dialog_for_files_opens_where_the_system_knows_nothing_of_gtk(tmp_path):
    """A GTK outside the system's folders: GLib would end the program for want of a schema."""
    code = ("from m00nny_utils.gui.window import Window\nimport dataclasses, threading, time\n"
            "@dataclasses.dataclass\nclass S:\n    a: float = 1.0\n"
            "w = Window(S(), 'dialog')\n"
            "def go():\n    time.sleep(0.5); w.ask('save', 'Save', '/tmp/a.py'); w.ask_file('Open'); time.sleep(1.5); w.quit()\n"
            "threading.Thread(target=go).start(); w.run(); print('still there')")
    try:
        with display() as number:
            env = on(number) | {"XDG_CACHE_HOME": str(tmp_path)}
            env.pop("XDG_DATA_DIRS", None)
            done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0 and "still there" in done.stdout, done.stderr


def user(window, until):
    folder, turn = sys.argv[1:]
    desk, main = window.desk, os.path.join(folder, "main.py")
    until(lambda: window.state is not None and window.fields and window.text("scene"), "a picture")
    if turn == "2":
        assert (desk.main, [r.name for r in window.scene.regions]) == (main, ["c0", "c1", "block"])
        assert "size(1, 1)\n" in [f.text for f in desk.files.values()]
        return
    with open(main, "w") as f:
        f.write(USES)
    event = window.event
    event("path", main, 0)
    until(lambda: main in desk.files, "the file")
    event("run", main, 0)
    until(lambda: desk.main == main and window.scene.regions, "the main one")
    event("path", os.path.join(folder, "posts.py"), 0)
    until(lambda: len(desk.files) == 2 and desk.shown.endswith("posts.py"), "a module, and the untouched example gone")
    window.write_file(desk.shown, desk.files[desk.shown].text.replace("0.5", "1.5"))
    until(lambda: "1.5" in window.read(desk.shown), "its text")
    event("run", desk.shown, 0)                 # not one to be reckoned: the main script is, with what is new here
    until(lambda: desk.main == main and window.scene.regions[0].bounds()[0] == 2.25, "what it makes of it")
    event("menu", "new", 0)
    until(lambda: len(desk.files) == 3 and not desk.files[desk.shown].path, "one more")
    window.write_file(desk.shown, "size(1, 1)\n")
    until(lambda: window.read(desk.shown) == "size(1, 1)\n", "its text")
    event("edited", desk.shown, 0)
    until(lambda: desk.files[desk.shown].text == "size(1, 1)\n", "that it is known")
    for where in ("float", "right", "away", "home", "right"):
        window.arrange(f"curves={where}")
        until(lambda: f"curves={'right' if where == 'home' else where}" in window.layout(), where)      # noqa: B023
    window.arrange("picture=float")
    until(lambda: "picture=float" in window.layout(), "the picture in a window of its own")
    drawn = window.fields
    event("run", main, 0)
    until(lambda: window.fields > drawn, "a picture there")
    window.arrange("picture=home")
    until(lambda: "curves=right" in desk._layout and "picture=middle" in desk._layout, "that it is where it was, and kept")
    before = window.layout().split(";#subs")[0]
    for where in ("sub", "home", "away", "home"):
        window.arrange(f"script={where}")
        until(lambda: f"script={'left' if where == 'home' else where}" in window.layout(), where)       # noqa: B023
    until(lambda: re.sub(r"[.0-9]+", "", window.layout().split(";#subs")[0]) == re.sub(r"[.0-9]+", "", before), "the panes as they were")


if __name__ == "__main__":
    from test_edit import drawing

    Drawing, Settings = drawing(Words)
    use(Drawing(), Settings(), user)
