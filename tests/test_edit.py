"""What a hand does to a picture is done to the numbers of the script."""
import os
import subprocess
import sys

import numpy as np
import pytest

from m00nny_utils.simulator.deck import Deck
from m00nny_utils.simulator.edit import Editor, handles, seen
from m00nny_utils.simulator.trial import NoDisplay, display, on, use

TEXT = '''size(x=(-12.5, 12.5), y=20)
wide = 3
for i in range(3):
    region(f"post{i+1}", "gold", x=(5*i - 10, 5*i - 9), y=(0, 5))   # posts
    contact(f"post{i+1}", 0)
region("bar", "gold", x=(1, 2), y=(3, 4), round=0.05)
circle("dot", "gold", diameter=wide)
contact("bar", 5)
polygon("tip", "gold", [(0, 0), (2, 0), (1, 3)])
region("low", "gold", y=2)
'''


class Volts(Deck):
    WORDS = (*Deck.WORDS, "contact")

    def contact(self, name, volts):
        self.named(name)


def acted(act, name, text=TEXT):
    """(the lines that changed as they are now, the bounds of the thing before and after)."""
    deck = Volts(text)
    region = next(r for r in deck.regions if r.name == name)
    new = act(Editor(deck), region)
    new = new if isinstance(new, str) else new[0]
    after = next((r for r in Volts(new).regions if r.name == name), None)
    return [line for line in new.splitlines() if line not in text.splitlines()], region.bounds()[:4], after and after.bounds()[:4]


def test_a_thing_is_moved_and_the_line_stays_as_it_was_written():
    lines, a, b = acted(lambda e, r: e.move(r, 2, 0), "post1")
    assert lines == ['    region(f"post{i+1}", "gold", x=(5*i - 8, 5*i - 7), y=(0, 5))   # posts'] and b[0] - a[0] == 2
    assert acted(lambda e, r: e.move(r, 0.5, 1), "bar")[0] == ['region("bar", "gold", x=(1.5, 2.5), y=(4, 5), round=0.05)']


@pytest.mark.parametrize("name", ["post2", "bar", "dot", "tip"])
def test_what_is_moved_is_there(name):
    _, a, b = acted(lambda e, r: e.move(r, 1, 2), name)
    assert b == pytest.approx((a[0] + 1, a[1] + 1, a[2] + 2, a[3] + 2), abs=1e-9)


def test_it_is_stretched_by_the_side_that_is_pulled():
    assert acted(lambda e, r: e.stretch(r, ("right", "top"), 0.5, 1), "bar")[2] == pytest.approx((1, 2.5, 3, 5))
    assert acted(lambda e, r: e.corner(r, 2, 0.5, -1), "tip")[0] == ['polygon("tip", "gold", [(0, 0), (2, 0), (1.5, 2)])']


def test_it_is_turned_copied_and_taken_away_with_what_is_said_of_it():
    assert acted(lambda e, r: e.turn(r, 30), "bar")[0] == ['tilt("bar", 30)']
    new = acted(lambda e, r: e.copy(r, 1, 0), "bar")[0]
    assert len(new) == 2 and 'contact("bar2", 5)' in new
    lines, _, after = acted(lambda e, r: e.delete(r), "bar")
    assert after is None and lines == []


def test_the_handles():
    deck = Volts(TEXT)
    of = {r.name: [h[0][0] for h in handles(r)] for r in deck.regions}
    assert of["bar"].count("stretch") == 8 and of["tip"].count("corner") == 3 and "turn" in of["bar"]


def test_from_above_it_is_x_and_z():
    deck = Volts('size(x=10, y=9, z=10)\ncylinder("p", "gold", at=(2, 3), diameter=1, y=(0, 5))\nregion("b", "gold", x=(5, 6), y=(0, 2), z=(1, 4))\nregion("g", "gold", y=(0, 1))\n')
    p, b, g = deck.regions
    line = lambda act, i: act(Editor(deck, above=True)).splitlines()[i]       # noqa: E731
    assert line(lambda e: e.move(p, 1, -1), 1) == 'cylinder("p", "gold", at=(3, 2), diameter=1, y=(0, 5))'
    assert line(lambda e: e.stretch(p, ("top",), 0, 0.5), 1) == 'cylinder("p", "gold", at=(2, 3), diameter=2, y=(0, 5))'
    assert line(lambda e: e.move(b, 1, 2), 2) == 'region("b", "gold", x=(6, 7), y=(0, 2), z=(3, 6))'
    assert line(lambda e: e.stretch(b, ("right",), 1, 2), 2) == 'region("b", "gold", x=(5, 7), y=(0, 2), z=(1, 4))'
    assert seen(p, above=6.0) == [] and np.ptp(seen(p, above=4.0)[0], 0) == pytest.approx((1, 1), abs=0.01)
    assert np.allclose(seen(g, above=0.5, through=(0, 10))[0], [[0, 0], [10, 0], [10, 10], [0, 10]])


def test_the_hand_in_a_window(tmp_path):
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), os.path.join(tmp_path, "hand.png")], env=on(number), capture_output=True, text=True, timeout=120)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    until(lambda: window.state is not None and window.fields and window.text("scene"), "a picture")

    def drag(a, b):
        window.pointed("begin", *a), window.pointed("move", *b), window.pointed("end", *b)
    line = lambda: next((t for t in window.settings.scene.splitlines() if '"plate"' in t), None)       # noqa: E731

    drag((4, 5), (6, 5))
    assert line() == 'region("plate", "gold", x=(5, 7), y=(4, 6))', (window.settings.scene, window.status_line, window.trouble)
    window.event("key", "ctrl+z", 0)
    assert line() == 'region("plate", "gold", x=(3, 5), y=(4, 6))', line()
    window.event("key", "ctrl+shift+z", 0)
    window.event("key", "ctrl+d", 0)
    assert window.settings.scene.count("region(") == 2 and window.hand.held[0] == "plate2"
    window.event("key", "Delete", 0)
    assert window.settings.scene.count("region(") == 1
    until(lambda: window.text("scene") == window.settings.scene, "the script in the window")
    window.event("cursor", "scene", 1)
    assert window.hand.held[0] == "plate"


def drawing(scene=Deck):
    """(the class of a simulator that shows a deck, its settings)."""
    import dataclasses

    from m00nny_utils.simulator import glyphs, program
    from m00nny_utils.simulator.program import Example, Simulator, Tool, View
    from m00nny_utils.util.params import param

    EXAMPLES = {"one": Example("one", 'size(20, 10)\nregion("plate", "gold", x=(3, 5), y=(4, 6))\n'), "own": Example("own", "")}
    VIEWS = {"there": View("there", "there", "no", "", "yes")}
    TOOLS = {"select": Tool("select", glyphs.tool("select"))}

    @dataclasses.dataclass
    class Settings:
        example: str = program.begin_with(EXAMPLES)
        show: str = program.look_at(VIEWS)
        tool: str = param("select", choices=tuple(TOOLS), group="bar")
        scene: str = program.script()

    class Drawing(Simulator):
        NAME, TITLE, FIRST, SCRIPT = "drawing", "drawing", "one", ".py"
        Scene = scene

        def play(self, settings, scene, before):
            yield scene, 0.0

        def span(self, state, settings):
            return 0, 20, 0, 10

        def picture(self, state, settings, fine):
            x, y = np.meshgrid((np.arange(80) + 0.5) / 4, (np.arange(40) + 0.5) / 4)
            return sum((r.depth(x, y) > 0).astype(float) for r in state.regions) + 0 * x

    Drawing.EXAMPLES, Drawing.VIEWS, Drawing.TOOLS, Drawing.Settings = EXAMPLES, VIEWS, TOOLS, Settings
    return Drawing, Settings


if __name__ == "__main__":
    Drawing, Settings = drawing()
    use(Drawing(), Settings(), user, sys.argv[1])
