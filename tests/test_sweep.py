"""A script that goes through the values of a number, and the graph of what comes of it."""
import os
import subprocess
import sys

import pytest

from m00nny_utils.simulator import program
from m00nny_utils.simulator.deck import Deck, DeckError
from m00nny_utils.simulator.program import Simulator, View
from m00nny_utils.simulator.sweep import Measure, collect
from m00nny_utils.simulator.trial import NoDisplay, display, on, use

TEXT = 'size(20, 10)\nw = sweep("wide", 1, 5, 5, unit="µm")\nregion("a", "gold", x=(0, w), y=(0, 2))\n'


class Areas(Simulator):
    """The area of what stands there."""
    NAME, TITLE, SCRIPT, Scene = "areas", "areas", ".py", Deck
    MEASURES = {"area": "all of it", "charge": "one more"}

    def play(self, settings, scene, before):
        if any(r.bounds()[1] - r.bounds()[0] > 4.5 and r.name == "narrow" for r in scene.regions):
            raise ValueError("too wide")
        yield scene, 0.0

    def measures(self, state, settings, names):
        a = sum((r.bounds()[1] - r.bounds()[0]) * (r.bounds()[3] - r.bounds()[2]) for r in state.regions)
        return {"area": Measure("Area", "µm²", {"area": a}), "charge": Measure("Charge", "C", {"q": 1e-15 * a}, True)}


def swept(text):
    *_, last = collect(Areas(), None, Deck(text))
    return last


def test_the_script_is_run_with_each_value():
    s = swept(TEXT)
    (x, y, name), = s.curves
    assert list(x) == [1, 2, 3, 4, 5] and list(y) == [2, 4, 6, 8, 10] and s.axes == ("wide (µm)", "Area (µm²)") and name == "area" and s.done == s.count == 5
    assert Deck(TEXT).regions[0].bounds()[1] == 1 and Deck(TEXT, values={"wide": 3.9}).regions[0].bounds()[1] == 4


def test_a_second_sweep_is_a_line_for_each_value_and_a_function_measures_with_its_numbers():
    s = swept(TEXT + 'h = sweep("high", [1, 2])\nregion("b", "gold", x=(10, 11), y=(0, h))\nmeasure("b", lambda s: s.regions[1].bounds()[3] * 10 + w)\n')
    assert [c[2] for c in s.curves] == ["b  high 1", "b  high 2"] and [list(c[1]) for c in s.curves] == [[11, 12, 13, 14, 15], [21, 22, 23, 24, 25]]


def test_units_and_what_is_not_reckoned():
    s = swept(TEXT + 'measure("charge")\n')
    assert s.axes[1] == "Charge (fC)" and s.curves[0][1][-1] == pytest.approx(10)
    s = swept(TEXT + 'measure("charge", "area")\n')
    assert [c[1][-1] for c in s.curves] == [1, 1] and "10 fC" in s.curves[0][2] and "10 µm²" in s.curves[1][2]
    s = swept(TEXT.replace('"a"', '"narrow"'))
    assert list(s.curves[0][0]) == [1, 2, 3, 4] and "too wide" in s.axes[0]
    for text, why in (('measure("nope")\n', "nope"), ('sweep("b", [1, 2])\nsweep("c", [1, 2])\n', "two|둘"), ('sweep("b", 1, 2, 300)\n', "1500")):
        with pytest.raises(ValueError, match=why):
            swept(TEXT + text)
    for text in ('sweep("one", 3)', 'sweep("a", 0, 1, log=True)', 'sweep("a", 1, 2)\nsweep("a", 1, 2)', "measure(3)"):
        with pytest.raises(DeckError):
            Deck(text)


def test_the_graph_in_a_window(tmp_path):
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), str(tmp_path)], env=on(number), capture_output=True, text=True, timeout=120)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    until(lambda: window.state is not None, "a picture")
    assert window.settings.graph == "usual"
    window.write(TEXT)
    until(lambda: window._swept and window._swept.done == 5 and window.settings.graph == "sweep", "the graph")
    drawn, runs = window.fields, window._swept
    window.picked(3.2)
    until(lambda: window.fields > drawn and window.scene.regions[0].bounds()[1] == 3, "the picture of the value that was pointed at")
    assert window._swept is runs                        # which is no reason to go through all again
    window.written("table", os.path.join(sys.argv[1], "a.csv"))
    assert open(os.path.join(sys.argv[1], "a.csv"), encoding="utf-8").read().splitlines()[1:3] == ["1.0,2.0", "2.0,4.0"]
    window.write(TEXT.replace("(0, 2)", "(0, 3)"))
    until(lambda: window._swept is not None and window._swept is not runs and window._swept.done == 5 and window._swept.curves[0][1][0] == 3, "another graph of another script")
    window.write('size(20, 10)\nregion("a", "gold", x=(0, 1), y=(0, 2))\n')
    until(lambda: window.settings.graph == "usual", "the graph that was there before")


if __name__ == "__main__":
    import dataclasses

    import numpy as np

    from m00nny_utils.simulator.program import Example
    from m00nny_utils.util.params import param

    @dataclasses.dataclass
    class Settings:
        example: str = program.begin_with({"one": Example("one", 'size(20, 10)\nregion("a", "gold", x=(0, 1), y=(0, 2))\n'), "own": Example("own", "")})
        show: str = program.look_at({"there": View("there", "there")})
        graph: str = param("usual", choices=("usual", "sweep"), group="result")
        scene: str = program.script()

    class Seen(Areas):
        EXAMPLES, FIRST, LOOKS = {"one": Example("one", 'size(20, 10)\nregion("a", "gold", x=(0, 1), y=(0, 2))\n'), "own": Example("own", "")}, "one", Areas.LOOKS | {"graph"}
        VIEWS = {"there": View("there", "there")}

        def span(self, state, settings):
            return 0, 20, 0, 10

        def picture(self, state, settings, fine):
            return np.zeros((10, 20))

        def curves(self, state, settings):
            return [(np.arange(3), np.arange(3), "usual")]

    Seen.Settings = Settings
    use(Seen(), Settings(), user)
