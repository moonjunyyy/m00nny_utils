"""The simulator with the smallest program that uses all of it: a ripple about what the scene places."""
import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

from m00nny_utils.simulator import files, program
from m00nny_utils.simulator.program import Example, Simulator, View
from m00nny_utils.simulator.scene import Scene, SceneError
from m00nny_utils.simulator.trial import NoDisplay, display, on, use
from m00nny_utils.util.params import param

EXAMPLES = {"one": Example("one", "wall circle at 50% 50% size 0.2\nwaves 3\n"), "two": Example("two", "wall box at 20% 50% size 0.1\nwall box at 80% 50% size 0.1\nwaves 5\n"),
            "own": Example("mine", "")}
VIEWS = {"height": View("height", "How high", "low", "", "high"), "steep": View("steep", "How steep", "", "", "", True)}


@dataclasses.dataclass
class Settings:
    example: str = program.begin_with(EXAMPLES)
    show: str = program.look_at(VIEWS)
    waves: float = param(4.0, low=1.0, high=9.0)
    pause: bool = program.pause()
    again: bool = program.again()
    file: bool = program.file()
    tool: str = program.draw_with(Simulator.TOOLS)
    scene: str = program.scene()
    until: int = param(5, low=1, high=100, more=True)


@dataclasses.dataclass
class Step:
    scene: Scene
    waves: float
    time: float = 0.0


class Ripple(Simulator):
    NAME, TITLE, X_LABEL, Y_LABEL = "ripple", "Ripple", "Time", "Size"
    EXAMPLES, VIEWS, FIRST, Settings = EXAMPLES, VIEWS, "one", Settings
    GROUPS = {"begin": ("Begin", ""), "own": ("Ripple", "what is its own"), "scene": ("Scene", "")}

    def play(self, settings, scene, before):
        state = Step(scene, settings.waves, before.time if before else 0.0)
        yield state, 0.0
        while state.time < settings.until:
            state = dataclasses.replace(state, time=state.time + 1)
            yield state, 1.0

    def picture(self, state, settings, fine):
        x, y = np.meshgrid(*[(np.arange(40) + 0.5) / 40] * 2, indexing="ij")
        p = sum(np.sin(2 * np.pi * (state.waves * np.hypot(x - a, y - b) - state.time / 5)) for a, b in map(state.scene.middle, state.scene.items))
        p = np.abs(p) if settings.show == "steep" else p
        for item in state.scene.items:
            p = np.where(state.scene.share(item, (x, y), 0.0) > 0.5, np.nan, p)
        return p.T

    def curves(self, state, settings):
        return [(np.arange(state.time + 1), np.arange(state.time + 1) * state.waves, "size")]

    def report(self, state, settings):
        return f"t = {state.time:.0f}, {len(state.scene.items)} there"


def test_a_scene():
    sim = Ripple()
    settings, scene = sim.scene_of(Settings(scene="# nothing\nwaves 6   # many\nwall circle at 50% 25% size 40%\nwall outside box at 0.5 0.5 size 0.9 0.9\n"))
    assert settings.waves == 6 and [i.kind for i in scene.items] == ["wall"] * 2 and np.allclose(scene.middle(scene.items[0]), (0.5, 0.25))
    assert scene.at(0.5, 0.25) == 2 and scene.at(0.99, 0.5) == 3 and scene.at(0.8, 0.8) is None
    for text in ("wal circle", "waves", "waves 60", "waves many", "wall circle at 1 size", "tool line", "example one"):
        with pytest.raises(ValueError):
            sim.scene_of(Settings(scene=text + "\n"))
    with pytest.raises(SceneError, match="2"):
        Scene("\nwall 3 circle at 0 0 size 1")


def test_round_a_shape():
    marks = np.zeros((40, 60), np.uint8)
    marks[5:35, 10:50] = 1
    marks[10:20, 20:30] = 0         # a hole, and a speck, that are not the outline
    marks[2, 2] = 1
    p = files.outline(marks)
    x, y = p.T
    assert abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2 == pytest.approx(1200, abs=1) and x.min() == 10 and y.max() == 35


def test_files_without_a_window(tmp_path):
    picture, table = tmp_path / "a.png", tmp_path / "a.csv"
    words = ["--example", "two", "--table", str(table)]
    assert Ripple().main(words) == 0 and len(table.read_text().splitlines()) == 7
    try:
        from m00nny_utils.gui.picture import render_field
        render_field(np.ones((2, 2)), 4, 4)
    except (RuntimeError, ImportError) as error:
        pytest.skip(f"no off-screen OpenGL here: {error}")
    assert Ripple().main([*words, "--picture", str(picture), "--show", "steep"]) == 0 and picture.read_bytes()[:4] == b"\x89PNG"
    assert Ripple().main(["--scene", "wal\n", "--table", str(table)]) == 2


def test_a_window(tmp_path):
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), str(tmp_path / "a.png")], env=on(number), capture_output=True, text=True, timeout=120)
    except (NoDisplay, ImportError) as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def test_lines_of_equal_value():
    from m00nny_utils.simulator import lines
    x = (np.arange(80) + 0.5) / 80 * 4 - 2
    found = lines.contours(np.hypot(*np.meshgrid(x, x)), [1.0, 5.0], (-2, 2, -2, 2))
    assert np.abs(np.hypot(found[:, 0], found[:, 1]) - 1).max() < 2e-3 and abs(np.hypot(*(found[:, 2:4] - found[:, :2]).T).sum() - 2 * np.pi) < 0.02
    assert not len(lines.contours(np.full((5, 5), np.nan), [0.0], (0, 1, 0, 1)))
    assert np.allclose(lines.steps(0.1, 1.02, 10), np.arange(0.1, 1.01, 0.1)) and not len(lines.steps(1, 1))


def test_units():
    from m00nny_utils.util.units import prefixed, said
    assert prefixed(5.94e-5, "m") == (pytest.approx(59.4), "µm") and prefixed(1000, "Pa") == (1.0, "kPa") and said(4.5e-8, "s") == "45 ns" and prefixed(0, "V") == (0.0, "V")


def user(window, until):
    until(lambda: window.state and window.state.time == 5, "the end")
    window.set("waves", 7.0, tell=True)
    until(lambda: "waves 7.0" in window.settings.scene and window.state.waves == 7, "the slider in the text and in what runs")
    window.set("until", 7, tell=True)
    until(lambda: window.state.time == 7, "going on from where it was")
    window.add("waves 2")
    until(lambda: window.state.waves == 2, "a line that sets something")
    assert window.settings.scene.count("waves") == 1 and window.settings.example == "own"
    window.pointed("begin", 0.1, 0.1), window.pointed("move", 0.2, 0.1), window.pointed("end", 0.3, 0.1)
    until(lambda: len(window.state.scene.items) == 2, "a line that was drawn")
    window.set("tool", "erase", tell=True)
    until(lambda: window.settings.tool == "erase", "the tool")
    window.pointed("begin", 0.2, 0.1), window.pointed("end", 0.2, 0.1)
    until(lambda: len(window.state.scene.items) == 1, "the eraser")
    window.write("wal\n")
    until(lambda: "wal" in window.status_line, "what is wrong")
    window.pressed("again")
    window.set("example", "two", tell=True)
    until(lambda: window.state.waves == 5 and len(window.state.scene.items) == 2 and window.state.time == 7 and "2 there" in window.status_line, "an example")


if __name__ == "__main__":
    use(Ripple(), Settings(), user, sys.argv[1])
