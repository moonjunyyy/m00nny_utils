"""What a script says of the picture, and the words that one finds without knowing them."""
import numpy as np
import pytest

from m00nny_utils.simulator import look
from m00nny_utils.simulator.deck import Deck, DeckError
from m00nny_utils.simulator.edit import Editor
from m00nny_utils.simulator.help import Assistant, Help

SCRIPT = 'size(4, 3)\nregion("a", 1, x=(1, 2))  # one\n'


class Known(Deck):
    HELP = {"region": Help("region(‹\"a\"›)", "A box from where to where"), "view": Help('view("‹a›")', "Colours")}


@pytest.mark.parametrize("view, name, value, first, after", [
    ("", "colors", "gray", True, 'view(colors="gray")\n'), ("", "colors", "gray", False, None), ("", "colors", "auto", True, None),
    ('view("a")\n', "show", "b", False, 'view("b")\n'), ('view("a")\n', "most", 2.0, True, 'view("a", most=2.0)\n'), ('view("a")\n', "most", 2.0, False, None),
    ('view(most=1)\n', "show", "b", True, 'view("b", most=1)\n'), ('view("a", most=1)\n', "most", 0.0, False, 'view("a", most=0.0)\n'), ('view()\n', "names", False, True, 'view(names=False)\n')])
def test_a_setting_is_written_into_the_script(view, name, value, first, after):
    usual = {"colors": "auto", "show": "a", "most": 0.0, "names": True}[name]
    assert look.written(Editor(Deck(SCRIPT + view)), name, value, usual, first) == (None if after is None else SCRIPT + after)


def test_a_look_is_no_other_run():
    assert Deck(SCRIPT).rest == Deck("# more\n" + SCRIPT + 'view("a", most=2)\n').rest != Deck(SCRIPT.replace("2)", "3)")).rest
    assert Deck(SCRIPT + 'view("a", most=2)').look == {"show": "a", "most": 2}


def test_words_are_found_by_what_is_meant():
    of = Assistant(Known)
    found = lambda word: [o[0] for o in of.offers(word, len(word))[1]]      # noqa: E731
    assert found("wall")[0] == found("벽")[0] == found("reg")[0] == "region" and "view" in found("색") and found("qq") == []
    assert found("size") == ["size"]            # known: nothing else is meant


def test_colours():
    assert len(look.palette("auto")) == 0
    for name in look.COLORS[1:]:
        assert look.palette(name).shape == (27,) and 0 <= look.palette(name).min() <= look.palette(name).max() <= 1


def test_a_picture_has_the_colours_that_are_asked_for():
    pytest.importorskip("m00nny_utils.gui.native")
    from m00nny_utils.gui.picture import render_field
    try:
        seen = render_field(np.array([[0.0, 1.0]]), 32, 16, True, 1.0, colors=look.palette("gray"))
    except RuntimeError as error:
        pytest.skip(str(error))
    assert seen[4, 1].max() < 12 and seen[4, -2].min() > 243
    with pytest.raises(ValueError):
        render_field(np.ones((2, 2)), 8, 8, colors=np.zeros(6))


def test_what_view_does_not_know_is_said_with_its_line():
    from dataclasses import dataclass
    from m00nny_utils.simulator.program import Simulator, View, look_at
    from m00nny_utils.util.params import param

    @dataclass
    class Settings:
        example: str = param("own", choices=("own",))
        scene: str = ""
        show: str = look_at({"a": View("a", "a"), "b": View("b", "b")})
        colors: str = look.colors()

    class One(Simulator):
        LOOKS = Simulator.LOOKS | {"colors"}
    One.Settings, One.Scene = Settings, Deck
    assert One().scene_of(Settings(scene=SCRIPT + 'view("b", colors="turbo")\n'), ".")[0].colors == "turbo"
    for wrong in ('view("c")', 'view(color="gray")', 'view(colors="grey")'):
        with pytest.raises(DeckError) as told:
            One().scene_of(Settings(scene=SCRIPT + wrong + "\n"), ".")
        assert told.value.at == (None, 2)
