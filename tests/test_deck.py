import numpy as np
import pytest

from m00nny_utils.simulator.deck import Deck, DeckError, rounded


def test_from_where_to_where():
    d = Deck('size(x=20, y=(1, 11))\nregion("a", "gold", x=(2, 4))\ncircle("b", "gold", at=(10, 5), diameter=2)\nfor i in range(3):\n    region(f"c{i}", "gold", x=(i, i+1), y=(1, 2))\n')
    assert d.sizes == {"x": (0, 20), "y": (1, 11)} and [r.name for r in d.regions] == ["a", "b", "c0", "c1", "c2"]
    a, b = d.regions[:2]
    assert a.bounds()[:4] == (2, 4, 1, 11) and a.depth(np.array([3.0]), np.array([6.0]))[0] == 1 and a.depth(np.array([5.0]), np.array([6.0]))[0] == -1
    assert abs(b.depth(np.array([10.0]), np.array([5.5]))[0] - 0.5) < 1e-12


def test_what_stands_along_y():
    r = Deck('size(x=4, y=9, z=4)\ncylinder("p", "gold", at=(1, 2), diameter=2, y=(0, 5))').regions[0]
    x, y, z = (np.array(v, float) for v in ([1, 1, 1], [4, 6, 4], [2, 2, 3.5]))
    assert list(r.depth(x, y, z) > 0) == [True, False, False]
    assert r.lines(3.5) == [] and np.ptp(r.lines(2.0)[0][:, 0]) == pytest.approx(2, abs=0.02)


def test_corners_are_rounded_and_things_are_tilted():
    p = rounded(np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float), 0.2)
    x, y = p.T
    assert len(p) > 12 and abs(0.5 * abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) - (2 - (4 - np.pi) * 0.04)) < 2e-3
    r = Deck('size(9, 9)\nregion("a", "gold", x=(2, 6), y=(3, 5))\ntilt("a", 90)').regions[0]
    assert np.allclose(r.bounds()[:4], (3, 5, 2, 6))


def test_a_drag_is_a_line_and_the_eraser_finds_it():
    d = Deck('size(20, 10)\nregion("drawn1", "gold", x=(1, 2), y=(1, 2))\nfor i in (5, 7):\n    circle(f"c{i}", "gold", at=(i, 5), diameter=1)\n')
    line = d.code("box", np.array([3.0, 4.0]), np.array([1.0, 2.0]), "gold")
    assert line == 'region("drawn2", gold, x=(1, 3), y=(2, 4))'
    assert d.code("circle", np.array([3.0, 4.0]), np.array([3.0, 4.01]), "gold") is None
    assert d.at(1.5, 1.5) == 1 and d.at(5, 5) is None and d.at(15, 5) is None        # not a line in a loop


@pytest.mark.parametrize("text,line", [("size(1, 1)\nregion('a', 'gold', x=(2, 1))", 2), ("size(1, 1)\n\nsize(", 3), ("x = 1\ny = x / 0", 2), ("region('a')", 1)])
def test_the_line_that_is_wrong_is_told(text, line):
    with pytest.raises(DeckError, match=str(line)):
        Deck(text)


def test_what_it_is_reckoned_with():
    assert Deck('compute(precision="double")').reckoned == {"precision": "double"}
    assert Deck('compute("single", device="cpu")').reckoned == {"precision": "single", "device": "cpu"}
    assert Deck("size(x=1, y=1)").reckoned == {}
    with pytest.raises(DeckError, match="precision"):
        Deck('compute(precision="half")')
