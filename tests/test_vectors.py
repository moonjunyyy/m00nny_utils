"""A picture of dots becomes the curves it was drawn from."""
import numpy as np
import pytest
from m00nny_utils.simulator import files, vectors
from m00nny_utils.util.png import save_png


def drawn(tmp_path, inside, side=40, fine=8, name="a.png"):
    """A picture of what is `inside`, each dot as dark as it is covered; fine 1: black or white."""
    t = (np.arange(side * fine) + 0.5) / fine
    share = inside(t[None], t[:, None]).reshape(side, fine, side, fine).mean((1, 3))
    save_png(str(tmp_path / name), np.repeat(np.round(255 * (1 - share)).astype(np.uint8)[..., None], 3, -1))
    return str(tmp_path / name)


@pytest.mark.parametrize("fine, off, curves", [(8, 0.2, 12), (1, 0.5, 22)])
def test_a_disc_with_a_hole(tmp_path, fine, off, curves):
    path = drawn(tmp_path, lambda x, y: (np.hypot(x - 20.3, y - 19.6) < 14.2) & (np.hypot(x - 20.3, y - 19.6) > 6.1), fine=fine)
    traced = sorted(vectors.trace(path), key=lambda c: -np.ptp(c[..., 0]))
    assert len(traced) == 2 and sum(map(len, traced)) <= curves
    for loop, radius in zip(traced, (14.2, 6.1)):
        assert np.abs(np.hypot(*(vectors.along(loop, 0.5) - [20.3, 19.6]).T) - radius).max() < off


def test_corners_stay(tmp_path):
    turn = np.radians(17)
    path = drawn(tmp_path, lambda x, y: np.maximum(abs((x - 20) * np.cos(turn) + (y - 20) * np.sin(turn)), abs((y - 20) * np.cos(turn) - (x - 20) * np.sin(turn))) < 11)
    loop, = vectors.trace(path)
    ends = loop[:, 0] - 20
    corners = np.array([[11, 11], [-11, 11], [-11, -11], [11, -11]]) @ [[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]
    assert len(loop) == 4 and all(np.hypot(*(ends - c).T).min() < 0.15 for c in corners)


def test_it_is_kept_as_an_svg_that_is_the_same(tmp_path):
    path = drawn(tmp_path, lambda x, y: (np.hypot(x - 20, y - 20) < 15) & ~((abs(x - 20) < 5) & (abs(y - 20) < 3)))
    assert vectors.main([path, str(tmp_path / "a.svg")]) == 0
    was, now = vectors.outlines(path)[0], vectors.outlines(str(tmp_path / "a.svg"))[0]
    area = lambda shapes: sum(abs(vectors._area(line)) for lines, _ in shapes for line in lines)      # noqa: E731
    assert area(now) == pytest.approx(area(was), rel=0.01) and area(was) == pytest.approx(np.pi * 225 + 60, rel=0.01)
    marks, _ = files.marks(str(tmp_path / "a.svg"))
    assert marks.mean() == pytest.approx((np.pi * 225 - 60) / 900, rel=0.01)


def test_a_small_picture_is_filled_smoothly(tmp_path):
    path = drawn(tmp_path, lambda x, y: np.hypot(x - 10, y - 10) < 7, side=20)
    marks, wide = vectors.marks(path)
    t = (np.arange(1024) + 0.5) / 1024 * 20
    assert wide == 1 and marks.shape == (1024, 1024) and (marks != (np.hypot(t[None] - 10, t[:, None] - 10) < 7)).mean() < 0.008


def test_nothing_dark_is_said(tmp_path):
    with pytest.raises(ValueError):
        vectors.trace(drawn(tmp_path, lambda x, y: (x + y) < -1))
