"""m00nny_utils.algorithm.Brownian: the law of what it draws, against that of the path given what is known of it."""
import pytest

torch = pytest.importorskip("torch")
import m00nny_utils  # noqa: E402

Brownian = getattr(m00nny_utils.algorithm, "Brownian", None)
if Brownian is None:
    pytest.skip("the native library is not built here", allow_module_level=True)

MANY = 400_000                                                          # elements of the state, each a path of its own
WITHIN = 0.012                                                          # some five deviations of a covariance of size 1


def seed(value=0):
    return torch.Generator().manual_seed(value)


def moments(drawn, start=0.0):
    """[time, element] -> the mean of each time, and the covariance of the times."""
    _from = drawn.double() - start
    return _from.mean(1), _from @ _from.T / drawn.shape[1]


@pytest.mark.parametrize("groups", [[[.3, 1., .1, .7]], [[1.], [.3], [.7, .1]], [[.1], [.3], [.7], [1.]]])
def test_law_in_any_order(groups):
    path = Brownian(torch.full((MANY,), 2.), generator=seed())
    times, drawn = torch.tensor(sum(groups, [])), torch.cat([path.at(torch.tensor(g)) for g in groups])
    mean, covariance = moments(drawn, 2.0)
    assert mean.abs().max() < WITHIN
    assert (covariance - torch.minimum(times[:, None], times)).abs().max() < WITHIN


def test_law_where_much_is_known():
    path = Brownian(torch.zeros(MANY), generator=seed())
    times = torch.tensor([.25, .5, .75, 1., .6, .55, 1.5], dtype=torch.float64)
    drawn = torch.stack([path.at(t) for t in times])
    assert (moments(drawn)[1] - torch.minimum(times[:, None], times)).abs().max() < 1.5 * WITHIN
    assert torch.equal(path.at(times), drawn) and torch.equal(path.at(.6), drawn[4])


def test_bridge():
    path = Brownian(torch.zeros(MANY), 1.0, std=2.0, generator=seed())
    path.pin(3.0, torch.full((MANY,), 5.))
    times = torch.tensor([2.5, 1.2, 2.0])
    mean, covariance = moments(path.at(times))
    share = (times.double() - 1) / 2
    low, high = torch.minimum(times[:, None], times).double(), torch.maximum(times[:, None], times).double()
    assert (mean - 5 * share).abs().max() < 4 * WITHIN
    assert (covariance - 25 * share[:, None] * share - 4 * (low - 1) * (3 - high) / 2).abs().max() < 12 * WITHIN
    after = path.at(4.0) - 5                                            # past the pinned state it walks on from it
    assert abs(after.var() - 4) < 8 * WITHIN


def test_the_same_again():
    path = Brownian(torch.randn(5, 7), generator=seed())
    first = path.at(torch.tensor([.5, 2.]))
    path.at(torch.tensor([.2, 1.1, 3.]))
    assert torch.equal(path.at(torch.tensor([2., .5, 2.])), first[[1, 0, 1]])
    assert torch.equal(path.at(0.0), path.states[0])
    assert (path.times.diff() >= 0).all()
    known = path.times.shape
    assert not torch.equal(path.at(.9, remember=False), path.at(.9, remember=False)) and path.times.shape == known


def test_paths_with_times_of_their_own():
    start, time = torch.zeros(3, MANY), torch.tensor([0., 1., 2.])
    times = time[:, None] + torch.tensor([[1., .5], [.25, 2.], [3., 1.]])
    path = Brownian(start, time, std=torch.tensor([[1.], [2.], [.5]]), generator=seed())
    drawn = path.at(times)
    assert drawn.shape == (3, 2, MANY) and path.states.shape == (3, 3, MANY)
    for one, t, t0, std in zip(drawn, times, time, (1, 2, .5)):
        gone = (t - t0).double()
        assert (moments(one)[1] - std**2 * torch.minimum(gone[:, None], gone)).abs().max() < 10 * WITHIN
    assert path.at(torch.tensor([5., 5., 6.])).shape == (3, MANY)
    assert path.at(9.0).shape == (3, MANY)


def test_shape_dtype_generator_gradient():
    start = torch.zeros(2, 3, 4, 5, dtype=torch.float64, requires_grad=True)
    times = torch.rand(2, 3, 6)
    drawn = Brownian(start, torch.zeros(2, 3), std=torch.ones(5), generator=seed(3)).at(times)
    assert drawn.shape == (2, 3, 6, 4, 5) and drawn.dtype == torch.float64
    assert torch.equal(drawn, Brownian(start, torch.zeros(2, 3), generator=seed(3)).at(times))
    drawn.sum().backward()
    assert torch.allclose(start.grad, torch.full_like(start, 6.))


def test_refuses():
    path = Brownian(torch.zeros(2, 3), torch.zeros(2))
    for wrong in (lambda: path.at(-1.0), lambda: path.at(torch.zeros(3, 1)), lambda: path.at(float("nan")),
                  lambda: path.pin(0.0, torch.zeros(2, 3)), lambda: path.pin(1.0, torch.zeros(3)),
                  lambda: Brownian(torch.zeros(2), std=-1.0), lambda: Brownian(torch.zeros(3), torch.zeros(2)),
                  lambda: Brownian(torch.zeros(2, dtype=torch.long))):
        with pytest.raises(ValueError):
            wrong()
    with pytest.raises(TypeError):
        Brownian(torch.zeros(2), generator=0)
    with pytest.raises(TypeError):
        path.at("1")
    with pytest.raises(RuntimeError):
        Brownian.__new__(Brownian).at(1.0)
