import torch
from typing import Optional, Union

class Brownian:
    """A Brownian path, known where it has been looked at: looked at in any order, and the same again at the same time.

        path = Brownian(x, std=c)               # x: the whole tensor is one path, at x at time 0
        path = Brownian(x, torch.zeros(len(x))) # x[i]: a path each, with times of its own
        path.at(t)                              # t: [*paths, n] -> [*paths, n, *shape]

    After the last known time the path walks on; between two known times it is a bridge. An element gathers the variance
    std^2 in a unit of time. A Brownian motion with another clock u(t) is `at(u(t))`; an element whose clock runs k times as
    fast has sqrt(k) times the std. Gradients reach the states that were given (start, pin).
    """
    def __init__(self,
                 start: torch.Tensor,                               # [*paths, *shape]
                 time: Union[float, torch.Tensor] = 0.0,            # [*paths], the time of start
                 *,
                 std: Union[float, torch.Tensor] = 1.0,             # broadcasts to start
                 generator: Optional[torch.Generator] = None) -> None: ...
    def at(self, times: Union[float, torch.Tensor], remember: bool = True) -> torch.Tensor:
        """times: [*paths, n], or one for each path ([*paths] or a number), not before the first known time.
        Returns [*paths, n, *shape], or [*paths, *shape]. remember=False: what is drawn does not become known."""
    def __call__(self, times: Union[float, torch.Tensor], remember: bool = True) -> torch.Tensor: ...
    def pin(self, time: Union[float, torch.Tensor], state: torch.Tensor) -> None:
        """From here on the state at this time is this one: what is drawn before it is a bridge to it."""
    @property
    def times(self) -> torch.Tensor: ...                            # [*paths, known], ascending
    @property
    def states(self) -> torch.Tensor: ...                           # [*paths, known, *shape]
