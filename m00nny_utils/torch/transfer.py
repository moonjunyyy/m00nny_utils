"""Copies to a device ahead of use: the step the Dataloader's batches and the offloaded parameters share.

A copy is started on a stream of its own (from pinned host memory it runs while the current stream computes) and
taken on the current stream after waiting for its event. What is copied is any tree of tensors (lists, tuples,
dicts) or a representation (its stored tensors: an Int4's codes and scales). No device type is named: the
streams and events are torch.Stream / torch.Event; on the CPU a copy to the CPU is the tensor itself.
"""
import torch
from torch.utils._pytree import tree_map

from ..system.log import Log

log = Log(name="transfer")


def _representation():
    from .substitution.representation import Representation
    return Representation


def leaves(t) -> list:
    """The plain tensors a tensor, a representation or a tree of them stores."""
    Representation = _representation()
    if isinstance(t, Representation):
        names, _ = t.__tensor_flatten__()
        return [leaf for n in names for leaf in leaves(getattr(t, n))]
    if isinstance(t, torch.Tensor):
        return [t]
    if isinstance(t, (list, tuple)):
        return [leaf for x in t for leaf in leaves(x)]
    if isinstance(t, dict):
        return [leaf for x in t.values() for leaf in leaves(x)]
    return []


def map_tensors(t, fn):
    """The same tensor, representation or tree with each stored tensor replaced by fn of it."""
    Representation = _representation()
    if isinstance(t, Representation):
        names, fields = t.__tensor_flatten__()
        inner = {n: map_tensors(getattr(t, n), fn) for n in names}
        return type(t).__tensor_unflatten__(inner, fields, t.shape, t.stride())
    if isinstance(t, torch.Tensor):
        return fn(t)
    return tree_map(lambda x: map_tensors(x, fn) if isinstance(x, torch.Tensor) else x, t)


def nbytes(t) -> int:
    return sum(leaf.numel() * leaf.element_size() for leaf in leaves(t))


_PIN_WARNED = []


def pin(t):
    """Pinned host memory, so that a device copies from it asynchronously; where the host cannot pin (no
    accelerator), as it is."""
    try:
        return map_tensors(t, lambda leaf: leaf if leaf.is_pinned() else leaf.pin_memory())
    except RuntimeError as e:
        if not _PIN_WARNED:
            _PIN_WARNED.append(True)
            log.warning(f"host memory not pinned ({e}): copies to the device are synchronous")
        return t


def move(t, device):
    return map_tensors(t, lambda leaf: leaf.to(device, non_blocking=True))


class Ahead:
    """Copies to one device on a stream of its own: start(t) gives a ticket, take(ticket) the copy, ready on the
    current stream."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = None if self.device.type == "cpu" else torch.Stream(device=self.device)

    def start(self, t):
        if self.stream is None:
            return move(t, self.device), None
        with self.stream:
            form = move(t, self.device)
            event = torch.Event(device=self.device)
            event.record(self.stream)
        return form, event

    def take(self, ticket):
        form, event = ticket
        if event is not None:
            current = torch.accelerator.current_stream(self.device)
            current.wait_event(event)
            for leaf in leaves(form):
                leaf.record_stream(current)  # made on the copy stream, used on this one
        return form
