"""Which parameters a device holds and which stay in host memory, from the bytes the device can give.

Nothing here knows a device or a model: the bytes come from the device at run time (device_memory) or from the
caller, the sizes from the model's parameters as the loader's expressions would hold them (split, in codes), and
the repeated blocks from the model's structure (the children of its largest ModuleList), or from the caller.

plan_offload returns what load_as_sharded_module takes (offload_ids, prefetch): the fewest blocks offloaded so that
what stays, with the copies in flight, fits the budget; the blocks offloaded spread evenly among the others, so that
the copy of one overlaps the computation of the resident ones before it.
"""
import re
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

from .load_parallel import _specs, _index

_EXPRESSIONS = ("embed_parallel_ids", "row_parallel_ids", "col_parallel_ids", "seq_parallel_ids",
                "conv_parallel_ids")


def device_memory(device) -> tuple[int, int]:
    """(free, total) bytes of the device's memory, as its backend reports them now."""
    device = torch.device(device)
    if device.type == "cpu":
        raise ValueError("the CPU has no device memory of its own to plan: give the budget in bytes")
    return torch.accelerator.get_memory_info(device)


def held_bytes(model: torch.nn.Module, quantize_ids: list[str] = [], quantize_group: int = 32,
               **expressions) -> dict[str, int]:
    """Each parameter's bytes as this rank would hold it (its part when split, its codes and scales when
    quantized), by its first name (a tied parameter is counted once)."""
    expressions = {k: expressions.get(k, []) for k in _EXPRESSIONS}
    specs, places, names = _specs(model, expressions, quantize_ids, quantize_group)
    sizes = {}
    for key, name in names.items():
        module, attr = places[key][0]
        param = module._parameters[attr]
        shape = list(param.shape)
        spec = specs.get(key)
        if spec is not None and spec.dim is not None:
            part = _index(spec, param.shape)
            part = part if isinstance(part, slice) else part[spec.dim]
            shape[spec.dim] = part.stop - part.start
        numel = 1
        for s in shape:
            numel *= s
        element = param.element_size()
        if spec is not None and spec.group is not None:
            rows = numel // shape[-1] if shape[-1] else 0
            sizes[name] = numel // 2 + rows * (shape[-1] // spec.group) * element  # codes, scales
        else:
            sizes[name] = numel * element
    return sizes


def blocks_of(model: torch.nn.Module) -> list[str]:
    """The names of the model's repeated blocks: the children of the ModuleList holding the most parameters."""
    best, most = None, -1
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList):
            n = sum(p.numel() for p in module.parameters())
            if n > most:
                best, most = name, n
    if best is None:
        raise ValueError("the model has no ModuleList: give its blocks (the names of the modules to offload whole)")
    return [f"{best}.{child}" if best else child for child, _ in model.get_submodule(best).named_children()]


class OffloadPlan(NamedTuple):
    """What load_as_sharded_module takes (offload_ids, prefetch), and what it comes to in bytes."""
    offload_ids: list
    prefetch: Optional[int]
    offloaded: list      # the blocks offloaded
    resident: int        # bytes held on the device
    in_flight: int       # bytes the copies may take on the device besides (the prefetch and the one in use)
    host: int            # bytes held in host memory


def _under(name: str, block: str) -> bool:
    return name == block or name.startswith(block + ".")


def plan_offload(model: torch.nn.Module, budget: int, blocks: Optional[list[str]] = None,
                 prefetch: Optional[int] = None, quantize_ids: list[str] = [], quantize_group: int = 32,
                 **expressions) -> OffloadPlan:
    """The fewest blocks to keep in host memory so that the parameters held on the device, with the copies in
    flight, take at most `budget` bytes (what the device gives the weights: its free memory less what the caches
    and the activations take, device_memory). The model may be on the meta device, in the dtype it will be read in.

    blocks: the modules offloaded whole, in the order they compute (None: blocks_of(model)).
    prefetch: the bytes copied ahead (None: the largest block offloaded, one block ahead).
    quantize_ids, quantize_group and the split expressions: as the loader will be given them (they change the bytes).
    Raises ValueError when even every block offloaded does not fit."""
    sizes = held_bytes(model, quantize_ids, quantize_group, **expressions)
    blocks = blocks_of(model) if blocks is None else list(blocks)
    block_bytes = [sum(b for n, b in sizes.items() if _under(n, block)) for block in blocks]
    largest_param = {block: max([b for n, b in sizes.items() if _under(n, block)] or [0]) for block in blocks}
    rest = sum(sizes.values()) - sum(block_bytes)
    n = len(blocks)
    for k in range(n + 1):
        chosen = sorted({min(n - 1, int((j + 0.5) * n / k)) for j in range(k)}) if k else []
        if len(chosen) < k:  # rounding met an index twice: take the next free ones
            free = [i for i in range(n) if i not in chosen]
            chosen = sorted(chosen + free[:k - len(chosen)])
        offloaded = [blocks[i] for i in chosen]
        resident = rest + sum(block_bytes[i] for i in range(n) if i not in chosen)
        if k:
            ahead = max(block_bytes[i] for i in chosen) if prefetch is None else prefetch
            in_use = max(largest_param[b] for b in offloaded)
            in_flight = ahead + in_use
        else:
            ahead, in_flight = None, 0
        if resident + in_flight <= budget:
            ids = [re.escape(b) + r"(\.|$)" for b in offloaded]
            host = sum(block_bytes[i] for i in chosen)
            return OffloadPlan(ids, ahead if k else prefetch, offloaded, resident, in_flight, host)
    raise ValueError(f"the device budget {budget} bytes does not hold even the parameters outside the blocks "
                     f"({rest} bytes) with one block in flight: offload more (give blocks) or quantize more")
