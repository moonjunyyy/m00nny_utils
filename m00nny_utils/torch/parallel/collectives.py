"""The collectives of the sharded computations, as autograd functions: a sum over the ranks (backward: the
gradient as it is, for a sum) and a gather of every rank's part (backward: the gradient of this rank's part). Without
a process group, all_reduce gives its input and all_gather the input alone."""
from typing import Tuple

import torch
import torch.distributed as dist


class AllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, op=dist.ReduceOp.SUM):
        ctx.op = op
        ctx.save_for_backward(input)
        dist.all_reduce(input, op=op)
        return input

    @staticmethod
    def backward(ctx, grad_output):
        # We need to divide the gradient by the world size
        op = ctx.op
        input = ctx.saved_tensors[0]
        if op == dist.ReduceOp.SUM:
            return grad_output, None
        elif op == dist.ReduceOp.PRODUCT:
            return grad_output / input, None
        elif op == dist.ReduceOp.AVG:
            return grad_output / dist.get_world_size(), None
        else:
            raise NotImplementedError(
                f"Impossible to perform backward for {op}")


class AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, strict_same_shape: bool = False):
        device = input.device
        dtype = input.dtype
        if not strict_same_shape:
            local_size = torch.tensor(input.size(), device=device)
            all_sizes = [
                torch.zeros_like(local_size)
                for _ in range(dist.get_world_size())
            ]
            dist.all_gather(all_sizes, local_size)
            max_size = torch.max(torch.stack(all_sizes), dim=0).values
            padded = torch.empty(*max_size, device=device, dtype=dtype)
            slices = [slice(0, s) for s in input.size()]
            padded[slices] = input
        else:
            max_size = torch.tensor(input.size(), device=device)
            all_sizes = [max_size for _ in range(dist.get_world_size())]
            padded = input
        all_qs_padded = [torch.zeros_like(padded)
                         for _ in range(dist.get_world_size())]
        dist.all_gather(all_qs_padded, padded)
        if not strict_same_shape:
            all_qs = []
            for q, size in zip(all_qs_padded, all_sizes):
                size = [slice(0, s) for s in size]
                all_qs.append(q[size])
            return tuple(all_qs)
        else:
            return tuple(all_qs_padded)

    @staticmethod
    def backward(ctx, *grad_outputs):
        return grad_outputs[dist.get_rank()], None


def all_reduce(
    input: torch.Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM
) -> torch.Tensor:
    if dist.is_initialized():
        return AllReduce.apply(input, op)
    else:
        return input


def all_gather(
    input: torch.Tensor, strict_same_shape: bool = False
) -> Tuple[torch.Tensor]:
    if dist.is_initialized():
        return AllGather.apply(input, strict_same_shape)
    else:
        return (input,)
