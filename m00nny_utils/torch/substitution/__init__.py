"""Substitution: what a module sees in place of its own tensors or calls, its forward left as it is.

 - representation.py: Representation, a tensor held in another form behind the whole tensor's shape, dtype and
   device; its rules answer the functions a module calls with it.
 - shard.py (Shard: one part among the ranks), int4.py (Int4: 4-bit codes in groups), delta.py (Delta: a tensor
   plus an adapter's change), offload.py (Offload: kept in host memory, brought to the device that computes, the
   next ones copied ahead by the device's Prefetcher), meta_tensor.py (MetaTensor: rows of different lengths
   padded, each slot's position carried, so that attention masks by positions).
 - site.py: CallSite, the substitutions that hold only for the length of a module's call (an adapter's weight,
   a function the module calls, its input).
A substitution that lasts is the parameter itself replaced (torch/parallel/load_parallel.py does that); one that
holds per call is a CallSite (torch/layer: LoRA, prompts).
"""
from .representation import Representation
from .shard import Shard, shard_index, shard_part
from .int4 import Int4
from .delta import Delta
from .offload import Offload, Prefetcher, prefetcher, set_prefetch
from .meta_tensor import MetaTensor
from .site import CallSite

__all__ = ["Representation", "Shard", "shard_index", "shard_part", "Int4", "Delta", "Offload", "Prefetcher", "prefetcher", "MetaTensor",
           "set_prefetch", "CallSite"]
