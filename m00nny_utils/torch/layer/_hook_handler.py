import re

import torch
from torch import Tensor, nn
from re import Pattern
from typing import Union, List, Callable, TypeVar
# import torch.distributed as dist

_RegEx = Union[str, Pattern, List[Union[str, Pattern]]]
_Tensor = TypeVar('_Tensor', bound=Tensor)
_Module = TypeVar('_Module', bound=torch.nn.Module)
_Param = TypeVar('_Param', bound=torch.nn.Parameter)

_PreForwardHook = Callable[[_Module, _Tensor], None]
_ForwardHook = Callable[[_Module, _Tensor, _Tensor], None]
_BackwardHook = Callable[[_Module, _Tensor], None]


def module_attribute(module: torch.nn.Module, pattern: str, kind=int) -> dict:
    """{name: value} of the attributes of `module` whose names match `pattern` (re.fullmatch) and whose values are
    of `kind` (bool is not an int here): its own instance attributes, then those of its `config` when it has one
    (transformers keeps the sizes there). Reads two dicts: it is meant to run once, when a handler is made."""
    found = {}
    config = getattr(module, "config", None)
    for source in (vars(module), vars(config) if hasattr(config, "__dict__") else {}):
        for name, value in source.items():
            if isinstance(value, kind) and not isinstance(value, bool) and re.fullmatch(pattern, name):
                found.setdefault(name, value)
    return found


class _MetaPEFTHandler(nn.Module):
    def __init__(
        self,
        module: _Module,
        *args,
        own: bool = True,
        **kwargs,
    ):
        super().__init__()
        # own: the module is this handler's submodule (a handler that wraps a model saves it with itself);
        # not owned, it is only referred to — a handler kept as a submodule of the module it adapts (lora's
        # apply_lora) would otherwise make a cycle in the module tree.
        if own:
            self.module = module
        else:
            object.__setattr__(self, "module", module)
        self._enabled = True

    def enable(self): pass
    def disable(self): pass

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        if value:
            self.enable()
        else:
            self.disable()
