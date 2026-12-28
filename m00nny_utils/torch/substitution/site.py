"""What a module sees, changed for the length of each of its calls; the module's forward is not replaced.

CallSite(module, params=..., functions=..., inputs=..., required=...) is attached by a forward pre-hook and a forward
hook that runs even when the forward raises:
 - params: {name: make}, make() giving the tensor the module reads as `name` during the call (a representation such
   as Delta), or None to leave it; it shadows the registered parameter through the module's __dict__, as an
   attribute does, and is taken away after the call.
 - functions: {function: rule}, rule(function, *args, **kwargs) answering each call of `function` the module's code
   makes during its call (a TorchFunctionMode); a key may instead be an expression the called function's name
   must match (re.fullmatch). A function torch itself handles as a whole (e.g.
   F.multi_head_attention_forward) is seen as that call, not inside it, so the rules name the call the module makes.
 - ops: {aten op (or an expression for its name): rule}, rule(original, *args, **kwargs) answering each call of
   the op during the module's call at the dispatcher, above autograd and before a backend is chosen (aten.py):
   it sees the op inside functions torch handles as a whole too. While ops are active a torch-function mode is
   on as well, which keeps fused fast paths (nn.MultiheadAttention's) from going around the op.
 - inputs: (args, kwargs) -> (args, kwargs), the call's arguments changed before the forward runs.
 - required: functions of which at least one must have been answered in a call that returned and was due (due():
   whether this call has anything to change; default always); otherwise the call raises (a rule that never met
   its function would leave the output silently unchanged), naming what was called.
"""
import re
from collections import Counter

import torch
from torch.overrides import TorchFunctionMode

from . import aten as _aten


class _Rules(TorchFunctionMode):
    def __init__(self, rules):
        super().__init__()
        self.rules, self.fired, self.seen = rules, Counter(), []
        self.patterns = [(re.compile(k), k) for k in rules if isinstance(k, str)]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", None)
        key = func if func in self.rules else next(
            (k for p, k in self.patterns if name and p.fullmatch(name)), None)
        if key is not None:
            self.fired[key] += 1
            return self.rules[key](func, *args, **kwargs)
        if name and name != "__get__" and len(self.seen) < 64:
            self.seen.append(name)
        return func(*args, **kwargs)


class CallSite:
    def __init__(self, module, params=None, functions=None, inputs=None, required=(), due=None, ops=None):
        self.module, self.params, self.functions = module, dict(params or {}), dict(functions or {})
        self.ops = {_aten.resolve(k): r for k, r in (ops or {}).items()}
        self._op_keys = {k: _aten.resolve(k) for k in (ops or {})}
        self.inputs, self.required, self.due = inputs, tuple(required), due
        self._handles, self._calls = [], []

    @property
    def attached(self) -> bool:
        return bool(self._handles)

    def attach(self):
        if not self._handles:
            self._handles = [self.module.register_forward_pre_hook(self._enter, with_kwargs=True),
                             self.module.register_forward_hook(self._exit, always_call=True)]
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _enter(self, module, args, kwargs):
        due = self.due() if self.due is not None else True
        changed = self.inputs(args, kwargs) if self.inputs is not None else None
        shadowed = []
        for name, make in self.params.items():
            t = make()
            if t is not None:
                module.__dict__[name] = t
                shadowed.append(name)
        mode = frame = None
        if self.functions or self.ops:
            mode = _Rules(self.functions)
            mode.__enter__()
        if self.ops:
            device = next((a.device.type for a in args if isinstance(a, torch.Tensor)), "cpu")
            for op in self.ops:
                _aten.register(op, device)
            frame = _aten.Frame(self.ops).__enter__()
        self._calls.append((shadowed, mode, frame, due))
        return changed

    def _exit(self, module, args, output):
        shadowed, mode, frame, due = self._calls.pop()
        if frame is not None:
            frame.__exit__()
        if mode is not None:
            mode.__exit__(None, None, None)
        for name in shadowed:
            module.__dict__.pop(name, None)
        def fired(key):
            return (mode.fired[key] if mode is not None else 0) + \
                (frame.fired[self._op_keys[key]] if frame is not None and key in self._op_keys else 0)
        if output is not None and due and self.required and not any(fired(f) for f in self.required):
            names = ", ".join(f if isinstance(f, str) else getattr(f, "__name__", str(f)) for f in self.required)
            raise RuntimeError(f"{type(module).__name__}: its forward called none of {names} (it called: "
                               f"{', '.join(dict.fromkeys(mode.seen)) or 'nothing torch handles'}), so what is to "
                               "change in them was not applied")
