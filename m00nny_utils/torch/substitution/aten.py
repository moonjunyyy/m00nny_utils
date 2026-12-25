"""Rules on aten ops at the dispatcher: above autograd, before a backend is chosen.

An op with a CompositeImplicitAutograd kernel (aten::scaled_dot_product_attention, which each backend then splits
into its own kernels) gets a Python kernel at the Autograd key of each device it is called on (AutogradCPU,
AutogradCUDA, ...: such a key goes before the composite) and at CompositeExplicitAutograd (the backend keys, for
calls outside autograd, as under inference_mode). The kernel hands the call to the innermost active rule for the
op — a thread-local stack that CallSite pushes for the length of a module's call — or, with none, to the op's own
composite kernel (OpOverload.decompose). The ops either runs are dispatched as usual, so autograd records what a
rule adds, and every backend sees the same rule.

aten::scaled_dot_product_attention has its kernel in C++ (the native m00nny_utils.dispatch, csrc/dispatch): a call
with no rule active on its thread goes to the composite without leaving C++, so the registration costs the calls no
site is on nothing that Python would. Without the native build it takes the Python kernel below.
"""
import re
import threading
from collections import Counter

import torch
from torch.library import Library

_LIB = None
_KEYS = {}            # op -> the dispatch keys its kernel is registered at
_LOCAL = threading.local()


def resolve(key):
    """The aten op a rule's key names: an OpOverload as it is, or an expression for op names (re.fullmatch on
    'namespace::name' or 'namespace::name.overload'), which must name exactly one op."""
    if not isinstance(key, str):
        return key
    names = [n for n in torch._C._dispatch_get_all_op_names() if re.fullmatch(key, n)]
    if len(names) != 1:
        raise ValueError(f"{key!r} names {len(names)} ops{': ' + ', '.join(names[:5]) if names else ''}")
    ns, rest = names[0].split("::")
    name, _, overload = rest.partition(".")
    return getattr(getattr(getattr(torch.ops, ns), name), overload or "default")


SDPA = torch.ops.aten.scaled_dot_product_attention.default


def _native():
    # the native dispatch module (absent: LIBM00NNY_SKIP_NATIVE, or a library built without it)
    try:
        from ... import dispatch
    except ImportError:
        return None
    return dispatch if hasattr(dispatch, "install") else None


def _native_handler(*args):
    # a call the C++ kernel hands over (a rule is active on this thread): the innermost frame's rule answers it
    native = _native()
    for frame in reversed(getattr(_LOCAL, "stack", ())):
        rule = frame.rules.get(SDPA)
        if rule is not None:
            frame.fired[SDPA] += 1
            return rule(native.sdpa, *args)
    return native.sdpa(*args)


def _kernel(op):
    def kernel(*args, **kwargs):
        for frame in reversed(getattr(_LOCAL, "stack", ())):
            rule = frame.rules.get(op)
            if rule is not None:
                frame.fired[op] += 1
                return rule(op.decompose, *args, **kwargs)
        return op.decompose(*args, **kwargs)
    return kernel


def register(op, device_type: str = "cpu"):
    """The op's kernel at the Autograd key of `device_type` (and once at CompositeExplicitAutograd)."""
    global _LIB
    keys = _KEYS.setdefault(op, set())
    native = _native() if op is SDPA else None
    if native is not None:
        if not native.installed():
            native.set_handler(_native_handler)
            native.install()
        keys.add("native")
        return
    backend = torch._C._dispatch_key_for_device(device_type)
    wanted = [f"Autograd{backend}"] + ([] if keys else ["CompositeExplicitAutograd"])
    if all(k in keys for k in wanted):
        return
    if not torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), "CompositeImplicitAutograd"):
        raise ValueError(f"{op.name()} has no CompositeImplicitAutograd kernel to fall back to")
    if _LIB is None:
        _LIB = Library("aten", "IMPL")
    name = op.name().split("::", 1)[1] + ("" if op._overloadname == "default" else f".{op._overloadname}")
    for key in wanted:
        if key not in keys:
            _LIB.impl(name, _kernel(op), key)
            keys.add(key)


class Frame:
    """The rules of one module call: {op: rule(original, *args, **kwargs)}, and how often each was used."""

    def __init__(self, rules):
        self.rules, self.fired = rules, Counter()
        self.native = _native() if any("native" in _KEYS.get(op, ()) for op in rules) else None

    def __enter__(self):
        if not hasattr(_LOCAL, "stack"):
            _LOCAL.stack = []
        _LOCAL.stack.append(self)
        if self.native is not None:
            self.native.enter()
        return self

    def __exit__(self, *exc):
        if self.native is not None:
            self.native.exit_()
        _LOCAL.stack.remove(self)
