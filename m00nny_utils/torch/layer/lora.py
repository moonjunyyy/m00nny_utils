"""LoRA.

Handler form — ``_LayerLoRA`` and ``LoRAHandler``.  A layer handler attaches
to one weight matrix the way ``_LayerPromptTuning`` attaches to one attention
module: the module stays where it is, with its own weight; the handler owns
the low-rank factors and, while enabled, puts its own function in place of
the module's ``forward``.  That function lets the module see

    W + scale * sum_{n in active} B_n A_n^T

for the length of the call and then runs the original forward.  Because the
weight is reached by name, any matrix a module reads as an attribute can be
adapted: ``weight`` of an ``nn.Linear``, ``in_proj_weight`` of an
``nn.MultiheadAttention``.

The module sees the adapted matrix as a ``Delta`` (torch/substitution): its
F.linear is the module's own weight (a plain tensor, or a Shard or an Int4)
plus x A B^T, the sum never made.  The handler stands on the module through a
``CallSite`` (forward hooks): the module's ``forward`` is not replaced.

Adapters per row — ``set_rows(specs)``: each row of the input (its first
dimension: the sessions of a batch) gets its own adapters, an adapter's name,
several with weights (the row's change is their weighted sum: linear in the
adapters), or none.  The adapters of all the rows are concatenated along the
rank, as ``active`` ones are, and each row weighs the ranks of its own:

    y_b = x_b W^T + scale * ((x_b A_cat) * w_b) B_cat^T,

w_b the row's weight on each rank (0 on the ranks of adapters it does not use).
``set_rows(None)`` goes back to the active adapters for every row.

Module-handle form — ``apply_lora``, ``get_handle``, ``LoRAHandle``, further
down — keeps the same layer handler as a submodule of the module it adapts:
the model's state_dict saves the adapters next to the weights, under the
weights' own names, and a handle controls them together.
"""
import re
from typing import Iterable, Union

import torch
import torch.nn as nn

from ._hook_handler import _MetaPEFTHandler
from ..substitution import CallSite, Delta

# The attention input projections of a ViT: timm (a fused nn.Linear) and
# torchvision (the in_proj_weight of an nn.MultiheadAttention).
DEFAULT_TARGETS = (r".*attn\.qkv$", r".*self_attention$")


class _LayerLoRA(_MetaPEFTHandler):
    """LoRA on one weight matrix of `module`.

    A_n = ``_as[n]`` (in, rank) is the down-projection and B_n = ``_bs[n]``
    (out, rank) the up-projection of the adapter named n; ``active`` lists
    the adapters that are in the weight.  The adapted weight itself (and its
    bias) no longer trains.
    """

    def __init__(
        self,
        module: nn.Module,
        weight_name: str = None,
        rank: int = 4,
        alpha: int = None,
        names: Iterable[str] = ("base",),
        row_mask: torch.Tensor = None,
        own: bool = True,
    ):
        super().__init__(module, own=own)
        if weight_name is None:
            weight_name = "weight" if isinstance(module, nn.Linear) \
                else "in_proj_weight"
        self.weight_name = weight_name
        self.weight.requires_grad = False
        _bias = module._parameters.get(weight_name.replace("weight", "bias"))
        if _bias is not None:
            _bias.requires_grad = False
        self.dim_out, self.dim_in = self.weight.shape
        self.rank = rank
        self.alpha = alpha if alpha is not None else rank
        self.lora_scale = self.alpha / self.rank
        # (out, 1) of 0/1: rows of the weight the adapters may change.
        self.register_buffer("row_mask", row_mask)
        self._as = nn.ParameterDict()
        self._bs = nn.ParameterDict()
        names = (names,) if isinstance(names, str) else tuple(names)
        for _n in names:
            self.add_lora(_n)
        self.active = [names[0]]
        # adapter name -> (B,) weight of each row (set_rows); None: the active adapters for every row
        self.rows = None
        self._site = CallSite(self.module, params={weight_name: self._adapted_weight},
                              inputs=self._seen)
        self.enable()

    @property
    def weight(self):
        return self.module._parameters[self.weight_name]

    # ── in / out ────────────────────────────────────────────────────────
    def enable(self):
        self._enabled = True
        self._site.attach()

    def disable(self):
        self._enabled = False
        self._site.detach()

    def _seen(self, args, kwargs):
        if args:
            self._observe(args[0])

    def _adapted_weight(self):
        # what the module reads as its weight for the length of the call: the weight and the active adapters (or
        # the rows' adapters, set_rows)
        if self.rows is not None:
            return Delta(self.weight, self) if self.rows else None
        return Delta(self.weight, self) if self.active else None

    def _observe(self, x):
        """Sees the module's input on every adapted call; unused here."""

    # ── adapters ────────────────────────────────────────────────────────
    def _init_adapter(self):
        _like = dict(device=self.weight.device, dtype=self.weight.dtype)
        return (torch.randn(self.dim_in, self.rank, **_like),
                torch.zeros(self.dim_out, self.rank, **_like))

    def add_lora(self, name: str):
        _a, _b = self._init_adapter()
        self._as[name] = nn.Parameter(_a)
        self._bs[name] = nn.Parameter(_b)

    def remove_lora(self, name: str):
        if name in self._as:
            del self._as[name]
            del self._bs[name]
        self.active = [_n for _n in self.active if _n != name]

    def activate(self, name: str = None):
        self.active = [name if name is not None else next(iter(self._as))]

    def names(self):
        return list(self._as.keys())

    def set_rows(self, specs):
        """The adapters of each row of the input (its first dimension) for the calls that follow. `specs` has one
        entry a row: an adapter's name, a dict of names and weights, {} for none, or None for the active adapters;
        `specs` None goes back to the active adapters for every row."""
        if specs is None:
            self.rows = None
            return
        names, rows = [], []
        for spec in specs:
            if spec is None:
                spec = {_n: 1.0 for _n in self.active}
            elif isinstance(spec, str):
                spec = {spec: 1.0}
            else:
                spec = dict(spec)
            for _n in spec:
                if _n not in self._as:
                    raise KeyError(f"no adapter {_n!r} (the adapters: {list(self._as)})")
                if _n not in names:
                    names.append(_n)
            rows.append(spec)
        self.rows = {_n: torch.tensor([float(_s.get(_n, 0.0)) for _s in rows], dtype=self._as[_n].dtype,
                                      device=self._as[_n].device) for _n in names}

    def rank_weights(self):
        """(B, rank of the adapters factors() gives): each row's weight on each of their ranks, while set_rows is
        in force; None otherwise."""
        if self.rows is None:
            return None
        return torch.cat([_w[:, None].expand(-1, self._as[_n].shape[1]) for _n, _w in self.rows.items()], 1)

    def set_trainable(self, name: str, down: bool = True, up: bool = True):
        """Only adapter `name` trains; `down` / `up` choose which half."""
        for _n in self._as.keys():
            self._as[_n].requires_grad = down and _n == name
            self._bs[_n].requires_grad = up and _n == name

    def delta(self):
        if self.rows is not None:
            raise NotImplementedError("adapters per row (set_rows) have no single dense change")
        if not self.active:
            return self.weight.new_zeros(())
        _a = torch.cat([self._as[_n] for _n in self.active], dim=1)
        _b = torch.cat([self._bs[_n] for _n in self.active], dim=1)
        _delta = (_b @ _a.T) * self.lora_scale
        if self.row_mask is not None:
            _delta = _delta * self.row_mask
        return _delta

    def factors(self):
        """(A, B, scale, row_mask) of the active adapters: delta() = scale * B A^T (rows masked).  None when
        a subclass computes delta() its own way: the change is then taken as delta(), dense."""
        names = list(self.rows) if self.rows is not None else self.active
        if type(self).delta is not _LayerLoRA.delta or not names:
            return None
        _a = torch.cat([self._as[_n] for _n in names], dim=1)
        _b = torch.cat([self._bs[_n] for _n in names], dim=1)
        return _a, _b, self.lora_scale, self.row_mask


def lora_targets(module: nn.Module, module_names: Iterable[str],
                 qv_only: bool = False):
    """The weights the names select, as (name, module, weight_name, row_mask).

    A name matches as in ``re.match`` (an empty list matches everything).  A
    matching ``nn.Linear`` gives its ``weight``, a matching
    ``nn.MultiheadAttention`` its ``in_proj_weight``.  With qv_only, a fused
    q/k/v projection (out = 3 * in) gets a row mask that leaves the key rows
    alone.
    """
    _pattern = "|".join(module_names)
    _attentions = [name for name, sub in module.named_modules()
                   if isinstance(sub, nn.MultiheadAttention)]
    targets = []
    for name, sub in module.named_modules():
        if not re.match(_pattern, name):
            continue
        if isinstance(sub, nn.MultiheadAttention):
            if sub.in_proj_weight is None:
                continue
            _weight_name = "in_proj_weight"
        elif isinstance(sub, nn.Linear):
            # out_proj of an nn.MultiheadAttention is read as a matrix by the
            # attention, never called: its forward is not a place to stand.
            if any(name.startswith(_a + ".") for _a in _attentions):
                continue
            _weight_name = "weight"
        else:
            continue
        _weight = getattr(sub, _weight_name)
        _mask = None
        if qv_only and _weight.shape[0] == 3 * _weight.shape[1]:
            _mask = torch.ones(_weight.shape[0], 1, device=_weight.device,
                               dtype=_weight.dtype)
            _mask[_weight.shape[1]:2 * _weight.shape[1]] = 0.0
        targets.append((name, sub, _weight_name, _mask))
    return targets


class LoRAHandler(_MetaPEFTHandler):
    """LoRA on every weight `module_names` selects (see lora_targets).

    One adapter is active at a time, the first of `lora_names` to begin
    with; ``activate(name)`` changes it, ``disable()`` gives the bare model.
    """

    def __init__(
        self, module, rank, alpha=None,
        module_names=[], lora_names=[], **kwargs
    ):
        super().__init__(module, **kwargs)
        if isinstance(lora_names, str):
            lora_names = [lora_names]
        elif len(lora_names) == 0:
            lora_names = ["base"]
        self.loras = nn.ModuleList([
            _LayerLoRA(_sub, _weight_name, rank=rank, alpha=alpha,
                       names=lora_names)
            for _, _sub, _weight_name, _ in lora_targets(module, module_names)
        ])

    def enable(self):
        self._enabled = True
        for lora in self.loras:
            lora.enable()

    def disable(self):
        self._enabled = False
        for lora in self.loras:
            lora.disable()

    def activate(self, name=None):
        for lora in self.loras:
            lora.activate(name)

    def set_rows(self, specs):
        """Adapters per row of the input, in every adapted weight (_LayerLoRA.set_rows)."""
        for lora in self.loras:
            lora.set_rows(specs)

    def add_lora(self, name: str):
        for lora in self.loras:
            lora.add_lora(name)

    def remove_lora(self, name: str):
        for lora in self.loras:
            lora.remove_lora(name)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


# ── module-handle form: the adapters kept on the modules they adapt ──────

# The attribute under which an adapted module keeps its layer handler. In the module's state_dict its weight keeps
# its own name (``q_proj.weight``, what a pretrained checkpoint holds) and the adapters come next to it
# (``q_proj.lora._as.base``).
HANDLE_ATTRIBUTE = "lora"


def _under_attention(model: nn.Module):
    # The modules inside an nn.MultiheadAttention: it reads their weights as matrices and never calls them, so a
    # call is no place to stand (as in lora_targets).
    _attentions = [name for name, sub in model.named_modules() if isinstance(sub, nn.MultiheadAttention)]
    return lambda name: any(name.startswith(_a + ".") for _a in _attentions)


class LoRAHandle:
    """The adapters of a model, controlled together: the active adapter, adding and removing one, turning them all
    off and on, and saving them alone.

    They are submodules of the modules they adapt (apply_lora), so ``model.state_dict()`` saves them with the
    model and ``load_state_dict`` restores them into a model apply_lora was called on with the same names;
    ``get_handle`` finds them in a model loaded whole.  ``state_dict()`` / ``load_state_dict()`` of the handle are
    the adapters' alone, under the model's names."""

    def __init__(self, loras: Iterable[_LayerLoRA], names: Iterable[str] = None) -> None:
        self.loras = list(loras)
        self.names = list(names) if names is not None else [str(i) for i in range(len(self.loras))]

    def activate(self, name=None):
        for lora in self.loras:
            lora.activate(name)

    def deactivate(self):
        # no adapter active: each module computes with its own weight
        for lora in self.loras:
            lora.active = []

    def set_rows(self, specs):
        """Adapters per row of the input, in every adapted weight (_LayerLoRA.set_rows)."""
        for lora in self.loras:
            lora.set_rows(specs)

    def add_lora(self, name: str, active_init: bool = False):
        for lora in self.loras:
            lora.add_lora(name)
            if active_init:
                lora.activate(name)

    def remove_lora(self, name: str):
        for lora in self.loras:
            lora.remove_lora(name)

    def enable(self):
        for lora in self.loras:
            lora.enable()

    def disable(self):
        for lora in self.loras:
            lora.disable()

    def state_dict(self):
        return {f"{name}.{key}": value for name, lora in zip(self.names, self.loras)
                for key, value in lora.state_dict().items()}

    def load_state_dict(self, state_dict, strict: bool = True):
        for name, lora in zip(self.names, self.loras):
            prefix = f"{name}."
            part = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
            for key in part:  # adapters saved under names this one does not have yet
                if key.startswith("_as.") and key[4:] not in lora._as:
                    lora.add_lora(key[4:])
            lora.load_state_dict(part, strict=strict)


def apply_lora(
    model: nn.Module,
    rank: int,
    alpha: float = None,
    module_names: Iterable[str] = [],
    lora_names: Iterable[str] = [],
):
    """
    Apply LoRA to the model.
    The LoRA is applied to all linear layers in the model.

    Args:
        model (nn.Module):
            The model to apply LoRA.

        rank (int):
            The rank of the LoRA.

        alpha (int):
            The alpha value of the LoRA. (default: rank)

        module_names (Iterable[str]):
            The names of the modules to apply LoRA (a module whose name contains one).
            If empty, apply to all linear layers.

        lora_names (Iterable[str]):
            The names of the applied LoRAs.
            If empty, only one LoRA is applied.

    Each selected nn.Linear keeps its class and its forward; it gets a layer handler (_LayerLoRA) as its submodule
    ``lora``, active on the first name. Linear layers inside an nn.MultiheadAttention are left out (the attention
    reads their weights without calling them).
    """
    if isinstance(lora_names, str):
        lora_names = [lora_names]
    elif len(lora_names) == 0:
        lora_names = ["base"]
    inside = _under_attention(model)
    names, loras = [], []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and not inside(name) and (
            len(module_names) == 0
            or any([module_name in name for module_name in module_names])
        ):
            if isinstance(getattr(module, HANDLE_ATTRIBUTE, None), _LayerLoRA):
                raise ValueError(f"{name} already has a LoRA: get_handle(model) controls it")
            _lora = _LayerLoRA(module, "weight", rank=rank, alpha=alpha, names=lora_names, own=False)
            setattr(module, HANDLE_ATTRIBUTE, _lora)
            names.append(f"{name}.{HANDLE_ATTRIBUTE}" if name else HANDLE_ATTRIBUTE)
            loras.append(_lora)
    return LoRAHandle(loras, names)


def get_handle(model: nn.Module, module_names: Iterable[str] = []):
    """
    Get the LoRAHandle object from the model.
    This function is useful when you restore the model from the checkpoint.

    Args:
        model (nn.Module):
            The model to get the LoRAHandle.

        module_names (Iterable[str]):
            The names of the modules to get the LoRAHandle.
            If empty, get all LoRAHandle.
    """
    names, loras = [], []
    for name, module in model.named_modules():
        if isinstance(module, _LayerLoRA) and (
            len(module_names) == 0
            or any([module_name in name for module_name in module_names])
        ):
            names.append(name)
            loras.append(module)
    return LoRAHandle(loras, names)
