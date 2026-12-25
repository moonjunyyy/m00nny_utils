import re
import json
from glob import glob
from os import path
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist
from ...system.log import Log
from ...system.task_pool import Task
from .info import MultiprocessDeviceInfo, TensorParallelInfo  # noqa: F401 (the records the runtime passes)
from .meta_device_context import MetaDeviceContext
from ..substitution import Int4, Offload, Shard, set_prefetch, shard_index

log = Log(name="load_parallel")

# The expressions are parameters: each is matched (re.match) against the dotted name of a module, the name it
# has in the model (layers.0.self_attn.q_proj). They are the fields of TensorParallelInfo, by the same names,
# so a record passes as **dataclasses.asdict(info).
#
# The modules stay as they are: what an expression decides is how the parameters of the module it names are held
# (torch/substitution). A split holds the part of one dimension that this rank has (Shard); quantize_ids hold a
# matrix in 4-bit codes (Int4), of the part when it is split too; offload_ids keep what is held in host memory,
# brought to the device when used (Offload, inside the Shard). The module's own forward computes on them.

# (the expressions' argument, the module types, {parameter: the dimension split}), in the order an expression
# was tried: the first that names a module of its types decides.
_SPLITS = (
    ("embed_parallel_ids", (torch.nn.Embedding,), {"weight": 0}),
    ("row_parallel_ids", (torch.nn.Linear,), {"weight": 0, "bias": 0}),
    ("col_parallel_ids", (torch.nn.Linear,), {"weight": 1}),
    ("conv_parallel_ids", (torch.nn.Conv1d, torch.nn.Conv2d), {"weight": 1}),
)
# the module types whose matrix quantize_ids may name, and the matrix
_QUANTIZED = ((torch.nn.Linear, torch.nn.Embedding), "weight")


class _Spec(NamedTuple):
    """How a parameter is held: `dim` split among the `world` ranks (None: whole), its part the `rank`-th; in
    4-bit codes of `group` columns a scale (None: as it is); in host memory (offload) or on the device."""
    dim: Optional[int]
    rank: int
    world: int
    group: Optional[int]
    offload: bool = False


def default_device() -> torch.device:
    """The current accelerator's current device (whatever backend torch has), or the CPU without one."""
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None:
        return torch.device("cpu")
    return torch.device(accelerator.type, torch.accelerator.current_device_index())


def _set_module(
    name: str,
    module: torch.nn.Module,
    new_module: torch.nn.Module
):
    names = name.split(".")
    sub_module = module
    for n in names[:-1]:
        sub_module = getattr(sub_module, n)
    setattr(sub_module, names[-1], new_module)


def _check_regex_match(name: str, regex_list: list[str]) -> bool:
    for regex in regex_list:
        if re.match(regex, name):
            return True
    return False


def _spec_of(module_name: str, module: torch.nn.Module, attr: str, expressions: dict,
             quantize_ids: list[str], quantize_group: int, offload_ids: list[str] = []) -> Optional[_Spec]:
    dim = None
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if dist.is_initialized():  # without a process group nothing is split: every rank holds the whole
        for argument, types, dims in _SPLITS:
            if isinstance(module, types) and _check_regex_match(module_name, expressions[argument]):
                if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d)) and module.groups != 1:
                    raise ValueError(f"{module_name}: splitting a convolution's input channels needs groups == 1 "
                                     f"(this one has groups == {module.groups})")
                dim = dims.get(attr)
                break
    group = None
    if (isinstance(module, _QUANTIZED[0]) and attr == _QUANTIZED[1]
            and _check_regex_match(module_name, quantize_ids)):
        group = quantize_group
    offload = _check_regex_match(module_name, offload_ids)
    if dim is None and group is None and not offload:
        return None
    return _Spec(dim, rank, world, group, offload)


def _specs(model: torch.nn.Module, expressions: dict, quantize_ids: list[str], quantize_group: int,
           offload_ids: list[str] = []):
    """Each parameter (by identity) with how it is held, and every (module, attribute) that holds it. A parameter
    that several modules share (tied) is one tensor: it is held one way, the way the names that decide it agree."""
    specs, places, names = {}, {}, {}
    for module_name, module in model.named_modules():
        for attr, param in module.named_parameters(recurse=False):
            name = f"{module_name}.{attr}" if module_name else attr
            spec = _spec_of(module_name, module, attr, expressions, quantize_ids, quantize_group, offload_ids)
            key = id(param)
            places.setdefault(key, []).append((module, attr))
            names.setdefault(key, name)
            if spec is not None:
                if specs.get(key) not in (None, spec):
                    raise ValueError(f"{name} is the parameter {names[key]} (tied), which the expressions hold "
                                     f"another way: {specs[key]} and {spec}")
                specs[key] = spec
    return specs, places, names


def _index(spec: _Spec, shape):
    # the block of the full tensor that is read and held (None: the whole)
    return None if spec.dim is None else shard_index(shape, spec.dim, spec.rank, spec.world)


def _represent(block: torch.Tensor, spec: _Spec, shape, requires_grad: bool, device=None) -> torch.nn.Parameter:
    """The parameter holding `block` (the full tensor's block _index names) as `spec` says; an offloaded one
    computes on `device` (None: where the block is)."""
    if spec.group is not None:
        if spec.dim == 1 and _index(spec, shape)[1].start % spec.group != 0:
            raise ValueError(f"the part of columns {_index(spec, shape)[1]} does not start at a group of "
                             f"{spec.group}: its codes would not be the matrix's")
        block = Int4.quantize(block, spec.group)
        requires_grad = False  # a matrix in codes is not trained
    if spec.offload:
        block = Offload.put(block, block.device if device is None else device)
    if spec.dim is not None:
        block = Shard(block, shape, spec.dim, spec.rank, spec.world)
    return torch.nn.Parameter(block, requires_grad=requires_grad)


def convert_to_sharded_module(
    module: torch.nn.Module,
    embed_parallel_ids: list[str] = [],
    row_parallel_ids: list[str] = [],
    col_parallel_ids: list[str] = [],
    seq_parallel_ids: list[str] = [],
    conv_parallel_ids: list[str] = [],
    quantize_ids: list[str] = [],
    quantize_group: int = 32,
    offload_ids: list[str] = [],
    device=None,
) -> torch.nn.Module:
    """The module, with the parameters of every submodule at any depth whose name an expression matches held as
    it says (the modules themselves stay): embed → an Embedding's rows split; row → a Linear's output features
    split (weight and bias); col → a Linear's input features split; conv → a Conv1d's / Conv2d's input channels
    split (groups == 1); quantize → a Linear's / Embedding's matrix in 4-bit codes of `quantize_group` columns a
    scale; offload → every parameter of the module in host memory, computing on `device` (None: where it is).
    Splits need a process group (without one, nothing is split)."""
    # The sequeance parallel, adopted to the normalization layer
    # can be model dependant, so it is not implemented here.
    return _convert_to_sharded_module_recursive(
        module,
        embed_parallel_ids,
        row_parallel_ids,
        col_parallel_ids,
        seq_parallel_ids,
        conv_parallel_ids,
        quantize_ids=quantize_ids,
        quantize_group=quantize_group,
        offload_ids=offload_ids,
        device=device,
    )


def _convert_to_sharded_module_recursive(
    model: torch.nn.Module,
    embed_parallel_ids: list[str] = [],
    row_parallel_ids: list[str] = [],
    col_parallel_ids: list[str] = [],
    seq_parallel_ids: list[str] = [],
    conv_parallel_ids: list[str] = [],
    prefix: str = "",
    quantize_ids: list[str] = [],
    quantize_group: int = 32,
    offload_ids: list[str] = [],
    device=None,
) -> torch.nn.Module:
    expressions = dict(embed_parallel_ids=embed_parallel_ids, row_parallel_ids=row_parallel_ids,
                       col_parallel_ids=col_parallel_ids, seq_parallel_ids=seq_parallel_ids,
                       conv_parallel_ids=conv_parallel_ids)
    # Every parameter is decided before any is replaced; a parameter held in modules at any depth is replaced in each.
    specs, places, _ = _specs(model, expressions, quantize_ids, quantize_group, offload_ids)
    for key, spec in specs.items():
        module, attr = places[key][0]
        param = module._parameters[attr]
        index = _index(spec, param.shape)
        block = param.detach() if index is None else param.detach()[index]
        new = _represent(block.clone(), spec, param.shape, param.requires_grad,
                         param.device if device is None else device)
        for module, attr in places[key]:
            setattr(module, attr, new)
    return model


def _load_single_tensor_shareded(
    name: str,
    path: str,
    index,
    dtype: torch.dtype,
    device,
) -> torch.Tensor:
    # Only the block `index` names is read from the file (m00nny_utils.safetensor: csrc/utils/safetensor.h), and it
    # comes in the parameter's dtype on the device. A read does not hold the GIL: the Tasks can read at once.
    # (Imported here: the reader is part of the built library, which this module does not need to be imported.)
    from ...safetensor import Safetensor
    return Safetensor(path).read(name, index, dtype=dtype, device=device)


def _weight_files(location: str) -> dict[str, str]:
    """Where each tensor of a checkpoint folder is: the weight maps of its *.safetensors.index.json, or, without
    one, the names in each of its *.safetensors files."""
    files = {}
    for index in sorted(glob(path.join(location, "*.safetensors.index.json"))):
        with open(index) as f:
            for name, file in json.load(f)["weight_map"].items():
                files[name] = path.join(location, file)
    if not files:
        from ...safetensor import Safetensor
        for file in sorted(glob(path.join(location, "*.safetensors"))):
            for name in Safetensor(file).keys():
                files[name] = file
    if not files:
        raise FileNotFoundError(f"{location}: no *.safetensors.index.json and no *.safetensors file")
    return files


def _checkpoint_name(name: str, checkpoint_names: list[tuple[str, str]]) -> str:
    # The name a parameter has in the checkpoint: each (expression, replacement) in order, by re.sub.
    for expression, replacement in checkpoint_names:
        name = re.sub(expression, replacement, name)
    return name


def load_as_sharded_module(
    model: torch.nn.Module,
    model_name_or_path: str,
    embed_parallel_ids: list[str] = [],
    row_parallel_ids: list[str] = [],
    col_parallel_ids: list[str] = [],
    seq_parallel_ids: list[str] = [],
    conv_parallel_ids: list[str] = [],
    checkpoint_names: list[tuple[str, str]] = [],
    device=None,
    quantize_ids: list[str] = [],
    quantize_group: int = 32,
    offload_ids: list[str] = [],
    prefetch=None,
) -> torch.nn.Module:
    """The model with every parameter read from the checkpoint, held as the expressions say
    (convert_to_sharded_module): of a split parameter only the block its part holds is read, a quantized matrix
    is put in codes as it is read (its part, when split too), any other is read whole; in the parameter's dtype.

    model_name_or_path: a folder holding the checkpoint, or a Hugging Face repository, which is downloaded.
    checkpoint_names: (expression, replacement) pairs that turn a parameter's name in the model into its name in
        the checkpoint (re.sub, in order); none: the same name.
    device: where the tensors go; None: the current accelerator's device, or the CPU without one.
    offload_ids: the modules whose parameters are read into host memory and stay there, brought to `device` when
        used (Offload); prefetch: the bytes the device may hold in flight, copied ahead (None: the next tensor).
        plan_offload (parallel/placement.py) chooses both from the bytes the device can give.

    The model may be made on the meta device (MetaDeviceContext): its parameters are replaced by the ones read,
    and its buffers, which the checkpoint does not hold, are kept and moved to the device. A parameter that two
    modules share (tied) is read under its first name and set under the others."""
    if path.isdir(model_name_or_path):
        weight_location = model_name_or_path
    else:
        from huggingface_hub import snapshot_download
        weight_location = snapshot_download(repo_id=model_name_or_path)
    files = _weight_files(weight_location)
    expressions = dict(embed_parallel_ids=embed_parallel_ids, row_parallel_ids=row_parallel_ids,
                       col_parallel_ids=col_parallel_ids, seq_parallel_ids=seq_parallel_ids,
                       conv_parallel_ids=conv_parallel_ids)
    specs, places, names = _specs(model, expressions, quantize_ids, quantize_group, offload_ids)
    device = default_device() if device is None else torch.device(device)

    state_dict, tasks = {}, {}
    for key, name in names.items():
        module, attr = places[key][0]
        param = module._parameters[attr]
        checkpoint_key = _checkpoint_name(name, checkpoint_names)
        if checkpoint_key not in files:
            raise KeyError(f"{name}: the checkpoint at {weight_location} has no tensor {checkpoint_key!r} "
                           "(checkpoint_names maps the model's names to the checkpoint's)")
        task = Task(
            target=_load_single_tensor_shareded,
            kwargs={
                "name": checkpoint_key,
                "path": files[checkpoint_key],
                "index": _index(specs[key], param.shape) if key in specs else None,
                "dtype": param.dtype,
                "device": torch.device("cpu") if key in specs and specs[key].offload else device,
            }
        )
        task.start()  # a Task runs once started; join waits for it
        tasks[key] = task
    held = {}
    for key, task in tasks.items():
        block = task.join()
        module, attr = places[key][0]
        param = module._parameters[attr]
        if key in specs:
            held[key] = _represent(block, specs[key], param.shape, param.requires_grad, device)
        else:
            state_dict[names[key]] = block
    # Not strict: the tied names, the held parameters and the buffers are not in state_dict.
    model.load_state_dict(state_dict, strict=False, assign=True)
    parameters = dict(model.named_parameters())
    for key, places_of in places.items():
        new = held.get(key, parameters.get(names[key]))
        for module, attr in places_of:
            setattr(module, attr, new)
    unread = [n for n, p in model.named_parameters(remove_duplicate=False) if p.is_meta]
    if unread:
        raise RuntimeError(f"parameters left on the meta device, not read: {unread}")
    if any(spec.offload for spec in specs.values()):
        set_prefetch(device, prefetch)
    return model.to(device)


def load_transformers_as_sharded_module(
    model_name_or_path: str,
    embed_parallel_ids: list[str] = [],
    row_parallel_ids: list[str] = [],
    col_parallel_ids: list[str] = [],
    seq_parallel_ids: list[str] = [],
    conv_parallel_ids: list[str] = [],
    checkpoint_names: list[tuple[str, str]] = [],
    device=None,
    quantize_ids: list[str] = [],
    quantize_group: int = 32,
    offload_ids: list[str] = [],
    prefetch=None,
    **kwargs,
) -> torch.nn.Module:
    """The transformers model of `model_name_or_path` (AutoConfig.from_pretrained with **kwargs, then
    AutoModel.from_config), made on the meta device and loaded with its parameters held as the expressions say
    (load_as_sharded_module)."""
    from transformers import AutoConfig, AutoModel
    config = AutoConfig.from_pretrained(model_name_or_path, **kwargs)
    with MetaDeviceContext():
        model = AutoModel.from_config(config)
    return load_as_sharded_module(
        model,
        model_name_or_path,
        embed_parallel_ids,
        row_parallel_ids,
        col_parallel_ids,
        seq_parallel_ids,
        conv_parallel_ids,
        checkpoint_names=checkpoint_names,
        device=device,
        quantize_ids=quantize_ids,
        quantize_group=quantize_group,
        offload_ids=offload_ids,
        prefetch=prefetch,
    )
