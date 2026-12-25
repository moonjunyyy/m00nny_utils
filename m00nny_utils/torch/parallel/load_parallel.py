import re
import json
from glob import glob
from os import path

import torch
from ...system.log import Log
from ...system.task_pool import Task
from .info import MultiprocessDeviceInfo, TensorParallelInfo  # noqa: F401 (the records the runtime passes)
from .meta_device_context import MetaDeviceContext
from .sharded_modules import (
    ShardedEmbedding,
    ShardedLinear,
    ShardedConv1D,
    ShardedConv2D
)

log = Log(name="load_parallel")

# The modules that hold a part of their tensors: each says which part (shard_of).
SHARDED_MODULES = (ShardedEmbedding, ShardedLinear, ShardedConv1D, ShardedConv2D)

# The expressions are parameters: each is matched (re.match) against the dotted name of a module, the name it
# has in the model (layers.0.self_attn.q_proj). They are the fields of TensorParallelInfo, by the same names,
# so a record passes as **dataclasses.asdict(info).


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


def convert_to_sharded_module(
    module: torch.nn.Module,
    embed_parallel_ids: list[str] = [],
    row_parallel_ids: list[str] = [],
    col_parallel_ids: list[str] = [],
    seq_parallel_ids: list[str] = [],
    conv_parallel_ids: list[str] = [],
) -> torch.nn.Module:
    """The module, with every submodule at any depth whose name an expression matches replaced by its sharded
    module: embed → ShardedEmbedding, row → ShardedLinear(row_parallel=True), col → ShardedLinear(row_parallel=
    False), conv → ShardedConv1D / ShardedConv2D."""
    # The sequeance parallel, adopted to the normalization layer
    # can be model dependant, so it is not implemented here.
    return _convert_to_sharded_module_recursive(
        module,
        embed_parallel_ids,
        row_parallel_ids,
        col_parallel_ids,
        seq_parallel_ids,
        conv_parallel_ids,
    )


def _check_replaceable(name: str, module: torch.nn.Module, base: type) -> None:
    # The sharded module stands in for `base` itself. A subclass with a forward of its own (Gemma 4's scaled
    # embedding multiplies after the lookup) would lose it: refused, rather than giving another output.
    if type(module).forward is not base.forward:
        raise TypeError(f"{name}: {type(module).__name__} has a forward of its own; replacing it by the sharded "
                        f"{base.__name__} would drop it")


def _convert_to_sharded_module_recursive(
    model: torch.nn.Module,
    embed_parallel_ids: list[str] = [],
    row_parallel_ids: list[str] = [],
    col_parallel_ids: list[str] = [],
    seq_parallel_ids: list[str] = [],
    conv_parallel_ids: list[str] = [],
    prefix: str = "",
) -> torch.nn.Module:
    # The modules are listed before any is replaced: the walk does not go into a module it has just put in.
    for module_name, module in list(model.named_modules()):
        if (
            any(re.match(_expression, module_name,)
                for _expression in embed_parallel_ids) and
            isinstance(module, torch.nn.Embedding)
        ):
            _check_replaceable(module_name, module, torch.nn.Embedding)
            _set_module(
                module_name,
                model,
                ShardedEmbedding(module),
            )
        elif (
            any(re.match(_expression, module_name,)
                for _expression in row_parallel_ids) and
            isinstance(module, torch.nn.Linear)
        ):
            _check_replaceable(module_name, module, torch.nn.Linear)
            _set_module(
                module_name,
                model,
                ShardedLinear(module, row_parallel=True),
            )
        elif (
            any(re.match(_expression, module_name,)
                for _expression in col_parallel_ids) and
            isinstance(module, torch.nn.Linear)
        ):
            _check_replaceable(module_name, module, torch.nn.Linear)
            _set_module(
                module_name,
                model,
                ShardedLinear(module, row_parallel=False),
            )
        elif (
            any(re.match(_expression, module_name,)
                for _expression in conv_parallel_ids) and
            isinstance(module, torch.nn.Conv1d)
        ):
            _check_replaceable(module_name, module, torch.nn.Conv1d)
            _set_module(
                module_name,
                model,
                ShardedConv1D(module),
            )
        elif (
            any(re.match(_expression, module_name,)
                for _expression in conv_parallel_ids) and
            isinstance(module, torch.nn.Conv2d)
        ):
            _check_replaceable(module_name, module, torch.nn.Conv2d)
            _set_module(
                module_name,
                model,
                ShardedConv2D(module),
            )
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
) -> torch.nn.Module:
    """The model with the modules the expressions name sharded (convert_to_sharded_module) and every parameter
    read from the checkpoint: of a sharded module the block it holds (shard_of), of any other the whole tensor,
    in the parameter's dtype.

    model_name_or_path: a folder holding the checkpoint, or a Hugging Face repository, which is downloaded.
    checkpoint_names: (expression, replacement) pairs that turn a parameter's name in the model into its name in
        the checkpoint (re.sub, in order); none: the same name.
    device: where the tensors go; None: the current CUDA device, or the CPU without one.

    The model may be made on the meta device (MetaDeviceContext): its parameters are replaced by the ones read,
    and its buffers, which the checkpoint does not hold, are kept and moved to the device. A parameter that two
    modules share (tied) is read under its first name and set under the others."""
    if path.isdir(model_name_or_path):
        weight_location = model_name_or_path
    else:
        from huggingface_hub import snapshot_download
        weight_location = snapshot_download(repo_id=model_name_or_path)
    files = _weight_files(weight_location)
    model = convert_to_sharded_module(
        model,
        embed_parallel_ids,
        row_parallel_ids,
        col_parallel_ids,
        seq_parallel_ids,
        conv_parallel_ids,
    )
    if device is None:
        device = (torch.device("cuda", torch.cuda.current_device())
                  if torch.cuda.is_available() else torch.device("cpu"))

    state_dict, first_name, tied = {}, {}, []
    for module_name, module in model.named_modules():
        for attr, param in module.named_parameters(recurse=False):
            name = f"{module_name}.{attr}" if module_name else attr
            if id(param) in first_name:
                tied.append((module, attr, first_name[id(param)]))
                continue
            first_name[id(param)] = name
            key = _checkpoint_name(name, checkpoint_names)
            if key not in files:
                raise KeyError(f"{name}: the checkpoint at {weight_location} has no tensor {key!r} "
                               "(checkpoint_names maps the model's names to the checkpoint's)")
            task = Task(
                target=_load_single_tensor_shareded,
                kwargs={
                    "name": key,
                    "path": files[key],
                    "index": module.shard_of(attr) if isinstance(module, SHARDED_MODULES) else None,
                    "dtype": param.dtype,
                    "device": device,
                }
            )
            task.start()  # a Task runs once started; join waits for it
            state_dict[name] = task
    for k, v in state_dict.items():
        state_dict[k] = v.join()
    # Not strict: the tied names and the buffers are not in state_dict.
    model.load_state_dict(state_dict, strict=False, assign=True)
    parameters = dict(model.named_parameters())
    for module, attr, name in tied:
        setattr(module, attr, parameters[name])
    unread = [n for n, p in model.named_parameters(remove_duplicate=False) if p.is_meta]
    if unread:
        raise RuntimeError(f"parameters left on the meta device, not read: {unread}")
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
    **kwargs,
) -> torch.nn.Module:
    """The transformers model of `model_name_or_path` (AutoConfig.from_pretrained with **kwargs, then
    AutoModel.from_config), made on the meta device and loaded sharded (load_as_sharded_module)."""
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
    )
