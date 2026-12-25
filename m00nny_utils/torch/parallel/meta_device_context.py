import torch
from ...system.log import Log

log = Log(name="meta_device_context")


class MetaDeviceContext:
    def __enter__(self):
        self.original_register_parameter = torch.nn.Module.register_parameter

        def register_parameter_meta(module, name, param):
            # One already on the meta device is registered as it is, so that a parameter set under a second
            # name (tied weights) stays the same object.
            if param is not None and not param.is_meta:
                param = torch.nn.Parameter(
                    param.to(device="meta"),
                    requires_grad=param.requires_grad,)

            self.original_register_parameter(module, name, param)
        torch.nn.Module.register_parameter = register_parameter_meta
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        torch.nn.Module.register_parameter = self.original_register_parameter
