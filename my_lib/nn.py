import os
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


def convert_to_ntk(model: nn.Module, *, std_w: float = 1.0, std_b: float = 1.0) -> nn.Module:
    """
    Clone `model` and convert every `nn.Linear` and `nn.Conv2d` layer to NTK parameterisation.

    Parameters
    ----------
    model   : nn.Module
        The network to clone and rescale.
    std_w   : float
        The *standard deviation* used when the weights were originally
        initialised (σ_w).  It sets the weight-scaling factor σ_w/√fan_in.
        For Linear layers: fan_in = in_features
        For Conv2d layers: fan_in = in_channels * kernel_height * kernel_width
        This value is applied globally to all layers with weights.
    std_b   : float
        The *standard deviation* used when the biases were originally
        initialised (σ_b).  It is the bias-scaling factor.
        This value is applied globally to all layers with biases.

    Returns
    -------
    nn.Module
        A **new** model; the source model is untouched.
        
    Notes
    -----
    The conversion is function-preserving: the network output remains unchanged
    but the Jacobian follows NTK scaling, which is useful for theoretical analysis
    and understanding infinite-width behavior.
    """

    class NTKLinear(nn.Module):
        """
        Drop-in replacement for `nn.Linear` that:
        • stores parameters divided by their NTK scale, then
        • multiplies outputs by the same scale during the forward pass,
          so the network's function value is unchanged but its Jacobian
          follows NTK scaling.
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            weight_scale: float,
            bias_scale: float | None,
            bias: bool = True,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight_scale = weight_scale
            self.bias_scale = bias_scale

            # Parameters live *in NTK units* (i.e. divided by their scale)
            self.weight = nn.Parameter(torch.empty(out_features, in_features))
            if bias:
                self.bias = nn.Parameter(torch.empty(out_features))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Weight contribution, re-scaled
            out = F.linear(x, self.weight, None) * self.weight_scale
            # Bias contribution (separate scale)
            if self.bias is not None and self.bias_scale is not None:
                out = out + self.bias * self.bias_scale
            return out

    class NTKConv2d(nn.Module):
        """
        Drop-in replacement for `nn.Conv2d` that:
        • stores parameters divided by their NTK scale, then
        • multiplies outputs by the same scale during the forward pass,
          so the network's function value is unchanged but its Jacobian
          follows NTK scaling.
        
        Note: Only supports padding_mode='zeros' (the default).
        """

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            weight_scale: float = 1.0,
            bias_scale: float | None = None,
            bias: bool = True,
        ):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
            self.stride = stride if isinstance(stride, tuple) else (stride, stride)
            self.padding = padding if isinstance(padding, tuple) else (padding, padding)
            self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
            self.groups = groups
            self.weight_scale = weight_scale
            self.bias_scale = bias_scale

            # Parameters live *in NTK units* (i.e. divided by their scale)
            self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
            if bias:
                self.bias = nn.Parameter(torch.empty(out_channels))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Weight contribution, re-scaled
            out = F.conv2d(x, self.weight, None, self.stride, self.padding, self.dilation, self.groups) * self.weight_scale
            # Bias contribution (separate scale)
            if self.bias is not None and self.bias_scale is not None:
                out = out + self.bias.view(1, -1, 1, 1) * self.bias_scale
            return out

    # ------------------------------------------------------------------ #
    new_model = copy.deepcopy(model)            # original stays intact
    
    # Preserve device and training mode
    device = next(model.parameters()).device
    training_mode = model.training

    def _convert(module: nn.Module) -> None:
        """Recursively replace Linear and Conv2d sub-modules with NTK equivalents."""
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                in_f, out_f = child.in_features, child.out_features

                # Scaling factors required by NTK theory
                w_scale = std_w / math.sqrt(in_f)
                b_scale = std_b if child.bias is not None else None

                ntk_layer = NTKLinear(
                    in_features=in_f,
                    out_features=out_f,
                    weight_scale=w_scale,
                    bias_scale=b_scale,
                    bias=(child.bias is not None),
                )

                # Copy existing parameters but divide by their scale
                with torch.no_grad():
                    ntk_layer.weight.copy_(child.weight / w_scale)
                    if child.bias is not None and b_scale is not None:
                        if b_scale == 0:
                            raise ValueError(
                                "std_b is zero – cannot rescale bias (division by 0)."
                            )
                        ntk_layer.bias.copy_(child.bias / b_scale)

                setattr(module, name, ntk_layer)
                print(
                    f"[NTK] Converted Linear '{name}' "
                    f"({in_f}→{out_f})  "
                    f"weight_scale={w_scale:.4g}  "
                    f"bias_scale={b_scale if b_scale else 'N/A'}"
                )

            elif isinstance(child, nn.Conv2d):
                # Skip Conv2d layers with non-zero padding modes
                if child.padding_mode != 'zeros':
                    print(
                        f"[SKIP] Conv2d '{name}' has padding_mode='{child.padding_mode}' "
                        "(only 'zeros' is supported)"
                    )
                    continue
                
                in_c, out_c = child.in_channels, child.out_channels
                kernel_size = child.kernel_size
                stride = child.stride
                padding = child.padding
                dilation = child.dilation
                groups = child.groups

                # For Conv2d, fan_in = in_channels * kernel_height * kernel_width
                fan_in = in_c * kernel_size[0] * kernel_size[1]
                
                # Scaling factors required by NTK theory
                w_scale = std_w / math.sqrt(fan_in)
                b_scale = std_b if child.bias is not None else None

                ntk_layer = NTKConv2d(
                    in_channels=in_c,
                    out_channels=out_c,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                    weight_scale=w_scale,
                    bias_scale=b_scale,
                    bias=(child.bias is not None),
                )

                # Copy existing parameters but divide by their scale
                with torch.no_grad():
                    ntk_layer.weight.copy_(child.weight / w_scale)
                    if child.bias is not None and b_scale is not None:
                        if b_scale == 0:
                            raise ValueError(
                                "std_b is zero – cannot rescale bias (division by 0)."
                            )
                        ntk_layer.bias.copy_(child.bias / b_scale)

                setattr(module, name, ntk_layer)
                print(
                    f"[NTK] Converted Conv2d '{name}' "
                    f"({in_c}→{out_c}, k={kernel_size})  "
                    f"fan_in={fan_in}  "
                    f"weight_scale={w_scale:.4g}  "
                    f"bias_scale={b_scale if b_scale else 'N/A'}"
                )

            elif isinstance(child, nn.BatchNorm2d):
                # BatchNorm2d layers don't need NTK conversion and have no children
                # No recursion needed since BatchNorm2d is a leaf module
                print(f"[OK] BatchNorm2d '{name}' (no conversion needed)")

            else:
                _convert(child)
                # After recursion, check if this sub-module itself still has
                # trainable params that *weren't* converted.
                has_trainable = any(
                    p.requires_grad for p in child.parameters(recurse=False)
                )
                if has_trainable:
                    print(
                        f"[SKIP] Layer '{name}' ({child.__class__.__name__}) "
                        "has trainable parameters and was not converted."
                    )

    _convert(new_model)
    
    # Ensure converted model is on same device and in same mode as original
    new_model = new_model.to(device)
    new_model.train(training_mode)
    
    return new_model
