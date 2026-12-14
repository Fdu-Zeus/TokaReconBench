"""Small clean-room primitives shared by local model implementations."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn


def make_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    hidden_layers: int,
    layer_norm: bool = False,
) -> nn.Sequential:
    if input_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
        raise ValueError("MLP dimensions must be positive")
    if hidden_layers < 1:
        raise ValueError("hidden_layers must be at least one")
    modules: list[nn.Module] = []
    in_features = input_dim
    for _ in range(hidden_layers):
        modules.append(nn.Linear(in_features, hidden_dim))
        if layer_norm:
            modules.append(nn.LayerNorm(hidden_dim))
        modules.append(nn.SiLU())
        in_features = hidden_dim
    modules.append(nn.Linear(in_features, output_dim))
    return nn.Sequential(*modules)


def reset_linear_layers(module: nn.Module, *, seed: int) -> None:
    """Apply deterministic Xavier initialization without changing global RNG."""

    generators: dict[torch.device, torch.Generator] = {}
    for child in module.modules():
        if isinstance(child, nn.Linear):
            device = child.weight.device
            generator = generators.get(device)
            if generator is None:
                generator = torch.Generator(device=device)
                generator.manual_seed(seed)
                generators[device] = generator
            nn.init.xavier_uniform_(child.weight, generator=generator)
            if child.bias is not None:
                nn.init.zeros_(child.bias)


def masked_mean_max_sum(values: Tensor, padding_mask: Tensor) -> Tensor:
    """Concatenate padding-invariant mean, max, and sum set statistics.

    ``padding_mask=True`` marks excluded padding.  Rows containing no active
    token return finite all-zero statistics.
    """

    if values.ndim != 3 or padding_mask.ndim != 2:
        raise ValueError("values must be [B,N,D] and padding_mask [B,N]")
    if tuple(values.shape[:2]) != tuple(padding_mask.shape):
        raise ValueError("values and padding_mask must align")
    if padding_mask.dtype is not torch.bool:
        raise TypeError("padding_mask must use torch.bool")
    if not values.is_floating_point():
        raise TypeError("values must be floating point")
    active = (~padding_mask).unsqueeze(-1)
    active_values = values.masked_fill(~active, 0.0)
    count = active.sum(dim=1).clamp_min(1).to(values.dtype)
    mean = active_values.sum(dim=1) / count
    total = active_values.sum(dim=1)
    floor = torch.finfo(values.dtype).min
    maximum = values.masked_fill(~active, floor).amax(dim=1)
    empty = active.sum(dim=1).eq(0)
    maximum = torch.where(empty, torch.zeros_like(maximum), maximum)
    return torch.cat((mean, maximum, total), dim=-1)


def iter_parameter_devices(module: nn.Module) -> Iterable[torch.device]:
    return (parameter.device for parameter in module.parameters())
