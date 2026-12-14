"""One deterministic Gaussian splat implementation shared by all field views."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class GaussianSplatConfig:
    """Frozen normalized-coordinate Gaussian rasterization policy.

    Version 1 retains the original behaviour: each truncated point kernel is
    renormalized over the represented grid so its discrete mass sums to one.
    Version 2 may instead preserve the represented probability mass, so a
    boundary-clipped or external point contributes only its in-domain tail.
    A point with no represented support fails closed under either policy.
    """

    bandwidth_r_bar: float = 0.12
    bandwidth_z_bar: float = 0.12
    truncate_sigma: float = 4.0
    boundary_mode: str = "renormalize_truncated_kernel"
    kernel_normalization: str = "discrete_unit_mass"
    value_normalization: str = "divide_by_valid_density"
    epsilon: float = 1.0e-12
    version: str = "rdsbench.gaussian-splat.v1"

    def __post_init__(self) -> None:
        for name in (
            "bandwidth_r_bar",
            "bandwidth_z_bar",
            "truncate_sigma",
            "epsilon",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite positive real number")
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.value_normalization != "divide_by_valid_density":
            raise ValueError("only divide_by_valid_density is supported")
        policy = (self.version, self.boundary_mode, self.kernel_normalization)
        supported = {
            (
                "rdsbench.gaussian-splat.v1",
                "renormalize_truncated_kernel",
                "discrete_unit_mass",
            ),
            (
                "rdsbench.gaussian-splat.v2",
                "preserve_truncated_probability_mass",
                "continuous_probability_mass",
            ),
        }
        if policy not in supported:
            raise ValueError(
                "unsupported Gaussian splat policy; version, boundary_mode, and "
                "kernel_normalization must select one complete frozen policy"
            )

    @property
    def content_digest(self) -> str:
        encoded = json.dumps(
            asdict(self),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class SplatResult:
    weighted_sum: Tensor
    density: Tensor


def _validate_grid(name: str, value: Tensor) -> None:
    if value.ndim != 1 or value.numel() < 2:
        raise ValueError(f"{name} must be a one-dimensional grid with at least two points")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be floating point")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    if not torch.all(value[1:] > value[:-1]):
        raise ValueError(f"{name} must be strictly increasing")


def _validate_rms_spreads(
    value: Tensor | None,
    *,
    positions: Tensor,
    grid: Tensor,
) -> Tensor:
    if value is None:
        return grid.new_zeros((positions.shape[0], 2))
    if value.ndim != 2 or value.shape != positions.shape:
        raise ValueError("rms_spreads_rz_bar must have shape [point,2] in [R,Z] order")
    if value.device != grid.device or value.dtype != grid.dtype:
        raise ValueError("RMS spreads, positions, and grid must share dtype and device")
    if not value.is_floating_point():
        raise TypeError("rms_spreads_rz_bar must be floating point")
    if not torch.isfinite(value).all():
        raise ValueError("rms_spreads_rz_bar must be finite")
    if bool((value < 0.0).any()):
        raise ValueError("rms_spreads_rz_bar must be non-negative")
    return value


def _cell_edges(grid: Tensor) -> Tensor:
    """Return domain-clipped Voronoi cell edges for a monotone node grid."""

    midpoints = 0.5 * (grid[:-1] + grid[1:])
    return torch.cat((grid[:1], midpoints, grid[-1:]))


def _normal_probability_between(lower: Tensor, upper: Tensor) -> Tensor:
    sqrt_two = math.sqrt(2.0)
    return 0.5 * (torch.erf(upper / sqrt_two) - torch.erf(lower / sqrt_two))


def gaussian_kernels(
    grid_r_bar: Tensor,
    grid_z_bar: Tensor,
    positions_rz_bar: Tensor,
    *,
    config: GaussianSplatConfig,
    rms_spreads_rz_bar: Tensor | None = None,
) -> Tensor:
    """Return frozen-policy Gaussian kernels with shape ``[point,z,r]``.

    ``rms_spreads_rz_bar`` is an optional physical point footprint.  It is
    convolved with the configured base kernel in variance space.  Supplying
    zero spreads is therefore exactly equivalent to the base bandwidth.
    """

    _validate_grid("grid_r_bar", grid_r_bar)
    _validate_grid("grid_z_bar", grid_z_bar)
    if grid_z_bar.device != grid_r_bar.device or grid_z_bar.dtype != grid_r_bar.dtype:
        raise ValueError("grid_r_bar and grid_z_bar must share dtype and device")
    if positions_rz_bar.ndim != 2 or positions_rz_bar.shape[-1] != 2:
        raise ValueError("positions_rz_bar must have shape [point,2] in [R,Z] order")
    if positions_rz_bar.device != grid_r_bar.device:
        raise ValueError("positions and grid must share a device")
    if positions_rz_bar.dtype != grid_r_bar.dtype:
        raise TypeError("positions and grid must share a dtype")
    if not positions_rz_bar.is_floating_point():
        raise TypeError("positions_rz_bar must be floating point")
    if not torch.isfinite(positions_rz_bar).all():
        raise ValueError("positions_rz_bar must be finite")
    rms_spreads = _validate_rms_spreads(
        rms_spreads_rz_bar,
        positions=positions_rz_bar,
        grid=grid_r_bar,
    )

    point_count = int(positions_rz_bar.shape[0])
    height = int(grid_z_bar.numel())
    width = int(grid_r_bar.numel())
    if point_count == 0:
        return grid_r_bar.new_zeros((0, height, width))

    bandwidth_r = torch.sqrt(
        rms_spreads[:, 0].square() + float(config.bandwidth_r_bar) ** 2
    )
    bandwidth_z = torch.sqrt(
        rms_spreads[:, 1].square() + float(config.bandwidth_z_bar) ** 2
    )
    z_mesh, r_mesh = torch.meshgrid(grid_z_bar, grid_r_bar, indexing="ij")
    delta_r = (
        r_mesh.unsqueeze(0) - positions_rz_bar[:, 0, None, None]
    ) / bandwidth_r[:, None, None]
    delta_z = (
        z_mesh.unsqueeze(0) - positions_rz_bar[:, 1, None, None]
    ) / bandwidth_z[:, None, None]
    radius_sq = delta_r.square() + delta_z.square()
    support = radius_sq <= float(config.truncate_sigma * config.truncate_sigma)

    if config.version == "rdsbench.gaussian-splat.v1":
        raw = torch.exp(-0.5 * radius_sq).masked_fill(~support, 0.0)
    else:
        r_edges = _cell_edges(grid_r_bar)
        z_edges = _cell_edges(grid_z_bar)
        r_lower = (
            r_edges[:-1].unsqueeze(0) - positions_rz_bar[:, 0, None]
        ) / bandwidth_r[:, None]
        r_upper = (
            r_edges[1:].unsqueeze(0) - positions_rz_bar[:, 0, None]
        ) / bandwidth_r[:, None]
        z_lower = (
            z_edges[:-1].unsqueeze(0) - positions_rz_bar[:, 1, None]
        ) / bandwidth_z[:, None]
        z_upper = (
            z_edges[1:].unsqueeze(0) - positions_rz_bar[:, 1, None]
        ) / bandwidth_z[:, None]
        r_probability = _normal_probability_between(r_lower, r_upper).clamp_min(0.0)
        z_probability = _normal_probability_between(z_lower, z_upper).clamp_min(0.0)
        raw = (z_probability[:, :, None] * r_probability[:, None, :]).masked_fill(
            ~support,
            0.0,
        )
    mass = raw.sum(dim=(-2, -1), keepdim=True)
    unsupported = mass.reshape(point_count) <= float(config.epsilon)
    if bool(unsupported.any()):
        indices = unsupported.nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(
            "Gaussian point has no support on the frozen grid under the configured "
            f"truncation: indices={indices}"
        )
    if config.boundary_mode == "renormalize_truncated_kernel":
        return raw / mass
    return raw


def gaussian_splat(
    grid_r_bar: Tensor,
    grid_z_bar: Tensor,
    positions_rz_bar: Tensor,
    weights: Tensor,
    *,
    config: GaussianSplatConfig,
    rms_spreads_rz_bar: Tensor | None = None,
) -> Tensor:
    """Splat scalar weights under the selected boundary-mass policy."""

    kernels = gaussian_kernels(
        grid_r_bar,
        grid_z_bar,
        positions_rz_bar,
        config=config,
        rms_spreads_rz_bar=rms_spreads_rz_bar,
    )
    if weights.ndim != 1 or weights.shape[0] != positions_rz_bar.shape[0]:
        raise ValueError("weights must have shape [point]")
    if weights.device != grid_r_bar.device or weights.dtype != grid_r_bar.dtype:
        raise ValueError("weights and grid must share dtype and device")
    if not torch.isfinite(weights).all():
        raise ValueError("weights must be finite")
    return (kernels * weights[:, None, None]).sum(dim=0)


def gaussian_value_and_density(
    grid_r_bar: Tensor,
    grid_z_bar: Tensor,
    positions_rz_bar: Tensor,
    values: Tensor,
    active: Tensor,
    *,
    config: GaussianSplatConfig,
    rms_spreads_rz_bar: Tensor | None = None,
) -> SplatResult:
    """Return a local value average and its active-point density.

    The average is exactly zero where density is zero.  ``active`` is numeric
    (normally zero/one) rather than a padding mask; callers retain physical mask
    channels independently.
    """

    if values.ndim != 1 or active.ndim != 1:
        raise ValueError("values and active must have shape [point]")
    if values.shape != active.shape or values.shape[0] != positions_rz_bar.shape[0]:
        raise ValueError("values, active, and positions must align")
    density = gaussian_splat(
        grid_r_bar,
        grid_z_bar,
        positions_rz_bar,
        active,
        config=config,
        rms_spreads_rz_bar=rms_spreads_rz_bar,
    )
    numerator = gaussian_splat(
        grid_r_bar,
        grid_z_bar,
        positions_rz_bar,
        active * values,
        config=config,
        rms_spreads_rz_bar=rms_spreads_rz_bar,
    )
    average = torch.where(
        density > float(config.epsilon),
        numerator / density.clamp_min(float(config.epsilon)),
        torch.zeros_like(numerator),
    )
    return SplatResult(weighted_sum=average, density=density)


__all__ = [
    "GaussianSplatConfig",
    "SplatResult",
    "gaussian_kernels",
    "gaussian_splat",
    "gaussian_value_and_density",
]
