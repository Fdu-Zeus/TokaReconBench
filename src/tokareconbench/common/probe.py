"""Differentiable magnetic-probe observations on the physical native grid.

For total psi in Wb/rad and R/Z in metres, BR=-psi_Z/R and BZ=psi_R/R.
We interpolate those fields to usable probes; flux loops are not this loss.
Only complete central-difference crosses at all four interpolation corners
are accepted. No extrapolation, fitted sign, or target-derived observations.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rdsbench.views.schema import SensorType


@dataclass(frozen=True)
class ProbePlan:
    grid_shape: tuple
    sensor_indices: tuple
    gather_indices: tuple
    coefficients: tuple


def _physical_frame(frame):
    return getattr(frame, "physical", frame)


def _affine(axis, geometry_axis):
    geometry_axis = np.asarray(geometry_axis, dtype=float)
    if geometry_axis.shape != axis.shape or not np.isfinite(geometry_axis).all():
        raise ValueError("probe geometry axes must match physical R/Z")
    length = (axis[-1] - axis[0]) / (geometry_axis[-1] - geometry_axis[0])
    center = axis[0] - length * geometry_axis[0]
    if not np.isfinite(length) or length <= 0 or not np.allclose(
            center + length * geometry_axis, axis, rtol=1e-7, atol=1e-9):
        raise ValueError("probe geometry axes must be affine physical coordinates")
    return center, length


@lru_cache(maxsize=64)
def _cached_plan(r, z, r_bar, z_bar, mask_bytes, sensors):
    r, z = np.asarray(r), np.asarray(z)
    if min(len(r), len(z)) < 4 or not all(
            np.isfinite(a).all() and (np.diff(a) > 0).all() for a in (r, z)):
        raise ValueError("probe differences need finite increasing R/Z with at least four nodes")
    cr, lr = _affine(r, r_bar)
    cz, lz = _affine(z, z_bar)
    mask = np.frombuffer(mask_bytes, dtype=bool).reshape(len(z), len(r))
    mask = mask & (r[None, :] > 0)
    support = np.zeros_like(mask)
    support[1:-1, 1:-1] = (mask[1:-1, 1:-1] & mask[1:-1, :-2]
        & mask[1:-1, 2:] & mask[:-2, 1:-1] & mask[2:, 1:-1])
    ids, indices, coefficients = [], [], []

    def fd(axis, k):
        left, right = axis[k] - axis[k - 1], axis[k + 1] - axis[k]
        return np.asarray((-right / (left * (left + right)),
                           (right - left) / (left * right),
                           left / (right * (left + right))))

    for n, sr_bar, sz_bar, direction_cos, direction_sin in sensors:
        sr, sz = cr + lr * sr_bar, cz + lz * sz_bar
        j = int(np.searchsorted(r, sr, side="right")) - 1
        i = int(np.searchsorted(z, sz, side="right")) - 1
        if not (0 <= i < len(z) - 1 and 0 <= j < len(r) - 1):
            continue
        if not support[i:i + 2, j:j + 2].all():
            continue
        wr, wz = (sr - r[j]) / (r[j + 1] - r[j]), (sz - z[i]) / (z[i + 1] - z[i])
        weights = ((1 - wz) * (1 - wr), (1 - wz) * wr, wz * (1 - wr), wz * wr)
        ix, co = [], []
        for (ii, jj), weight in zip(((i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)), weights):
            ix.extend((ii * len(r) + jj - 1, ii * len(r) + jj, ii * len(r) + jj + 1,
                       (ii - 1) * len(r) + jj, ii * len(r) + jj, (ii + 1) * len(r) + jj))
            co.extend(weight * direction_sin * fd(r, jj) / r[jj])
            co.extend(-weight * direction_cos * fd(z, ii) / r[jj])
        ids.append(n)
        indices.append(tuple(ix))
        coefficients.append(tuple(map(float, co)))
    return ProbePlan((len(z), len(r)), tuple(ids), tuple(indices), tuple(coefficients))


def build_probe_plan(frame):
    """Freeze usable physical probes, caching identical geometry/mask layouts.

    Sensor locations are recovered from the original physical frame's affine
    geometry axes. They are never interpreted as universal [-1,1] coordinates
    or taken from the cross-device model views. Values are not cached, so
    augmentation and record-specific measurements remain effective.
    """
    frame = _physical_frame(frame)
    sensors = tuple((i, s.r_bar, s.z_bar, s.direction_cos, s.direction_sin)
        for i, s in enumerate(frame.sample.sensors)
        if s.sensor_type == SensorType.MAGNETIC_PROBE
        and s.installed and s.valid and s.orientation_valid)
    plan = _cached_plan(tuple(frame.r), tuple(frame.z), tuple(frame.geometry.r_bar),
        tuple(frame.geometry.z_bar), np.asarray(frame.sample.target_mask, dtype=bool).tobytes(), sensors)
    if not plan.sensor_indices:
        raise ValueError(f"no valid physical probe support: {frame.record.get('sample_id', '<unknown>')}")
    return plan


def numpy_forward(psi, plan):
    """Map physical psi [...,Z,R] to magnetic observations [...,P] in tesla."""
    psi = np.asarray(psi)
    if psi.shape[-2:] != plan.grid_shape:
        raise ValueError("probe psi shape does not match the frozen grid")
    values = psi.reshape(*psi.shape[:-2], -1)[..., np.asarray(plan.gather_indices)]
    # Subtract a shared stencil value before multiplying: exact gauge
    # cancellation also avoids multiplying a large constant psi offset.
    return ((values - values[..., :1]) * np.asarray(plan.coefficients)).sum(-1)


_DEVICE_PLANS = OrderedDict()


def _device_plan(plan, prediction):
    import torch
    key = (id(plan), str(prediction.device), prediction.dtype)
    cached = _DEVICE_PLANS.get(key)
    if cached is not None and cached[0] is plan:
        _DEVICE_PLANS.move_to_end(key)
        return cached[1:]
    indices = torch.tensor(plan.gather_indices, dtype=torch.long, device=prediction.device)
    coefficients = torch.tensor(plan.coefficients, dtype=prediction.dtype, device=prediction.device)
    _DEVICE_PLANS[key] = (plan, indices, coefficients)
    if len(_DEVICE_PLANS) > 64:
        _DEVICE_PLANS.popitem(last=False)
    return indices, coefficients


def _scalars(value, prediction, name):
    import torch
    if not torch.is_tensor(value) or value.device.type == "cpu":
        numeric = np.asarray(value)
        if not (np.isfinite(numeric).all() and (numeric > 0).all()):
            raise ValueError(f"probe {name} must be a positive frozen physical scale")
    tensor = torch.as_tensor(value, dtype=prediction.dtype, device=prediction.device)
    if tensor.numel() not in (1, len(prediction)):
        raise ValueError(f"probe {name} must be scalar or one scalar per record")
    return tensor.reshape(-1).expand(len(prediction))


def probe_loss(prediction, frames, *, psi_scale, scale, plans=None):
    """Return per-record mean probe pseudo-Huber losses for normalized psi.

    ``psi_scale`` is the physical slope of inverse_psi (including device flux
    scaling). Its additive offset cancels. ``scale`` is a fixed positive
    training-side magnetic scale in tesla; no statistics are fitted here.
    ``frames`` may contain PhysicalFrame or PreparedFrame objects. Optional
    plans, aligned with frames, avoid rebuilding cache keys in the hot path.
    Original frame sensor values must be physical tesla, not model features.
    All usable probes receive equal weight; no unprovided family is invented.
    """
    import torch
    if prediction.ndim != 3 or len(frames) != len(prediction):
        raise ValueError("probe prediction must be [B,Z,R] with one frame per record")
    frames = [_physical_frame(frame) for frame in frames]
    plans = [build_probe_plan(frame) for frame in frames] if plans is None else list(plans)
    if len(plans) != len(frames):
        raise ValueError("probe plans must align with frames")
    slopes, scales = _scalars(psi_scale, prediction, "psi_scale"), _scalars(scale, prediction, "scale")
    groups = {}
    for i, (frame, plan) in enumerate(zip(frames, plans)):
        if not plan.sensor_indices:
            raise ValueError(f"no valid physical probe support: {frame.record.get('sample_id', '<unknown>')}")
        if tuple(prediction.shape[-2:]) != plan.grid_shape:
            raise ValueError("probe prediction shape does not match the frozen grid")
        groups.setdefault(id(plan), (plan, []))[1].append(i)
    result = prediction.new_zeros(len(prediction))
    for plan, rows in groups.values():
        batch = torch.tensor(rows, dtype=torch.long, device=prediction.device)
        indices, coefficients = _device_plan(plan, prediction)
        values = prediction.index_select(0, batch).flatten(1)[:, indices]
        observed = ((values - values[..., :1]) * coefficients).sum(-1) * slopes[batch, None]
        measured = torch.tensor([[frames[i].sample.sensors[j].value for j in plan.sensor_indices]
                                 for i in rows], dtype=prediction.dtype, device=prediction.device)
        residual = (observed - measured) / scales[batch, None]
        penalty = (torch.sqrt(1 + residual.square()) - 1).mean(-1)
        result = result.index_copy(0, batch, penalty)
    return result


__all__ = ["ProbePlan", "build_probe_plan", "numpy_forward", "probe_loss"]
