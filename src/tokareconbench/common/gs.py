"""Physical Grad--Shafranov operator, supervised loss, and equation residual.

All derivatives use native physical R/Z in metres and psi in Wb/rad:
``D psi = psi_RR - psi_R/R + psi_ZZ = -mu0 * R * j_phi``.
Operator supervision compares D(prediction) with D(reference). An equation
residual instead requires an independently supplied, collocated physical RHS;
these are separate endpoints and neither treats an absent source as vacuum.
"""
from __future__ import annotations

import math

import numpy as np

from rdsbench.evaluation import ref_metrics as numeric

MU0 = 4e-7 * math.pi
EPSILON = 1e-12


def _operator(field, r, z, mask, xp):
    """Backend-neutral nonuniform three-point derivatives, [B,Z,R] input."""
    valid = mask & (r[:, None, :] > 0)
    support = (valid[:, 1:-1, 1:-1] & valid[:, 1:-1, :-2]
               & valid[:, 1:-1, 2:] & valid[:, :-2, 1:-1]
               & valid[:, 2:, 1:-1])
    f = xp.where(valid, field, 0.)
    center = f[:, 1:-1, 1:-1]
    rl = (r[:, 1:-1] - r[:, :-2])[:, None, :]
    rr = (r[:, 2:] - r[:, 1:-1])[:, None, :]
    zl = (z[:, 1:-1] - z[:, :-2])[:, :, None]
    zr = (z[:, 2:] - z[:, 1:-1])[:, :, None]
    dr_left = (center - f[:, 1:-1, :-2]) / rl
    dr_right = (f[:, 1:-1, 2:] - center) / rr
    dr = (rr * dr_left + rl * dr_right) / (rl + rr)
    drr = 2 * (dr_right - dr_left) / (rl + rr)
    dzz = 2 * ((f[:, 2:, 1:-1] - center) / zr
               - (center - f[:, :-2, 1:-1]) / zl) / (zl + zr)
    radius = r[:, None, 1:-1]
    result = drr - dr / xp.where(radius > 0, radius, 1.) + dzz
    return xp.where(support, result, 0.), support


def gs_operator(field, r, z, mask):
    """Differentiable D_h(field) and five-point support, both [B,Z-2,R-2].

    Axes have shape [N], [1,N], or [B,N]. Coordinate monotonicity and finite
    values belong to the frame-loading contract; this hot path does not copy
    tensors to the CPU or synchronize the GPU for repeated value checks.
    Every stencil node must be valid and have positive R. Masked padding is
    removed before differencing, so its NaNs do not contaminate gradients.
    """
    import torch
    if field.ndim != 3 or mask.shape != field.shape:
        raise ValueError("GS field and mask must have identical [B,Z,R] shapes")
    if min(field.shape[-2:]) < 3:
        raise ValueError("GS differences need at least three nodes per axis")
    axes = []
    for value, size in ((r, field.shape[-1]), (z, field.shape[-2])):
        axis = torch.as_tensor(value, dtype=field.dtype, device=field.device)
        if axis.ndim == 1:
            axis = axis[None]
        if axis.ndim != 2 or axis.shape[-1] != size or axis.shape[0] not in (1, field.shape[0]):
            raise ValueError("GS physical axes must match the field dimensions")
        axes.append(axis)
    return _operator(field, *axes, mask.bool(), torch)


def _record_scalar(value, field):
    import torch
    value = torch.as_tensor(value, dtype=field.dtype, device=field.device)
    if value.ndim == 0:
        return value
    if value.numel() not in (1, field.shape[0]):
        raise ValueError("GS scales must be scalar or one scalar per record")
    return value.reshape(-1, 1, 1)


def gs_loss(prediction, target, mask, *, r, z, psi_scale, scale,
            mode, rhs=None, plasma_mask=None):
    """Return per-record pseudo-Huber penalties in a frozen physical scale.

    ``operator`` uses D_h(prediction-target)*psi_scale. ``equation`` uses
    D_h(prediction)*psi_scale-rhs only at explicit plasma-mask centres.
    psi_scale is the slope of inverse_psi, including any device flux scale;
    its spatially constant offset cancels. ``scale`` is a positive, fixed
    training-side quantity in tesla, never fitted from evaluation records.
    Empty support yields a nonfinite loss instead of an artificial zero.
    """
    import torch
    if mode not in ("operator", "equation"):
        raise ValueError("GS mode must be operator or equation")
    if prediction.shape != target.shape:
        raise ValueError("GS prediction and target shapes differ")
    # Python/CPU scale checks are cheap; GPU tensors are validated by the
    # caller when frozen, avoiding a device synchronization on every update.
    if not torch.is_tensor(scale) or scale.device.type == "cpu":
        value = np.asarray(scale)
        if not (np.isfinite(value).all() and (value > 0).all()):
            raise ValueError("GS scale must be a positive frozen training-side scale")
    field = prediction - target if mode == "operator" else prediction
    values, support = gs_operator(field, r, z, mask)
    values = values * _record_scalar(psi_scale, values)
    if mode == "equation":
        if rhs is None or plasma_mask is None:
            raise ValueError("GS equation loss requires physical rhs and plasma_mask")
        source = torch.as_tensor(rhs, dtype=prediction.dtype, device=prediction.device)
        plasma = torch.as_tensor(plasma_mask, dtype=torch.bool, device=prediction.device)
        if source.ndim == 2:
            source = source[None]
        if plasma.ndim == 2:
            plasma = plasma[None]
        for item in (source, plasma):
            if item.ndim != 3 or item.shape[-2:] != prediction.shape[-2:] or item.shape[0] not in (1, len(prediction)):
                raise ValueError("GS rhs and plasma_mask must use the native [B,Z,R] grid")
        support = support & plasma[:, 1:-1, 1:-1]
        values = values - torch.where(support, source[:, 1:-1, 1:-1], 0.)
    # Mask before the nonlinear penalty: NaNs outside plasma must not enter
    # its derivative and turn an otherwise valid backward pass into NaNs.
    residual = torch.where(support, values, 0.) / _record_scalar(scale, values)
    penalty = torch.sqrt(1 + residual.square()) - 1
    return penalty.sum((1, 2)) / support.sum((1, 2))


def physical_source(frame):
    """Read an explicit collocated physical RHS and plasma mask from a frame.

    ``metric_metadata['gs']`` must contain ``rhs``/``rhs_units='T'`` OR
    ``j_phi``/``j_phi_units='A/m^2'``, plus ``plasma_mask`` and nonempty
    ``provenance``. Native arrays have exact shape [Z,R]; staggered current
    grids need an explicitly documented conversion before this interface.
    Invalid/missing input raises ValueError. No target-derived RHS is fitted.
    """
    source = (frame.metric_metadata or {}).get("gs")
    if not isinstance(source, dict):
        raise ValueError("gs_source_unavailable")
    if "native_source" in source:
        from .gs_sources import load_native_source
        source = load_native_source(frame, source["native_source"])
    if not isinstance(source.get("provenance"), str) or not source["provenance"].strip():
        raise ValueError("gs_source_provenance_unavailable")
    if ("rhs" in source) == ("j_phi" in source):
        raise ValueError("gs_source_requires_exactly_one_rhs_or_j_phi")
    shape = (len(frame.z), len(frame.r))
    plasma = np.asarray(source.get("plasma_mask"))
    if plasma.shape != shape or plasma.dtype.kind != "b":
        raise ValueError("gs_plasma_mask_must_be_native_boolean_ZR")
    if not plasma.any():
        raise ValueError("gs_plasma_mask_empty")
    key, units = ("rhs", "T") if "rhs" in source else ("j_phi", "A/m^2")
    if source.get(key + "_units") != units:
        raise ValueError("gs_" + key + "_units_must_be_" + units)
    try:
        values = np.asarray(source[key], dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError("gs_source_must_be_numeric") from error
    if values.shape != shape:
        raise ValueError("gs_source_must_be_collocated_native_ZR")
    if not np.isfinite(values[plasma]).all():
        raise ValueError("gs_source_nonfinite_on_plasma_mask")
    rhs = np.where(plasma, values, 0.)
    if key == "j_phi":
        rhs = -MU0 * np.asarray(frame.r, dtype=float)[None, :] * rhs
    if not np.isfinite(rhs[plasma]).all():
        raise ValueError("gs_rhs_nonfinite_on_plasma_mask")
    return rhs, plasma


def _endpoint(status, value=None, reason=None):
    return numeric._endpoint(status, value, reason=reason,
                             eligible=status != "EXCLUDED", infinity=status == "FAIL")


def score_gs(frame, prediction):
    """Score physical operator agreement and independent equation consistency.

    Both use native trapezoid-area weighted RMS on valid five-point stencil
    centres. E_GS additionally restricts centres to the supplied plasma mask.
    Their respective denominators are RMS(D_h reference)+eps and RMS(rhs)+eps.
    No physical RHS means E_GS is EXCLUDED, while operator agreement can still
    be evaluated. Prediction failures remain FAIL with a JSON-null value.
    """
    names = ("gs_operator_relative_l2", "E_GS")
    r, z = np.asarray(frame.r, dtype=float), np.asarray(frame.z, dtype=float)
    shape = (len(z), len(r))
    if min(shape) < 3 or not all(np.isfinite(axis).all() and (np.diff(axis) > 0).all() for axis in (r, z)):
        raise ValueError("GS reference R/Z must be finite increasing grids of at least three nodes")
    reference = np.asarray(frame.sample.target_psi, dtype=float).reshape(shape)
    mask = np.asarray(frame.sample.target_mask, dtype=bool).reshape(shape)
    qc = (frame.metric_metadata or {}).get("reference_qc", {})
    reason = None
    if qc.get("status") == "EXCLUDED":
        reason = "caller_reference_qc:" + str(qc.get("reason", "unspecified"))
    elif not mask.any():
        reason = "empty_reference_mask"
    elif not np.isfinite(reference[mask]).all():
        reason = "reference_nonfinite_on_mask"
    if reason:
        return {name: _endpoint("EXCLUDED", reason=reason) for name in names}
    dref, support = _operator(reference[None], r[None], z[None], mask[None], np)
    dref, support = dref[0], support[0]
    weights = numeric._weights(r, z)[1:-1, 1:-1]
    pred = np.asarray(prediction, dtype=float) if prediction is not None else np.full(shape, np.nan)
    bad_prediction = ("prediction_shape" if pred.shape != shape else
                      "prediction_nonfinite_on_mask" if not np.isfinite(pred[mask]).all() else None)
    output = {}
    if not support.any():
        output[names[0]] = _endpoint("EXCLUDED", reason="gs_no_valid_stencil")
    elif not np.isfinite(dref[support]).all():
        output[names[0]] = _endpoint("EXCLUDED", reason="gs_reference_operator_nonfinite")
    else:
        w = weights[support] / weights[support].sum()
        amplitude = numeric._rms(dref[support], w)
        if amplitude <= EPSILON:
            output[names[0]] = _endpoint("EXCLUDED", reason="gs_reference_operator_amplitude_zero")
        elif bad_prediction:
            output[names[0]] = _endpoint("FAIL", reason=bad_prediction)
        else:
            delta, _ = _operator((pred - reference)[None], r[None], z[None], mask[None], np)
            error = numeric._rms(delta[0][support], w) / (amplitude + EPSILON)
            output[names[0]] = (_endpoint("PASS", error) if math.isfinite(error) else
                                _endpoint("FAIL", reason="gs_operator_error_nonfinite"))
    try:
        rhs, plasma = physical_source(frame)
    except ValueError as error:
        output[names[1]] = _endpoint("EXCLUDED", reason=str(error))
        return output
    selected = support & plasma[1:-1, 1:-1]
    if not selected.any():
        output[names[1]] = _endpoint("EXCLUDED", reason="gs_no_valid_plasma_stencil")
    elif bad_prediction:
        output[names[1]] = _endpoint("FAIL", reason=bad_prediction)
    else:
        d_pred, _ = _operator(pred[None], r[None], z[None], mask[None], np)
        values = rhs[1:-1, 1:-1][selected]
        w = weights[selected] / weights[selected].sum()
        error = numeric._rms(d_pred[0][selected] - values, w) / (numeric._rms(values, w) + EPSILON)
        output[names[1]] = (_endpoint("PASS", error) if math.isfinite(error) else
                            _endpoint("FAIL", reason="gs_equation_error_nonfinite"))
    return output


__all__ = ["MU0", "gs_operator", "gs_loss", "physical_source", "score_gs"]
