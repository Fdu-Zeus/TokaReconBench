"""Central, label-free fixed summaries and frozen native/decode resampling.

The axes use the same normalized physical coordinates as GeoToken queries.
No dataset identity or channel index is available to any model through this DTO.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from rdsbench.views.batches import GeoFieldBatch, GeoTokenBatch

SUMMARY_SIZE = 1536
DECODE_SHAPE = (64, 64)
VIEW_VERSION = "GeoField-v2-area-summary-8x8-native-decode-v1"


def _axes(axis: Tensor, batch: int, name: str) -> Tensor:
    if axis.ndim == 1:
        axis = axis[None].expand(batch, -1)
    if axis.ndim != 2 or axis.shape[0] != batch or axis.shape[1] < 2:
        raise ValueError(f"{name} must be [B,N>=2] or [N>=2]")
    if not torch.isfinite(axis).all() or not (axis[:, 1:] > axis[:, :-1]).all():
        raise ValueError(f"{name} must be finite and strictly increasing")
    return axis


@dataclass(frozen=True, slots=True)
class SummaryBatch:
    summary: Tensor
    query_features: Tensor
    query_padding_mask: Tensor
    native_r: Tensor
    native_z: Tensor
    target_psi: Tensor | None = None
    target_mask: Tensor | None = None

    def __post_init__(self):
        b = self.summary.shape[0]
        if self.summary.ndim != 2 or self.summary.shape[1] != SUMMARY_SIZE:
            raise ValueError("summary must have shape [B,1536]")
        if self.query_features.ndim != 3 or self.query_features.shape[0] != b or self.query_features.shape[2] != 4:
            raise ValueError("query_features must have shape [B,Q,4]")
        if self.query_padding_mask.shape != self.query_features.shape[:2] or self.query_padding_mask.dtype != torch.bool:
            raise ValueError("query padding must be bool [B,Q]")
        _axes(self.native_r, b, "native_r")
        _axes(self.native_z, b, "native_z")
        for value in (self.summary, self.query_features, self.native_r, self.native_z):
            if not value.is_floating_point() or value.device != self.summary.device or value.dtype != self.summary.dtype:
                raise ValueError("all input tensors must share floating dtype and device")
            if not torch.isfinite(value).all():
                raise ValueError("non-finite summary/geometry input")
        if self.query_padding_mask.device != self.summary.device:
            raise ValueError("query padding device differs")
        if (self.target_psi is None) != (self.target_mask is None):
            raise ValueError("target and mask must be supplied together")
        if self.target_psi is not None:
            if self.target_psi.shape != self.query_features.shape[:2] or self.target_mask.shape != self.target_psi.shape or self.target_mask.dtype != torch.bool:
                raise ValueError("targets and bool mask must align with queries")
            if self.target_psi.dtype != self.summary.dtype or self.target_psi.device != self.summary.device or self.target_mask.device != self.summary.device:
                raise ValueError("target tensors must share input dtype/device")

    @property
    def batch_size(self):
        return self.summary.shape[0]

    @property
    def query_count(self):
        return self.query_features.shape[1]

    def inputs_only(self):
        return replace(self, target_psi=None, target_mask=None)


def _bin_fractions(axis: Tensor, bins: int = 8) -> Tensor:
    """Fraction of each nodal Voronoi cell in each physical equal-width bin."""
    middle = (axis[:, 1:] + axis[:, :-1]) * .5
    bounds = torch.cat((axis[:, :1], middle, axis[:, -1:]), dim=1)
    edges = axis[:, :1] + (axis[:, -1:] - axis[:, :1]) * torch.linspace(0, 1, bins + 1, device=axis.device, dtype=axis.dtype)
    overlap = (torch.minimum(edges[:, 1:, None], bounds[:, None, 1:]) - torch.maximum(edges[:, :-1, None], bounds[:, None, :-1])).clamp_min(0)
    return overlap / (bounds[:, None, 1:] - bounds[:, None, :-1])


def make_summary_batch(field: GeoFieldBatch, tokens: GeoTokenBatch, native_r: Tensor,
                       native_z: Tensor, area_weights: Tensor) -> SummaryBatch:
    """Area-weighted Basic24 summary; reads only field.features and geometry.

    ``area_weights`` is the central native quadrature [Z,R] or [B,Z,R],
    independent of label validity. Empty bins fail instead of inventing data.
    """
    x = field.features
    b, c, h, w = x.shape
    if c != 24 or tokens.batch_size != b:
        raise ValueError("the unified summary requires central Basic24 and matching batch")
    r, z = _axes(native_r, b, "native_r"), _axes(native_z, b, "native_z")
    if r.shape[1] != w or z.shape[1] != h:
        raise ValueError("native axes must align with central field")
    area = area_weights.expand(b, h, w) if area_weights.ndim == 2 else area_weights
    if area.shape != (b, h, w) or not torch.isfinite(area).all() or not (area > 0).all():
        raise ValueError("area_weights must be finite positive native quadrature")
    for value in (r, z, area):
        if value.dtype != x.dtype or value.device != x.device:
            raise ValueError("geometry and quadrature must share field dtype/device")
    fr, fz = _bin_fractions(r), _bin_fractions(z)
    denominator = torch.einsum("bzh,bhw,brw->bzr", fz, area, fr)
    numerator = torch.einsum("bzh,bchw,brw->bczr", fz, x * area[:, None], fr)
    if not (denominator > 0).all():
        raise ValueError("empty physical summary bin")
    return SummaryBatch((numerator / denominator[:, None]).flatten(1), tokens.query_features,
                        tokens.query_padding_mask, r, z, tokens.target_psi, tokens.target_mask)


def decode_coordinates(batch: SummaryBatch) -> tuple[Tensor, Tensor]:
    """64x64 physical coordinate grids on each record's native rectangle."""
    r = _axes(batch.native_r, batch.batch_size, "native_r")
    z = _axes(batch.native_z, batch.batch_size, "native_z")
    t = torch.linspace(0, 1, 64, device=r.device, dtype=r.dtype)
    rr = r[:, :1] + (r[:, -1:] - r[:, :1]) * t
    zz = z[:, :1] + (z[:, -1:] - z[:, :1]) * t
    return rr[:, None, :].expand(-1, 64, -1), zz[:, :, None].expand(-1, -1, 64)


def decode_to_native(decoded: Tensor, batch: SummaryBatch) -> Tensor:
    """Bilinear values at native queries; never reduce the common scoring mask."""
    if decoded.shape != (batch.batch_size, 64, 64):
        raise ValueError("decoded field must be [B,64,64]")
    r = _axes(batch.native_r, batch.batch_size, "native_r")
    z = _axes(batch.native_z, batch.batch_size, "native_z")
    q = batch.query_features[..., :2]
    lo, hi = torch.stack((r[:, 0], z[:, 0]), -1), torch.stack((r[:, -1], z[:, -1]), -1)
    grid = 2 * (q - lo[:, None]) / (hi - lo)[:, None] - 1
    active = ~batch.query_padding_mask
    if ((grid.abs() > 1 + 1e-6) & active[..., None]).any():
        raise ValueError("native query outside decode rectangle; extrapolation forbidden")
    grid = torch.where(active[..., None], grid.clamp(-1, 1), torch.zeros_like(grid))
    out = F.grid_sample(decoded[:, None], grid[:, None], mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0, 0]
    return out.masked_fill(~active, 0)


def project_targets_to_decode(target: Tensor, mask: Tensor, native_r: Tensor,
                              native_z: Tensor) -> tuple[Tensor, Tensor]:
    """Project normalized native labels; all nonzero-weight neighbors required.

    Supports irregular native axes, with exact bilinear interpolation in physical
    coordinates. Invalid values are replaced before arithmetic (NaN*0 is unsafe).
    """
    if target.ndim != 3 or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("target and bool mask must be [B,Z,R]")
    b, h, w = target.shape
    r, z = _axes(native_r, b, "native_r"), _axes(native_z, b, "native_z")
    if r.shape[1] != w or z.shape[1] != h:
        raise ValueError("native target axes mismatch")
    if not torch.isfinite(target[mask]).all():
        raise ValueError("non-finite valid target")
    t = torch.linspace(0, 1, 64, device=target.device, dtype=target.dtype)
    rq = r[:, :1] + (r[:, -1:] - r[:, :1]) * t
    zq = z[:, :1] + (z[:, -1:] - z[:, :1]) * t
    ir = torch.searchsorted(r.contiguous(), rq.contiguous(), right=True).clamp(1, w - 1)
    iz = torch.searchsorted(z.contiguous(), zq.contiguous(), right=True).clamp(1, h - 1)
    ar = ((rq - r.gather(1, ir - 1)) / (r.gather(1, ir) - r.gather(1, ir - 1))).clamp(0, 1)
    az = ((zq - z.gather(1, iz - 1)) / (z.gather(1, iz) - z.gather(1, iz - 1))).clamp(0, 1)
    clean = torch.where(mask, target, torch.zeros_like(target))
    result = target.new_zeros((b, 64, 64))
    valid = torch.ones_like(result, dtype=torch.bool)
    bi = torch.arange(b, device=target.device)[:, None, None]
    for dz, zw in ((0, 1 - az), (1, az)):
        for dr, rw in ((0, 1 - ar), (1, ar)):
            weight = zw[:, :, None] * rw[:, None, :]
            zi, ri = (iz - 1 + dz)[:, :, None], (ir - 1 + dr)[:, None, :]
            result += weight * clean[bi, zi, ri]
            valid &= (weight == 0) | mask[bi, zi, ri]
    return torch.where(valid, result, torch.zeros_like(result)), valid
