"""Versioned 24/25-channel builders, without modifying the frozen v1 lane.

The Basic builder delegates all original channels, targets and tokens to the
v1 central builder with its existing RMS-aware kernel option.  Only the six
declared coil-quantity carriers are appended.  Their receipt verifies numerical
carrier agreement, not complete recoverability or formal dataset readiness.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor

from .builders import (
    BasicViewConfig,
    CANDIDATE_COIL_SPREAD_PARITY_CONTRACT,
    PairedBasicViews,
    _canonical_sort_key,
    _digest,
    build_basic_views,
)
from .schema import COIL_FEATURE_NAMES, CoilType, EXLSlice, GEOTOKEN_VERSION, SmokeGeometry
from .schema_v2 import (
    BASIC_VIEW_BUILDER_VERSION_V2,
    COIL_CARRIER_FEATURE_NAMES,
    GEOFIELD_AUGMENTED_CHANNEL_NAMES_V2,
    GEOFIELD_AUGMENTED_VERSION_V2,
    GEOFIELD_CHANNEL_NAMES_V2,
    GEOFIELD_CHANNEL_UNITS_V2,
    GEOFIELD_VERSION_V2,
    GEOTOKEN_AUGMENTED_VERSION_V2,
    PHYSICS_AUGMENTED_VIEW_BUILDER_VERSION_V2,
    QUERY_AUGMENTED_FEATURE_NAMES_V2,
    REPRESENTATION_LIMITATIONS_V2,
    coil_carrier_contract_v2,
)
from .splat import GaussianSplatConfig, gaussian_kernels, gaussian_value_and_density


@dataclass(frozen=True, slots=True, kw_only=True)
class BasicViewConfigV2:
    splat: GaussianSplatConfig = GaussianSplatConfig(
        version="rdsbench.gaussian-splat.v2",
        boundary_mode="preserve_truncated_probability_mass",
        kernel_normalization="continuous_probability_mass",
    )
    dtype: str = "float32"
    sensor_pad_to: int | None = None
    coil_pad_to: int | None = None
    query_pad_to: int | None = None
    version: str = BASIC_VIEW_BUILDER_VERSION_V2

    def __post_init__(self) -> None:
        self.base_config()
        if self.version != BASIC_VIEW_BUILDER_VERSION_V2:
            raise ValueError("unsupported v2 builder version")
        if self.splat.version != "rdsbench.gaussian-splat.v2":
            raise ValueError("v2 views require the existing probability-mass-preserving splat")

    def base_config(self) -> BasicViewConfig:
        return BasicViewConfig(
            splat=self.splat,
            dtype=self.dtype,
            sensor_pad_to=self.sensor_pad_to,
            coil_pad_to=self.coil_pad_to,
            query_pad_to=self.query_pad_to,
            physical_information_parity_contract=CANDIDATE_COIL_SPREAD_PARITY_CONTRACT,
        )

    @property
    def content_digest(self) -> str:
        return _digest({
            "version": self.version,
            "base_config_digest": self.base_config().content_digest,
            "channels": GEOFIELD_CHANNEL_NAMES_V2,
            "units": GEOFIELD_CHANNEL_UNITS_V2,
            "coil_carrier_contract": coil_carrier_contract_v2(),
        })


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewManifestV2:
    builder_config_digest: str
    geometry_digest: str
    model_input_digest: str
    splat_digest: str
    coil_carrier_contract_digest: str
    source_basic_manifest_digest: str
    version: str = BASIC_VIEW_BUILDER_VERSION_V2
    lane: str = "Basic"
    geotoken_version: str = GEOTOKEN_VERSION
    geofield_version: str = GEOFIELD_VERSION_V2
    green_operator_digest: str | None = None
    vacuum_psi_digest: str | None = None
    target_semantics: str = "total_psi"
    representation_limitations: tuple[str, ...] = REPRESENTATION_LIMITATIONS_V2

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))


def _coil_carriers(
    geometry: SmokeGeometry,
    sample: EXLSlice,
    *,
    reference: Tensor,
    splat: GaussianSplatConfig,
) -> Tensor:
    grid_r = reference.new_tensor(geometry.r_bar)
    grid_z = reference.new_tensor(geometry.z_bar)
    ordered = tuple(sorted(sample.coils, key=_canonical_sort_key))
    positions = reference.new_tensor([
        [item.r_centroid_bar, item.z_centroid_bar] for item in ordered
    ])
    spreads = reference.new_tensor([
        [item.r_rms_spread_bar, item.z_rms_spread_bar] for item in ordered
    ])
    channels: list[Tensor] = []
    for coil_type in (CoilType.CS, CoilType.PF):
        active = reference.new_tensor([
            float(item.coil_type is coil_type and item.installed and item.valid)
            for item in ordered
        ])
        for feature in COIL_CARRIER_FEATURE_NAMES:
            values = reference.new_tensor([float(getattr(item, feature)) for item in ordered])
            result = gaussian_value_and_density(
                grid_r, grid_z, positions, values, active,
                config=splat, rms_spreads_rz_bar=spreads,
            )
            channels.append(result.weighted_sum)
    return torch.stack(channels)


def build_basic_views_v2(
    geometry: SmokeGeometry,
    sample: EXLSlice,
    *,
    config: BasicViewConfigV2 | None = None,
    device: str | torch.device = "cpu",
) -> PairedBasicViews:
    """Return v1-compatible batch containers with a distinct v2 view manifest."""

    config = BasicViewConfigV2() if config is None else config
    if not isinstance(config, BasicViewConfigV2):
        raise TypeError("config must be BasicViewConfigV2")
    base = build_basic_views(geometry, sample, config=config.base_config(), device=device)
    extra = _coil_carriers(
        geometry, sample, reference=base.field.features, splat=config.splat
    )
    field = replace(base.field, features=torch.cat((base.field.features, extra[None]), dim=1))
    manifest = ViewManifestV2(
        builder_config_digest=config.content_digest,
        geometry_digest=base.manifest.geometry_digest,
        model_input_digest=base.manifest.model_input_digest,
        splat_digest=base.manifest.splat_digest,
        coil_carrier_contract_digest=_digest(coil_carrier_contract_v2()),
        source_basic_manifest_digest=base.manifest.content_digest,
    )
    return PairedBasicViews(token=base.token, field=field, manifest=manifest)


def check_coil_carriers_v2(
    geometry: SmokeGeometry,
    views: PairedBasicViews,
    *,
    config: BasicViewConfigV2,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, object]:
    """Recompute expected carrier values from actual Token tensors, not DTOs.

    This intentionally checks a narrower property than per-coil invertibility.
    Tolerances are explicit, recorded, and must be finite and nonnegative.
    """

    for name, value in (("atol", atol), ("rtol", rtol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a nonnegative finite real")
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a nonnegative finite real")
    if not isinstance(views.manifest, ViewManifestV2) or views.manifest.lane != "Basic":
        raise ValueError("the carrier check requires a Basic v2 manifest")
    if (views.manifest.builder_config_digest != config.content_digest
            or views.manifest.geometry_digest != geometry.content_digest
            or views.manifest.coil_carrier_contract_digest != _digest(coil_carrier_contract_v2())):
        raise ValueError("carrier check configuration/geometry/contract binding mismatch")
    if views.field.features.shape != (1, 24, *geometry.spatial_shape):
        raise ValueError("carrier check requires a single 24-channel grid")
    if views.token.coil_features.shape[0] != 1:
        raise ValueError("carrier check requires a single Token sample")
    rows = views.token.coil_features[0][~views.token.coil_padding_mask[0]]
    if rows.shape[1] != len(COIL_FEATURE_NAMES) or not torch.isfinite(rows).all():
        raise ValueError("invalid GeoToken coil features")
    index = {name: offset for offset, name in enumerate(COIL_FEATURE_NAMES)}
    for flag in ("is_cs", "is_pf", "installed", "valid"):
        values = rows[:, index[flag]]
        if not torch.all((values == 0.0) | (values == 1.0)):
            raise ValueError(f"invalid token boolean carrier: {flag}")
    if not torch.all(rows[:, 0] + rows[:, 1] == 1.0):
        raise ValueError("coil types must be exclusive and exhaustive")
    if not torch.all(rows[:, index["valid"]] <= rows[:, index["installed"]]):
        raise ValueError("valid coil must be installed")
    reference = views.field.features
    kernels = gaussian_kernels(
        reference.new_tensor(geometry.r_bar), reference.new_tensor(geometry.z_bar),
        rows[:, [index["r_centroid_bar"], index["z_centroid_bar"]]],
        config=config.splat,
        rms_spreads_rz_bar=rows[:, [index["r_rms_spread_bar"], index["z_rms_spread_bar"]]],
    )
    errors: dict[str, float] = {}
    offset = 18
    for type_feature in ("is_cs", "is_pf"):
        active = rows[:, index[type_feature]] * rows[:, index["installed"]] * rows[:, index["valid"]]
        density = (kernels * active[:, None, None]).sum(dim=0)
        for feature in COIL_CARRIER_FEATURE_NAMES:
            numerator = (
                kernels * (active * rows[:, index[feature]])[:, None, None]
            ).sum(dim=0)
            expected = torch.where(
                density > config.splat.epsilon,
                numerator / density.clamp_min(config.splat.epsilon),
                torch.zeros_like(numerator),
            )
            actual = reference[0, offset]
            if not torch.isfinite(actual).all() or not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                raise ValueError(f"Token/Field carrier mismatch: {GEOFIELD_CHANNEL_NAMES_V2[offset]}")
            errors[GEOFIELD_CHANNEL_NAMES_V2[offset]] = float((actual - expected).abs().max().item())
            offset += 1
    return {
        "schema_version": "rdsbench.coil-carrier-numerical-receipt.v2",
        "status": "passed",
        "scope": "six effective-coil scalar carriers agree with actual Token quantities",
        "view_manifest_digest": views.manifest.content_digest,
        "contract_digest": views.manifest.coil_carrier_contract_digest,
        "max_absolute_error_by_channel": errors,
        "atol": atol,
        "rtol": rtol,
        "lossless_recovery": False,
        "full_information_equivalence": "not_established",
        "representation_limitations": REPRESENTATION_LIMITATIONS_V2,
    }


def build_physics_augmented_views_v2(
    geometry: SmokeGeometry,
    sample: EXLSlice,
    *,
    vacuum_psi: Tensor,
    green_operator_digest: str,
    config: BasicViewConfigV2 | None = None,
    device: str | torch.device = "cpu",
) -> PairedBasicViews:
    """Expose one supplied, shared Green result in both views and residual targets.

    This performs no Green calculation and does not qualify its provenance.
    ``vacuum_psi`` must already be on the exact normalized canonical [z,r]
    grid; there is no private interpolation or independent Token evaluation.
    """

    if (not isinstance(green_operator_digest, str) or len(green_operator_digest) != 64
            or any(char not in "0123456789abcdef" for char in green_operator_digest)):
        raise ValueError("green_operator_digest must be a lowercase SHA256")
    basic = build_basic_views_v2(geometry, sample, config=config, device=device)
    reference = basic.field.features
    if not isinstance(vacuum_psi, Tensor) or tuple(vacuum_psi.shape) != geometry.spatial_shape:
        raise ValueError("vacuum_psi must have exact canonical [z,r] shape")
    if vacuum_psi.dtype != reference.dtype or vacuum_psi.device != reference.device:
        raise ValueError("vacuum_psi must share the view dtype and device")
    if not torch.isfinite(vacuum_psi).all():
        raise ValueError("vacuum_psi must be finite")
    vacuum_flat = vacuum_psi.reshape(1, -1)
    query_count = basic.token.query_features.shape[1]
    if query_count > geometry.query_count:
        vacuum_flat = torch.cat((vacuum_flat, vacuum_flat.new_zeros((1, query_count - geometry.query_count))), dim=1)
    token = replace(
        basic.token,
        query_features=torch.cat((basic.token.query_features, vacuum_flat[..., None]), dim=-1),
        target_psi=basic.token.target_psi - vacuum_flat,
    )
    field = replace(
        basic.field,
        features=torch.cat((basic.field.features, vacuum_psi[None, None]), dim=1),
        target_psi=basic.field.target_psi - vacuum_psi[None],
    )
    # Small-grid JSON hashing avoids numpy/storage reinterpretation and binds
    # canonical shape, dtype and actual vacuum values, independent of device.
    vacuum_digest = _digest({
        "shape": list(vacuum_psi.shape),
        "dtype": str(vacuum_psi.dtype),
        "values": vacuum_psi.detach().cpu().tolist(),
    })
    manifest = replace(
        basic.manifest,
        version=PHYSICS_AUGMENTED_VIEW_BUILDER_VERSION_V2,
        builder_config_digest=_digest({
            "version": PHYSICS_AUGMENTED_VIEW_BUILDER_VERSION_V2,
            "basic_config_digest": basic.manifest.builder_config_digest,
            "field_channels": GEOFIELD_AUGMENTED_CHANNEL_NAMES_V2,
            "query_features": QUERY_AUGMENTED_FEATURE_NAMES_V2,
            "target_semantics": "psi_plasma = total_psi - shared_psi_vac",
        }),
        lane="Physics-Augmented",
        geotoken_version=GEOTOKEN_AUGMENTED_VERSION_V2,
        geofield_version=GEOFIELD_AUGMENTED_VERSION_V2,
        green_operator_digest=green_operator_digest,
        vacuum_psi_digest=vacuum_digest,
        target_semantics="psi_plasma = total_psi - shared_psi_vac",
    )
    return PairedBasicViews(token=token, field=field, manifest=manifest)


def restore_total_psi_v2(plasma_psi: Tensor, vacuum_psi: Tensor) -> Tensor:
    """Shared augmentation postprocess; callers supply matching grid/query shapes."""

    if (plasma_psi.shape != vacuum_psi.shape or plasma_psi.dtype != vacuum_psi.dtype
            or plasma_psi.device != vacuum_psi.device):
        raise ValueError("plasma and vacuum predictions must share shape, dtype and device")
    return plasma_psi + vacuum_psi


__all__ = [
    "BasicViewConfigV2", "ViewManifestV2", "build_basic_views_v2",
    "build_physics_augmented_views_v2", "check_coil_carriers_v2", "restore_total_psi_v2",
]
