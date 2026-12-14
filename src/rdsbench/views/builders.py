"""Central construction of paired Basic GeoToken-v1 and GeoField-v1 views."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

from .batches import GeoFieldBatch, GeoTokenBatch
from .schema import (
    BASIC_VIEW_BUILDER_VERSION,
    COIL_FEATURE_NAMES,
    GEOFIELD_CHANNEL_NAMES,
    GEOFIELD_CHANNEL_UNITS,
    GEOFIELD_VERSION,
    GEOTOKEN_VERSION,
    QUERY_FEATURE_NAMES,
    SENSOR_FEATURE_NAMES,
    CoilType,
    EXLSlice,
    SensorType,
    SmokeCoil,
    SmokeGeometry,
    SmokeSensor,
)
from .splat import GaussianSplatConfig, gaussian_splat, gaussian_value_and_density


def _digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


TOKEN_FIELD_PHYSICAL_PARITY_CONTRACT_VERSION = (
    "rdsbench.token-field-physical-parity-contract.v1"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenFieldPhysicalParityContract:
    """Machine-checkable, deliberately partial candidate-view parity contract.

    The frozen v1 contract guarantees sensitivity to the two independent coil
    footprint moments.  It does not claim full token/field information parity
    and is permanently non-formal.  The listed field channels are carriers:
    changing either guaranteed token feature on an installed coil must change
    at least one of them.  Token-only decomposition fields that are not yet
    represented independently are disclosed rather than silently certified.
    """

    sensitivity_mapping: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "r_rms_spread_bar",
            ("cs_ampere_turn_source", "pf_ampere_turn_source", "coil_density"),
        ),
        (
            "z_rms_spread_bar",
            ("cs_ampere_turn_source", "pf_ampere_turn_source", "coil_density"),
        ),
    )
    encoding: str = "gaussian_variance_addition"
    applicability: str = "installed_coil_with_nonzero_carrier_weight"
    known_unmatched_token_features: tuple[str, ...] = (
        "nturns",
        "multiplier",
        "polarity",
    )
    status: str = "candidate_partial"
    full_parity: bool = False
    formal: bool = False
    version: str = TOKEN_FIELD_PHYSICAL_PARITY_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.version != TOKEN_FIELD_PHYSICAL_PARITY_CONTRACT_VERSION:
            raise ValueError("unsupported token/field physical parity contract version")
        if self.encoding != "gaussian_variance_addition":
            raise ValueError("unsupported token/field physical parity encoding")
        if self.applicability != "installed_coil_with_nonzero_carrier_weight":
            raise ValueError("unsupported token/field physical parity applicability")
        if (
            self.status != "candidate_partial"
            or self.full_parity is not False
            or self.formal is not False
        ):
            raise ValueError(
                "the v1 token/field physical parity contract is partial and non-formal"
            )
        if self.known_unmatched_token_features != (
            "nturns",
            "multiplier",
            "polarity",
        ):
            raise ValueError("the v1 parity contract must disclose its unmatched features")
        if not isinstance(self.sensitivity_mapping, tuple) or any(
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], tuple)
            or any(not isinstance(channel, str) for channel in item[1])
            for item in self.sensitivity_mapping
        ):
            raise TypeError("sensitivity_mapping must be an immutable tuple mapping")
        feature_names = tuple(feature for feature, _channels in self.sensitivity_mapping)
        if feature_names != ("r_rms_spread_bar", "z_rms_spread_bar"):
            raise ValueError("the v1 parity contract must cover both coil RMS spreads")
        for feature, channels in self.sensitivity_mapping:
            if feature not in COIL_FEATURE_NAMES:
                raise ValueError(f"unknown parity token feature: {feature}")
            if not channels or any(channel not in GEOFIELD_CHANNEL_NAMES for channel in channels):
                raise ValueError(f"unknown or empty parity field carriers for {feature}")

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))


CANDIDATE_COIL_SPREAD_PARITY_CONTRACT = TokenFieldPhysicalParityContract()


@dataclass(frozen=True, slots=True, kw_only=True)
class BasicViewConfig:
    """Deterministic builder configuration included in every view manifest."""

    splat: GaussianSplatConfig = GaussianSplatConfig()
    dtype: str = "float32"
    sensor_pad_to: int | None = None
    coil_pad_to: int | None = None
    query_pad_to: int | None = None
    physical_information_parity_contract: TokenFieldPhysicalParityContract | None = None
    version: str = BASIC_VIEW_BUILDER_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.splat, GaussianSplatConfig):
            raise TypeError("splat must be GaussianSplatConfig")
        if self.physical_information_parity_contract is not None and not isinstance(
            self.physical_information_parity_contract,
            TokenFieldPhysicalParityContract,
        ):
            raise TypeError(
                "physical_information_parity_contract must be "
                "TokenFieldPhysicalParityContract or null"
            )
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        for name in ("sensor_pad_to", "coil_pad_to", "query_pad_to"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or null")
        if self.version != BASIC_VIEW_BUILDER_VERSION:
            raise ValueError(f"version must be {BASIC_VIEW_BUILDER_VERSION}")

    @property
    def content_digest(self) -> str:
        payload = {
            "version": self.version,
            "lane": "Basic",
            "dtype": self.dtype,
            "sensor_pad_to": self.sensor_pad_to,
            "coil_pad_to": self.coil_pad_to,
            "query_pad_to": self.query_pad_to,
            "geotoken_version": GEOTOKEN_VERSION,
            "geofield_version": GEOFIELD_VERSION,
            "sensor_features": SENSOR_FEATURE_NAMES,
            "coil_features": COIL_FEATURE_NAMES,
            "query_features": QUERY_FEATURE_NAMES,
            "geofield_channels": GEOFIELD_CHANNEL_NAMES,
            "geofield_units": GEOFIELD_CHANNEL_UNITS,
            "splat": asdict(self.splat),
            "splat_digest": self.splat.content_digest,
        }
        contract = self.physical_information_parity_contract
        if contract is not None:
            payload["physical_information_parity_contract"] = asdict(contract)
            payload["physical_information_parity_contract_digest"] = (
                contract.content_digest
            )
        return _digest(payload)


@dataclass(frozen=True, slots=True, kw_only=True)
class BasicViewManifest:
    """Out-of-band provenance for a paired view; never passed to a model."""

    builder_config_digest: str
    geometry_digest: str
    model_input_digest: str
    splat_digest: str
    physical_information_parity_contract_digest: str | None = None
    lane: str = "Basic"
    geotoken_version: str = GEOTOKEN_VERSION
    geofield_version: str = GEOFIELD_VERSION

    @property
    def content_digest(self) -> str:
        payload = asdict(self)
        if self.physical_information_parity_contract_digest is None:
            payload.pop("physical_information_parity_contract_digest")
        return _digest(payload)


@dataclass(frozen=True, slots=True)
class PairedBasicViews:
    token: GeoTokenBatch
    field: GeoFieldBatch
    manifest: BasicViewManifest


def assert_token_field_physical_parity(
    reference: PairedBasicViews,
    perturbed: PairedBasicViews,
    *,
    contract: TokenFieldPhysicalParityContract,
) -> None:
    """Assert a configured coil-footprint sensitivity probe across both views."""

    if not isinstance(reference, PairedBasicViews) or not isinstance(
        perturbed, PairedBasicViews
    ):
        raise TypeError("reference and perturbed must be PairedBasicViews")
    if not isinstance(contract, TokenFieldPhysicalParityContract):
        raise TypeError("contract must be TokenFieldPhysicalParityContract")
    for label, views in (("reference", reference), ("perturbed", perturbed)):
        if (
            views.manifest.physical_information_parity_contract_digest
            != contract.content_digest
        ):
            raise ValueError(f"{label} view is not bound to the supplied parity contract")
    if reference.token.coil_features.shape != perturbed.token.coil_features.shape:
        raise ValueError("parity probes must preserve the GeoToken coil shape")
    if reference.field.features.shape != perturbed.field.features.shape:
        raise ValueError("parity probes must preserve the GeoField shape")

    changed_features: list[str] = []
    missing_carriers: list[str] = []
    for feature, carrier_names in contract.sensitivity_mapping:
        feature_index = COIL_FEATURE_NAMES.index(feature)
        if torch.equal(
            reference.token.coil_features[..., feature_index],
            perturbed.token.coil_features[..., feature_index],
        ):
            continue
        changed_features.append(feature)
        if not any(
            not torch.equal(
                reference.field.features[:, GEOFIELD_CHANNEL_NAMES.index(channel)],
                perturbed.field.features[:, GEOFIELD_CHANNEL_NAMES.index(channel)],
            )
            for channel in carrier_names
        ):
            missing_carriers.append(feature)
    if not changed_features:
        raise ValueError("parity probe did not change a contracted token feature")
    if missing_carriers:
        raise AssertionError(
            "GeoToken changed while all contracted GeoField carriers were unchanged: "
            + ", ".join(missing_carriers)
        )


def _torch_dtype(name: str) -> torch.dtype:
    return torch.float32 if name == "float32" else torch.float64


def _canonical_sort_key(item: SmokeSensor | SmokeCoil) -> str:
    return json.dumps(
        item.consumed_payload(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _pad_features(features: Tensor, pad_to: int | None, *, name: str) -> tuple[Tensor, Tensor]:
    count, width = int(features.shape[0]), int(features.shape[1])
    total = count if pad_to is None else pad_to
    if total < count:
        raise ValueError(f"{name}_pad_to={total} is smaller than {name} count {count}")
    padding_mask = torch.zeros(total, dtype=torch.bool, device=features.device)
    if total == count:
        return features, padding_mask
    padding_mask[count:] = True
    padding = features.new_zeros((total - count, width))
    return torch.cat((features, padding), dim=0), padding_mask


def _sensor_row(sensor: SmokeSensor) -> list[float]:
    usable = sensor.measurement_usable
    sigma = sensor.sigma if usable and sensor.sigma is not None else 0.0
    return [
        float(sensor.sensor_type is SensorType.FLUX_LOOP),
        float(sensor.sensor_type is SensorType.MAGNETIC_PROBE),
        sensor.r_bar,
        sensor.z_bar,
        sensor.direction_cos,
        sensor.direction_sin,
        float(sensor.orientation_valid),
        sensor.value if usable else 0.0,
        float(sensor.installed),
        float(sensor.valid),
        sigma,
        sensor.precision,
    ]


def _coil_row(coil: SmokeCoil) -> list[float]:
    return [
        float(coil.coil_type is CoilType.CS),
        float(coil.coil_type is CoilType.PF),
        coil.r_centroid_bar,
        coil.z_centroid_bar,
        coil.r_rms_spread_bar,
        coil.z_rms_spread_bar,
        coil.ampere_turn if coil.valid else 0.0,
        coil.nturns,
        coil.multiplier,
        float(coil.polarity),
        float(coil.installed),
        float(coil.valid),
    ]


def _positions(
    items: tuple[SmokeSensor, ...] | tuple[SmokeCoil, ...],
    *,
    reference: Tensor,
) -> Tensor:
    if not items:
        return reference.new_zeros((0, 2))
    rows: list[list[float]] = []
    for item in items:
        if isinstance(item, SmokeSensor):
            rows.append([item.r_bar, item.z_bar])
        else:
            rows.append([item.r_centroid_bar, item.z_centroid_bar])
    return torch.tensor(rows, dtype=reference.dtype, device=reference.device)


def _vector(values: list[float], *, reference: Tensor) -> Tensor:
    return torch.tensor(values, dtype=reference.dtype, device=reference.device)


def _build_geofield(
    geometry: SmokeGeometry,
    sample: EXLSlice,
    *,
    grid_r: Tensor,
    grid_z: Tensor,
    vessel: Tensor,
    wall_sdf: Tensor,
    splat: GaussianSplatConfig,
    parity_contract: TokenFieldPhysicalParityContract | None,
) -> Tensor:
    height, width = geometry.spatial_shape
    z_mesh, r_mesh = torch.meshgrid(grid_z, grid_r, indexing="ij")
    channels = grid_r.new_zeros((len(GEOFIELD_CHANNEL_NAMES), height, width))
    channels[0] = r_mesh
    channels[1] = z_mesh
    channels[2] = vessel
    channels[3] = wall_sdf

    # Canonical physical sorting makes raster accumulation deterministic under
    # an arbitrary input-token permutation without introducing channel IDs.
    ordered_sensors = tuple(sorted(sample.sensors, key=_canonical_sort_key))
    flux = tuple(item for item in ordered_sensors if item.sensor_type is SensorType.FLUX_LOOP)
    probes = tuple(
        item for item in ordered_sensors if item.sensor_type is SensorType.MAGNETIC_PROBE
    )

    flux_pos = _positions(flux, reference=grid_r)
    flux_values = _vector([item.value for item in flux], reference=grid_r)
    flux_valid = _vector([float(item.measurement_usable) for item in flux], reference=grid_r)
    flux_installed = _vector([float(item.installed) for item in flux], reference=grid_r)
    flux_precision = _vector([item.precision for item in flux], reference=grid_r)
    flux_result = gaussian_value_and_density(
        grid_r,
        grid_z,
        flux_pos,
        flux_values,
        flux_valid,
        config=splat,
    )
    channels[4] = flux_result.weighted_sum
    channels[5] = flux_result.density
    channels[6] = gaussian_splat(
        grid_r, grid_z, flux_pos, flux_installed, config=splat
    )
    channels[7] = gaussian_splat(
        grid_r, grid_z, flux_pos, flux_precision, config=splat
    )

    probe_pos = _positions(probes, reference=grid_r)
    probe_value = _vector([item.value for item in probes], reference=grid_r)
    probe_cos = _vector([item.direction_cos for item in probes], reference=grid_r)
    probe_sin = _vector([item.direction_sin for item in probes], reference=grid_r)
    probe_usable = _vector(
        [float(item.measurement_usable) for item in probes], reference=grid_r
    )
    probe_orientation = _vector(
        [float(item.installed and item.orientation_valid) for item in probes],
        reference=grid_r,
    )
    probe_valid = _vector([float(item.valid) for item in probes], reference=grid_r)
    probe_installed = _vector([float(item.installed) for item in probes], reference=grid_r)
    probe_precision = _vector([item.precision for item in probes], reference=grid_r)
    channels[8] = gaussian_splat(
        grid_r,
        grid_z,
        probe_pos,
        probe_usable * probe_value * probe_cos,
        config=splat,
    )
    channels[9] = gaussian_splat(
        grid_r,
        grid_z,
        probe_pos,
        probe_usable * probe_value * probe_sin,
        config=splat,
    )
    channels[10] = gaussian_splat(
        grid_r,
        grid_z,
        probe_pos,
        probe_orientation * probe_cos,
        config=splat,
    )
    channels[11] = gaussian_splat(
        grid_r,
        grid_z,
        probe_pos,
        probe_orientation * probe_sin,
        config=splat,
    )
    channels[12] = gaussian_splat(
        grid_r, grid_z, probe_pos, probe_valid, config=splat
    )
    channels[13] = gaussian_splat(
        grid_r, grid_z, probe_pos, probe_installed, config=splat
    )
    channels[14] = gaussian_splat(
        grid_r, grid_z, probe_pos, probe_precision, config=splat
    )

    ordered_coils = tuple(sorted(sample.coils, key=_canonical_sort_key))
    coil_pos = _positions(ordered_coils, reference=grid_r)
    cs_source = _vector(
        [
            item.ampere_turn
            if item.coil_type is CoilType.CS and item.installed and item.valid
            else 0.0
            for item in ordered_coils
        ],
        reference=grid_r,
    )
    pf_source = _vector(
        [
            item.ampere_turn
            if item.coil_type is CoilType.PF and item.installed and item.valid
            else 0.0
            for item in ordered_coils
        ],
        reference=grid_r,
    )
    coil_installed = _vector(
        [float(item.installed) for item in ordered_coils], reference=grid_r
    )
    coil_spreads = None
    if parity_contract is not None:
        coil_spreads = torch.tensor(
            [
                [item.r_rms_spread_bar, item.z_rms_spread_bar]
                for item in ordered_coils
            ],
            dtype=grid_r.dtype,
            device=grid_r.device,
        )
    channels[15] = gaussian_splat(
        grid_r,
        grid_z,
        coil_pos,
        cs_source,
        config=splat,
        rms_spreads_rz_bar=coil_spreads,
    )
    channels[16] = gaussian_splat(
        grid_r,
        grid_z,
        coil_pos,
        pf_source,
        config=splat,
        rms_spreads_rz_bar=coil_spreads,
    )
    channels[17] = gaussian_splat(
        grid_r,
        grid_z,
        coil_pos,
        coil_installed,
        config=splat,
        rms_spreads_rz_bar=coil_spreads,
    )
    return channels


def build_basic_views(
    geometry: SmokeGeometry,
    sample: EXLSlice,
    *,
    config: BasicViewConfig | None = None,
    device: str | torch.device = "cpu",
) -> PairedBasicViews:
    """Build paired single-sample Basic views from explicit canonical arrays.

    The function performs no raw I/O, geometry lookup, normalization fitting,
    channel-name matching, device branching, or Green/operator evaluation.
    Query rows are flattened in row-major ``[z,r]`` order, exactly matching the
    returned GeoField pixels.
    """

    if not isinstance(geometry, SmokeGeometry):
        raise TypeError("geometry must be SmokeGeometry")
    if not isinstance(sample, EXLSlice):
        raise TypeError("sample must be EXLSlice")
    config = BasicViewConfig() if config is None else config
    if not isinstance(config, BasicViewConfig):
        raise TypeError("config must be BasicViewConfig")
    if len(sample.target_psi) != geometry.query_count:
        raise ValueError("sample target must align with the explicit geometry grid")

    dtype = _torch_dtype(config.dtype)
    torch_device = torch.device(device)
    grid_r = torch.tensor(geometry.r_bar, dtype=dtype, device=torch_device)
    grid_z = torch.tensor(geometry.z_bar, dtype=dtype, device=torch_device)
    height, width = geometry.spatial_shape
    vessel = torch.tensor(
        geometry.vessel_mask, dtype=dtype, device=torch_device
    ).reshape(height, width)
    wall_sdf = torch.tensor(
        geometry.wall_sdf_bar, dtype=dtype, device=torch_device
    ).reshape(height, width)

    sensor_features = torch.tensor(
        [_sensor_row(item) for item in sample.sensors],
        dtype=dtype,
        device=torch_device,
    )
    sensor_features, sensor_padding = _pad_features(
        sensor_features, config.sensor_pad_to, name="sensor"
    )
    coil_features = torch.tensor(
        [_coil_row(item) for item in sample.coils],
        dtype=dtype,
        device=torch_device,
    )
    coil_features, coil_padding = _pad_features(
        coil_features, config.coil_pad_to, name="coil"
    )

    z_mesh, r_mesh = torch.meshgrid(grid_z, grid_r, indexing="ij")
    query_features = torch.stack(
        (r_mesh.reshape(-1), z_mesh.reshape(-1), wall_sdf.reshape(-1), vessel.reshape(-1)),
        dim=-1,
    )
    query_features, query_padding = _pad_features(
        query_features, config.query_pad_to, name="query"
    )

    target_flat = torch.tensor(sample.target_psi, dtype=dtype, device=torch_device)
    target_mask_flat = torch.tensor(
        sample.target_mask, dtype=torch.bool, device=torch_device
    )
    if query_features.shape[0] > target_flat.shape[0]:
        pad_count = int(query_features.shape[0] - target_flat.shape[0])
        target_flat = torch.cat((target_flat, target_flat.new_zeros(pad_count)))
        target_mask_flat = torch.cat(
            (
                target_mask_flat,
                torch.zeros(pad_count, dtype=torch.bool, device=torch_device),
            )
        )

    field_features = _build_geofield(
        geometry,
        sample,
        grid_r=grid_r,
        grid_z=grid_z,
        vessel=vessel,
        wall_sdf=wall_sdf,
        splat=config.splat,
        parity_contract=config.physical_information_parity_contract,
    )
    field_target = torch.tensor(
        sample.target_psi, dtype=dtype, device=torch_device
    ).reshape(height, width)
    field_target_mask = torch.tensor(
        sample.target_mask, dtype=torch.bool, device=torch_device
    ).reshape(height, width)

    token_batch = GeoTokenBatch(
        sensor_features=sensor_features.unsqueeze(0),
        sensor_padding_mask=sensor_padding.unsqueeze(0),
        coil_features=coil_features.unsqueeze(0),
        coil_padding_mask=coil_padding.unsqueeze(0),
        query_features=query_features.unsqueeze(0),
        query_padding_mask=query_padding.unsqueeze(0),
        target_psi=target_flat.unsqueeze(0),
        target_mask=target_mask_flat.unsqueeze(0),
    )
    field_batch = GeoFieldBatch(
        features=field_features.unsqueeze(0),
        target_psi=field_target.unsqueeze(0),
        target_mask=field_target_mask.unsqueeze(0),
    )
    manifest = BasicViewManifest(
        builder_config_digest=config.content_digest,
        geometry_digest=geometry.content_digest,
        model_input_digest=sample.model_input_digest,
        splat_digest=config.splat.content_digest,
        physical_information_parity_contract_digest=(
            config.physical_information_parity_contract.content_digest
            if config.physical_information_parity_contract is not None
            else None
        ),
    )
    return PairedBasicViews(token=token_batch, field=field_batch, manifest=manifest)


__all__ = [
    "BasicViewConfig",
    "BasicViewManifest",
    "CANDIDATE_COIL_SPREAD_PARITY_CONTRACT",
    "PairedBasicViews",
    "TOKEN_FIELD_PHYSICAL_PARITY_CONTRACT_VERSION",
    "TokenFieldPhysicalParityContract",
    "assert_token_field_physical_parity",
    "build_basic_views",
]
