"""Explicitly downgraded EXL simulation bridge for engineering smoke tests.

This module is intentionally *not* a formal EXL adapter.  It joins the strict
owner-HDF5 reader to one observed candidate ``exl50u.toml`` geometry only when
the caller opts into both unverified geometry binding and an assumed ``[z,r]``
psi layout.  Every unsupported inference is returned as a machine-readable
formal blocker beside the model-facing smoke objects.

The bridge never imports PTEFIT, never evaluates Green functions, never uses
reconstruction-solver weights as uncertainty, and never exposes IP, TF,
VLoops, or eddy-current placeholders to the official Basic views.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rdsbench.views.schema import (
    CoilType,
    EXLSlice,
    SensorType,
    SmokeCoil,
    SmokeGeometry,
    SmokeSensor,
)

from .exl_real import profile_exl_real_file, read_exl_real_slice
from .exl_sim import ExlSimObservedArray, profile_exl_sim_file, read_exl_sim_slice


EXL_ENGINEERING_SMOKE_BRIDGE_VERSION = (
    "rdsbench.exl-sim-engineering-smoke-bridge.v1"
)
EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION = (
    "rdsbench.exl-real-engineering-smoke-bridge.v1"
)
EXL_ENGINEERING_SMOKE_REFUSED = "exl_engineering_smoke_explicit_opt_in_required"
EXL_ENGINEERING_SMOKE_GEOMETRY_ERROR = "exl_engineering_smoke_geometry_mismatch"

# Fixed engineering scales are physical constants of this smoke bridge, never
# statistics fitted from the requested slice (or from any evaluation data).
EXL_SMOKE_FLUX_SCALE_WB_PER_RAD = 1.0
EXL_SMOKE_PROBE_SCALE_T = 1.0
EXL_SMOKE_AMPERE_TURN_SCALE_A_TURN = 1_000_000.0
EXL_SMOKE_PSI_SCALE_WB_PER_RAD = 1.0

# The real release has no qualified external unit table.  These are deliberately
# unit-agnostic divisors for an execution smoke, not claims about physical units.
EXL_REAL_SMOKE_FLUX_SCALE_RAW = 1.0
EXL_REAL_SMOKE_PROBE_SCALE_RAW = 1.0
EXL_REAL_SMOKE_CURRENT_TURNS_SCALE_RAW = 1_000_000.0
EXL_REAL_SMOKE_PSI_SCALE_RAW = 1.0


class ExlEngineeringSmokeRefused(PermissionError):
    """Raised unless both dangerous engineering-smoke assumptions are explicit."""

    code = EXL_ENGINEERING_SMOKE_REFUSED

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


class ExlEngineeringSmokeGeometryError(ValueError):
    """Raised when the candidate TOML cannot satisfy the observed smoke map."""

    code = EXL_ENGINEERING_SMOKE_GEOMETRY_ERROR

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


@dataclass(frozen=True, slots=True)
class ExlEngineeringSmokeBlocker:
    """One stable reason why a smoke result is ineligible for formal reporting."""

    code: str
    detail: str
    blocks_formal_reporting: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExlEngineeringSmokeProvenance:
    """Machine-readable record of the deliberately provisional bridge choices."""

    bridge_version: str
    mode: str
    smoke_only: bool
    formal: bool
    source_hdf5_path: str
    geometry_toml_path: str
    shot_id: int
    time_index: int
    time_ms: int
    coordinate_center_r_m: float
    coordinate_center_z_m: float
    coordinate_length_scale_m: float
    coordinate_transform: str
    psi_layout: str
    target_kind: str
    geometry_binding_status: str
    probe_mapping_status: str
    flux_mapping_status: str
    coil_current_source_unit: str
    coil_current_conversion_status: str
    mapped_flux_count: int
    mapped_mpt_count: int
    mapped_mpn_count: int
    discarded_mpt_count: int
    discarded_mpn_count: int
    mapped_coil_count: int
    uncertainty_status: str
    installed_status: str
    signal_normalization_status: str
    flux_scale_wb_per_rad: float
    probe_scale_t: float
    ampere_turn_scale_a_turn: float
    psi_scale_wb_per_rad: float
    excluded_inputs: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["excluded_inputs"] = list(self.excluded_inputs)
        return payload


@dataclass(frozen=True, slots=True)
class ExlEngineeringSmokeDigests:
    hdf5_file_sha256: str
    hdf5_schema_fingerprint: str
    geometry_toml_sha256: str
    normalized_geometry_digest: str
    model_input_digest: str
    bridge_digest: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExlEngineeringSmokeResult:
    """Official-view inputs plus an audit record that always says non-formal."""

    geometry: SmokeGeometry
    sample: EXLSlice
    provenance: ExlEngineeringSmokeProvenance
    digests: ExlEngineeringSmokeDigests
    blockers: tuple[ExlEngineeringSmokeBlocker, ...]

    @property
    def smoke_only(self) -> bool:
        return True

    @property
    def formal(self) -> bool:
        return False

    def to_manifest_dict(self) -> dict[str, object]:
        """Return a compact JSON-safe manifest without duplicating field arrays."""

        return {
            "schema": EXL_ENGINEERING_SMOKE_BRIDGE_VERSION,
            "smoke_only": True,
            "formal": False,
            "provenance": self.provenance.to_dict(),
            "digests": self.digests.to_dict(),
            "blockers": [item.to_dict() for item in self.blockers],
            "geometry_summary": {
                "r_count": len(self.geometry.r_bar),
                "z_count": len(self.geometry.z_bar),
                "inside_count": sum(self.geometry.vessel_mask),
            },
            "sample_summary": {
                "sensor_count": len(self.sample.sensors),
                "coil_count": len(self.sample.coils),
                "target_count": len(self.sample.target_psi),
                "target_valid_count": sum(self.sample.target_mask),
            },
        }


@dataclass(frozen=True, slots=True)
class ExlRealEngineeringSmokeProvenance:
    """Audit facts for the deliberately unqualified real-data bridge."""

    bridge_version: str
    mode: str
    source_kind: str
    smoke_only: bool
    formal: bool
    source_hdf5_path: str
    geometry_toml_path: str
    shot_id: int
    time_index: int
    time_value: int
    time_unit_status: str
    coordinate_center_raw: float
    coordinate_center_z_raw: float
    coordinate_length_scale_raw: float
    coordinate_transform: str
    coordinate_unit_status: str
    psi_layout: str
    target_kind: str
    target_lineage_status: str
    geometry_binding_status: str
    channel_identity_status: str
    probe_mapping_status: str
    flux_mapping_status: str
    coil_current_source_unit_status: str
    coil_current_conversion_status: str
    cocos_status: str
    gauge_status: str
    mapped_flux_count: int
    mapped_mpt_count: int
    mapped_mpn_count: int
    mapped_coil_count: int
    uncertainty_status: str
    installed_status: str
    signal_normalization_status: str
    flux_scale_raw: float
    probe_scale_raw: float
    current_turns_scale_raw: float
    psi_scale_raw: float
    excluded_inputs: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["excluded_inputs"] = list(self.excluded_inputs)
        return payload


@dataclass(frozen=True, slots=True)
class ExlRealEngineeringSmokeResult:
    """Model-facing real-data smoke object that can never become formal."""

    geometry: SmokeGeometry
    sample: EXLSlice
    provenance: ExlRealEngineeringSmokeProvenance
    digests: ExlEngineeringSmokeDigests
    blockers: tuple[ExlEngineeringSmokeBlocker, ...]

    @property
    def smoke_only(self) -> bool:
        return True

    @property
    def formal(self) -> bool:
        return False

    def to_manifest_dict(self) -> dict[str, object]:
        return {
            "schema": EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION,
            "source_kind": "exl-real",
            "smoke_only": True,
            "formal": False,
            "provenance": self.provenance.to_dict(),
            "digests": self.digests.to_dict(),
            "blockers": [item.to_dict() for item in self.blockers],
            "geometry_summary": {
                "r_count": len(self.geometry.r_bar),
                "z_count": len(self.geometry.z_bar),
                "inside_count": sum(self.geometry.vessel_mask),
            },
            "sample_summary": {
                "sensor_count": len(self.sample.sensors),
                "coil_count": len(self.sample.coils),
                "target_count": len(self.sample.target_psi),
                "target_valid_count": sum(self.sample.target_mask),
            },
        }


@dataclass(frozen=True, slots=True)
class _CandidateGeometry:
    loops: tuple[dict[str, Any], ...]
    probes: tuple[dict[str, Any], ...]
    pfcoils: tuple[dict[str, Any], ...]
    limiter_r: tuple[float, ...]
    limiter_z: tuple[float, ...]
    file_sha256: str
    resolved_path: str


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _finite_number(value: object, *, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExlEngineeringSmokeGeometryError(f"{location} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ExlEngineeringSmokeGeometryError(f"{location} must be finite")
    return result


def _nonempty_name(value: object, *, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExlEngineeringSmokeGeometryError(f"{location} must be a non-empty string")
    return value.strip()


def _table_list(document: dict[str, Any], name: str, expected: int) -> tuple[dict[str, Any], ...]:
    value = document.get(name)
    if not isinstance(value, list) or len(value) != expected:
        actual = len(value) if isinstance(value, list) else type(value).__name__
        raise ExlEngineeringSmokeGeometryError(
            f"TOML {name} must contain exactly {expected} tables, got {actual}"
        )
    if any(not isinstance(item, dict) for item in value):
        raise ExlEngineeringSmokeGeometryError(f"every TOML {name} entry must be a table")
    return tuple(value)


def _load_candidate_geometry(path: str | Path) -> _CandidateGeometry:
    resolved = Path(path).expanduser().resolve(strict=True)
    raw = resolved.read_bytes()
    try:
        tomllib = importlib.import_module("tomllib")
    except ModuleNotFoundError:
        try:
            # Python 3.10 compatibility only; 3.11+ always takes stdlib tomllib.
            tomllib = importlib.import_module("tomli")
        except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "engineering smoke TOML parsing requires Python 3.11+ stdlib "
                "tomllib, or the `tomli` compatibility dependency on Python 3.10"
            ) from exc
    try:
        document = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ExlEngineeringSmokeGeometryError(f"cannot parse {resolved}: {exc}") from exc
    if not isinstance(document, dict):  # defensive; tomllib currently always returns dict
        raise ExlEngineeringSmokeGeometryError("TOML root must be a table")

    loops = _table_list(document, "loops", 47)
    probes = _table_list(document, "probes", 100)
    pfcoils = _table_list(document, "pfcoils", 15)

    for group_name, rows, required in (
        ("loops", loops, ("name", "r", "z")),
        ("probes", probes, ("name", "r", "z", "angle")),
    ):
        for index, row in enumerate(rows):
            _nonempty_name(row.get("name"), location=f"{group_name}[{index}].name")
            for key in required[1:]:
                _finite_number(row.get(key), location=f"{group_name}[{index}].{key}")

    t_names = tuple(
        _nonempty_name(item.get("name"), location=f"probes[{index}].name")
        for index, item in enumerate(probes[:52])
    )
    n_names = tuple(
        _nonempty_name(item.get("name"), location=f"probes[{index + 52}].name")
        for index, item in enumerate(probes[52:])
    )
    if any(not name.endswith("T") for name in t_names):
        raise ExlEngineeringSmokeGeometryError(
            "candidate probes[0:52] must be the compact *T prefix inventory"
        )
    if any(not name.endswith("N") for name in n_names):
        raise ExlEngineeringSmokeGeometryError(
            "candidate probes[52:100] must be the compact *N prefix inventory"
        )

    expected_coils = ("ICS01",) + tuple(f"IPF{index:02d}" for index in range(1, 15))
    actual_coils: list[str] = []
    for index, row in enumerate(pfcoils):
        actual_coils.append(
            _nonempty_name(row.get("name"), location=f"pfcoils[{index}].name")
        )
        nturns = _finite_number(
            row.get("nturns"), location=f"pfcoils[{index}].nturns"
        )
        if nturns <= 0.0:
            raise ExlEngineeringSmokeGeometryError(
                f"pfcoils[{index}].nturns must be positive"
            )
        _polygon_arrays(row, location=f"pfcoils[{index}]")
    if tuple(actual_coils) != expected_coils:
        raise ExlEngineeringSmokeGeometryError(
            f"pfcoils must be ordered {expected_coils!r}, got {tuple(actual_coils)!r}"
        )

    limiter = document.get("limiter")
    if not isinstance(limiter, dict):
        raise ExlEngineeringSmokeGeometryError("TOML limiter must be one table")
    limiter_r, limiter_z = _polygon_arrays(limiter, location="limiter")
    return _CandidateGeometry(
        loops=loops,
        probes=probes,
        pfcoils=pfcoils,
        limiter_r=limiter_r,
        limiter_z=limiter_z,
        file_sha256=_sha256_bytes(raw),
        resolved_path=str(resolved),
    )


def _polygon_arrays(
    row: dict[str, Any], *, location: str
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    raw_r = row.get("vertices_r")
    raw_z = row.get("vertices_z")
    if not isinstance(raw_r, list) or not isinstance(raw_z, list):
        raise ExlEngineeringSmokeGeometryError(
            f"{location}.vertices_r/z must both be arrays"
        )
    if len(raw_r) != len(raw_z) or len(raw_r) < 3:
        raise ExlEngineeringSmokeGeometryError(
            f"{location}.vertices_r/z must align and contain at least three points"
        )
    vertices_r = tuple(
        _finite_number(value, location=f"{location}.vertices_r[{index}]")
        for index, value in enumerate(raw_r)
    )
    vertices_z = tuple(
        _finite_number(value, location=f"{location}.vertices_z[{index}]")
        for index, value in enumerate(raw_z)
    )
    return vertices_r, vertices_z


def _open_polygon(
    vertices_r: tuple[float, ...], vertices_z: tuple[float, ...]
) -> tuple[tuple[float, float], ...]:
    points = tuple(zip(vertices_r, vertices_z))
    if len(points) > 3 and points[0] == points[-1]:
        points = points[:-1]
    if len(set(points)) < 3:
        raise ExlEngineeringSmokeGeometryError("polygon must contain three distinct vertices")
    return points


def _distance_to_segment(
    r: float,
    z: float,
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dr = end[0] - start[0]
    dz = end[1] - start[1]
    denominator = dr * dr + dz * dz
    if denominator == 0.0:
        return math.hypot(r - start[0], z - start[1])
    fraction = ((r - start[0]) * dr + (z - start[1]) * dz) / denominator
    fraction = min(1.0, max(0.0, fraction))
    return math.hypot(r - (start[0] + fraction * dr), z - (start[1] + fraction * dz))


def _inside_and_distance(
    r: float, z: float, polygon: tuple[tuple[float, float], ...]
) -> tuple[bool, float]:
    edges = tuple(zip(polygon, polygon[1:] + polygon[:1]))
    distances = tuple(_distance_to_segment(r, z, start, end) for start, end in edges)
    distance = min(distances)
    tolerance = 1e-12 * max(1.0, abs(r), abs(z))
    if distance <= tolerance:
        return True, 0.0

    inside = False
    for (r0, z0), (r1, z1) in edges:
        if (z0 > z) == (z1 > z):
            continue
        crossing_r = r0 + (z - z0) * (r1 - r0) / (z1 - z0)
        if r < crossing_r:
            inside = not inside
    return inside, distance if inside else -distance


def _normalization(
    r_grid: tuple[float, ...], z_grid: tuple[float, ...]
) -> tuple[float, float, float, tuple[float, ...], tuple[float, ...]]:
    if len(r_grid) < 2 or any(right <= left for left, right in zip(r_grid, r_grid[1:])):
        raise ExlEngineeringSmokeGeometryError("HDF5 R grid must be strictly increasing")
    if len(z_grid) < 2 or any(right <= left for left, right in zip(z_grid, z_grid[1:])):
        raise ExlEngineeringSmokeGeometryError("HDF5 Z grid must be strictly increasing")
    center_r = 0.5 * (r_grid[0] + r_grid[-1])
    center_z = 0.5 * (z_grid[0] + z_grid[-1])
    length_scale = max(
        0.5 * (r_grid[-1] - r_grid[0]),
        0.5 * (z_grid[-1] - z_grid[0]),
    )
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ExlEngineeringSmokeGeometryError("derived smoke length scale must be positive")
    r_bar = tuple((value - center_r) / length_scale for value in r_grid)
    z_bar = tuple((value - center_z) / length_scale for value in z_grid)
    return center_r, center_z, length_scale, r_bar, z_bar


def _sensor(
    geometry_row: dict[str, Any],
    observation: ExlSimObservedArray,
    source_index: int,
    *,
    sensor_type: SensorType,
    center_r: float,
    center_z: float,
    length_scale: float,
    signal_scale: float,
) -> SmokeSensor:
    if sensor_type is SensorType.MAGNETIC_PROBE:
        angle = math.radians(
            _finite_number(geometry_row.get("angle"), location="probe.angle")
        )
        direction_cos = math.cos(angle)
        direction_sin = math.sin(angle)
        orientation_valid = True
    else:
        direction_cos = 0.0
        direction_sin = 0.0
        orientation_valid = False
    return SmokeSensor(
        sensor_type=sensor_type,
        r_bar=(
            _finite_number(geometry_row.get("r"), location="sensor.r") - center_r
        )
        / length_scale,
        z_bar=(
            _finite_number(geometry_row.get("z"), location="sensor.z") - center_z
        )
        / length_scale,
        direction_cos=direction_cos,
        direction_sin=direction_sin,
        orientation_valid=orientation_valid,
        value=float(observation.values.data[source_index]) / signal_scale,
        installed=True,
        valid=bool(observation.valid_mask.data[source_index]),
        sigma=None,
        solver_weight=float(observation.solver_weight.data[source_index]),
    )


def _coil_geometry_moments(
    row: dict[str, Any], *, center_r: float, center_z: float, length_scale: float
) -> tuple[float, float, float, float]:
    raw_r, raw_z = _polygon_arrays(row, location=f"pfcoil {row.get('name')!r}")
    points = _open_polygon(raw_r, raw_z)
    centroid_r = sum(point[0] for point in points) / len(points)
    centroid_z = sum(point[1] for point in points) / len(points)
    spread_r = math.sqrt(
        sum((point[0] - centroid_r) ** 2 for point in points) / len(points)
    )
    spread_z = math.sqrt(
        sum((point[1] - centroid_z) ** 2 for point in points) / len(points)
    )
    return (
        (centroid_r - center_r) / length_scale,
        (centroid_z - center_z) / length_scale,
        spread_r / length_scale,
        spread_z / length_scale,
    )


def build_exl_sim_engineering_smoke_sample(
    hdf5_path: str | Path,
    geometry_toml_path: str | Path,
    *,
    time_index: int = 0,
    allow_unverified_geometry: bool = False,
    assume_psi_layout_zr: bool = False,
) -> ExlEngineeringSmokeResult:
    """Build one non-formal EXL smoke sample under two explicit assumptions.

    ``allow_unverified_geometry`` acknowledges that the candidate TOML has no
    signed binding to the HDF5 release. ``assume_psi_layout_zr`` acknowledges
    that the owner HDF5 contract does not prove the two physical psi axes.
    Neither flag upgrades the resulting sample; both merely permit engineering
    execution while permanent formal blockers remain attached.
    """

    if allow_unverified_geometry is not True:
        raise ExlEngineeringSmokeRefused(
            "set allow_unverified_geometry=True to acknowledge the unsigned candidate geometry binding"
        )
    if assume_psi_layout_zr is not True:
        raise ExlEngineeringSmokeRefused(
            "set assume_psi_layout_zr=True to acknowledge the unverified inv_result/psi axis order"
        )
    if type(time_index) is not int:
        raise TypeError("time_index must be int")

    profile = profile_exl_sim_file(hdf5_path)
    source = read_exl_sim_slice(hdf5_path, time_index, profile=profile)
    candidate = _load_candidate_geometry(geometry_toml_path)

    return transform_exl_sim_engineering_smoke_core(
        source,
        candidate,
        allow_unverified_geometry=allow_unverified_geometry,
        assume_psi_layout_zr=assume_psi_layout_zr,
    )


def transform_exl_sim_engineering_smoke_core(
    source: Any,
    candidate: _CandidateGeometry,
    *,
    allow_unverified_geometry: bool = False,
    assume_psi_layout_zr: bool = False,
) -> ExlEngineeringSmokeResult:
    """Pure candidate transform shared by legacy and restricted native input.

    ``source`` provides only the grid, three observation arrays, CS/PF currents,
    target and explicit provenance consumed below. It need not contain IP, TF,
    auxiliary channels or privileged fields. No reader or fitter is called.
    The legacy wrapper retains its original acquisition and digest semantics.
    """
    if allow_unverified_geometry is not True:
        raise ExlEngineeringSmokeRefused(
            "set allow_unverified_geometry=True to acknowledge the unsigned candidate geometry binding"
        )
    if assume_psi_layout_zr is not True:
        raise ExlEngineeringSmokeRefused(
            "set assume_psi_layout_zr=True to acknowledge the unverified inv_result/psi axis order"
        )

    r_grid = tuple(float(value) for value in source.grid_r.data)
    z_grid = tuple(float(value) for value in source.grid_z.data)
    center_r, center_z, length_scale, r_bar, z_bar = _normalization(r_grid, z_grid)
    limiter = _open_polygon(candidate.limiter_r, candidate.limiter_z)
    inside: list[bool] = []
    sdf_bar: list[float] = []
    for z_value in z_grid:
        for r_value in r_grid:
            is_inside, signed_distance_m = _inside_and_distance(
                r_value, z_value, limiter
            )
            inside.append(is_inside)
            sdf_bar.append(signed_distance_m / length_scale)
    geometry = SmokeGeometry(
        r_bar=r_bar,
        z_bar=z_bar,
        vessel_mask=tuple(inside),
        wall_sdf_bar=tuple(sdf_bar),
    )

    observed = {item.source_dataset: item for item in source.observations}
    flux = observed["chns/flux"]
    mpt = observed["chns/mpt"]
    mpn = observed["chns/mpn"]
    sensors = tuple(
        _sensor(
            row,
            flux,
            index,
            sensor_type=SensorType.FLUX_LOOP,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
            signal_scale=EXL_SMOKE_FLUX_SCALE_WB_PER_RAD,
        )
        for index, row in enumerate(candidate.loops)
    )
    sensors += tuple(
        _sensor(
            row,
            mpt,
            index,
            sensor_type=SensorType.MAGNETIC_PROBE,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
            signal_scale=EXL_SMOKE_PROBE_SCALE_T,
        )
        for index, row in enumerate(candidate.probes[:52])
    )
    sensors += tuple(
        _sensor(
            row,
            mpn,
            index,
            sensor_type=SensorType.MAGNETIC_PROBE,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
            signal_scale=EXL_SMOKE_PROBE_SCALE_T,
        )
        for index, row in enumerate(candidate.probes[52:])
    )

    currents = {item.source_dataset: item for item in source.coil_currents}
    cs = currents["chns/CS"]
    pf = currents["chns/PF"]
    coils: list[SmokeCoil] = []
    for index, row in enumerate(candidate.pfcoils):
        current = cs if index == 0 else pf
        current_index = 0 if index == 0 else index - 1
        nturns = _finite_number(
            row.get("nturns"), location=f"pfcoils[{index}].nturns"
        )
        centroid_r, centroid_z, spread_r, spread_z = _coil_geometry_moments(
            row,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
        )
        coils.append(
            SmokeCoil(
                coil_type=CoilType.CS if index == 0 else CoilType.PF,
                r_centroid_bar=centroid_r,
                z_centroid_bar=centroid_z,
                r_rms_spread_bar=spread_r,
                z_rms_spread_bar=spread_z,
                ampere_turn=(
                    float(current.values.data[current_index])
                    * nturns
                    / EXL_SMOKE_AMPERE_TURN_SCALE_A_TURN
                ),
                nturns=nturns,
                multiplier=1.0,
                polarity=1,
                installed=True,
                valid=bool(current.valid_mask.data[current_index]),
            )
        )

    expected_psi_shape = (len(z_grid), len(r_grid))
    if source.target.psi.shape != expected_psi_shape:
        raise ExlEngineeringSmokeGeometryError(
            "assumed [z,r] psi shape does not align with the HDF5 Z/R grids: "
            f"{source.target.psi.shape} != {expected_psi_shape}"
        )
    target_psi = tuple(
        float(value) / EXL_SMOKE_PSI_SCALE_WB_PER_RAD
        for value in source.target.psi.data
    )
    target_mask = tuple(
        bool(source_valid) and in_limiter
        for source_valid, in_limiter in zip(source.target.valid_mask.data, inside)
    )
    sample = EXLSlice(
        sensors=sensors,
        coils=tuple(coils),
        target_psi=target_psi,
        target_mask=target_mask,
    )

    provenance = ExlEngineeringSmokeProvenance(
        bridge_version=EXL_ENGINEERING_SMOKE_BRIDGE_VERSION,
        mode="engineering_smoke_only",
        smoke_only=True,
        formal=False,
        source_hdf5_path=source.path,
        geometry_toml_path=candidate.resolved_path,
        shot_id=source.shot_id,
        time_index=source.time_index,
        time_ms=source.time_ms,
        coordinate_center_r_m=center_r,
        coordinate_center_z_m=center_z,
        coordinate_length_scale_m=length_scale,
        coordinate_transform="x_bar=(x-static_grid_midpoint)/max(R_half_span,Z_half_span)",
        psi_layout="assumed row-major [z,r]; not provider-verified",
        target_kind=source.target.target_kind.value,
        geometry_binding_status="candidate TOML binding unverified",
        probe_mapping_status=(
            "unverified prefix assumption: mpt[0:52]->probes[0:52], "
            "mpn[0:48]->probes[52:100]"
        ),
        flux_mapping_status="positional 47-to-47 candidate mapping; unverified binding",
        coil_current_source_unit="A",
        coil_current_conversion_status=(
            "provisional A-turn = HDF5 current A * candidate TOML nturns; "
            "multiplier=1 and polarity=+1 assumed"
        ),
        mapped_flux_count=47,
        mapped_mpt_count=52,
        mapped_mpn_count=48,
        discarded_mpt_count=32,
        discarded_mpn_count=32,
        mapped_coil_count=15,
        uncertainty_status="unknown; sigma=None and precision=0 for every sensor",
        installed_status="assumed true from candidate geometry presence",
        signal_normalization_status=(
            "fixed engineering scales only; no slice/evaluation statistics fitted; "
            "not an approved train-only normalization artifact"
        ),
        flux_scale_wb_per_rad=EXL_SMOKE_FLUX_SCALE_WB_PER_RAD,
        probe_scale_t=EXL_SMOKE_PROBE_SCALE_T,
        ampere_turn_scale_a_turn=EXL_SMOKE_AMPERE_TURN_SCALE_A_TURN,
        psi_scale_wb_per_rad=EXL_SMOKE_PSI_SCALE_WB_PER_RAD,
        excluded_inputs=("chns/IP", "chns/TF", "chns/vloops", "chns/eddy_current"),
    )
    blockers = (
        ExlEngineeringSmokeBlocker(
            "engineering_smoke_only",
            "bridge output is permanently marked smoke_only=true and formal=false",
        ),
        ExlEngineeringSmokeBlocker(
            "geometry_binding_unverified",
            "candidate exl50u.toml has no signed release binding to this HDF5 object",
        ),
        ExlEngineeringSmokeBlocker(
            "probe_prefix_mapping_unverified",
            "84/80 source probes were reduced to candidate 52/48 prefixes without provider identity evidence",
        ),
        ExlEngineeringSmokeBlocker(
            "discarded_probe_channels",
            "32 mpt and 32 mpn values are excluded because this candidate geometry has no matching entries",
        ),
        ExlEngineeringSmokeBlocker(
            "coil_ampere_turn_conversion_provisional",
            "source says A but turns/multiplier/polarity binding is not provider-signed",
        ),
        ExlEngineeringSmokeBlocker(
            "psi_layout_assumed_zr",
            "inv_result/psi physical axis order is assumed [z,r] for smoke execution",
        ),
        ExlEngineeringSmokeBlocker(
            "target_lineage_and_gauge_unknown",
            "psi remains target_kind=unknown with unverified generator lineage and gauge",
        ),
        ExlEngineeringSmokeBlocker(
            "uncertainty_unavailable",
            "no calibrated sigma is available; precision is correctly fixed to zero",
        ),
        ExlEngineeringSmokeBlocker(
            "formal_normalization_unavailable",
            "fixed engineering scales are used instead of an approved train-only normalization artifact",
        ),
    )
    bridge_payload = {
        "bridge_version": EXL_ENGINEERING_SMOKE_BRIDGE_VERSION,
        "hdf5_file_sha256": source.file_sha256,
        "hdf5_schema_fingerprint": source.schema_fingerprint,
        "geometry_toml_sha256": candidate.file_sha256,
        "normalized_geometry_digest": geometry.content_digest,
        "model_input_digest": sample.model_input_digest,
        "shot_id": source.shot_id,
        "time_index": source.time_index,
        "blocker_codes": [item.code for item in blockers],
    }
    digests = ExlEngineeringSmokeDigests(
        hdf5_file_sha256=source.file_sha256,
        hdf5_schema_fingerprint=source.schema_fingerprint,
        geometry_toml_sha256=candidate.file_sha256,
        normalized_geometry_digest=geometry.content_digest,
        model_input_digest=sample.model_input_digest,
        bridge_digest=_canonical_sha256(bridge_payload),
    )
    return ExlEngineeringSmokeResult(
        geometry=geometry,
        sample=sample,
        provenance=provenance,
        digests=digests,
        blockers=blockers,
    )


def build_exl_real_engineering_smoke_sample(
    hdf5_path: str | Path,
    geometry_toml_path: str | Path,
    *,
    time_index: int = 0,
    allow_unverified_geometry: bool = False,
    allow_unverified_real_semantics: bool = False,
) -> ExlRealEngineeringSmokeResult:
    """Build one permanently non-formal real-data execution-smoke sample.

    The two opt-ins acknowledge independent gaps.  The first permits joining
    an unsigned candidate geometry.  The second permits fixed numeric scaling,
    positional 47/52/48 mapping, and candidate turns even though unit, channel,
    COCOS, gauge, and target-lineage evidence is unavailable.  Neither opt-in
    qualifies those assumptions; every one remains a formal blocker.
    """

    if allow_unverified_geometry is not True:
        raise ExlEngineeringSmokeRefused(
            "set allow_unverified_geometry=True to acknowledge the unsigned candidate geometry binding"
        )
    if allow_unverified_real_semantics is not True:
        raise ExlEngineeringSmokeRefused(
            "set allow_unverified_real_semantics=True to acknowledge unqualified units, "
            "positional channel mapping, candidate turns, COCOS, gauge, and target lineage"
        )
    if type(time_index) is not int:
        raise TypeError("time_index must be int")

    profile = profile_exl_real_file(hdf5_path)
    source = read_exl_real_slice(hdf5_path, time_index, profile=profile)
    candidate = _load_candidate_geometry(geometry_toml_path)

    return transform_exl_real_engineering_smoke_core(
        source, candidate, allow_unverified_geometry=allow_unverified_geometry,
        allow_unverified_real_semantics=allow_unverified_real_semantics,
    )


def transform_exl_real_engineering_smoke_core(
    source: Any, candidate: _CandidateGeometry, *,
    allow_unverified_geometry: bool = False,
    allow_unverified_real_semantics: bool = False,
) -> ExlRealEngineeringSmokeResult:
    """Pure legacy REAL candidate transform of restricted, already-read core."""
    if allow_unverified_geometry is not True or allow_unverified_real_semantics is not True:
        raise ExlEngineeringSmokeRefused("explicit candidate geometry and unverified REAL semantics required")

    r_grid = tuple(float(value) for value in source.grid_r.values.data)
    z_grid = tuple(float(value) for value in source.grid_z.values.data)
    center_r, center_z, length_scale, r_bar, z_bar = _normalization(r_grid, z_grid)
    limiter = _open_polygon(candidate.limiter_r, candidate.limiter_z)
    inside: list[bool] = []
    sdf_bar: list[float] = []
    for z_value in z_grid:
        for r_value in r_grid:
            is_inside, signed_distance = _inside_and_distance(r_value, z_value, limiter)
            inside.append(is_inside)
            sdf_bar.append(signed_distance / length_scale)
    geometry = SmokeGeometry(
        r_bar=r_bar,
        z_bar=z_bar,
        vessel_mask=tuple(inside),
        wall_sdf_bar=tuple(sdf_bar),
    )

    observed = {item.source_dataset: item for item in source.observations}
    flux = observed["chns/flux"]
    mpt = observed["chns/mpt"]
    mpn = observed["chns/mpn"]
    for name, item, expected in (
        ("flux", flux, 47),
        ("mpt", mpt, 52),
        ("mpn", mpn, 48),
    ):
        if item.values.shape != (expected,):
            raise ExlEngineeringSmokeGeometryError(
                f"real {name} slice must contain exactly {expected} source positions"
            )
        if item.solver_weight is None:
            raise ExlEngineeringSmokeGeometryError(
                f"real {name} slice is missing its separate solver-weight audit array"
            )

    sensors = tuple(
        _sensor(
            row,
            flux,
            index,
            sensor_type=SensorType.FLUX_LOOP,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
            signal_scale=EXL_REAL_SMOKE_FLUX_SCALE_RAW,
        )
        for index, row in enumerate(candidate.loops)
    )
    sensors += tuple(
        _sensor(
            row,
            mpt,
            index,
            sensor_type=SensorType.MAGNETIC_PROBE,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
            signal_scale=EXL_REAL_SMOKE_PROBE_SCALE_RAW,
        )
        for index, row in enumerate(candidate.probes[:52])
    )
    sensors += tuple(
        _sensor(
            row,
            mpn,
            index,
            sensor_type=SensorType.MAGNETIC_PROBE,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
            signal_scale=EXL_REAL_SMOKE_PROBE_SCALE_RAW,
        )
        for index, row in enumerate(candidate.probes[52:])
    )

    currents = {item.source_dataset: item for item in source.coil_currents}
    cs = currents["chns/CS"]
    pf = currents["chns/PF"]
    if cs.values.shape != () or pf.values.shape != (14,):
        raise ExlEngineeringSmokeGeometryError(
            "real coil slice must contain scalar CS and exactly 14 PF source positions"
        )
    coils: list[SmokeCoil] = []
    for index, row in enumerate(candidate.pfcoils):
        current = cs if index == 0 else pf
        current_index = 0 if index == 0 else index - 1
        nturns = _finite_number(
            row.get("nturns"), location=f"pfcoils[{index}].nturns"
        )
        centroid_r, centroid_z, spread_r, spread_z = _coil_geometry_moments(
            row,
            center_r=center_r,
            center_z=center_z,
            length_scale=length_scale,
        )
        coils.append(
            SmokeCoil(
                coil_type=CoilType.CS if index == 0 else CoilType.PF,
                r_centroid_bar=centroid_r,
                z_centroid_bar=centroid_z,
                r_rms_spread_bar=spread_r,
                z_rms_spread_bar=spread_z,
                ampere_turn=(
                    float(current.values.data[current_index])
                    * nturns
                    / EXL_REAL_SMOKE_CURRENT_TURNS_SCALE_RAW
                ),
                nturns=nturns,
                multiplier=1.0,
                polarity=1,
                installed=True,
                valid=bool(current.valid_mask.data[current_index]),
            )
        )

    expected_psi_shape = (len(z_grid), len(r_grid))
    if source.target.psi.shape != expected_psi_shape:
        raise ExlEngineeringSmokeGeometryError(
            "root-declared [z,r] psi shape does not align with the HDF5 Z/R grids: "
            f"{source.target.psi.shape} != {expected_psi_shape}"
        )
    target_psi = tuple(
        float(value) / EXL_REAL_SMOKE_PSI_SCALE_RAW
        for value in source.target.psi.data
    )
    target_mask = tuple(
        bool(source_valid) and in_limiter
        for source_valid, in_limiter in zip(source.target.valid_mask.data, inside)
    )
    sample = EXLSlice(
        sensors=sensors,
        coils=tuple(coils),
        target_psi=target_psi,
        target_mask=target_mask,
    )

    provenance = ExlRealEngineeringSmokeProvenance(
        bridge_version=EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION,
        mode="engineering_smoke_only",
        source_kind="exl-real",
        smoke_only=True,
        formal=False,
        source_hdf5_path=source.path,
        geometry_toml_path=candidate.resolved_path,
        shot_id=source.shot_id,
        time_index=source.time_index,
        time_value=source.time_value,
        time_unit_status=source.time_unit_status,
        coordinate_center_raw=center_r,
        coordinate_center_z_raw=center_z,
        coordinate_length_scale_raw=length_scale,
        coordinate_transform=(
            "x_bar=(raw_x-static_raw_grid_midpoint)/max(raw_R_half_span,raw_Z_half_span)"
        ),
        coordinate_unit_status=source.unit_lineage_status,
        psi_layout=(
            "source root attribute proves array order [time,nz,nr] => slice [z,r]; "
            "COCOS, gauge, units, and physical coordinate binding remain unverified"
        ),
        target_kind=source.target.target_kind.value,
        target_lineage_status=source.target.target_lineage_status,
        geometry_binding_status="candidate TOML binding unverified",
        channel_identity_status=source.channel_identity_status,
        probe_mapping_status=(
            "exact-width positional engineering map only: mpt[0:52]->candidate probes[0:52], "
            "mpn[0:48]->candidate probes[52:100]; no identity claim"
        ),
        flux_mapping_status=(
            "exact-width positional engineering map only: flux[0:47]->candidate loops[0:47]; "
            "no identity claim"
        ),
        coil_current_source_unit_status=source.unit_lineage_status,
        coil_current_conversion_status=(
            "engineering numeric proxy = raw current * unsigned candidate TOML nturns / fixed scale; "
            "multiplier=1 and polarity=+1 assumed; not qualified A-turn"
        ),
        cocos_status="UNKNOWN/unverified",
        gauge_status="UNKNOWN/unverified",
        mapped_flux_count=47,
        mapped_mpt_count=52,
        mapped_mpn_count=48,
        mapped_coil_count=15,
        uncertainty_status="unknown; sigma=None and precision=0 for every sensor",
        installed_status="assumed true from candidate geometry presence",
        signal_normalization_status=(
            "fixed unit-agnostic engineering divisors only; no slice/evaluation statistics fitted; "
            "not an approved unit table or train-only normalization artifact"
        ),
        flux_scale_raw=EXL_REAL_SMOKE_FLUX_SCALE_RAW,
        probe_scale_raw=EXL_REAL_SMOKE_PROBE_SCALE_RAW,
        current_turns_scale_raw=EXL_REAL_SMOKE_CURRENT_TURNS_SCALE_RAW,
        psi_scale_raw=EXL_REAL_SMOKE_PSI_SCALE_RAW,
        excluded_inputs=("chns/IP", "chns/TF", "chns/vloops", "chns/eddy_current"),
    )
    blockers = (
        ExlEngineeringSmokeBlocker(
            "engineering_smoke_only",
            "bridge output is permanently marked smoke_only=true and formal=false",
        ),
        ExlEngineeringSmokeBlocker(
            "real_unit_lineage_unverified",
            "the frozen real file has no qualified external versioned unit table",
        ),
        ExlEngineeringSmokeBlocker(
            "geometry_binding_unverified",
            "candidate exl50u.toml has no signed release binding to this real HDF5 object",
        ),
        ExlEngineeringSmokeBlocker(
            "real_channel_identity_unverified",
            "47/52/48 shape equality does not prove channel IDs, ordering, signs, or calibration",
        ),
        ExlEngineeringSmokeBlocker(
            "candidate_coordinate_join_unverified",
            "raw R/Z and candidate TOML coordinates are joined numerically without qualified unit/geometry binding",
        ),
        ExlEngineeringSmokeBlocker(
            "coil_turns_conversion_unverified",
            "candidate turns, multiplier, polarity, and current semantics are not provider-signed",
        ),
        ExlEngineeringSmokeBlocker(
            "cocos_and_gauge_unknown",
            "root psi_layout proves array axes only; COCOS, sign, additive gauge, and unit remain unknown",
        ),
        ExlEngineeringSmokeBlocker(
            "target_lineage_unknown",
            "inv_result/psi producer role/config/digests are unqualified so target_kind remains unknown",
        ),
        ExlEngineeringSmokeBlocker(
            "candidate_limiter_mask_unverified",
            "target scoring mask uses an unsigned candidate limiter solely for execution smoke",
        ),
        ExlEngineeringSmokeBlocker(
            "uncertainty_unavailable",
            "no calibrated sigma is available; solver weights are retained only for audit and precision is zero",
        ),
        ExlEngineeringSmokeBlocker(
            "formal_normalization_unavailable",
            "fixed engineering divisors are used instead of approved units and train-only normalization",
        ),
    )
    bridge_payload = {
        "bridge_version": EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION,
        "source_kind": "exl-real",
        "hdf5_file_sha256": source.file_sha256,
        "hdf5_schema_fingerprint": source.schema_fingerprint,
        "geometry_toml_sha256": candidate.file_sha256,
        "normalized_geometry_digest": geometry.content_digest,
        "model_input_digest": sample.model_input_digest,
        "shot_id": source.shot_id,
        "time_index": source.time_index,
        "blocker_codes": [item.code for item in blockers],
    }
    digests = ExlEngineeringSmokeDigests(
        hdf5_file_sha256=source.file_sha256,
        hdf5_schema_fingerprint=source.schema_fingerprint,
        geometry_toml_sha256=candidate.file_sha256,
        normalized_geometry_digest=geometry.content_digest,
        model_input_digest=sample.model_input_digest,
        bridge_digest=_canonical_sha256(bridge_payload),
    )
    return ExlRealEngineeringSmokeResult(
        geometry=geometry,
        sample=sample,
        provenance=provenance,
        digests=digests,
        blockers=blockers,
    )


__all__ = [
    "EXL_ENGINEERING_SMOKE_BRIDGE_VERSION",
    "EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION",
    "EXL_ENGINEERING_SMOKE_GEOMETRY_ERROR",
    "EXL_ENGINEERING_SMOKE_REFUSED",
    "EXL_SMOKE_AMPERE_TURN_SCALE_A_TURN",
    "EXL_SMOKE_FLUX_SCALE_WB_PER_RAD",
    "EXL_SMOKE_PROBE_SCALE_T",
    "EXL_SMOKE_PSI_SCALE_WB_PER_RAD",
    "EXL_REAL_SMOKE_CURRENT_TURNS_SCALE_RAW",
    "EXL_REAL_SMOKE_FLUX_SCALE_RAW",
    "EXL_REAL_SMOKE_PROBE_SCALE_RAW",
    "EXL_REAL_SMOKE_PSI_SCALE_RAW",
    "ExlEngineeringSmokeBlocker",
    "ExlEngineeringSmokeDigests",
    "ExlEngineeringSmokeGeometryError",
    "ExlEngineeringSmokeProvenance",
    "ExlEngineeringSmokeRefused",
    "ExlEngineeringSmokeResult",
    "ExlRealEngineeringSmokeProvenance",
    "ExlRealEngineeringSmokeResult",
    "build_exl_real_engineering_smoke_sample",
    "build_exl_sim_engineering_smoke_sample",
]
