"""Frozen, model-facing schemas for the two official Basic views.

The DTOs in this module are deliberately small analytic/smoke inputs.  They
start *after* source adaptation, information-budget filtering, physical
transforms, and train-only normalization.  In particular, they are not raw EXL
readers and they never infer geometry from an array position or a device name.

All numeric values passed to :func:`rdsbench.views.build_basic_views` are
dimensionless, already-normalized physical quantities.  Stable channel names,
raw array indices, release/device identities, paths, and content hashes are not
represented by any feature column.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


GEOTOKEN_VERSION = "GeoToken-v1"
GEOFIELD_VERSION = "GeoField-v1"
BASIC_VIEW_BUILDER_VERSION = "rdsbench.basic-view-builder.v1"


# Two one-hot physical types + position + orientation + measurement/mask/noise.
# ``sigma`` and ``precision`` are both zero when calibrated uncertainty is
# unavailable.  Precision is derived by the builder as sigma**-2; it is never
# copied from a reconstruction solver weight.
SENSOR_FEATURE_NAMES: tuple[str, ...] = (
    "is_flux_loop",
    "is_magnetic_probe",
    "r_bar",
    "z_bar",
    "direction_cos",
    "direction_sin",
    "orientation_valid",
    "value",
    "installed",
    "valid",
    "sigma",
    "precision",
)
SENSOR_FEATURE_UNITS: tuple[str, ...] = ("1",) * len(SENSOR_FEATURE_NAMES)


# Coil locations/spreads are explicit geometry moments supplied upstream.  The
# view builder does not derive or guess them from raw coil arrays.
COIL_FEATURE_NAMES: tuple[str, ...] = (
    "is_cs",
    "is_pf",
    "r_centroid_bar",
    "z_centroid_bar",
    "r_rms_spread_bar",
    "z_rms_spread_bar",
    "ampere_turn",
    "nturns",
    "multiplier",
    "polarity",
    "installed",
    "valid",
)
COIL_FEATURE_UNITS: tuple[str, ...] = ("1",) * len(COIL_FEATURE_NAMES)


QUERY_FEATURE_NAMES: tuple[str, ...] = (
    "r_bar",
    "z_bar",
    "wall_sdf_bar",
    "vessel_mask",
)
QUERY_FEATURE_UNITS: tuple[str, ...] = ("1",) * len(QUERY_FEATURE_NAMES)


# Indices 0--17 are normative and follow design.md verbatim.  Under the legacy
# default, ``*_density`` denotes a sum of boundary-renormalized, unit-mass
# Gaussian kernels.  A digest-bound non-formal candidate config may instead
# preserve only represented probability mass without changing channel shape.
# Channel 4 is the valid-density-normalized local flux-loop value; the oriented
# probe channels are signed value/orientation densities as specified by the
# design.
GEOFIELD_CHANNEL_NAMES: tuple[str, ...] = (
    "r_bar",
    "z_bar",
    "vessel_mask",
    "wall_sdf_bar",
    "flux_loop_value",
    "flux_loop_valid_density",
    "flux_loop_installed_density",
    "flux_loop_precision_density",
    "probe_value_cos_density",
    "probe_value_sin_density",
    "probe_orientation_cos_density",
    "probe_orientation_sin_density",
    "probe_valid_density",
    "probe_installed_density",
    "probe_precision_density",
    "cs_ampere_turn_source",
    "pf_ampere_turn_source",
    "coil_density",
)
GEOFIELD_CHANNEL_UNITS: tuple[str, ...] = (
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
    "1",
)


SENSOR_FEATURE_INDEX = {name: index for index, name in enumerate(SENSOR_FEATURE_NAMES)}
COIL_FEATURE_INDEX = {name: index for index, name in enumerate(COIL_FEATURE_NAMES)}
QUERY_FEATURE_INDEX = {name: index for index, name in enumerate(QUERY_FEATURE_NAMES)}
GEOFIELD_CHANNEL_INDEX = {
    name: index for index, name in enumerate(GEOFIELD_CHANNEL_NAMES)
}


class SensorType(str, Enum):
    FLUX_LOOP = "flux_loop"
    MAGNETIC_PROBE = "magnetic_probe"


class CoilType(str, Enum):
    CS = "cs"
    PF = "pf"


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _strict_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be bool")
    return value


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class SmokeSensor:
    """One already-filtered and normalized physical sensor observation.

    ``solver_weight`` is accepted solely to make the non-interference contract
    testable.  It is intentionally omitted from every model feature and digest.
    """

    sensor_type: SensorType
    r_bar: float
    z_bar: float
    direction_cos: float
    direction_sin: float
    orientation_valid: bool
    value: float
    installed: bool
    valid: bool
    sigma: float | None = None
    solver_weight: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_type, SensorType):
            raise TypeError("sensor_type must be SensorType")
        for name in ("r_bar", "z_bar", "direction_cos", "direction_sin", "value"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        for name in ("orientation_valid", "installed", "valid"):
            _strict_bool(name, getattr(self, name))
        if self.valid and not self.installed:
            raise ValueError("a valid sensor must be installed")
        if self.sensor_type is SensorType.MAGNETIC_PROBE and self.orientation_valid:
            norm = self.direction_cos**2 + self.direction_sin**2
            if not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("valid probe orientation must be a unit direction")
        if not self.orientation_valid and (
            self.direction_cos != 0.0 or self.direction_sin != 0.0
        ):
            raise ValueError("invalid orientation must use zero direction components")
        if self.sensor_type is SensorType.FLUX_LOOP and self.orientation_valid:
            raise ValueError("flux-loop orientation is not a GeoField-v1 input")
        if self.sigma is not None:
            sigma = _finite("sigma", self.sigma)
            if sigma <= 0.0:
                raise ValueError("sigma must be positive when supplied")
            object.__setattr__(self, "sigma", sigma)
        if self.solver_weight is not None:
            solver_weight = _finite("solver_weight", self.solver_weight)
            if solver_weight < 0.0:
                raise ValueError("solver_weight must be non-negative")
            object.__setattr__(self, "solver_weight", solver_weight)

    @property
    def measurement_usable(self) -> bool:
        """Whether the signal may enter a model value feature."""

        return self.valid and (
            self.sensor_type is SensorType.FLUX_LOOP or self.orientation_valid
        )

    @property
    def precision(self) -> float:
        """Calibrated inverse variance, or zero when it is unknown/unusable."""

        if not self.measurement_usable or self.sigma is None:
            return 0.0
        return 1.0 / (self.sigma * self.sigma)

    def consumed_payload(self) -> dict[str, object]:
        """Return only fields permitted to influence official model views."""

        return {
            "sensor_type": self.sensor_type.value,
            "r_bar": self.r_bar,
            "z_bar": self.z_bar,
            "direction_cos": self.direction_cos,
            "direction_sin": self.direction_sin,
            "orientation_valid": self.orientation_valid,
            "value": self.value if self.measurement_usable else 0.0,
            "installed": self.installed,
            "valid": self.valid,
            "sigma": self.sigma if self.measurement_usable and self.sigma is not None else 0.0,
            "precision": self.precision,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class SmokeCoil:
    """One normalized coil circuit with explicit upstream geometry moments."""

    coil_type: CoilType
    r_centroid_bar: float
    z_centroid_bar: float
    r_rms_spread_bar: float
    z_rms_spread_bar: float
    ampere_turn: float
    nturns: float
    multiplier: float
    polarity: int
    installed: bool
    valid: bool

    def __post_init__(self) -> None:
        if not isinstance(self.coil_type, CoilType):
            raise TypeError("coil_type must be CoilType")
        for name in (
            "r_centroid_bar",
            "z_centroid_bar",
            "r_rms_spread_bar",
            "z_rms_spread_bar",
            "ampere_turn",
            "nturns",
            "multiplier",
        ):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.r_rms_spread_bar < 0.0 or self.z_rms_spread_bar < 0.0:
            raise ValueError("coil RMS spreads must be non-negative")
        if self.nturns <= 0.0:
            raise ValueError("nturns must be positive")
        if self.multiplier == 0.0:
            raise ValueError("multiplier must be non-zero")
        if type(self.polarity) is not int or self.polarity not in (-1, 1):
            raise ValueError("polarity must be exactly -1 or +1")
        for name in ("installed", "valid"):
            _strict_bool(name, getattr(self, name))
        if self.valid and not self.installed:
            raise ValueError("a valid coil current must belong to an installed coil")

    def consumed_payload(self) -> dict[str, object]:
        return {
            "coil_type": self.coil_type.value,
            "r_centroid_bar": self.r_centroid_bar,
            "z_centroid_bar": self.z_centroid_bar,
            "r_rms_spread_bar": self.r_rms_spread_bar,
            "z_rms_spread_bar": self.z_rms_spread_bar,
            "ampere_turn": self.ampere_turn if self.valid else 0.0,
            "nturns": self.nturns,
            "multiplier": self.multiplier,
            "polarity": self.polarity,
            "installed": self.installed,
            "valid": self.valid,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class SmokeGeometry:
    """Explicit normalized grid, vessel mask, and wall SDF for analytic smoke."""

    r_bar: tuple[float, ...]
    z_bar: tuple[float, ...]
    vessel_mask: tuple[bool, ...]
    wall_sdf_bar: tuple[float, ...]

    def __post_init__(self) -> None:
        r_bar = tuple(_finite(f"r_bar[{i}]", value) for i, value in enumerate(self.r_bar))
        z_bar = tuple(_finite(f"z_bar[{i}]", value) for i, value in enumerate(self.z_bar))
        if len(r_bar) < 2 or len(z_bar) < 2:
            raise ValueError("r_bar and z_bar must each contain at least two grid points")
        if any(b <= a for a, b in zip(r_bar, r_bar[1:])):
            raise ValueError("r_bar must be strictly increasing")
        if any(b <= a for a, b in zip(z_bar, z_bar[1:])):
            raise ValueError("z_bar must be strictly increasing")
        object.__setattr__(self, "r_bar", r_bar)
        object.__setattr__(self, "z_bar", z_bar)

        expected = len(r_bar) * len(z_bar)
        vessel_mask = tuple(self.vessel_mask)
        if len(vessel_mask) != expected:
            raise ValueError("vessel_mask must be flat row-major [z, r]")
        for index, value in enumerate(vessel_mask):
            _strict_bool(f"vessel_mask[{index}]", value)
        object.__setattr__(self, "vessel_mask", vessel_mask)

        wall_sdf = tuple(
            _finite(f"wall_sdf_bar[{i}]", value)
            for i, value in enumerate(self.wall_sdf_bar)
        )
        if len(wall_sdf) != expected:
            raise ValueError("wall_sdf_bar must be flat row-major [z, r]")
        object.__setattr__(self, "wall_sdf_bar", wall_sdf)

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return len(self.z_bar), len(self.r_bar)

    @property
    def query_count(self) -> int:
        height, width = self.spatial_shape
        return height * width

    @property
    def content_digest(self) -> str:
        return _canonical_digest(
            {
                "r_bar": self.r_bar,
                "z_bar": self.z_bar,
                "vessel_mask": self.vessel_mask,
                "wall_sdf_bar": self.wall_sdf_bar,
            }
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class EXLSlice:
    """Explicit post-canonicalization slice used only by analytic/EXL smoke.

    The name describes the first smoke consumer, not a raw EXL schema.  It has
    no path, release, channel identity, device identity, or privileged field.
    """

    sensors: tuple[SmokeSensor, ...]
    coils: tuple[SmokeCoil, ...]
    target_psi: tuple[float, ...]
    target_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        sensors = tuple(self.sensors)
        coils = tuple(self.coils)
        if not sensors or any(not isinstance(item, SmokeSensor) for item in sensors):
            raise ValueError("sensors must contain SmokeSensor values")
        if not coils or any(not isinstance(item, SmokeCoil) for item in coils):
            raise ValueError("coils must contain SmokeCoil values")
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "coils", coils)
        target_psi = tuple(
            _finite(f"target_psi[{i}]", value) for i, value in enumerate(self.target_psi)
        )
        target_mask = tuple(self.target_mask)
        if len(target_psi) != len(target_mask):
            raise ValueError("target_psi and target_mask must align")
        for index, value in enumerate(target_mask):
            _strict_bool(f"target_mask[{index}]", value)
        object.__setattr__(self, "target_psi", target_psi)
        object.__setattr__(self, "target_mask", target_mask)

    @classmethod
    def from_arrays(cls, *, sensors, coils, target_psi: np.ndarray,
                    target_mask: np.ndarray) -> EXLSlice:
        """Validate native arrays once and freeze exactly the usual DTO values.

        Readers already hold typed arrays. Vector validation avoids formatting
        and checking 16,641 individual Python scalars per 129x129 frame. The
        ordinary constructor retains its strict scalar checks for external
        callers. This path still validates every pixel, including masked ones,
        and copies values into immutable, flat C-order Python tuples.
        """
        if not isinstance(target_psi, np.ndarray) or target_psi.dtype.kind != "f" or target_psi.dtype.itemsize > 8:
            raise TypeError("target_psi must be a float16/32/64 NumPy array")
        if not isinstance(target_mask, np.ndarray) or target_mask.dtype != np.dtype(bool):
            raise TypeError("target_mask must be a bool NumPy array")
        if np.ma.isMaskedArray(target_psi) or np.ma.isMaskedArray(target_mask):
            raise TypeError("use explicit target_mask, not NumPy masked arrays")
        if target_psi.ndim not in (1, 2) or target_psi.shape != target_mask.shape:
            raise ValueError("target_psi and target_mask must have the same 1D or 2D shape")
        psi = np.asarray(target_psi, dtype=np.float64)
        if not np.isfinite(psi).all():
            raise ValueError("target_psi must be finite")
        sensors, coils = tuple(sensors), tuple(coils)
        if not sensors or any(not isinstance(item, SmokeSensor) for item in sensors):
            raise ValueError("sensors must contain SmokeSensor values")
        if not coils or any(not isinstance(item, SmokeCoil) for item in coils):
            raise ValueError("coils must contain SmokeCoil values")
        result = object.__new__(cls)
        object.__setattr__(result, "sensors", sensors)
        object.__setattr__(result, "coils", coils)
        object.__setattr__(result, "target_psi", tuple(psi.ravel(order="C").tolist()))
        object.__setattr__(result, "target_mask", tuple(target_mask.ravel(order="C").tolist()))
        return result

    def consumed_payload(self) -> dict[str, object]:
        """Canonical, permutation-invariant model-input payload.

        Targets and solver weights are deliberately absent: this digest is for
        the model view, not for supervision or reconstruction-solver lineage.
        """

        sensors = sorted(
            (item.consumed_payload() for item in self.sensors),
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
        coils = sorted(
            (item.consumed_payload() for item in self.coils),
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
        return {"sensors": sensors, "coils": coils}

    @property
    def model_input_digest(self) -> str:
        return _canonical_digest(self.consumed_payload())


__all__ = [
    "BASIC_VIEW_BUILDER_VERSION",
    "COIL_FEATURE_INDEX",
    "COIL_FEATURE_NAMES",
    "COIL_FEATURE_UNITS",
    "GEOFIELD_CHANNEL_INDEX",
    "GEOFIELD_CHANNEL_NAMES",
    "GEOFIELD_CHANNEL_UNITS",
    "GEOFIELD_VERSION",
    "GEOTOKEN_VERSION",
    "QUERY_FEATURE_INDEX",
    "QUERY_FEATURE_NAMES",
    "QUERY_FEATURE_UNITS",
    "SENSOR_FEATURE_INDEX",
    "SENSOR_FEATURE_NAMES",
    "SENSOR_FEATURE_UNITS",
    "CoilType",
    "EXLSlice",
    "SensorType",
    "SmokeCoil",
    "SmokeGeometry",
    "SmokeSensor",
]
