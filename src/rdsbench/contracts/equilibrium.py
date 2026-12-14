"""Strongly typed, source-independent equilibrium data contracts.

The contracts intentionally use only the Python standard library.  Numeric
arrays are represented by :class:`ArrayPayload`: data stay flat and every
payload carries its declared dtype, shape, axis names, and unit.  Adapters are
therefore unable to hide a squeeze, cast, transpose, or missing-value sentinel
behind a convenient container conversion.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TypeAlias


EQUILIBRIUM_CONTRACT_VERSION = "rdsbench.equilibrium-contract.v1"

ARRAY_SCHEMA_VERSION = "rdsbench.array-payload.v1"
SENSOR_SCHEMA_VERSION = "rdsbench.sensor-geometry.v1"
COIL_ELEMENT_SCHEMA_VERSION = "rdsbench.coil-element-geometry.v1"
COIL_SCHEMA_VERSION = "rdsbench.coil-circuit-geometry.v1"
GEOMETRY_SCHEMA_VERSION = "rdsbench.device-geometry-manifest.v1"
OBSERVATION_SCHEMA_VERSION = "rdsbench.observation-set.v1"
MEASURED_SCALAR_SCHEMA_VERSION = "rdsbench.measured-scalar.v1"
DRIVER_SCHEMA_VERSION = "rdsbench.driver-set.v1"
LINEAGE_SCHEMA_VERSION = "rdsbench.target-lineage.v1"
TARGET_SCHEMA_VERSION = "rdsbench.equilibrium-target.v1"
NAMED_ARRAY_SCHEMA_VERSION = "rdsbench.named-array.v1"
SAMPLE_SCHEMA_VERSION = "rdsbench.equilibrium-sample.v1"


class ArrayDType(str, Enum):
    """Portable scalar dtypes allowed in canonical JSON records."""

    BOOL = "bool"
    INT32 = "int32"
    INT64 = "int64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    UTF8 = "utf8"


class TargetKind(str, Enum):
    """The only admissible evidence semantics for a flux target."""

    SYNTHETIC_GROUND_TRUTH = "synthetic_ground_truth"
    SYNTHETIC_REFERENCE_RECONSTRUCTION = "synthetic_reference_reconstruction"
    REAL_REFERENCE_RECONSTRUCTION = "real_reference_reconstruction"
    UNKNOWN = "unknown"


class ValidityReason(str, Enum):
    """Why an observation is or is not physically usable."""

    VALID = "valid"
    NOT_INSTALLED = "not_installed"
    UNREADABLE = "unreadable"
    MISSING = "missing"
    INVALID = "invalid"
    ALIGNMENT_ERROR = "alignment_error"
    UNKNOWN = "unknown"


class CurrentInputKind(str, Enum):
    """Which declared current representation a renderer consumes."""

    RAW_AMPERE = "current_raw_A"
    AMPERE_TURN = "ampere_turn_Aturn"


class LineageRole(str, Enum):
    """Role played by a target producer in the evidence chain."""

    STATE_PROVIDER = "state_provider"
    REFERENCE_SOLVER = "reference_solver"
    UNKNOWN = "unknown"


class SourceKind(str, Enum):
    SYNTHETIC = "synthetic"
    REAL = "real"
    UNKNOWN = "unknown"


class QualificationStatus(str, Enum):
    QUALIFIED = "qualified"
    UNVERIFIED = "unverified"
    REJECTED = "rejected"


MetadataScalar: TypeAlias = str | int | float | bool | None
ArrayScalar: TypeAlias = str | int | float | bool

_SHA256_RE = re.compile(r"(?:sha256:)?[0-9a-fA-F]{64}\Z")


def _require_string(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_optional_string(name: str, value: object) -> str | None:
    if value is None:
        return None
    return _require_string(name, value)


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _optional_finite_float(name: str, value: object) -> float | None:
    if value is None:
        return None
    return _finite_float(name, value)


def _require_digest(name: str, value: object) -> str:
    text = _require_string(name, value)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{name} must be a 64-hex SHA-256 digest, optionally prefixed by 'sha256:'")
    return text


def _tuple_of_strings(name: str, values: Sequence[str], *, non_empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of strings")
    result = tuple(values)
    if non_empty and not result:
        raise ValueError(f"{name} must not be empty")
    for index, value in enumerate(result):
        _require_string(f"{name}[{index}]", value)
    return result


def _freeze_metadata(
    name: str,
    value: Mapping[str, MetadataScalar],
    *,
    non_empty: bool = True,
) -> Mapping[str, MetadataScalar]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    frozen: dict[str, MetadataScalar] = {}
    for key, item in value.items():
        _require_string(f"{name} key", key)
        if item is not None and type(item) not in (str, int, float, bool):
            raise TypeError(f"{name}[{key!r}] must be a JSON scalar or null")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{name}[{key!r}] must be finite")
        frozen[key] = item
    if non_empty and not frozen:
        raise ValueError(f"{name} must not be empty")
    return MappingProxyType(dict(sorted(frozen.items())))


def _require_schema(actual: object, expected: str, owner: str) -> None:
    if actual != expected:
        raise ValueError(f"{owner}.schema_version must be {expected!r}, got {actual!r}")


def _require_unique(name: str, values: Sequence[str]) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique identities")


def _require_array(
    name: str,
    value: ArrayPayload,
    *,
    dtype: ArrayDType | tuple[ArrayDType, ...] | None = None,
    shape: tuple[int, ...] | None = None,
    axes: tuple[str, ...] | None = None,
    unit: str | None = None,
) -> None:
    if not isinstance(value, ArrayPayload):
        raise TypeError(f"{name} must be ArrayPayload")
    allowed = (dtype,) if isinstance(dtype, ArrayDType) else dtype
    if allowed is not None and value.dtype not in allowed:
        expected = ", ".join(item.value for item in allowed)
        raise TypeError(f"{name}.dtype must be one of ({expected}), got {value.dtype.value}")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name}.shape must be {shape}, got {value.shape}")
    if axes is not None and value.axes != axes:
        raise ValueError(f"{name}.axes must be {axes}, got {value.axes}")
    if unit is not None and value.unit != unit:
        raise ValueError(f"{name}.unit must be {unit!r}, got {value.unit!r}")


@dataclass(frozen=True, slots=True, kw_only=True)
class ArrayPayload:
    """Flat row-major array with explicit portable representation metadata."""

    data: tuple[ArrayScalar, ...]
    dtype: ArrayDType
    shape: tuple[int, ...]
    axes: tuple[str, ...]
    unit: str
    schema_version: str = ARRAY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, ARRAY_SCHEMA_VERSION, type(self).__name__)
        if not isinstance(self.dtype, ArrayDType):
            raise TypeError("ArrayPayload.dtype must be an ArrayDType enum")

        if isinstance(self.data, (str, bytes)) or not isinstance(self.data, Sequence):
            raise TypeError("ArrayPayload.data must be a flat sequence")
        data = tuple(self.data)
        object.__setattr__(self, "data", data)

        if not isinstance(self.shape, Sequence) or isinstance(self.shape, (str, bytes)):
            raise TypeError("ArrayPayload.shape must be a sequence of dimensions")
        shape = tuple(self.shape)
        for index, dimension in enumerate(shape):
            if type(dimension) is not int or dimension < 0:
                raise ValueError(f"ArrayPayload.shape[{index}] must be a non-negative integer")
        object.__setattr__(self, "shape", shape)

        axes = _tuple_of_strings("ArrayPayload.axes", self.axes)
        if len(axes) != len(shape):
            raise ValueError("ArrayPayload.axes length must equal array rank")
        _require_unique("ArrayPayload.axes", axes)
        object.__setattr__(self, "axes", axes)
        _require_string("ArrayPayload.unit", self.unit)

        expected_size = math.prod(shape) if shape else 1
        if len(data) != expected_size:
            raise ValueError(
                f"ArrayPayload.data has {len(data)} values but declared shape {shape} requires {expected_size}"
            )
        for index, item in enumerate(data):
            self._validate_scalar(index, item)

    def _validate_scalar(self, index: int, item: ArrayScalar) -> None:
        name = f"ArrayPayload.data[{index}]"
        if self.dtype is ArrayDType.BOOL:
            _require_bool(name, item)
            return
        if self.dtype in (ArrayDType.INT32, ArrayDType.INT64):
            if type(item) is not int:
                raise TypeError(f"{name} must be int for dtype {self.dtype.value}")
            return
        if self.dtype in (ArrayDType.FLOAT32, ArrayDType.FLOAT64):
            if type(item) is not float:
                raise TypeError(f"{name} must be float for dtype {self.dtype.value}; implicit casts are forbidden")
            if not math.isfinite(item):
                raise ValueError(f"{name} must be finite; missing/invalid values require an explicit mask")
            return
        if self.dtype is ArrayDType.UTF8:
            _require_string(name, item)
            return
        raise TypeError(f"unsupported ArrayPayload dtype {self.dtype!r}")

    @property
    def size(self) -> int:
        return len(self.data)


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorGeometry:
    channel_id: str
    raw_name: str
    sensor_type: str
    subgroup: str | None
    r_m: float
    z_m: float
    cos_angle: float | None
    sin_angle: float | None
    orientation_valid: bool
    raw_unit: str
    canonical_unit: str
    sign: float
    installed: bool
    raw_readable: bool
    calibration_identity: str | None
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = SENSOR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, SENSOR_SCHEMA_VERSION, type(self).__name__)
        for name in ("channel_id", "raw_name", "sensor_type", "raw_unit", "canonical_unit"):
            _require_string(name, getattr(self, name))
        _require_optional_string("subgroup", self.subgroup)
        _require_optional_string("calibration_identity", self.calibration_identity)
        object.__setattr__(self, "r_m", _finite_float("r_m", self.r_m))
        object.__setattr__(self, "z_m", _finite_float("z_m", self.z_m))
        _require_bool("orientation_valid", self.orientation_valid)
        _require_bool("installed", self.installed)
        _require_bool("raw_readable", self.raw_readable)
        if self.raw_readable and not self.installed:
            raise ValueError("raw_readable cannot be true for a sensor that is not installed")

        if self.orientation_valid:
            cos_angle = _finite_float("cos_angle", self.cos_angle)
            sin_angle = _finite_float("sin_angle", self.sin_angle)
            if not math.isclose(cos_angle * cos_angle + sin_angle * sin_angle, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("cos_angle and sin_angle must form a unit direction")
            object.__setattr__(self, "cos_angle", cos_angle)
            object.__setattr__(self, "sin_angle", sin_angle)
        elif self.cos_angle is not None or self.sin_angle is not None:
            raise ValueError("orientation values must be null when orientation_valid is false")

        sign = _finite_float("sign", self.sign)
        if sign not in (-1.0, 1.0):
            raise ValueError("sign must be exactly -1 or +1")
        object.__setattr__(self, "sign", sign)
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class CoilElementGeometry:
    element_id: str
    cross_section_kind: str
    r_m: float
    z_m: float
    width_m: float
    height_m: float
    angle1_deg: float
    angle2_deg: float
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = COIL_ELEMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, COIL_ELEMENT_SCHEMA_VERSION, type(self).__name__)
        _require_string("element_id", self.element_id)
        _require_string("cross_section_kind", self.cross_section_kind)
        for name in ("r_m", "z_m", "width_m", "height_m", "angle1_deg", "angle2_deg"):
            value = _finite_float(name, getattr(self, name))
            if name in ("width_m", "height_m") and value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class CoilCircuitGeometry:
    circuit_id: str
    circuit_type: str
    elements: tuple[CoilElementGeometry, ...]
    turn_weights: tuple[float, ...]
    nturns: float
    multiplier: float
    polarity: int
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = COIL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, COIL_SCHEMA_VERSION, type(self).__name__)
        _require_string("circuit_id", self.circuit_id)
        _require_string("circuit_type", self.circuit_type)
        elements = tuple(self.elements)
        if not elements or any(not isinstance(item, CoilElementGeometry) for item in elements):
            raise ValueError("elements must contain at least one CoilElementGeometry")
        _require_unique("elements.element_id", tuple(item.element_id for item in elements))
        object.__setattr__(self, "elements", elements)

        if isinstance(self.turn_weights, (str, bytes)) or not isinstance(self.turn_weights, Sequence):
            raise TypeError("turn_weights must be a sequence")
        weights = tuple(_finite_float(f"turn_weights[{index}]", item) for index, item in enumerate(self.turn_weights))
        if len(weights) != len(elements):
            raise ValueError("turn_weights must align one-to-one with elements")
        if not any(item != 0.0 for item in weights):
            raise ValueError("turn_weights must contain at least one non-zero winding weight")
        object.__setattr__(self, "turn_weights", weights)

        nturns = _finite_float("nturns", self.nturns)
        multiplier = _finite_float("multiplier", self.multiplier)
        if nturns <= 0.0:
            raise ValueError("nturns must be positive")
        if multiplier == 0.0:
            raise ValueError("multiplier must be non-zero")
        if type(self.polarity) is not int or self.polarity not in (-1, 1):
            raise ValueError("polarity must be exactly -1 or +1")
        object.__setattr__(self, "nturns", nturns)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class DeviceGeometryManifest:
    device_id: str
    geometry_version: str
    coordinate_convention: str
    cocos: int | None
    gauge_identity: str
    r0_m: float
    z0_m: float
    a0_m: float
    bref_t: float
    sensors: tuple[SensorGeometry, ...]
    coils: tuple[CoilCircuitGeometry, ...]
    passive_elements: tuple[CoilElementGeometry, ...]
    output_grid_r: ArrayPayload
    output_grid_z: ArrayPayload
    first_wall_rz: ArrayPayload
    vessel_rz: ArrayPayload
    wall_sdf: ArrayPayload | None
    renderer_discretization: Mapping[str, MetadataScalar]
    channel_inventory_digest: str
    green_identity: str | None
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = GEOMETRY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, GEOMETRY_SCHEMA_VERSION, type(self).__name__)
        for name in ("device_id", "geometry_version", "coordinate_convention", "gauge_identity"):
            _require_string(name, getattr(self, name))
        if self.cocos is not None and (type(self.cocos) is not int or self.cocos <= 0):
            raise ValueError("cocos must be a positive integer or null")
        _require_optional_string("green_identity", self.green_identity)
        object.__setattr__(
            self,
            "channel_inventory_digest",
            _require_digest("channel_inventory_digest", self.channel_inventory_digest),
        )

        for name in ("r0_m", "z0_m", "a0_m", "bref_t"):
            value = _finite_float(name, getattr(self, name))
            if name in ("r0_m", "a0_m", "bref_t") and value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)

        sensors = tuple(self.sensors)
        coils = tuple(self.coils)
        passive_elements = tuple(self.passive_elements)
        if not sensors or any(not isinstance(item, SensorGeometry) for item in sensors):
            raise ValueError("sensors must contain at least one SensorGeometry")
        if not coils or any(not isinstance(item, CoilCircuitGeometry) for item in coils):
            raise ValueError("coils must contain at least one CoilCircuitGeometry")
        if any(not isinstance(item, CoilElementGeometry) for item in passive_elements):
            raise TypeError("passive_elements must contain only CoilElementGeometry records")
        _require_unique("sensors.channel_id", tuple(item.channel_id for item in sensors))
        _require_unique("coils.circuit_id", tuple(item.circuit_id for item in coils))
        _require_unique("passive_elements.element_id", tuple(item.element_id for item in passive_elements))
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "coils", coils)
        object.__setattr__(self, "passive_elements", passive_elements)

        float_dtypes = (ArrayDType.FLOAT32, ArrayDType.FLOAT64)
        _require_array("output_grid_r", self.output_grid_r, dtype=float_dtypes, axes=("r",), unit="m")
        _require_array("output_grid_z", self.output_grid_z, dtype=float_dtypes, axes=("z",), unit="m")
        if self.output_grid_r.shape[0] < 2 or self.output_grid_z.shape[0] < 2:
            raise ValueError("output grids must each contain at least two coordinates")
        if any(b <= a for a, b in zip(self.output_grid_r.data, self.output_grid_r.data[1:])):
            raise ValueError("output_grid_r coordinates must be strictly increasing")
        if any(b <= a for a, b in zip(self.output_grid_z.data, self.output_grid_z.data[1:])):
            raise ValueError("output_grid_z coordinates must be strictly increasing")

        for name, array in (("first_wall_rz", self.first_wall_rz), ("vessel_rz", self.vessel_rz)):
            _require_array(name, array, dtype=float_dtypes, axes=("vertex", "coordinate"), unit="m")
            if len(array.shape) != 2 or array.shape[0] < 3 or array.shape[1] != 2:
                raise ValueError(f"{name} must have shape (at_least_3_vertices, 2)")
        if self.wall_sdf is not None:
            _require_array(
                "wall_sdf",
                self.wall_sdf,
                dtype=float_dtypes,
                shape=(self.output_grid_z.shape[0], self.output_grid_r.shape[0]),
                axes=("z", "r"),
                unit="m",
            )
        object.__setattr__(
            self,
            "renderer_discretization",
            _freeze_metadata("renderer_discretization", self.renderer_discretization),
        )
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))

    @property
    def content_digest(self) -> str:
        from .serialization import canonical_json_sha256

        return canonical_json_sha256(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationSet:
    observation_set_id: str
    observation_type: str
    channel_ids: tuple[str, ...]
    values: ArrayPayload
    installed_mask: ArrayPayload
    valid_mask: ArrayPayload
    validity_reason: tuple[ValidityReason, ...]
    solver_weight: ArrayPayload | None
    sigma: ArrayPayload | None
    covariance: ArrayPayload | None
    source_times: ArrayPayload | None
    aligned_time_s: float | None
    channel_inventory_digest: str
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = OBSERVATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, OBSERVATION_SCHEMA_VERSION, type(self).__name__)
        _require_string("observation_set_id", self.observation_set_id)
        _require_string("observation_type", self.observation_type)
        channel_ids = _tuple_of_strings("channel_ids", self.channel_ids, non_empty=True)
        _require_unique("channel_ids", channel_ids)
        object.__setattr__(self, "channel_ids", channel_ids)
        object.__setattr__(
            self,
            "channel_inventory_digest",
            _require_digest("channel_inventory_digest", self.channel_inventory_digest),
        )

        count = len(channel_ids)
        float_dtypes = (ArrayDType.FLOAT32, ArrayDType.FLOAT64)
        _require_array("values", self.values, dtype=float_dtypes, shape=(count,), axes=("channel",))
        _require_array(
            "installed_mask",
            self.installed_mask,
            dtype=ArrayDType.BOOL,
            shape=(count,),
            axes=("channel",),
            unit="1",
        )
        _require_array(
            "valid_mask",
            self.valid_mask,
            dtype=ArrayDType.BOOL,
            shape=(count,),
            axes=("channel",),
            unit="1",
        )

        reasons = tuple(self.validity_reason)
        if len(reasons) != count or any(not isinstance(item, ValidityReason) for item in reasons):
            raise ValueError("validity_reason must contain one ValidityReason enum per channel")
        object.__setattr__(self, "validity_reason", reasons)
        for index, (installed, valid, reason) in enumerate(
            zip(self.installed_mask.data, self.valid_mask.data, reasons)
        ):
            if valid and not installed:
                raise ValueError(f"channel {index} cannot be valid when it is not installed")
            if valid and reason is not ValidityReason.VALID:
                raise ValueError(f"channel {index} is valid but validity_reason is {reason.value!r}")
            if not valid and reason is ValidityReason.VALID:
                raise ValueError(f"channel {index} is invalid but validity_reason is 'valid'")

        if self.solver_weight is not None:
            _require_array(
                "solver_weight",
                self.solver_weight,
                dtype=float_dtypes,
                shape=(count,),
                axes=("channel",),
                unit="1",
            )
            if any(item < 0.0 for item in self.solver_weight.data):
                raise ValueError("solver_weight values must be non-negative")
        if self.sigma is not None:
            _require_array(
                "sigma",
                self.sigma,
                dtype=float_dtypes,
                shape=(count,),
                axes=("channel",),
                unit=self.values.unit,
            )
            if any(item <= 0.0 for item in self.sigma.data):
                raise ValueError("sigma values must be positive when supplied")
        if self.covariance is not None:
            _require_array(
                "covariance",
                self.covariance,
                dtype=float_dtypes,
                shape=(count, count),
                axes=("channel_row", "channel_col"),
            )
        if self.source_times is not None:
            _require_array(
                "source_times",
                self.source_times,
                dtype=float_dtypes,
                shape=(count,),
                axes=("channel",),
                unit="s",
            )
        object.__setattr__(self, "aligned_time_s", _optional_finite_float("aligned_time_s", self.aligned_time_s))
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasuredScalar:
    quantity_id: str
    value: float | None
    valid: bool
    unit: str
    source_identity: str | None
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = MEASURED_SCALAR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, MEASURED_SCALAR_SCHEMA_VERSION, type(self).__name__)
        _require_string("quantity_id", self.quantity_id)
        _require_string("unit", self.unit)
        _require_bool("valid", self.valid)
        _require_optional_string("source_identity", self.source_identity)
        if self.valid:
            if self.value is None:
                raise ValueError("a valid measured scalar must carry a value")
            object.__setattr__(self, "value", _finite_float("value", self.value))
            _require_string("source_identity", self.source_identity)
        elif self.value is not None:
            raise ValueError("an invalid measured scalar must use null, not a numeric sentinel")
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class DriverSet:
    driver_set_id: str
    circuit_ids: tuple[str, ...]
    current_raw: ArrayPayload
    ampere_turn: ArrayPayload
    valid_mask: ArrayPayload
    current_input_kind: CurrentInputKind
    turn_rule_identity: str
    measured_ip: MeasuredScalar | None
    bt: MeasuredScalar | None
    bt_reference_radius: MeasuredScalar | None
    fvac: MeasuredScalar | None
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = DRIVER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, DRIVER_SCHEMA_VERSION, type(self).__name__)
        _require_string("driver_set_id", self.driver_set_id)
        _require_string("turn_rule_identity", self.turn_rule_identity)
        if not isinstance(self.current_input_kind, CurrentInputKind):
            raise TypeError("current_input_kind must be a CurrentInputKind enum")
        circuit_ids = _tuple_of_strings("circuit_ids", self.circuit_ids, non_empty=True)
        _require_unique("circuit_ids", circuit_ids)
        object.__setattr__(self, "circuit_ids", circuit_ids)
        count = len(circuit_ids)
        float_dtypes = (ArrayDType.FLOAT32, ArrayDType.FLOAT64)
        _require_array(
            "current_raw",
            self.current_raw,
            dtype=float_dtypes,
            shape=(count,),
            axes=("circuit",),
            unit="A",
        )
        _require_array(
            "ampere_turn",
            self.ampere_turn,
            dtype=float_dtypes,
            shape=(count,),
            axes=("circuit",),
            unit="A.turn",
        )
        _require_array(
            "valid_mask",
            self.valid_mask,
            dtype=ArrayDType.BOOL,
            shape=(count,),
            axes=("circuit",),
            unit="1",
        )

        for name, value, expected_unit in (
            ("measured_ip", self.measured_ip, "A"),
            ("bt", self.bt, "T"),
            ("bt_reference_radius", self.bt_reference_radius, "m"),
            ("fvac", self.fvac, "T.m"),
        ):
            if value is not None:
                if not isinstance(value, MeasuredScalar):
                    raise TypeError(f"{name} must be MeasuredScalar or null")
                if value.unit != expected_unit:
                    raise ValueError(f"{name}.unit must be {expected_unit!r}")

        if (
            self.bt is not None
            and self.bt_reference_radius is not None
            and self.fvac is not None
            and self.bt.valid
            and self.bt_reference_radius.valid
            and self.fvac.valid
        ):
            expected = self.bt.value * self.bt_reference_radius.value  # type: ignore[operator]
            if not math.isclose(self.fvac.value, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("fvac must equal bt * bt_reference_radius when all three are valid")
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class TargetLineage:
    lineage_id: str
    producer_role: LineageRole
    source_kind: SourceKind
    qualification_status: QualificationStatus
    producer_identity: str
    producer_version: str
    state_id: str | None
    shot_id: str | int | None
    config_digest: str
    input_digests: tuple[str, ...]
    output_digest: str
    evidence_digest: str
    parent_lineage_ids: tuple[str, ...]
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = LINEAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, LINEAGE_SCHEMA_VERSION, type(self).__name__)
        for name in ("lineage_id", "producer_identity", "producer_version"):
            _require_string(name, getattr(self, name))
        for name, enum_type in (
            ("producer_role", LineageRole),
            ("source_kind", SourceKind),
            ("qualification_status", QualificationStatus),
        ):
            if not isinstance(getattr(self, name), enum_type):
                raise TypeError(f"{name} must be a {enum_type.__name__} enum")
        _require_optional_string("state_id", self.state_id)
        if self.shot_id is not None:
            if isinstance(self.shot_id, bool) or not isinstance(self.shot_id, (str, int)):
                raise TypeError("shot_id must be str, int, or null")
            if isinstance(self.shot_id, str):
                _require_string("shot_id", self.shot_id)
        if self.source_kind is SourceKind.SYNTHETIC and self.state_id is None:
            raise ValueError("synthetic lineage requires state_id")
        if self.source_kind is SourceKind.REAL and self.shot_id is None:
            raise ValueError("real lineage requires shot_id")
        if self.producer_role is LineageRole.STATE_PROVIDER and self.source_kind is not SourceKind.SYNTHETIC:
            raise ValueError("state_provider lineage must be synthetic")
        object.__setattr__(self, "config_digest", _require_digest("config_digest", self.config_digest))
        input_digests = tuple(self.input_digests)
        if not input_digests:
            raise ValueError("input_digests must contain the explicit generator/solver inputs")
        for index, digest in enumerate(input_digests):
            _require_digest(f"input_digests[{index}]", digest)
        object.__setattr__(self, "input_digests", input_digests)
        object.__setattr__(self, "output_digest", _require_digest("output_digest", self.output_digest))
        object.__setattr__(self, "evidence_digest", _require_digest("evidence_digest", self.evidence_digest))
        parent_ids = _tuple_of_strings("parent_lineage_ids", self.parent_lineage_ids)
        _require_unique("parent_lineage_ids", parent_ids)
        object.__setattr__(self, "parent_lineage_ids", parent_ids)
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class EquilibriumTarget:
    target_id: str
    psi: ArrayPayload
    valid_mask: ArrayPayload
    target_kind: TargetKind
    layout: str
    gauge_identity: str
    generator_lineage: TargetLineage | None
    solver_lineage: TargetLineage | None
    quality_status: QualificationStatus
    quality: Mapping[str, MetadataScalar]
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = TARGET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, TARGET_SCHEMA_VERSION, type(self).__name__)
        _require_string("target_id", self.target_id)
        _require_string("layout", self.layout)
        _require_string("gauge_identity", self.gauge_identity)
        if not isinstance(self.target_kind, TargetKind):
            raise TypeError("target_kind must be a TargetKind enum")
        if not isinstance(self.quality_status, QualificationStatus):
            raise TypeError("quality_status must be a QualificationStatus enum")
        float_dtypes = (ArrayDType.FLOAT32, ArrayDType.FLOAT64)
        _require_array("psi", self.psi, dtype=float_dtypes, unit="Wb/rad")
        if len(self.psi.shape) != 2:
            raise ValueError("psi must be rank 2 with explicit spatial axes")
        _require_array(
            "valid_mask",
            self.valid_mask,
            dtype=ArrayDType.BOOL,
            shape=self.psi.shape,
            axes=self.psi.axes,
            unit="1",
        )
        if self.generator_lineage is not None and not isinstance(self.generator_lineage, TargetLineage):
            raise TypeError("generator_lineage must be TargetLineage or null")
        if self.solver_lineage is not None and not isinstance(self.solver_lineage, TargetLineage):
            raise TypeError("solver_lineage must be TargetLineage or null")

        if (
            self.target_kind is not TargetKind.UNKNOWN
            and self.quality_status is not QualificationStatus.QUALIFIED
        ):
            raise ValueError("a formal target kind requires qualified target quality status")

        if self.target_kind is TargetKind.SYNTHETIC_GROUND_TRUTH:
            lineage = self.generator_lineage
            if lineage is None:
                raise ValueError("synthetic_ground_truth requires explicit qualified generator_lineage")
            if (
                lineage.producer_role is not LineageRole.STATE_PROVIDER
                or lineage.source_kind is not SourceKind.SYNTHETIC
                or lineage.qualification_status is not QualificationStatus.QUALIFIED
                or lineage.state_id is None
            ):
                raise ValueError(
                    "synthetic_ground_truth requires qualified synthetic state_provider lineage with state_id"
                )
            if self.solver_lineage is not None:
                raise ValueError("synthetic_ground_truth cannot be promoted from a reference solver lineage")
        elif self.target_kind is TargetKind.SYNTHETIC_REFERENCE_RECONSTRUCTION:
            self._require_reference_solver(SourceKind.SYNTHETIC)
        elif self.target_kind is TargetKind.REAL_REFERENCE_RECONSTRUCTION:
            self._require_reference_solver(SourceKind.REAL)

        object.__setattr__(self, "quality", _freeze_metadata("quality", self.quality, non_empty=False))
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))

    def _require_reference_solver(self, expected_source: SourceKind) -> None:
        lineage = self.solver_lineage
        if lineage is None:
            raise ValueError(f"{self.target_kind.value} requires explicit qualified solver_lineage")
        if (
            lineage.producer_role is not LineageRole.REFERENCE_SOLVER
            or lineage.source_kind is not expected_source
            or lineage.qualification_status is not QualificationStatus.QUALIFIED
        ):
            raise ValueError(
                f"{self.target_kind.value} requires qualified {expected_source.value} reference_solver lineage"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class NamedArray:
    name: str
    payload: ArrayPayload
    reason: str
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = NAMED_ARRAY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, NAMED_ARRAY_SCHEMA_VERSION, type(self).__name__)
        _require_string("name", self.name)
        _require_string("reason", self.reason)
        if not isinstance(self.payload, ArrayPayload):
            raise TypeError("payload must be ArrayPayload")
        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))


@dataclass(frozen=True, slots=True, kw_only=True)
class EquilibriumSample:
    release_id: str
    sample_id: str
    shot_id: str | int | None
    time_s: float | None
    state_id: str | None
    family_id: str | None
    geometry_digest: str
    split_identity: str | None
    raw_pointer: str
    observations: tuple[ObservationSet, ...]
    drivers: DriverSet
    target: EquilibriumTarget | None
    query_grid_identity: str
    query_coordinates: ArrayPayload | None
    privileged_fields: tuple[NamedArray, ...]
    provenance: Mapping[str, MetadataScalar]
    schema_version: str = SAMPLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version, SAMPLE_SCHEMA_VERSION, type(self).__name__)
        for name in ("release_id", "sample_id", "raw_pointer", "query_grid_identity"):
            _require_string(name, getattr(self, name))
        _require_optional_string("state_id", self.state_id)
        _require_optional_string("family_id", self.family_id)
        _require_optional_string("split_identity", self.split_identity)
        object.__setattr__(self, "geometry_digest", _require_digest("geometry_digest", self.geometry_digest))

        if self.shot_id is not None:
            if isinstance(self.shot_id, bool) or not isinstance(self.shot_id, (str, int)):
                raise TypeError("shot_id must be str, int, or null")
            if isinstance(self.shot_id, str):
                _require_string("shot_id", self.shot_id)
        object.__setattr__(self, "time_s", _optional_finite_float("time_s", self.time_s))
        if self.shot_id is None and self.time_s is not None:
            raise ValueError("time_s cannot be present without shot_id")
        if self.shot_id is not None and self.time_s is None:
            raise ValueError("shot_id samples require an explicit time_s")
        if self.shot_id is None and self.state_id is None:
            raise ValueError("sample requires a shot/time identity, a state_id, or both")

        observations = tuple(self.observations)
        if not observations or any(not isinstance(item, ObservationSet) for item in observations):
            raise ValueError("observations must contain at least one ObservationSet")
        _require_unique(
            "observations.observation_set_id",
            tuple(item.observation_set_id for item in observations),
        )
        all_channel_ids = tuple(channel for group in observations for channel in group.channel_ids)
        _require_unique("observations.channel_ids", all_channel_ids)
        object.__setattr__(self, "observations", observations)
        if not isinstance(self.drivers, DriverSet):
            raise TypeError("drivers must be DriverSet")
        if self.target is not None and not isinstance(self.target, EquilibriumTarget):
            raise TypeError("target must be EquilibriumTarget or null")

        if self.query_coordinates is not None:
            _require_array(
                "query_coordinates",
                self.query_coordinates,
                dtype=(ArrayDType.FLOAT32, ArrayDType.FLOAT64),
                axes=("query", "coordinate"),
                unit="m",
            )
            if len(self.query_coordinates.shape) != 2 or self.query_coordinates.shape[1] != 2:
                raise ValueError("query_coordinates must have shape (query, 2)")

        privileged_fields = tuple(self.privileged_fields)
        if any(not isinstance(item, NamedArray) for item in privileged_fields):
            raise TypeError("privileged_fields must contain only NamedArray records")
        _require_unique("privileged_fields.name", tuple(item.name for item in privileged_fields))
        object.__setattr__(self, "privileged_fields", privileged_fields)

        if self.target is not None:
            target_lineage = self.target.generator_lineage or self.target.solver_lineage
            if self.target.target_kind in (
                TargetKind.SYNTHETIC_GROUND_TRUTH,
                TargetKind.SYNTHETIC_REFERENCE_RECONSTRUCTION,
            ):
                if self.state_id is None:
                    raise ValueError("synthetic target kinds require sample.state_id")
                if target_lineage is not None and target_lineage.state_id != self.state_id:
                    raise ValueError("sample.state_id must match target lineage state_id")
            if self.target.target_kind is TargetKind.REAL_REFERENCE_RECONSTRUCTION:
                if self.shot_id is None:
                    raise ValueError("real_reference_reconstruction requires sample.shot_id")
                if target_lineage is not None and str(target_lineage.shot_id) != str(self.shot_id):
                    raise ValueError("sample.shot_id must match target solver lineage shot_id")

        object.__setattr__(self, "provenance", _freeze_metadata("provenance", self.provenance))

    @property
    def content_digest(self) -> str:
        from .serialization import canonical_json_sha256

        return canonical_json_sha256(self)


ContractRecord: TypeAlias = (
    ArrayPayload
    | SensorGeometry
    | CoilElementGeometry
    | CoilCircuitGeometry
    | DeviceGeometryManifest
    | ObservationSet
    | MeasuredScalar
    | DriverSet
    | TargetLineage
    | EquilibriumTarget
    | NamedArray
    | EquilibriumSample
)


__all__ = [
    "ARRAY_SCHEMA_VERSION",
    "COIL_ELEMENT_SCHEMA_VERSION",
    "COIL_SCHEMA_VERSION",
    "DRIVER_SCHEMA_VERSION",
    "EQUILIBRIUM_CONTRACT_VERSION",
    "GEOMETRY_SCHEMA_VERSION",
    "LINEAGE_SCHEMA_VERSION",
    "MEASURED_SCALAR_SCHEMA_VERSION",
    "NAMED_ARRAY_SCHEMA_VERSION",
    "OBSERVATION_SCHEMA_VERSION",
    "SAMPLE_SCHEMA_VERSION",
    "SENSOR_SCHEMA_VERSION",
    "TARGET_SCHEMA_VERSION",
    "ArrayDType",
    "ArrayPayload",
    "CoilCircuitGeometry",
    "CoilElementGeometry",
    "ContractRecord",
    "CurrentInputKind",
    "DeviceGeometryManifest",
    "DriverSet",
    "EquilibriumSample",
    "EquilibriumTarget",
    "LineageRole",
    "MeasuredScalar",
    "NamedArray",
    "ObservationSet",
    "QualificationStatus",
    "SensorGeometry",
    "SourceKind",
    "TargetKind",
    "TargetLineage",
    "ValidityReason",
]
