"""Canonical JSON serialization for equilibrium contract records.

The wire format is deliberately small: every dataclass object carries a
``record_type`` discriminator, every declared field is present (including
explicit ``null`` values), enums are represented by their string values, and
tuples are represented by JSON arrays.  Deserialization rejects missing and
unknown fields before constructing the strongly typed record.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import fields
from enum import Enum
from typing import Any, Callable, TypeVar

from .equilibrium import (
    ArrayDType,
    ArrayPayload,
    CoilCircuitGeometry,
    CoilElementGeometry,
    ContractRecord,
    CurrentInputKind,
    DeviceGeometryManifest,
    DriverSet,
    EquilibriumSample,
    EquilibriumTarget,
    LineageRole,
    MeasuredScalar,
    NamedArray,
    ObservationSet,
    QualificationStatus,
    SensorGeometry,
    SourceKind,
    TargetKind,
    TargetLineage,
    ValidityReason,
)


_RECORD_TYPES = (
    ArrayPayload,
    SensorGeometry,
    CoilElementGeometry,
    CoilCircuitGeometry,
    DeviceGeometryManifest,
    ObservationSet,
    MeasuredScalar,
    DriverSet,
    TargetLineage,
    EquilibriumTarget,
    NamedArray,
    EquilibriumSample,
)

_RECORD_REGISTRY = {record_type.__name__: record_type for record_type in _RECORD_TYPES}

COLUMNAR_SCHEMA_VERSION = "rdsbench.contract-columnar.v1"

_T = TypeVar("_T", bound=ContractRecord)


def _encode(value: Any) -> Any:
    if isinstance(value, _RECORD_TYPES):
        encoded: dict[str, Any] = {"record_type": type(value).__name__}
        for item in fields(value):
            encoded[item.name] = _encode(getattr(value, item.name))
        return encoded
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        encoded_mapping: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("canonical JSON object keys must be strings")
            encoded_mapping[key] = _encode(item)
        return encoded_mapping
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("canonical JSON does not permit non-finite floats")
        return value
    raise TypeError(f"value of type {type(value).__name__} is not canonical-JSON serializable")


def record_to_dict(record: ContractRecord) -> dict[str, Any]:
    """Return the complete JSON-compatible object for a contract record."""

    if not isinstance(record, _RECORD_TYPES):
        raise TypeError("record must be an equilibrium ContractRecord")
    result = _encode(record)
    assert isinstance(result, dict)
    return result


def canonical_json_bytes(value: ContractRecord | Mapping[str, Any] | list[Any]) -> bytes:
    """Encode a contract record or JSON value using the benchmark canonical form."""

    encoded = _encode(value)
    return json.dumps(
        encoded,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: ContractRecord | Mapping[str, Any] | list[Any]) -> str:
    """Return the lowercase SHA-256 hex digest of canonical JSON bytes."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def dumps(record: ContractRecord) -> str:
    """Serialize one equilibrium contract record to canonical JSON text."""

    return canonical_json_bytes(record).decode("utf-8")


def records_to_columnar(records: list[ContractRecord] | tuple[ContractRecord, ...]) -> dict[str, Any]:
    """Encode a non-empty homogeneous record sequence as a stable column batch.

    This dependency-free envelope is intentionally compatible with a later
    Arrow/Parquet writer: one key represents one declared top-level field and
    each column has exactly ``row_count`` cells.  Nested typed records retain
    their ``record_type`` discriminators inside the cells.
    """

    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple")
    rows = tuple(records)
    if not rows:
        raise ValueError("columnar encoding requires at least one record")
    record_type = type(rows[0])
    if record_type not in _RECORD_TYPES:
        raise TypeError("records must contain equilibrium ContractRecord instances")
    if any(type(record) is not record_type for record in rows):
        raise TypeError("one columnar batch cannot mix record types")

    columns = {
        item.name: [_encode(getattr(record, item.name)) for record in rows]
        for item in fields(record_type)
    }
    return {
        "columnar_schema_version": COLUMNAR_SCHEMA_VERSION,
        "record_type": record_type.__name__,
        "row_count": len(rows),
        "columns": columns,
    }


def records_from_columnar(
    batch: Mapping[str, Any],
    expected_type: type[_T] | None = None,
) -> tuple[_T, ...] | tuple[ContractRecord, ...]:
    """Decode a strict column batch through the normal record validator."""

    if not isinstance(batch, Mapping):
        raise TypeError("columnar batch must be a mapping")
    envelope_fields = {
        "columnar_schema_version",
        "record_type",
        "row_count",
        "columns",
    }
    if set(batch) != envelope_fields:
        missing = sorted(envelope_fields - set(batch))
        unknown = sorted(set(batch) - envelope_fields)
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown fields: {', '.join(unknown)}")
        raise ValueError(f"invalid columnar envelope ({'; '.join(details)})")
    if batch["columnar_schema_version"] != COLUMNAR_SCHEMA_VERSION:
        raise ValueError(
            f"columnar_schema_version must be {COLUMNAR_SCHEMA_VERSION!r}"
        )
    discriminator = batch["record_type"]
    if not isinstance(discriminator, str) or discriminator not in _RECORD_REGISTRY:
        raise ValueError(f"unknown record_type {discriminator!r}")
    record_type = _RECORD_REGISTRY[discriminator]
    if expected_type is not None:
        if expected_type not in _RECORD_TYPES:
            raise TypeError("expected_type must be an equilibrium ContractRecord class")
        if expected_type is not record_type:
            raise TypeError(
                f"expected record type {expected_type.__name__}, got {record_type.__name__}"
            )
    row_count = batch["row_count"]
    if type(row_count) is not int or row_count <= 0:
        raise ValueError("row_count must be a positive integer")
    columns = batch["columns"]
    if not isinstance(columns, Mapping):
        raise TypeError("columns must be a mapping")
    expected_columns = _record_fields(record_type)
    actual_columns = set(columns)
    if actual_columns != expected_columns:
        missing = sorted(expected_columns - actual_columns)
        unknown = sorted(actual_columns - expected_columns)
        details = []
        if missing:
            details.append(f"missing columns: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown columns: {', '.join(unknown)}")
        raise ValueError(f"invalid {discriminator} columns ({'; '.join(details)})")
    for name, column in columns.items():
        if not isinstance(column, (list, tuple)):
            raise TypeError(f"column {name!r} must be a list or tuple")
        if len(column) != row_count:
            raise ValueError(
                f"column {name!r} has {len(column)} rows, expected {row_count}"
            )

    restored = []
    for row_index in range(row_count):
        payload = {"record_type": discriminator}
        payload.update({name: columns[name][row_index] for name in expected_columns})
        restored.append(record_from_dict(payload))
    return tuple(restored)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r} is forbidden")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r} is forbidden")
        result[key] = value
    return result


def loads(text: str | bytes | bytearray, expected_type: type[_T] | None = None) -> _T | ContractRecord:
    """Deserialize one record, optionally requiring its exact record class."""

    payload = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique_json_object,
    )
    record = record_from_dict(payload)
    if expected_type is not None:
        if expected_type not in _RECORD_TYPES:
            raise TypeError("expected_type must be an equilibrium ContractRecord class")
        if type(record) is not expected_type:
            raise TypeError(
                f"expected record type {expected_type.__name__}, got {type(record).__name__}"
            )
    return record


def _record_fields(record_type: type[ContractRecord]) -> set[str]:
    return {item.name for item in fields(record_type)}


def _checked_payload(payload: Any, record_type: type[_T]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError(f"{record_type.__name__} payload must be a JSON object")
    discriminator = payload.get("record_type")
    if discriminator != record_type.__name__:
        raise ValueError(
            f"record_type must be {record_type.__name__!r}, got {discriminator!r}"
        )
    expected = _record_fields(record_type) | {"record_type"}
    actual = set(payload)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown fields: {', '.join(unknown)}")
        raise ValueError(f"invalid {record_type.__name__} payload ({'; '.join(details)})")
    return {key: value for key, value in payload.items() if key != "record_type"}


def _nested(value: Any, expected_type: type[_T]) -> _T:
    result = record_from_dict(value)
    if type(result) is not expected_type:
        raise TypeError(f"expected nested {expected_type.__name__}, got {type(result).__name__}")
    return result


def _optional_nested(value: Any, expected_type: type[_T]) -> _T | None:
    return None if value is None else _nested(value, expected_type)


def _sequence(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON array")
    return value


def _metadata(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    return value


def _build_array(payload: Any) -> ArrayPayload:
    data = _checked_payload(payload, ArrayPayload)
    data["data"] = tuple(_sequence(data["data"], "ArrayPayload.data"))
    data["shape"] = tuple(_sequence(data["shape"], "ArrayPayload.shape"))
    data["axes"] = tuple(_sequence(data["axes"], "ArrayPayload.axes"))
    data["dtype"] = ArrayDType(data["dtype"])
    return ArrayPayload(**data)


def _build_sensor(payload: Any) -> SensorGeometry:
    data = _checked_payload(payload, SensorGeometry)
    data["provenance"] = _metadata(data["provenance"], "SensorGeometry.provenance")
    return SensorGeometry(**data)


def _build_coil_element(payload: Any) -> CoilElementGeometry:
    data = _checked_payload(payload, CoilElementGeometry)
    data["provenance"] = _metadata(data["provenance"], "CoilElementGeometry.provenance")
    return CoilElementGeometry(**data)


def _build_coil(payload: Any) -> CoilCircuitGeometry:
    data = _checked_payload(payload, CoilCircuitGeometry)
    data["elements"] = tuple(
        _nested(item, CoilElementGeometry)
        for item in _sequence(data["elements"], "CoilCircuitGeometry.elements")
    )
    data["turn_weights"] = tuple(
        _sequence(data["turn_weights"], "CoilCircuitGeometry.turn_weights")
    )
    data["provenance"] = _metadata(data["provenance"], "CoilCircuitGeometry.provenance")
    return CoilCircuitGeometry(**data)


def _build_geometry(payload: Any) -> DeviceGeometryManifest:
    data = _checked_payload(payload, DeviceGeometryManifest)
    data["sensors"] = tuple(
        _nested(item, SensorGeometry)
        for item in _sequence(data["sensors"], "DeviceGeometryManifest.sensors")
    )
    data["coils"] = tuple(
        _nested(item, CoilCircuitGeometry)
        for item in _sequence(data["coils"], "DeviceGeometryManifest.coils")
    )
    data["passive_elements"] = tuple(
        _nested(item, CoilElementGeometry)
        for item in _sequence(
            data["passive_elements"], "DeviceGeometryManifest.passive_elements"
        )
    )
    for name in ("output_grid_r", "output_grid_z", "first_wall_rz", "vessel_rz"):
        data[name] = _nested(data[name], ArrayPayload)
    data["wall_sdf"] = _optional_nested(data["wall_sdf"], ArrayPayload)
    data["renderer_discretization"] = _metadata(
        data["renderer_discretization"], "DeviceGeometryManifest.renderer_discretization"
    )
    data["provenance"] = _metadata(data["provenance"], "DeviceGeometryManifest.provenance")
    return DeviceGeometryManifest(**data)


def _build_observation(payload: Any) -> ObservationSet:
    data = _checked_payload(payload, ObservationSet)
    data["channel_ids"] = tuple(
        _sequence(data["channel_ids"], "ObservationSet.channel_ids")
    )
    for name in ("values", "installed_mask", "valid_mask"):
        data[name] = _nested(data[name], ArrayPayload)
    data["validity_reason"] = tuple(
        ValidityReason(item)
        for item in _sequence(data["validity_reason"], "ObservationSet.validity_reason")
    )
    for name in ("solver_weight", "sigma", "covariance", "source_times"):
        data[name] = _optional_nested(data[name], ArrayPayload)
    data["provenance"] = _metadata(data["provenance"], "ObservationSet.provenance")
    return ObservationSet(**data)


def _build_measured_scalar(payload: Any) -> MeasuredScalar:
    data = _checked_payload(payload, MeasuredScalar)
    data["provenance"] = _metadata(data["provenance"], "MeasuredScalar.provenance")
    return MeasuredScalar(**data)


def _build_drivers(payload: Any) -> DriverSet:
    data = _checked_payload(payload, DriverSet)
    data["circuit_ids"] = tuple(_sequence(data["circuit_ids"], "DriverSet.circuit_ids"))
    for name in ("current_raw", "ampere_turn", "valid_mask"):
        data[name] = _nested(data[name], ArrayPayload)
    data["current_input_kind"] = CurrentInputKind(data["current_input_kind"])
    for name in ("measured_ip", "bt", "bt_reference_radius", "fvac"):
        data[name] = _optional_nested(data[name], MeasuredScalar)
    data["provenance"] = _metadata(data["provenance"], "DriverSet.provenance")
    return DriverSet(**data)


def _build_lineage(payload: Any) -> TargetLineage:
    data = _checked_payload(payload, TargetLineage)
    data["producer_role"] = LineageRole(data["producer_role"])
    data["source_kind"] = SourceKind(data["source_kind"])
    data["qualification_status"] = QualificationStatus(data["qualification_status"])
    data["input_digests"] = tuple(
        _sequence(data["input_digests"], "TargetLineage.input_digests")
    )
    data["parent_lineage_ids"] = tuple(
        _sequence(data["parent_lineage_ids"], "TargetLineage.parent_lineage_ids")
    )
    data["provenance"] = _metadata(data["provenance"], "TargetLineage.provenance")
    return TargetLineage(**data)


def _build_target(payload: Any) -> EquilibriumTarget:
    data = _checked_payload(payload, EquilibriumTarget)
    data["psi"] = _nested(data["psi"], ArrayPayload)
    data["valid_mask"] = _nested(data["valid_mask"], ArrayPayload)
    data["target_kind"] = TargetKind(data["target_kind"])
    data["generator_lineage"] = _optional_nested(data["generator_lineage"], TargetLineage)
    data["solver_lineage"] = _optional_nested(data["solver_lineage"], TargetLineage)
    data["quality_status"] = QualificationStatus(data["quality_status"])
    data["quality"] = _metadata(data["quality"], "EquilibriumTarget.quality")
    data["provenance"] = _metadata(data["provenance"], "EquilibriumTarget.provenance")
    return EquilibriumTarget(**data)


def _build_named_array(payload: Any) -> NamedArray:
    data = _checked_payload(payload, NamedArray)
    data["payload"] = _nested(data["payload"], ArrayPayload)
    data["provenance"] = _metadata(data["provenance"], "NamedArray.provenance")
    return NamedArray(**data)


def _build_sample(payload: Any) -> EquilibriumSample:
    data = _checked_payload(payload, EquilibriumSample)
    data["observations"] = tuple(
        _nested(item, ObservationSet)
        for item in _sequence(data["observations"], "EquilibriumSample.observations")
    )
    data["drivers"] = _nested(data["drivers"], DriverSet)
    data["target"] = _optional_nested(data["target"], EquilibriumTarget)
    data["query_coordinates"] = _optional_nested(data["query_coordinates"], ArrayPayload)
    data["privileged_fields"] = tuple(
        _nested(item, NamedArray)
        for item in _sequence(
            data["privileged_fields"], "EquilibriumSample.privileged_fields"
        )
    )
    data["provenance"] = _metadata(data["provenance"], "EquilibriumSample.provenance")
    return EquilibriumSample(**data)


_BUILDERS: dict[str, Callable[[Any], ContractRecord]] = {
    "ArrayPayload": _build_array,
    "SensorGeometry": _build_sensor,
    "CoilElementGeometry": _build_coil_element,
    "CoilCircuitGeometry": _build_coil,
    "DeviceGeometryManifest": _build_geometry,
    "ObservationSet": _build_observation,
    "MeasuredScalar": _build_measured_scalar,
    "DriverSet": _build_drivers,
    "TargetLineage": _build_lineage,
    "EquilibriumTarget": _build_target,
    "NamedArray": _build_named_array,
    "EquilibriumSample": _build_sample,
}


def record_from_dict(payload: Any) -> ContractRecord:
    """Construct and validate a strongly typed record from a decoded JSON object."""

    if not isinstance(payload, dict):
        raise TypeError("contract payload must be a JSON object")
    discriminator = payload.get("record_type")
    if not isinstance(discriminator, str):
        raise ValueError("contract payload requires a string record_type")
    if discriminator not in _RECORD_REGISTRY:
        raise ValueError(f"unknown record_type {discriminator!r}")
    return _BUILDERS[discriminator](payload)


__all__ = [
    "COLUMNAR_SCHEMA_VERSION",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "dumps",
    "loads",
    "record_from_dict",
    "record_to_dict",
    "records_from_columnar",
    "records_to_columnar",
]
