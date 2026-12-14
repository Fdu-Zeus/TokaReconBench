"""Read-only profiler and single-slice reader for EXL-50U V58 server HDF5.

The contract in this module follows the frozen ``private_real`` file entity,
not the older public/simulation description.  In particular, it preserves the
52/48 probe widths, the four-dimensional ``surfs`` dataset, the two X-point
slots, and the ``[time, nz, nr]`` PSI layout recorded in root attributes.

The frozen files do not carry a qualified, versioned unit table or channel
inventory.  Consequently this adapter exposes source-position arrays with an
explicit ``UNKNOWN/unverified`` unit/identity status.  It never invents channel
IDs, geometry, units, target lineage, or ampere-turn semantics.  A later
canonicalization gate may add those facts only from separately frozen evidence.

``h5py`` and ``numpy`` remain optional validation dependencies and are imported
only when one of the public HDF5 functions is called.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdsbench.contracts.equilibrium import (
    ArrayDType,
    ArrayPayload,
    QualificationStatus,
    TargetKind,
)


EXL_REAL_RELEASE_ID = "exl50u_real_v58_server"
EXL_REAL_CONTRACT_VERSION = "rdsbench.exl50u-real-v58-server-frozen-schema.v1"
EXL_REAL_CONTRACT_ERROR = "exl_real_contract_mismatch"
EXL_REAL_UNSTABLE_ERROR = "exl_real_file_unstable"
UNKNOWN = "UNKNOWN/unverified"

EXL_REAL_UNIT_LINEAGE_STATUS = (
    "external versioned unit table not supplied; dataset names and optional "
    "attributes are not sufficient unit-lineage evidence"
)
EXL_REAL_CHANNEL_IDENTITY_STATUS = (
    "source positions only; compatible geometry/channel inventory binding UNKNOWN/unverified"
)


_CHNS_SHAPES: dict[str, tuple[int | str, ...]] = {
    "flux": ("T", 47),
    "mpt": ("T", 52),
    "mpn": ("T", 48),
    "IP": ("T",),
    "eddy_current": ("T",),
    "vloops": ("T", 47),
    "CS": ("T",),
    "PF": ("T", 14),
    "TF": ("T",),
}

_WEIGHT_SHAPES: dict[str, tuple[int, ...]] = {
    "flux": (47,),
    "mpt": (52,),
    "mpn": (48,),
    "IP": (),
    "eddy_current": (),
    "vloops": (47,),
    "CS": (),
    "PF": (14,),
    "TF": (),
}

_INV_SHAPES: dict[str, tuple[int | str, ...]] = {
    "psi": ("T", 129, 129),
    "jphi": ("T", 129, 128),
    "surfs": ("T", 2, 90, 2),
    "isoflux": ("T", 9),
    "rmin": ("T",),
    "rmax": ("T",),
    "zmin": ("T",),
    "zmax": ("T",),
    "rc": ("T",),
    "zc": ("T",),
    "a": ("T",),
    "kappa": ("T",),
    "deltal": ("T",),
    "deltau": ("T",),
    "psi_a": ("T",),
    "psi_b": ("T",),
    "ra": ("T",),
    "za": ("T",),
    "rx": ("T", 2),
    "zx": ("T", 2),
    "li": ("T",),
    "betap": ("T",),
    "betat": ("T",),
}

_REQUIRED_ROOT_ATTRS = {
    "n_flux",
    "n_mpt",
    "n_mpn",
    "n_times",
    "nr",
    "nz",
    "psi_layout",
    "shot",
}

_DOCUMENTATION_MISMATCHES = (
    "frozen real entity has 52 mpt and 48 mpn channels; the 84/80 two-shot description does not apply",
    "frozen real entity stores inv_result/surfs as [time,2,90,2]; its trailing axis is opaque",
    "frozen real entity stores two rx/zx candidates, not four",
    "frozen real entity does not establish units through dataset attributes; an external versioned unit table is required",
)


class ExlRealDependencyError(RuntimeError):
    """Raised when optional HDF5 validation dependencies are unavailable."""


class ExlRealContractError(ValueError):
    """Raised when an object differs from the frozen server schema."""

    code = EXL_REAL_CONTRACT_ERROR

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


class ExlRealStabilityError(RuntimeError):
    """Raised when an object changes across read-only opens or during a read."""

    code = EXL_REAL_UNSTABLE_ERROR

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


@dataclass(frozen=True, slots=True)
class ExlRealDatasetProfile:
    path: str
    shape: tuple[int, ...]
    dtype: str
    units_attribute: str | None
    chunks: tuple[int, ...] | None
    compression: str | None


@dataclass(frozen=True, slots=True)
class ExlRealStabilityFacts:
    size_before: int
    size_after: int
    mtime_ns_before: int
    mtime_ns_after: int
    first_schema_fingerprint: str
    second_schema_fingerprint: str
    reopened_read_only: bool
    stable: bool


@dataclass(frozen=True, slots=True)
class ExlRealFileProfile:
    release_id: str
    contract_version: str
    path: str
    file_sha256: str
    schema_fingerprint: str
    shot_id: int
    time_count: int
    time_values: tuple[int, ...]
    time_unit_status: str
    sample_ids: tuple[str, ...]
    sample_identity_status: str
    datasets: tuple[ExlRealDatasetProfile, ...]
    root_attributes: tuple[tuple[str, str], ...]
    unit_lineage_status: str
    channel_identity_status: str
    target_kind_if_no_external_evidence: TargetKind
    documentation_mismatches: tuple[str, ...]
    stability: ExlRealStabilityFacts


@dataclass(frozen=True, slots=True)
class ExlRealReadFact:
    dataset_path: str
    selection: str
    result_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ExlRealRawArray:
    """A lossless numeric source slice without invented semantic metadata."""

    source_dataset: str
    values: ArrayPayload
    valid_mask: ArrayPayload
    source_shape: tuple[int, ...]
    unit_lineage_status: str
    channel_identity_status: str
    solver_weight: ArrayPayload | None = None
    installed_mask: ArrayPayload | None = None

    def __post_init__(self) -> None:
        if self.values.shape != self.valid_mask.shape or self.values.axes != self.valid_mask.axes:
            raise ValueError("values and valid_mask must align")
        if self.solver_weight is not None:
            if self.values.shape != self.solver_weight.shape or self.values.axes != self.solver_weight.axes:
                raise ValueError("values and solver_weight must align")
            if any(float(item) < 0.0 for item in self.solver_weight.data):
                raise ValueError("solver weights must be non-negative")


@dataclass(frozen=True, slots=True)
class ExlRealRawTarget:
    """Unqualified raw ``inv_result/psi``; not a canonical formal target."""

    source_dataset: str
    values: ArrayPayload
    valid_mask: ArrayPayload
    layout: str
    target_kind: TargetKind
    quality_status: QualificationStatus
    unit_lineage_status: str
    target_lineage_status: str
    generator_lineage: None = None
    solver_lineage: None = None

    def __post_init__(self) -> None:
        if self.values.shape != self.valid_mask.shape or self.values.axes != self.valid_mask.axes:
            raise ValueError("target values and valid_mask must align")
        if self.target_kind is not TargetKind.UNKNOWN:
            raise ValueError("EXL real target cannot be promoted without qualified external lineage")
        if self.quality_status is not QualificationStatus.UNVERIFIED:
            raise ValueError("EXL real target quality remains unverified without external lineage")

    @property
    def psi(self) -> ArrayPayload:
        """Compatibility alias that does not change target qualification."""

        return self.values


@dataclass(frozen=True, slots=True)
class ExlRealSlice:
    release_id: str
    contract_version: str
    path: str
    file_sha256: str
    schema_fingerprint: str
    shot_id: int
    time_index: int
    time_value: int
    time_unit_status: str
    source_time_axis_size: int
    sample_id: str
    sample_identity_status: str
    grid_r: ExlRealRawArray
    grid_z: ExlRealRawArray
    observations: tuple[ExlRealRawArray, ...]
    auxiliary_observations: tuple[ExlRealRawArray, ...]
    measured_ip: ExlRealRawArray
    eddy_current: ExlRealRawArray
    coil_currents: tuple[ExlRealRawArray, ...]
    current_to_ampere_turn_status: str
    target: ExlRealRawTarget
    privileged_fields: tuple[ExlRealRawArray, ...]
    unit_lineage_status: str
    channel_identity_status: str
    read_facts: tuple[ExlRealReadFact, ...]

    def observation(self, source_dataset: str) -> ExlRealRawArray:
        groups = (
            self.observations
            + self.auxiliary_observations
            + (self.measured_ip, self.eddy_current)
            + self.coil_currents
        )
        for item in groups:
            if item.source_dataset == source_dataset:
                return item
        raise KeyError(source_dataset)

    def privileged(self, source_dataset: str) -> ExlRealRawArray:
        for item in self.privileged_fields:
            if item.source_dataset == source_dataset:
                return item
        raise KeyError(source_dataset)


@dataclass(frozen=True, slots=True)
class _Snapshot:
    shot_id: int
    time_values: tuple[int, ...]
    datasets: tuple[ExlRealDatasetProfile, ...]
    schema_fingerprint: str
    root_attributes: tuple[tuple[str, str], ...]


def _import_h5py() -> Any:
    try:
        return importlib.import_module("h5py")
    except (ImportError, ModuleNotFoundError) as exc:
        raise ExlRealDependencyError(
            "EXL real HDF5 support requires optional validation dependencies; "
            "install `h5py` and `numpy` in the validation environment"
        ) from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _decode_attr(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    if hasattr(value, "item"):
        scalar = value.item()
        if isinstance(scalar, bytes):
            return scalar.decode("utf-8")
        if isinstance(scalar, (str, int, float, bool)):
            return str(scalar)
    if isinstance(value, (int, float, bool)):
        return str(value)
    raise ExlRealContractError(f"attribute value {value!r} is not a supported scalar")


def _root_attr_facts(handle: Any) -> tuple[tuple[str, str], ...]:
    facts: list[tuple[str, str]] = []
    for key in sorted(handle.attrs):
        try:
            value = _decode_attr(handle.attrs[key])
        except ExlRealContractError:
            value = f"UNSUPPORTED:{type(handle.attrs[key]).__name__}"
        facts.append((str(key), value))
    return tuple(facts)


def _integer_attr(handle: Any, name: str) -> int:
    try:
        value = handle.attrs[name]
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError
        return int(value)
    except (KeyError, TypeError, ValueError) as exc:
        raise ExlRealContractError(f"root attribute {name!r} must be an integer scalar") from exc


def _string_attr(handle: Any, name: str) -> str:
    if name not in handle.attrs:
        raise ExlRealContractError(f"missing required root attribute {name!r}")
    return _decode_attr(handle.attrs[name])


def _expected_shape(template: tuple[int | str, ...], time_count: int) -> tuple[int, ...]:
    return tuple(time_count if item == "T" else int(item) for item in template)


def _require_shape(dataset: Any, path: str, expected: tuple[int, ...]) -> None:
    actual = tuple(int(item) for item in dataset.shape)
    if actual != expected:
        raise ExlRealContractError(f"{path}.shape must be {expected}, got {actual}")


def _require_dtype(dataset: Any, path: str, expected: str) -> None:
    if str(dataset.dtype) != expected:
        raise ExlRealContractError(f"{path}.dtype must be {expected}, got {dataset.dtype}")


def _require_float_dtype(dataset: Any, path: str) -> None:
    dtype = dataset.dtype
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ExlRealContractError(
            f"{path}.dtype must be float32 or float64 so source dtype is preserved without a cast, got {dtype}"
        )


def _optional_units_attribute(dataset: Any) -> str | None:
    if "units" not in dataset.attrs:
        return None
    return _decode_attr(dataset.attrs["units"])


def _dataset_profile(path: str, dataset: Any) -> ExlRealDatasetProfile:
    return ExlRealDatasetProfile(
        path=path,
        shape=tuple(int(item) for item in dataset.shape),
        dtype=str(dataset.dtype),
        units_attribute=_optional_units_attribute(dataset),
        chunks=None if dataset.chunks is None else tuple(int(item) for item in dataset.chunks),
        compression=None if dataset.compression is None else str(dataset.compression),
    )


def _schema_digest(
    datasets: tuple[ExlRealDatasetProfile, ...],
    root_attributes: tuple[tuple[str, str], ...],
) -> str:
    payload = {
        "contract_version": EXL_REAL_CONTRACT_VERSION,
        "datasets": [
            {
                "path": item.path,
                "shape": item.shape,
                "dtype": item.dtype,
                "units_attribute": item.units_attribute,
                "chunks": item.chunks,
                "compression": item.compression,
            }
            for item in datasets
        ],
        "root_attributes": root_attributes,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_grid(dataset: Any, path: str) -> None:
    numpy = importlib.import_module("numpy")
    values = numpy.asarray(dataset[()])
    if not bool(numpy.isfinite(values).all()):
        raise ExlRealContractError(f"{path} must contain only finite values")
    if not bool((numpy.diff(values) > 0).all()):
        raise ExlRealContractError(f"{path} must be strictly increasing")


def _read_snapshot(path: Path, h5py: Any) -> _Snapshot:
    try:
        with h5py.File(path, "r") as handle:
            missing_attrs = sorted(_REQUIRED_ROOT_ATTRS - set(handle.attrs))
            if missing_attrs:
                raise ExlRealContractError(f"missing required root attributes: {missing_attrs}")

            required = {"shot", "time", "R", "Z"}
            required.update(f"chns/{name}" for name in _CHNS_SHAPES)
            required.update(f"weights/{name}" for name in _WEIGHT_SHAPES)
            required.update(f"inv_result/{name}" for name in _INV_SHAPES)
            actual: set[str] = set()

            def record(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    actual.add(name)

            handle.visititems(record)
            missing = sorted(required - actual)
            unexpected = sorted(actual - required)
            if missing or unexpected:
                raise ExlRealContractError(
                    f"dataset tree differs from frozen server schema; missing={missing}, unexpected={unexpected}"
                )

            _require_shape(handle["shot"], "shot", ())
            _require_dtype(handle["shot"], "shot", "int32")
            _require_dtype(handle["time"], "time", "int32")
            _require_dtype(handle["R"], "R", "float32")
            _require_dtype(handle["Z"], "Z", "float32")

            time_count = int(handle["time"].shape[0])
            if time_count < 1:
                raise ExlRealContractError("time must contain at least one successful slice")
            _require_shape(handle["time"], "time", (time_count,))
            _require_shape(handle["R"], "R", (129,))
            _require_shape(handle["Z"], "Z", (129,))
            _validate_grid(handle["R"], "R")
            _validate_grid(handle["Z"], "Z")

            expected_attrs = {
                "n_flux": 47,
                "n_mpt": 52,
                "n_mpn": 48,
                "n_times": time_count,
                "nr": 129,
                "nz": 129,
            }
            for name, expected in expected_attrs.items():
                actual_value = _integer_attr(handle, name)
                if actual_value != expected:
                    raise ExlRealContractError(
                        f"root attribute {name!r} must be {expected}, got {actual_value}"
                    )
            layout = _string_attr(handle, "psi_layout")
            if layout != "inv_result/psi is [time, nz, nr]":
                raise ExlRealContractError(
                    "root attribute 'psi_layout' must be "
                    "'inv_result/psi is [time, nz, nr]'"
                )

            shot_id = int(handle["shot"][()])
            shot_attr = _integer_attr(handle, "shot")
            if shot_attr != shot_id:
                raise ExlRealContractError(
                    f"root shot attribute {shot_attr} does not match shot dataset {shot_id}"
                )

            profiles: list[ExlRealDatasetProfile] = [
                _dataset_profile("R", handle["R"]),
                _dataset_profile("Z", handle["Z"]),
                _dataset_profile("shot", handle["shot"]),
                _dataset_profile("time", handle["time"]),
            ]
            for name, shape_template in _CHNS_SHAPES.items():
                dataset_path = f"chns/{name}"
                dataset = handle[dataset_path]
                _require_shape(dataset, dataset_path, _expected_shape(shape_template, time_count))
                _require_float_dtype(dataset, dataset_path)
                profiles.append(_dataset_profile(dataset_path, dataset))
            for name, expected_shape in _WEIGHT_SHAPES.items():
                dataset_path = f"weights/{name}"
                dataset = handle[dataset_path]
                _require_shape(dataset, dataset_path, expected_shape)
                _require_float_dtype(dataset, dataset_path)
                profiles.append(_dataset_profile(dataset_path, dataset))
            for name, shape_template in _INV_SHAPES.items():
                dataset_path = f"inv_result/{name}"
                dataset = handle[dataset_path]
                _require_shape(dataset, dataset_path, _expected_shape(shape_template, time_count))
                _require_float_dtype(dataset, dataset_path)
                profiles.append(_dataset_profile(dataset_path, dataset))

            profiles_tuple = tuple(sorted(profiles, key=lambda item: item.path))
            root_attributes = _root_attr_facts(handle)
            time_values = tuple(int(item) for item in handle["time"][()].reshape(-1).tolist())
            return _Snapshot(
                shot_id=shot_id,
                time_values=time_values,
                datasets=profiles_tuple,
                schema_fingerprint=_schema_digest(profiles_tuple, root_attributes),
                root_attributes=root_attributes,
            )
    except (ExlRealContractError, ExlRealStabilityError):
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExlRealContractError(f"cannot open/profile {path} read-only: {exc}") from exc


def _sample_id(file_sha256: str, shot_id: int, time_value: int, time_index: int) -> str:
    identity = {
        "release_id": EXL_REAL_RELEASE_ID,
        "file_sha256": file_sha256,
        "shot_id": shot_id,
        "time_value": time_value,
        "time_index": time_index,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"exl50u-real-adapter-sample:{digest}"


def profile_exl_real_file(path: str | Path, *, require_stable: bool = True) -> ExlRealFileProfile:
    """Validate one frozen file with two read-only opens and return facts."""

    h5py = _import_h5py()
    resolved = Path(path).expanduser().resolve(strict=True)
    stat_before = resolved.stat()
    file_sha256 = _sha256_file(resolved)
    first = _read_snapshot(resolved, h5py)
    second = _read_snapshot(resolved, h5py)
    stat_after = resolved.stat()
    stable = (
        stat_before.st_size == stat_after.st_size
        and stat_before.st_mtime_ns == stat_after.st_mtime_ns
        and first == second
    )
    stability = ExlRealStabilityFacts(
        size_before=int(stat_before.st_size),
        size_after=int(stat_after.st_size),
        mtime_ns_before=int(stat_before.st_mtime_ns),
        mtime_ns_after=int(stat_after.st_mtime_ns),
        first_schema_fingerprint=first.schema_fingerprint,
        second_schema_fingerprint=second.schema_fingerprint,
        reopened_read_only=True,
        stable=stable,
    )
    if require_stable and not stable:
        raise ExlRealStabilityError(f"{resolved} changed across two read-only opens")

    sample_ids = tuple(
        _sample_id(file_sha256, first.shot_id, time_value, index)
        for index, time_value in enumerate(first.time_values)
    )
    return ExlRealFileProfile(
        release_id=EXL_REAL_RELEASE_ID,
        contract_version=EXL_REAL_CONTRACT_VERSION,
        path=str(resolved),
        file_sha256=file_sha256,
        schema_fingerprint=first.schema_fingerprint,
        shot_id=first.shot_id,
        time_count=len(first.time_values),
        time_values=first.time_values,
        time_unit_status=UNKNOWN,
        sample_ids=sample_ids,
        sample_identity_status="adapter-derived raw shot/time slice identity",
        datasets=first.datasets,
        root_attributes=first.root_attributes,
        unit_lineage_status=EXL_REAL_UNIT_LINEAGE_STATUS,
        channel_identity_status=EXL_REAL_CHANNEL_IDENTITY_STATUS,
        target_kind_if_no_external_evidence=TargetKind.UNKNOWN,
        documentation_mismatches=_DOCUMENTATION_MISMATCHES,
        stability=stability,
    )


def _array_dtype(dtype: Any, path: str) -> ArrayDType:
    text = str(dtype)
    if text == "float32":
        return ArrayDType.FLOAT32
    if text == "float64":
        return ArrayDType.FLOAT64
    raise ExlRealContractError(f"{path}.dtype {text!r} cannot be represented without a cast")


def _payload_and_mask(
    value: Any,
    *,
    dtype: Any,
    axes: tuple[str, ...],
    unit: str,
    path: str,
) -> tuple[ArrayPayload, ArrayPayload]:
    numpy = importlib.import_module("numpy")
    array = numpy.asarray(value)
    if array.ndim != len(axes):
        raise ExlRealContractError(
            f"slice {path} has rank {array.ndim}, but axes {axes!r} declare rank {len(axes)}"
        )
    finite = numpy.isfinite(array)
    clean = numpy.where(finite, array, numpy.zeros((), dtype=array.dtype))
    shape = tuple(int(item) for item in array.shape)
    payload = ArrayPayload(
        data=tuple(float(item) for item in clean.reshape(-1).tolist()),
        dtype=_array_dtype(dtype, path),
        shape=shape,
        axes=axes,
        unit=unit,
    )
    mask = ArrayPayload(
        data=tuple(bool(item) for item in finite.reshape(-1).tolist()),
        dtype=ArrayDType.BOOL,
        shape=shape,
        axes=axes,
        unit="1",
    )
    return payload, mask


def _finite_payload(
    value: Any,
    *,
    dtype: Any,
    axes: tuple[str, ...],
    unit: str,
    path: str,
) -> ArrayPayload:
    payload, valid_mask = _payload_and_mask(value, dtype=dtype, axes=axes, unit=unit, path=path)
    if not all(valid_mask.data):
        raise ExlRealContractError(f"{path} contains non-finite values where no source mask exists")
    return payload


def _raw_observation(
    handle: Any,
    *,
    name: str,
    time_index: int,
    axes: tuple[str, ...],
    read_facts: list[ExlRealReadFact],
) -> ExlRealRawArray:
    value_path = f"chns/{name}"
    weight_path = f"weights/{name}"
    value_dataset = handle[value_path]
    weight_dataset = handle[weight_path]
    values, valid_mask = _payload_and_mask(
        value_dataset[time_index],
        dtype=value_dataset.dtype,
        axes=axes,
        unit=UNKNOWN,
        path=value_path,
    )
    solver_weight = _finite_payload(
        weight_dataset[()],
        dtype=weight_dataset.dtype,
        axes=axes,
        unit="1",
        path=weight_path,
    )
    if values.shape != solver_weight.shape:
        raise ExlRealContractError(
            f"slice {value_path} shape {values.shape} does not align with {weight_path} {solver_weight.shape}"
        )
    if any(float(item) < 0.0 for item in solver_weight.data):
        raise ExlRealContractError(f"{weight_path} contains a negative solver weight")
    read_facts.extend(
        (
            ExlRealReadFact(value_path, f"time_index:{time_index}", values.shape),
            ExlRealReadFact(weight_path, "full_static_dataset", solver_weight.shape),
        )
    )
    return ExlRealRawArray(
        source_dataset=value_path,
        values=values,
        valid_mask=valid_mask,
        solver_weight=solver_weight,
        source_shape=tuple(int(item) for item in value_dataset.shape),
        unit_lineage_status=EXL_REAL_UNIT_LINEAGE_STATUS,
        channel_identity_status=EXL_REAL_CHANNEL_IDENTITY_STATUS,
    )


def _raw_source_array(
    handle: Any,
    *,
    path: str,
    selection: Any,
    selection_text: str,
    axes: tuple[str, ...],
    read_facts: list[ExlRealReadFact],
) -> ExlRealRawArray:
    dataset = handle[path]
    values, valid_mask = _payload_and_mask(
        dataset[selection],
        dtype=dataset.dtype,
        axes=axes,
        unit=UNKNOWN,
        path=path,
    )
    read_facts.append(ExlRealReadFact(path, selection_text, values.shape))
    return ExlRealRawArray(
        source_dataset=path,
        values=values,
        valid_mask=valid_mask,
        source_shape=tuple(int(item) for item in dataset.shape),
        unit_lineage_status=EXL_REAL_UNIT_LINEAGE_STATUS,
        channel_identity_status=EXL_REAL_CHANNEL_IDENTITY_STATUS,
    )


def read_exl_real_slice(
    path: str | Path,
    time_index: int,
    *,
    profile: ExlRealFileProfile | None = None,
) -> ExlRealSlice:
    """Read one time index without materialising a full time-dependent array."""

    if type(time_index) is not int:
        raise TypeError("time_index must be int")
    frozen = profile if profile is not None else profile_exl_real_file(path)
    resolved = Path(path).expanduser().resolve(strict=True)
    if Path(frozen.path) != resolved:
        raise ExlRealContractError("supplied profile belongs to a different file path")
    if time_index < 0 or time_index >= frozen.time_count:
        raise IndexError(f"time_index {time_index} outside [0, {frozen.time_count})")

    h5py = _import_h5py()
    stat_before = resolved.stat()
    read_facts: list[ExlRealReadFact] = []
    try:
        with h5py.File(resolved, "r") as handle:
            snapshot = _read_snapshot(resolved, h5py)
            if snapshot.schema_fingerprint != frozen.schema_fingerprint:
                raise ExlRealStabilityError("schema fingerprint changed after the frozen profile")
            if snapshot.shot_id != frozen.shot_id or snapshot.time_values != frozen.time_values:
                raise ExlRealStabilityError("shot/time identity changed after the frozen profile")

            grid_r = _raw_source_array(
                handle,
                path="R",
                selection=(),
                selection_text="full_static_dataset",
                axes=("r",),
                read_facts=read_facts,
            )
            grid_z = _raw_source_array(
                handle,
                path="Z",
                selection=(),
                selection_text="full_static_dataset",
                axes=("z",),
                read_facts=read_facts,
            )
            read_facts.append(ExlRealReadFact("time", f"time_index:{time_index}", ()))

            observations = tuple(
                _raw_observation(
                    handle,
                    name=name,
                    time_index=time_index,
                    axes=("source_channel",),
                    read_facts=read_facts,
                )
                for name in ("flux", "mpt", "mpn")
            )
            auxiliary_observations = (
                _raw_observation(
                    handle,
                    name="vloops",
                    time_index=time_index,
                    axes=("source_channel",),
                    read_facts=read_facts,
                ),
            )
            measured_ip = _raw_observation(
                handle, name="IP", time_index=time_index, axes=(), read_facts=read_facts
            )
            eddy_current = _raw_observation(
                handle,
                name="eddy_current",
                time_index=time_index,
                axes=(),
                read_facts=read_facts,
            )
            coil_currents = tuple(
                _raw_observation(
                    handle,
                    name=name,
                    time_index=time_index,
                    axes=("source_circuit",) if name == "PF" else (),
                    read_facts=read_facts,
                )
                for name in ("CS", "PF", "TF")
            )

            psi_raw = _raw_source_array(
                handle,
                path="inv_result/psi",
                selection=time_index,
                selection_text=f"time_index:{time_index}",
                axes=("z", "r"),
                read_facts=read_facts,
            )
            target = ExlRealRawTarget(
                source_dataset="inv_result/psi",
                values=psi_raw.values,
                valid_mask=psi_raw.valid_mask,
                layout="source-native[z,r], proven by root psi_layout=[time,nz,nr]",
                target_kind=TargetKind.UNKNOWN,
                quality_status=QualificationStatus.UNVERIFIED,
                unit_lineage_status=EXL_REAL_UNIT_LINEAGE_STATUS,
                target_lineage_status=(
                    "inv_result producer role/config/digests are not qualified; formal real-reference role UNKNOWN/unverified"
                ),
            )

            privileged_specs: dict[str, tuple[str, ...]] = {
                "jphi": ("z", "r_staggered"),
                "surfs": ("source_axis_0", "point", "opaque_axis"),
                "isoflux": ("constraint",),
                "rx": ("candidate",),
                "zx": ("candidate",),
            }
            for scalar_name in (
                "rmin",
                "rmax",
                "zmin",
                "zmax",
                "rc",
                "zc",
                "a",
                "kappa",
                "deltal",
                "deltau",
                "psi_a",
                "psi_b",
                "ra",
                "za",
                "li",
                "betap",
                "betat",
            ):
                privileged_specs[scalar_name] = ()
            privileged_fields = tuple(
                _raw_source_array(
                    handle,
                    path=f"inv_result/{name}",
                    selection=time_index,
                    selection_text=f"time_index:{time_index}",
                    axes=axes,
                    read_facts=read_facts,
                )
                for name, axes in privileged_specs.items()
            )
    except (ExlRealContractError, ExlRealStabilityError):
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExlRealContractError(f"cannot read slice {time_index} from {resolved}: {exc}") from exc

    stat_after = resolved.stat()
    if stat_before.st_size != stat_after.st_size or stat_before.st_mtime_ns != stat_after.st_mtime_ns:
        raise ExlRealStabilityError(f"{resolved} changed while slice {time_index} was read")

    return ExlRealSlice(
        release_id=EXL_REAL_RELEASE_ID,
        contract_version=EXL_REAL_CONTRACT_VERSION,
        path=str(resolved),
        file_sha256=frozen.file_sha256,
        schema_fingerprint=frozen.schema_fingerprint,
        shot_id=frozen.shot_id,
        time_index=time_index,
        time_value=frozen.time_values[time_index],
        time_unit_status=frozen.time_unit_status,
        source_time_axis_size=frozen.time_count,
        sample_id=frozen.sample_ids[time_index],
        sample_identity_status=frozen.sample_identity_status,
        grid_r=grid_r,
        grid_z=grid_z,
        observations=observations,
        auxiliary_observations=auxiliary_observations,
        measured_ip=measured_ip,
        eddy_current=eddy_current,
        coil_currents=coil_currents,
        current_to_ampere_turn_status=UNKNOWN,
        target=target,
        privileged_fields=privileged_fields,
        unit_lineage_status=frozen.unit_lineage_status,
        channel_identity_status=frozen.channel_identity_status,
        read_facts=tuple(read_facts),
    )


__all__ = [
    "EXL_REAL_CHANNEL_IDENTITY_STATUS",
    "EXL_REAL_CONTRACT_ERROR",
    "EXL_REAL_CONTRACT_VERSION",
    "EXL_REAL_RELEASE_ID",
    "EXL_REAL_UNIT_LINEAGE_STATUS",
    "EXL_REAL_UNSTABLE_ERROR",
    "ExlRealContractError",
    "ExlRealDatasetProfile",
    "ExlRealDependencyError",
    "ExlRealFileProfile",
    "ExlRealRawArray",
    "ExlRealRawTarget",
    "ExlRealReadFact",
    "ExlRealSlice",
    "ExlRealStabilityError",
    "ExlRealStabilityFacts",
    "profile_exl_real_file",
    "read_exl_real_slice",
]
