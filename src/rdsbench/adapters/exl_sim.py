"""Read-only adapter for the provisional EXL-50U two-shot HDF5 contract.

This module deliberately implements the owner-provided *two-shot* schema only.
It does not scan directories, select splits, infer channel identities, invent
geometry, apply turns, or promote ``inv_result/psi`` to synthetic truth.  The
formal provider release has a different identity and must be implemented from
its signed hand-off manifest rather than inferred from this fixture schema.

``h5py`` is an optional validation dependency.  Importing :mod:`rdsbench` does
not import it; the dependency is resolved only when a profiler/reader is used.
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
    EquilibriumTarget,
    NamedArray,
    QualificationStatus,
    TargetKind,
)


EXL_SIM_RELEASE_ID = "exl50u_sim_two_shot"
EXL_SIM_CONTRACT_VERSION = "rdsbench.exl50u-sim-two-shot-owner-contract.v1"
EXL_SIM_CONTRACT_ERROR = "exl_sim_contract_mismatch"
EXL_SIM_UNSTABLE_ERROR = "exl_sim_file_unstable"
UNKNOWN = "UNKNOWN/unverified"


_CHNS_SHAPES: dict[str, tuple[int | str, ...]] = {
    "flux": ("T", 47),
    "mpt": ("T", 84),
    "mpn": ("T", 80),
    "IP": ("T",),
    "eddy_current": ("T",),
    "vloops": ("T", 47),
    "CS": ("T",),
    "PF": ("T", 14),
    "TF": ("T",),
}

_WEIGHT_SHAPES: dict[str, tuple[int, ...]] = {
    "flux": (47,),
    "mpt": (84,),
    "mpn": (80,),
    "IP": (),
    "eddy_current": (),
    "vloops": (47,),
    "CS": (),
    "PF": (14,),
    "TF": (),
}

_CHNS_UNITS: dict[str, str] = {
    "flux": "Wb/rad",
    "mpt": "T",
    "mpn": "T",
    "IP": "A",
    "eddy_current": "A",
    "vloops": "V",
    "CS": "A",
    "PF": "A",
    "TF": "A",
}

_INV_SHAPES: dict[str, tuple[int | str, ...]] = {
    "psi": ("T", 129, 129),
    "jphi": ("T", 129, 128),
    "surfs": ("T", 2, 90),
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
    "rx": ("T", 4),
    "zx": ("T", 4),
    "li": ("T",),
    "betap": ("T",),
    "betat": ("T",),
}

_INV_UNITS: dict[str, str] = {
    "psi": "Wb/rad",
    # Server-authoritative HDF5 stores the ASCII spelling.  The prose README
    # renders a superscript, but the adapter validates the entity attribute.
    "jphi": "A/m^2",
    "surfs": "m",
    "isoflux": "Wb/rad",
    "rmin": "m",
    "rmax": "m",
    "zmin": "m",
    "zmax": "m",
    "rc": "m",
    "zc": "m",
    "a": "m",
    "kappa": "none",
    "deltal": "none",
    "deltau": "none",
    "psi_a": "Wb/rad",
    "psi_b": "Wb/rad",
    "ra": "m",
    "za": "m",
    "rx": "m",
    "zx": "m",
    "li": "none",
    "betap": "none",
    "betat": "none",
}


class ExlSimDependencyError(RuntimeError):
    """Raised when an optional HDF5 validation dependency is unavailable."""


class ExlSimContractError(ValueError):
    """Raised when a file does not satisfy the provisional owner contract."""

    code = EXL_SIM_CONTRACT_ERROR

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


class ExlSimStabilityError(RuntimeError):
    """Raised when a supposedly frozen object changes across read-only reopen."""

    code = EXL_SIM_UNSTABLE_ERROR

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


@dataclass(frozen=True, slots=True)
class ExlSimDatasetProfile:
    path: str
    shape: tuple[int, ...]
    dtype: str
    units: str | None
    chunks: tuple[int, ...] | None
    compression: str | None


@dataclass(frozen=True, slots=True)
class ExlSimStabilityFacts:
    size_before: int
    size_after: int
    mtime_ns_before: int
    mtime_ns_after: int
    first_schema_fingerprint: str
    second_schema_fingerprint: str
    reopened_read_only: bool
    stable: bool


@dataclass(frozen=True, slots=True)
class ExlSimFileProfile:
    release_id: str
    contract_version: str
    path: str
    file_sha256: str
    schema_fingerprint: str
    shot_id: int
    time_count: int
    time_ms: tuple[int, ...]
    state_ids: tuple[str, ...]
    state_identity_status: str
    datasets: tuple[ExlSimDatasetProfile, ...]
    root_attributes: tuple[tuple[str, str], ...]
    generator_identity: str | None
    label_lineage: str | None
    target_kind_if_no_external_evidence: TargetKind
    stability: ExlSimStabilityFacts


@dataclass(frozen=True, slots=True)
class ExlSimReadFact:
    dataset_path: str
    selection: str
    result_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ExlSimObservedArray:
    """One source array with masks and solver weights kept independent.

    Channel identities and installed status cannot be recovered from the HDF5
    layout alone, so this DTO intentionally exposes source positions rather
    than pretending that they are canonical channel IDs.
    """

    source_dataset: str
    values: ArrayPayload
    valid_mask: ArrayPayload
    solver_weight: ArrayPayload
    source_shape: tuple[int, ...]
    units_attribute: str
    channel_identity_status: str = UNKNOWN
    validity_basis: str = "finite source value only; installation/calibration UNKNOWN/unverified"
    installed_mask: ArrayPayload | None = None

    def __post_init__(self) -> None:
        if self.values.shape != self.valid_mask.shape or self.values.axes != self.valid_mask.axes:
            raise ValueError("values and valid_mask must align")
        if self.values.shape != self.solver_weight.shape:
            raise ValueError("values and solver_weight must align")
        if self.values.unit != self.units_attribute:
            raise ValueError("values unit must preserve the HDF5 units attribute")
        if any(float(item) < 0.0 for item in self.solver_weight.data):
            raise ValueError("solver weights must be non-negative")


@dataclass(frozen=True, slots=True)
class ExlSimSlice:
    release_id: str
    contract_version: str
    path: str
    file_sha256: str
    schema_fingerprint: str
    shot_id: int
    time_index: int
    time_ms: int
    source_time_axis_size: int
    state_id: str
    state_identity_status: str
    grid_r: ArrayPayload
    grid_z: ArrayPayload
    observations: tuple[ExlSimObservedArray, ...]
    auxiliary_observations: tuple[ExlSimObservedArray, ...]
    measured_ip: ExlSimObservedArray
    eddy_current: ExlSimObservedArray
    coil_currents: tuple[ExlSimObservedArray, ...]
    current_to_ampere_turn_status: str
    target: EquilibriumTarget
    privileged_fields: tuple[NamedArray, ...]
    generator_identity: str | None
    label_lineage: str | None
    read_facts: tuple[ExlSimReadFact, ...]

    def observation(self, source_dataset: str) -> ExlSimObservedArray:
        for item in self.observations + self.auxiliary_observations:
            if item.source_dataset == source_dataset:
                return item
        raise KeyError(source_dataset)


@dataclass(frozen=True, slots=True)
class _Snapshot:
    shot_id: int
    time_ms: tuple[int, ...]
    datasets: tuple[ExlSimDatasetProfile, ...]
    schema_fingerprint: str
    root_attributes: tuple[tuple[str, str], ...]
    generator_identity: str | None
    label_lineage: str | None


def _import_h5py() -> Any:
    try:
        return importlib.import_module("h5py")
    except (ImportError, ModuleNotFoundError) as exc:
        raise ExlSimDependencyError(
            "EXL simulation HDF5 support requires the optional validation dependency; "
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
    raise ExlSimContractError(f"attribute value {value!r} is not a supported scalar")


def _root_attr_facts(handle: Any) -> tuple[tuple[str, str], ...]:
    facts: list[tuple[str, str]] = []
    for key in sorted(handle.attrs):
        try:
            value = _decode_attr(handle.attrs[key])
        except ExlSimContractError:
            value = f"UNSUPPORTED:{type(handle.attrs[key]).__name__}"
        facts.append((str(key), value))
    return tuple(facts)


def _scalar_root_attr(handle: Any, name: str) -> str | None:
    if name not in handle.attrs:
        return None
    return _decode_attr(handle.attrs[name])


def _expected_shape(template: tuple[int | str, ...], time_count: int) -> tuple[int, ...]:
    return tuple(time_count if item == "T" else int(item) for item in template)


def _unit_attr(dataset: Any, path: str) -> str:
    if "units" not in dataset.attrs:
        raise ExlSimContractError(f"{path} is missing required HDF5 attribute 'units'")
    return _decode_attr(dataset.attrs["units"])


def _require_shape(dataset: Any, path: str, expected: tuple[int, ...]) -> None:
    actual = tuple(int(item) for item in dataset.shape)
    if actual != expected:
        raise ExlSimContractError(f"{path}.shape must be {expected}, got {actual}")


def _require_dtype(dataset: Any, path: str, expected: str) -> None:
    if str(dataset.dtype) != expected:
        raise ExlSimContractError(f"{path}.dtype must be {expected}, got {dataset.dtype}")


def _require_float_dtype(dataset: Any, path: str) -> None:
    dtype = dataset.dtype
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ExlSimContractError(
            f"{path}.dtype must be float32 or float64 so source dtype can be preserved without a cast, got {dtype}"
        )


def _dataset_profile(path: str, dataset: Any, units: str | None) -> ExlSimDatasetProfile:
    return ExlSimDatasetProfile(
        path=path,
        shape=tuple(int(item) for item in dataset.shape),
        dtype=str(dataset.dtype),
        units=units,
        chunks=None if dataset.chunks is None else tuple(int(item) for item in dataset.chunks),
        compression=None if dataset.compression is None else str(dataset.compression),
    )


def _schema_digest(
    datasets: tuple[ExlSimDatasetProfile, ...],
    root_attributes: tuple[tuple[str, str], ...],
) -> str:
    payload = {
        "contract_version": EXL_SIM_CONTRACT_VERSION,
        "datasets": [
            {
                "path": item.path,
                "shape": item.shape,
                "dtype": item.dtype,
                "units": item.units,
                "chunks": item.chunks,
                "compression": item.compression,
            }
            for item in datasets
        ],
        "root_attributes": root_attributes,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_snapshot(path: Path, h5py: Any) -> _Snapshot:
    try:
        with h5py.File(path, "r") as handle:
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
                raise ExlSimContractError(
                    f"dataset tree differs from owner contract; missing={missing}, unexpected={unexpected}"
                )

            _require_shape(handle["shot"], "shot", ())
            _require_shape(handle["time"], "time", (int(handle["time"].shape[0]),))
            _require_shape(handle["R"], "R", (129,))
            _require_shape(handle["Z"], "Z", (129,))
            _require_dtype(handle["shot"], "shot", "int32")
            _require_dtype(handle["time"], "time", "int32")
            _require_dtype(handle["R"], "R", "float32")
            _require_dtype(handle["Z"], "Z", "float32")

            time_count = int(handle["time"].shape[0])
            if time_count < 1:
                raise ExlSimContractError("time must contain at least one successful slice")

            profiles: list[ExlSimDatasetProfile] = [
                _dataset_profile("R", handle["R"], None),
                _dataset_profile("Z", handle["Z"], None),
                _dataset_profile("shot", handle["shot"], None),
                _dataset_profile("time", handle["time"], None),
            ]

            for name, shape_template in _CHNS_SHAPES.items():
                dataset_path = f"chns/{name}"
                dataset = handle[dataset_path]
                _require_shape(dataset, dataset_path, _expected_shape(shape_template, time_count))
                _require_float_dtype(dataset, dataset_path)
                units = _unit_attr(dataset, dataset_path)
                if units != _CHNS_UNITS[name]:
                    raise ExlSimContractError(
                        f"{dataset_path}.attrs['units'] must be {_CHNS_UNITS[name]!r}, got {units!r}"
                    )
                profiles.append(_dataset_profile(dataset_path, dataset, units))

            for name, expected_shape in _WEIGHT_SHAPES.items():
                dataset_path = f"weights/{name}"
                dataset = handle[dataset_path]
                _require_shape(dataset, dataset_path, expected_shape)
                _require_float_dtype(dataset, dataset_path)
                profiles.append(_dataset_profile(dataset_path, dataset, None))

            for name, shape_template in _INV_SHAPES.items():
                dataset_path = f"inv_result/{name}"
                dataset = handle[dataset_path]
                _require_shape(dataset, dataset_path, _expected_shape(shape_template, time_count))
                _require_float_dtype(dataset, dataset_path)
                units = _unit_attr(dataset, dataset_path)
                if units != _INV_UNITS[name]:
                    raise ExlSimContractError(
                        f"{dataset_path}.attrs['units'] must be {_INV_UNITS[name]!r}, got {units!r}"
                    )
                profiles.append(_dataset_profile(dataset_path, dataset, units))

            profiles_tuple = tuple(sorted(profiles, key=lambda item: item.path))
            root_attributes = _root_attr_facts(handle)
            shot_id = int(handle["shot"][()])
            time_values = handle["time"][()]
            time_ms = tuple(int(item) for item in time_values.reshape(-1).tolist())
            return _Snapshot(
                shot_id=shot_id,
                time_ms=time_ms,
                datasets=profiles_tuple,
                schema_fingerprint=_schema_digest(profiles_tuple, root_attributes),
                root_attributes=root_attributes,
                generator_identity=_scalar_root_attr(handle, "generator_identity"),
                label_lineage=_scalar_root_attr(handle, "label_lineage"),
            )
    except (ExlSimContractError, ExlSimStabilityError):
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExlSimContractError(f"cannot open/profile {path} read-only: {exc}") from exc


def _state_id(file_sha256: str, shot_id: int, time_ms: int, time_index: int) -> str:
    identity = {
        "release_id": EXL_SIM_RELEASE_ID,
        "file_sha256": file_sha256,
        "shot_id": shot_id,
        "time_ms": time_ms,
        "time_index": time_index,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"exl50u-sim-adapter-state:{digest}"


def profile_exl_sim_file(path: str | Path, *, require_stable: bool = True) -> ExlSimFileProfile:
    """Profile and validate one HDF5 object through two read-only opens.

    The returned state IDs are stable *adapter identities*, not evidence of a
    provider generator state.  That distinction is recorded explicitly and the
    default target kind remains :class:`TargetKind.UNKNOWN`.
    """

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
    stability = ExlSimStabilityFacts(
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
        raise ExlSimStabilityError(f"{resolved} changed across two read-only opens")

    state_ids = tuple(
        _state_id(file_sha256, first.shot_id, time_ms, index)
        for index, time_ms in enumerate(first.time_ms)
    )
    return ExlSimFileProfile(
        release_id=EXL_SIM_RELEASE_ID,
        contract_version=EXL_SIM_CONTRACT_VERSION,
        path=str(resolved),
        file_sha256=file_sha256,
        schema_fingerprint=first.schema_fingerprint,
        shot_id=first.shot_id,
        time_count=len(first.time_ms),
        time_ms=first.time_ms,
        state_ids=state_ids,
        state_identity_status="adapter-derived raw slice identity; provider generator state identity UNKNOWN/unverified",
        datasets=first.datasets,
        root_attributes=first.root_attributes,
        generator_identity=first.generator_identity,
        label_lineage=first.label_lineage,
        target_kind_if_no_external_evidence=TargetKind.UNKNOWN,
        stability=stability,
    )


def _array_dtype(dtype: Any, path: str) -> ArrayDType:
    text = str(dtype)
    if text == "float32":
        return ArrayDType.FLOAT32
    if text == "float64":
        return ArrayDType.FLOAT64
    raise ExlSimContractError(f"{path}.dtype {text!r} cannot be represented without a cast")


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
        raise ExlSimContractError(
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


def _payload(
    value: Any,
    *,
    dtype: Any,
    axes: tuple[str, ...],
    unit: str,
    path: str,
) -> ArrayPayload:
    payload, valid = _payload_and_mask(value, dtype=dtype, axes=axes, unit=unit, path=path)
    if not all(valid.data):
        raise ExlSimContractError(f"{path} contains non-finite values where the owner contract has no mask")
    return payload


def _observed_array(
    handle: Any,
    *,
    name: str,
    time_index: int,
    axes: tuple[str, ...],
    read_facts: list[ExlSimReadFact],
    validity_basis: str = "finite source value only; installation/calibration UNKNOWN/unverified",
) -> ExlSimObservedArray:
    value_path = f"chns/{name}"
    weight_path = f"weights/{name}"
    value_dataset = handle[value_path]
    weight_dataset = handle[weight_path]
    value = value_dataset[time_index]
    weight = weight_dataset[()]
    value_payload, valid_mask = _payload_and_mask(
        value,
        dtype=value_dataset.dtype,
        axes=axes,
        unit=_CHNS_UNITS[name],
        path=value_path,
    )
    weight_payload = _payload(
        weight,
        dtype=weight_dataset.dtype,
        axes=axes,
        unit="1",
        path=weight_path,
    )
    if value_payload.shape != weight_payload.shape:
        raise ExlSimContractError(
            f"slice {value_path} shape {value_payload.shape} does not align with {weight_path} {weight_payload.shape}"
        )
    if any(float(item) < 0.0 for item in weight_payload.data):
        raise ExlSimContractError(f"{weight_path} contains a negative solver weight")
    read_facts.append(
        ExlSimReadFact(value_path, f"time_index:{time_index}", value_payload.shape)
    )
    read_facts.append(
        ExlSimReadFact(weight_path, "full_static_dataset", weight_payload.shape)
    )
    return ExlSimObservedArray(
        source_dataset=value_path,
        values=value_payload,
        valid_mask=valid_mask,
        solver_weight=weight_payload,
        source_shape=tuple(int(item) for item in value_dataset.shape),
        units_attribute=_unit_attr(value_dataset, value_path),
        validity_basis=validity_basis,
    )


def _privileged_array(
    handle: Any,
    *,
    name: str,
    time_index: int,
    axes: tuple[str, ...],
    reason: str,
    file_sha256: str,
    read_facts: list[ExlSimReadFact],
) -> tuple[NamedArray, NamedArray]:
    path = f"inv_result/{name}"
    dataset = handle[path]
    value = dataset[time_index]
    payload, valid_mask = _payload_and_mask(
        value,
        dtype=dataset.dtype,
        axes=axes,
        unit=_INV_UNITS[name],
        path=path,
    )
    read_facts.append(ExlSimReadFact(path, f"time_index:{time_index}", payload.shape))
    return (
        NamedArray(
            name=name,
            payload=payload,
            reason=reason,
            provenance={
                "source_dataset": path,
                "file_sha256": file_sha256,
                "units_source": "HDF5 dataset attribute",
                "validity_basis": "finite source value",
            },
        ),
        NamedArray(
            name=f"{name}__valid_mask",
            payload=valid_mask,
            reason="derived finite-value mask for a privileged parity/QC field",
            provenance={
                "source_dataset": path,
                "file_sha256": file_sha256,
                "derivation": "isfinite before zero-filling invalid payload values",
            },
        ),
    )


def read_exl_sim_slice(
    path: str | Path,
    time_index: int,
    *,
    profile: ExlSimFileProfile | None = None,
) -> ExlSimSlice:
    """Read one time slice without materialising any time-dependent full array."""

    if type(time_index) is not int:
        raise TypeError("time_index must be int")
    frozen = profile if profile is not None else profile_exl_sim_file(path)
    resolved = Path(path).expanduser().resolve(strict=True)
    if Path(frozen.path) != resolved:
        raise ExlSimContractError("supplied profile belongs to a different file path")
    if time_index < 0 or time_index >= frozen.time_count:
        raise IndexError(f"time_index {time_index} outside [0, {frozen.time_count})")

    h5py = _import_h5py()
    stat_before = resolved.stat()
    read_facts: list[ExlSimReadFact] = []
    try:
        with h5py.File(resolved, "r") as handle:
            snapshot = _read_snapshot(resolved, h5py)
            if snapshot.schema_fingerprint != frozen.schema_fingerprint:
                raise ExlSimStabilityError("schema fingerprint changed after the frozen profile")
            if snapshot.shot_id != frozen.shot_id or snapshot.time_ms != frozen.time_ms:
                raise ExlSimStabilityError("shot/time identity changed after the frozen profile")

            r_dataset = handle["R"]
            z_dataset = handle["Z"]
            grid_r = _payload(r_dataset[()], dtype=r_dataset.dtype, axes=("r",), unit="m", path="R")
            grid_z = _payload(z_dataset[()], dtype=z_dataset.dtype, axes=("z",), unit="m", path="Z")
            read_facts.extend(
                (
                    ExlSimReadFact("R", "full_static_dataset", grid_r.shape),
                    ExlSimReadFact("Z", "full_static_dataset", grid_z.shape),
                    ExlSimReadFact("time", f"time_index:{time_index}", ()),
                )
            )

            observations = (
                _observed_array(
                    handle, name="flux", time_index=time_index, axes=("source_channel",), read_facts=read_facts
                ),
                _observed_array(
                    handle, name="mpt", time_index=time_index, axes=("source_channel",), read_facts=read_facts
                ),
                _observed_array(
                    handle, name="mpn", time_index=time_index, axes=("source_channel",), read_facts=read_facts
                ),
            )
            auxiliary_observations = (
                _observed_array(
                    handle,
                    name="vloops",
                    time_index=time_index,
                    axes=("source_channel",),
                    read_facts=read_facts,
                    validity_basis=(
                        "numeric finite mask only; owner declares current values zero-filled placeholders; "
                        "model input blocked without independent measurement provenance"
                    ),
                ),
            )
            measured_ip = _observed_array(
                handle, name="IP", time_index=time_index, axes=(), read_facts=read_facts
            )
            eddy_current = _observed_array(
                handle,
                name="eddy_current",
                time_index=time_index,
                axes=(),
                read_facts=read_facts,
                validity_basis=(
                    "numeric finite mask only; owner declares current value a zero-filled placeholder; "
                    "model input blocked without independent measurement provenance"
                ),
            )
            coil_currents = tuple(
                _observed_array(
                    handle,
                    name=name,
                    time_index=time_index,
                    axes=("source_circuit",) if name == "PF" else (),
                    read_facts=read_facts,
                )
                for name in ("CS", "PF", "TF")
            )

            psi_dataset = handle["inv_result/psi"]
            psi_value = psi_dataset[time_index]
            psi, psi_mask = _payload_and_mask(
                psi_value,
                dtype=psi_dataset.dtype,
                axes=("source_axis_0", "source_axis_1"),
                unit="Wb/rad",
                path="inv_result/psi",
            )
            read_facts.append(
                ExlSimReadFact("inv_result/psi", f"time_index:{time_index}", psi.shape)
            )
            state_id = frozen.state_ids[time_index]
            target = EquilibriumTarget(
                target_id=f"psi:{state_id}",
                psi=psi,
                valid_mask=psi_mask,
                target_kind=TargetKind.UNKNOWN,
                layout="source-native[source_axis_0,source_axis_1]; physical axis order UNKNOWN/unverified",
                gauge_identity=UNKNOWN,
                generator_lineage=None,
                solver_lineage=None,
                quality_status=QualificationStatus.UNVERIFIED,
                quality={"owner_contract_shape_verified": True},
                provenance={
                    "release_id": EXL_SIM_RELEASE_ID,
                    "source_dataset": "inv_result/psi",
                    "file_sha256": frozen.file_sha256,
                    "target_lineage_status": UNKNOWN,
                },
            )

            privileged_specs = {
                "jphi": (("source_axis_0", "source_axis_1"), "privileged current-density field"),
                "surfs": (("coordinate", "point"), "source reference surface; parity/QC only"),
                "isoflux": (("constraint",), "source reference isoflux values; parity/QC only"),
                "rx": (("candidate",), "source X-point candidates; postprocess parity/QC only"),
                "zx": (("candidate",), "source X-point candidates; postprocess parity/QC only"),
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
                privileged_specs[scalar_name] = ((), "source derived scalar; parity/QC only")
            privileged_fields = tuple(
                item
                for name, (axes, reason) in privileged_specs.items()
                for item in _privileged_array(
                    handle,
                    name=name,
                    time_index=time_index,
                    axes=axes,
                    reason=reason,
                    file_sha256=frozen.file_sha256,
                    read_facts=read_facts,
                )
            )
    except (ExlSimContractError, ExlSimStabilityError):
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExlSimContractError(f"cannot read slice {time_index} from {resolved}: {exc}") from exc

    stat_after = resolved.stat()
    if stat_before.st_size != stat_after.st_size or stat_before.st_mtime_ns != stat_after.st_mtime_ns:
        raise ExlSimStabilityError(f"{resolved} changed while slice {time_index} was read")

    return ExlSimSlice(
        release_id=EXL_SIM_RELEASE_ID,
        contract_version=EXL_SIM_CONTRACT_VERSION,
        path=str(resolved),
        file_sha256=frozen.file_sha256,
        schema_fingerprint=frozen.schema_fingerprint,
        shot_id=frozen.shot_id,
        time_index=time_index,
        time_ms=frozen.time_ms[time_index],
        source_time_axis_size=frozen.time_count,
        state_id=frozen.state_ids[time_index],
        state_identity_status=frozen.state_identity_status,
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
        generator_identity=frozen.generator_identity,
        label_lineage=frozen.label_lineage,
        read_facts=tuple(read_facts),
    )


__all__ = [
    "EXL_SIM_CONTRACT_ERROR",
    "EXL_SIM_CONTRACT_VERSION",
    "EXL_SIM_RELEASE_ID",
    "EXL_SIM_UNSTABLE_ERROR",
    "ExlSimContractError",
    "ExlSimDatasetProfile",
    "ExlSimDependencyError",
    "ExlSimFileProfile",
    "ExlSimObservedArray",
    "ExlSimReadFact",
    "ExlSimSlice",
    "ExlSimStabilityError",
    "ExlSimStabilityFacts",
    "profile_exl_sim_file",
    "read_exl_sim_slice",
]
