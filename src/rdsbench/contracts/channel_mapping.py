"""Release-bound channel mapping contracts.

Array width or positional agreement is never enough to qualify a physical
channel.  These records make every raw-slot-to-canonical-slot claim explicit
and keep candidate mappings useful for diagnostics without promoting them to
formal evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from enum import Enum


CHANNEL_MAPPING_SCHEMA_VERSION = "rdsbench.channel-mapping-manifest.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ChannelMappingKind(str, Enum):
    SENSOR = "sensor"
    COIL_CIRCUIT = "coil_circuit"


class MappingEvidenceStatus(str, Enum):
    RELEASE_BOUND_VERIFIED = "release_bound_verified"
    CANDIDATE = "candidate"
    UNKNOWN = "unknown"
    REJECTED = "rejected"


class OrientationStatus(str, Enum):
    VERIFIED_VECTOR = "verified_vector"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"


def _text(name: str, value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        suffix = " or null" if optional else ""
        raise TypeError(f"{name} must be a non-empty string{suffix}")
    return value.strip()


def _finite(name: str, value: object, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        suffix = " or null" if optional else ""
        raise TypeError(f"{name} must be a finite real number{suffix}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sha256(name: str, value: object) -> str:
    text = _text(name, value)
    assert text is not None
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return text


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelMappingRow:
    canonical_channel_id: str
    raw_dataset_path: str
    raw_index: int
    channel_kind: ChannelMappingKind
    physical_quantity: str
    r_m: float | None
    z_m: float | None
    orientation_status: OrientationStatus
    orientation_r: float | None
    orientation_z: float | None
    raw_unit: str
    canonical_unit: str
    sign: int | None
    calibration_identity: str | None
    turns: float | None
    multiplier: float | None
    polarity: int | None
    available: bool
    source_release_id: str
    source_revision: str
    evidence_status: MappingEvidenceStatus
    source_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "canonical_channel_id",
            "raw_dataset_path",
            "physical_quantity",
            "raw_unit",
            "canonical_unit",
            "source_release_id",
            "source_revision",
        ):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        if type(self.raw_index) is not int or self.raw_index < 0:
            raise ValueError("raw_index must be a non-negative integer")
        if not isinstance(self.channel_kind, ChannelMappingKind):
            raise TypeError("channel_kind must be ChannelMappingKind")
        if not isinstance(self.orientation_status, OrientationStatus):
            raise TypeError("orientation_status must be OrientationStatus")
        if not isinstance(self.evidence_status, MappingEvidenceStatus):
            raise TypeError("evidence_status must be MappingEvidenceStatus")
        if type(self.available) is not bool:
            raise TypeError("available must be bool")

        object.__setattr__(self, "r_m", _finite("r_m", self.r_m, optional=True))
        object.__setattr__(self, "z_m", _finite("z_m", self.z_m, optional=True))
        object.__setattr__(
            self,
            "orientation_r",
            _finite("orientation_r", self.orientation_r, optional=True),
        )
        object.__setattr__(
            self,
            "orientation_z",
            _finite("orientation_z", self.orientation_z, optional=True),
        )
        object.__setattr__(
            self,
            "calibration_identity",
            _text("calibration_identity", self.calibration_identity, optional=True),
        )
        object.__setattr__(self, "turns", _finite("turns", self.turns, optional=True))
        object.__setattr__(
            self,
            "multiplier",
            _finite("multiplier", self.multiplier, optional=True),
        )
        object.__setattr__(self, "source_sha256", _sha256("source_sha256", self.source_sha256))

        if self.sign is not None and (type(self.sign) is not int or self.sign not in (-1, 1)):
            raise ValueError("sign must be -1, +1, or null")
        if self.polarity is not None and (
            type(self.polarity) is not int or self.polarity not in (-1, 1)
        ):
            raise ValueError("polarity must be -1, +1, or null")
        if self.turns is not None and self.turns <= 0.0:
            raise ValueError("turns must be positive when declared")
        if self.multiplier is not None and self.multiplier == 0.0:
            raise ValueError("multiplier must be non-zero when declared")
        if self.orientation_status is OrientationStatus.VERIFIED_VECTOR:
            if self.orientation_r is None or self.orientation_z is None:
                raise ValueError("verified orientation requires both vector components")
            norm = self.orientation_r**2 + self.orientation_z**2
            if not math.isclose(norm, 1.0, rel_tol=1.0e-6, abs_tol=1.0e-6):
                raise ValueError("orientation vector must have unit norm")
        elif self.orientation_r is not None or self.orientation_z is not None:
            raise ValueError("orientation components require verified_vector status")

        if self.channel_kind is ChannelMappingKind.SENSOR:
            if any(value is not None for value in (self.turns, self.multiplier, self.polarity)):
                raise ValueError("sensor mapping cannot declare coil winding fields")
        else:
            if self.orientation_status is not OrientationStatus.NOT_APPLICABLE:
                raise ValueError("coil circuit orientation must be not_applicable")

    @property
    def formal_eligible(self) -> bool:
        common = (
            self.evidence_status is MappingEvidenceStatus.RELEASE_BOUND_VERIFIED
            and self.available
            and self.r_m is not None
            and self.z_m is not None
            and self.sign is not None
            and self.calibration_identity is not None
        )
        if not common:
            return False
        if self.channel_kind is ChannelMappingKind.SENSOR:
            return self.orientation_status is not OrientationStatus.UNKNOWN
        return (
            self.turns is not None
            and self.turns > 0.0
            and self.multiplier is not None
            and self.multiplier != 0.0
            and self.polarity is not None
        )

    @property
    def blocker_codes(self) -> tuple[str, ...]:
        blockers: list[str] = []
        if self.evidence_status is not MappingEvidenceStatus.RELEASE_BOUND_VERIFIED:
            blockers.append(f"evidence:{self.evidence_status.value}")
        if not self.available:
            blockers.append("unavailable")
        for name in ("r_m", "z_m", "sign", "calibration_identity"):
            if getattr(self, name) is None:
                blockers.append(f"missing:{name}")
        if self.channel_kind is ChannelMappingKind.SENSOR:
            if self.orientation_status is OrientationStatus.UNKNOWN:
                blockers.append("missing:orientation")
        else:
            for name in ("turns", "multiplier", "polarity"):
                if getattr(self, name) is None:
                    blockers.append(f"missing:{name}")
        return tuple(blockers)


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelMappingManifest:
    mapping_id: str
    source_release_id: str
    rows: tuple[ChannelMappingRow, ...]
    schema_version: str = CHANNEL_MAPPING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CHANNEL_MAPPING_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {CHANNEL_MAPPING_SCHEMA_VERSION}")
        object.__setattr__(self, "mapping_id", _text("mapping_id", self.mapping_id))
        object.__setattr__(
            self,
            "source_release_id",
            _text("source_release_id", self.source_release_id),
        )
        rows = tuple(self.rows)
        if not rows or any(not isinstance(row, ChannelMappingRow) for row in rows):
            raise ValueError("rows must contain ChannelMappingRow values")
        ids = [row.canonical_channel_id for row in rows]
        slots = [(row.raw_dataset_path, row.raw_index) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("canonical_channel_id values must be unique")
        if len(slots) != len(set(slots)):
            raise ValueError("raw dataset path/index slots must be unique")
        if any(row.source_release_id != self.source_release_id for row in rows):
            raise ValueError("all rows must bind the manifest source_release_id")
        object.__setattr__(self, "rows", rows)

    @property
    def formal_eligible(self) -> bool:
        return all(row.formal_eligible for row in self.rows)

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))

    def receipt(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "mapping_id": self.mapping_id,
            "mapping_sha256": self.content_digest,
            "source_release_id": self.source_release_id,
            "row_count": len(self.rows),
            "formal_eligible": self.formal_eligible,
            "blocked_rows": {
                row.canonical_channel_id: list(row.blocker_codes)
                for row in self.rows
                if not row.formal_eligible
            },
        }


__all__ = [
    "CHANNEL_MAPPING_SCHEMA_VERSION",
    "ChannelMappingKind",
    "ChannelMappingManifest",
    "ChannelMappingRow",
    "MappingEvidenceStatus",
    "OrientationStatus",
]
