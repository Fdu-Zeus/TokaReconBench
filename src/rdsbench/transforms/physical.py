"""Explicit physical nondimensionalization with reversible scale identities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from enum import Enum


PHYSICAL_SCALE_SCHEMA_VERSION = "rdsbench.physical-scales.v1"
MU0_H_PER_M = 4.0e-7 * math.pi
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ScaleEvidenceStatus(str, Enum):
    RELEASE_BOUND_VERIFIED = "release_bound_verified"
    CANDIDATE = "candidate"
    UNKNOWN = "unknown"


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string")
    return value.strip()


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicalScaleManifest:
    """Frozen engineering scales used by every dimensionless conversion.

    Candidate scales are useful for a development pilot, but only a
    release-bound manifest may satisfy a formal data gate.
    """

    scale_id: str
    source_release_id: str
    source_sha256: str
    evidence_status: ScaleEvidenceStatus
    r0_m: float
    z0_m: float
    a0_m: float
    b0_t: float
    coordinate_convention: str
    schema_version: str = PHYSICAL_SCALE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PHYSICAL_SCALE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PHYSICAL_SCALE_SCHEMA_VERSION}")
        for name in ("scale_id", "source_release_id", "coordinate_convention"):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        if not isinstance(self.evidence_status, ScaleEvidenceStatus):
            raise TypeError("evidence_status must be ScaleEvidenceStatus")
        digest = _text("source_sha256", self.source_sha256)
        if _SHA256_RE.fullmatch(digest) is None:
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        object.__setattr__(self, "source_sha256", digest)
        object.__setattr__(self, "r0_m", _positive("r0_m", self.r0_m))
        object.__setattr__(self, "z0_m", _finite("z0_m", self.z0_m))
        object.__setattr__(self, "a0_m", _positive("a0_m", self.a0_m))
        object.__setattr__(self, "b0_t", _positive("b0_t", self.b0_t))

    @property
    def formal_eligible(self) -> bool:
        return self.evidence_status is ScaleEvidenceStatus.RELEASE_BOUND_VERIFIED

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))

    def normalize_r(self, r_m: float) -> float:
        return (_finite("r_m", r_m) - self.r0_m) / self.a0_m

    def denormalize_r(self, r_bar: float) -> float:
        return self.r0_m + self.a0_m * _finite("r_bar", r_bar)

    def normalize_z(self, z_m: float) -> float:
        return (_finite("z_m", z_m) - self.z0_m) / self.a0_m

    def denormalize_z(self, z_bar: float) -> float:
        return self.z0_m + self.a0_m * _finite("z_bar", z_bar)

    def normalize_b(self, b_t: float) -> float:
        return _finite("b_t", b_t) / self.b0_t

    def denormalize_b(self, b_bar: float) -> float:
        return self.b0_t * _finite("b_bar", b_bar)

    def normalize_psi(self, psi_wb_per_rad: float) -> float:
        return _finite("psi_wb_per_rad", psi_wb_per_rad) / (
            self.b0_t * self.a0_m**2
        )

    def denormalize_psi(self, psi_bar: float) -> float:
        return self.b0_t * self.a0_m**2 * _finite("psi_bar", psi_bar)

    def normalize_ampere_turn(self, ampere_turn: float) -> float:
        return MU0_H_PER_M * _finite("ampere_turn", ampere_turn) / (
            self.b0_t * self.a0_m
        )

    def denormalize_ampere_turn(self, ampere_turn_bar: float) -> float:
        return (
            self.b0_t
            * self.a0_m
            * _finite("ampere_turn_bar", ampere_turn_bar)
            / MU0_H_PER_M
        )

    def normalize_jphi(self, jphi_a_per_m2: float) -> float:
        return (
            MU0_H_PER_M
            * self.a0_m
            * _finite("jphi_a_per_m2", jphi_a_per_m2)
            / self.b0_t
        )

    def denormalize_jphi(self, jphi_bar: float) -> float:
        return (
            self.b0_t
            * _finite("jphi_bar", jphi_bar)
            / (MU0_H_PER_M * self.a0_m)
        )

    def trace(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "scale_id": self.scale_id,
            "scale_manifest_sha256": self.content_digest,
            "source_release_id": self.source_release_id,
            "evidence_status": self.evidence_status.value,
            "formal_eligible": self.formal_eligible,
            "coordinate_transform": ["(R-R0)/a0", "(Z-Z0)/a0"],
            "field_transform": "B/B0",
            "flux_transform": "psi/(B0*a0^2)",
            "current_transform": "mu0*NI/(B0*a0)",
            "jphi_transform": "mu0*a0*jphi/B0",
        }


__all__ = [
    "MU0_H_PER_M",
    "PHYSICAL_SCALE_SCHEMA_VERSION",
    "PhysicalScaleManifest",
    "ScaleEvidenceStatus",
]
