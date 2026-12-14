"""Leakage-safe grouped split manifests.

The unit of independence is declared explicitly as a shot or a synthetic
state.  Time slices remain ordinary samples inside that block and can never be
counted as independent examples merely because there are many of them.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable


GROUPED_SPLIT_SCHEMA_VERSION = "rdsbench.grouped-split-manifest.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SplitName(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    CALIBRATION = "calibration"


class IndependentUnit(str, Enum):
    SHOT = "shot"
    STATE = "state"


def _text(name: str, value: object, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        suffix = " or null" if optional else ""
        raise TypeError(f"{name} must be a non-empty string{suffix}")
    return value.strip()


def _sha256(name: str, value: object) -> str:
    text = _text(name, value)
    assert text is not None
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return text


def _digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedSplitRecord:
    """One retained slice/row and its independent leakage block."""

    sample_id: str
    source_release_id: str
    split: SplitName
    independent_unit: IndependentUnit
    independent_id: str
    raw_source_sha256: str
    reason: str
    time_index: int | None = None
    time_block_id: str | None = None
    campaign_id: str | None = None
    calibration_regime_id: str | None = None
    operating_family_id: str | None = None
    duplicate_fingerprint: str | None = None

    def __post_init__(self) -> None:
        for name in ("sample_id", "source_release_id", "independent_id", "reason"):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        if not isinstance(self.split, SplitName):
            raise TypeError("split must be SplitName")
        if not isinstance(self.independent_unit, IndependentUnit):
            raise TypeError("independent_unit must be IndependentUnit")
        object.__setattr__(
            self,
            "raw_source_sha256",
            _sha256("raw_source_sha256", self.raw_source_sha256),
        )
        if self.time_index is not None and (
            type(self.time_index) is not int or self.time_index < 0
        ):
            raise ValueError("time_index must be a non-negative integer or null")
        for name in (
            "time_block_id",
            "campaign_id",
            "calibration_regime_id",
            "operating_family_id",
        ):
            object.__setattr__(
                self,
                name,
                _text(name, getattr(self, name), optional=True),
            )
        if self.duplicate_fingerprint is not None:
            object.__setattr__(
                self,
                "duplicate_fingerprint",
                _sha256("duplicate_fingerprint", self.duplicate_fingerprint),
            )

    @property
    def independent_block(self) -> tuple[str, str, str]:
        return (
            self.source_release_id,
            self.independent_unit.value,
            self.independent_id,
        )


def _assert_group_isolation(
    records: tuple[GroupedSplitRecord, ...],
    *,
    label: str,
    key_items: Iterable[tuple[object, ...] | None],
) -> None:
    seen: dict[tuple[object, ...], SplitName] = {}
    for record, key in zip(records, key_items):
        if key is None:
            continue
        previous = seen.setdefault(key, record.split)
        if previous is not record.split:
            raise ValueError(
                f"{label} {key!r} crosses splits: {previous.value} and "
                f"{record.split.value}"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedSplitManifest:
    """Immutable split assignment with shot/state-first accounting."""

    manifest_id: str
    source_release_ids: tuple[str, ...]
    records: tuple[GroupedSplitRecord, ...]
    algorithm: str
    split_seed: int
    formal: bool
    evidence_mode: str
    schema_version: str = GROUPED_SPLIT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != GROUPED_SPLIT_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GROUPED_SPLIT_SCHEMA_VERSION}")
        object.__setattr__(self, "manifest_id", _text("manifest_id", self.manifest_id))
        object.__setattr__(self, "algorithm", _text("algorithm", self.algorithm))
        object.__setattr__(
            self, "evidence_mode", _text("evidence_mode", self.evidence_mode)
        )
        if type(self.split_seed) is not int or self.split_seed < 0:
            raise ValueError("split_seed must be a non-negative integer")
        if type(self.formal) is not bool:
            raise TypeError("formal must be bool")

        releases = tuple(_text("source_release_ids[]", item) for item in self.source_release_ids)
        if not releases or len(set(releases)) != len(releases):
            raise ValueError("source_release_ids must be non-empty and unique")
        object.__setattr__(self, "source_release_ids", releases)

        records = tuple(self.records)
        if not records or any(not isinstance(item, GroupedSplitRecord) for item in records):
            raise ValueError("records must contain GroupedSplitRecord values")
        sample_ids = [item.sample_id for item in records]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("sample_id values must be unique")
        unknown_releases = sorted(
            {item.source_release_id for item in records}.difference(releases)
        )
        if unknown_releases:
            raise ValueError(
                f"records reference undeclared source releases: {unknown_releases}"
            )
        object.__setattr__(self, "records", records)

        _assert_group_isolation(
            records,
            label="independent block",
            key_items=(item.independent_block for item in records),
        )
        _assert_group_isolation(
            records,
            label="time block",
            key_items=(
                (
                    item.source_release_id,
                    item.independent_unit.value,
                    item.independent_id,
                    item.time_block_id,
                )
                if item.time_block_id is not None
                else None
                for item in records
            ),
        )
        for attribute, label in (
            ("campaign_id", "campaign"),
            ("calibration_regime_id", "calibration regime"),
            ("operating_family_id", "operating family"),
        ):
            _assert_group_isolation(
                records,
                label=label,
                key_items=(
                    (item.source_release_id, getattr(item, attribute))
                    if getattr(item, attribute) is not None
                    else None
                    for item in records
                ),
            )
        _assert_group_isolation(
            records,
            label="duplicate fingerprint",
            key_items=(
                (item.duplicate_fingerprint,)
                if item.duplicate_fingerprint is not None
                else None
                for item in records
            ),
        )

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))

    def split_for_sample(self, sample_id: str) -> SplitName:
        for record in self.records:
            if record.sample_id == sample_id:
                return record.split
        raise KeyError(sample_id)

    def summary(self) -> dict[str, object]:
        sample_counts = Counter(item.split.value for item in self.records)
        blocks: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        families: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for item in self.records:
            blocks[item.split.value].add(item.independent_block)
            if item.operating_family_id is not None:
                families[item.split.value].add(
                    (item.source_release_id, item.operating_family_id)
                )
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "manifest_sha256": self.content_digest,
            "formal": self.formal,
            "evidence_mode": self.evidence_mode,
            "sample_count": len(self.records),
            "sample_counts_by_split": dict(sorted(sample_counts.items())),
            "independent_block_counts_by_split": {
                key: len(value) for key, value in sorted(blocks.items())
            },
            "operating_family_counts_by_split": {
                key: len(value) for key, value in sorted(families.items())
            },
        }


__all__ = [
    "GROUPED_SPLIT_SCHEMA_VERSION",
    "GroupedSplitManifest",
    "GroupedSplitRecord",
    "IndependentUnit",
    "SplitName",
]
