"""Train-partition-only robust feature normalization."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from rdsbench.contracts.splits import GroupedSplitManifest, SplitName


ROBUST_NORMALIZER_SCHEMA_VERSION = "rdsbench.robust-normalizer.v1"


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_row(name: str, row: Sequence[float], width: int) -> tuple[float, ...]:
    if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    if len(row) != width:
        raise ValueError(f"{name} must have width {width}")
    values: list[float] = []
    for index, value in enumerate(row):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be a finite real number")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"{name}[{index}] must be finite")
        values.append(converted)
    return tuple(values)


@dataclass(frozen=True, slots=True, kw_only=True)
class RobustNormalizer:
    feature_names: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    split_manifest_sha256: str
    fit_sample_ids: tuple[str, ...]
    fit_partition_sha256: str
    epsilon: float
    schema_version: str = ROBUST_NORMALIZER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ROBUST_NORMALIZER_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {ROBUST_NORMALIZER_SCHEMA_VERSION}"
            )
        width = len(self.feature_names)
        if width == 0 or len(set(self.feature_names)) != width:
            raise ValueError("feature_names must be non-empty and unique")
        if len(self.center) != width or len(self.scale) != width:
            raise ValueError("center and scale must align with feature_names")
        if any(not math.isfinite(item) for item in self.center):
            raise ValueError("center must contain only finite values")
        if any(not math.isfinite(item) or item <= 0.0 for item in self.scale):
            raise ValueError("scale must contain only finite positive values")
        if len(self.fit_sample_ids) == 0 or len(set(self.fit_sample_ids)) != len(
            self.fit_sample_ids
        ):
            raise ValueError("fit_sample_ids must be non-empty and unique")
        for name in ("split_manifest_sha256", "fit_partition_sha256"):
            digest = getattr(self, name)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"{name} must be a SHA-256 digest")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive")

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))

    def transform_row(self, row: Sequence[float]) -> tuple[float, ...]:
        values = _finite_row("row", row, len(self.feature_names))
        return tuple(
            (value - center) / scale
            for value, center, scale in zip(values, self.center, self.scale)
        )

    def inverse_row(self, row: Sequence[float]) -> tuple[float, ...]:
        values = _finite_row("row", row, len(self.feature_names))
        return tuple(
            value * scale + center
            for value, center, scale in zip(values, self.center, self.scale)
        )


def fit_train_only_robust_normalizer(
    *,
    split_manifest: GroupedSplitManifest,
    sample_rows: Mapping[str, Sequence[float]],
    feature_names: Sequence[str],
    epsilon: float = 1.0e-12,
) -> RobustNormalizer:
    """Fit median/MAD statistics only to IDs assigned to ``train``.

    Passing a validation, test, calibration, or unknown sample is an error,
    rather than silently filtering it away.  This turns leakage into a visible
    contract failure.
    """

    if not isinstance(split_manifest, GroupedSplitManifest):
        raise TypeError("split_manifest must be GroupedSplitManifest")
    names = tuple(feature_names)
    if not names or any(not isinstance(item, str) or not item for item in names):
        raise ValueError("feature_names must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")
    if not isinstance(sample_rows, Mapping) or not sample_rows:
        raise ValueError("sample_rows must be a non-empty mapping")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    rows: list[tuple[float, ...]] = []
    for sample_id in sorted(sample_rows):
        try:
            split = split_manifest.split_for_sample(sample_id)
        except KeyError as error:
            raise ValueError(f"normalizer sample is absent from split: {sample_id}") from error
        if split is not SplitName.TRAIN:
            raise ValueError(
                f"normalizer fit sample {sample_id!r} belongs to {split.value}, not train"
            )
        rows.append(_finite_row(f"sample_rows[{sample_id!r}]", sample_rows[sample_id], len(names)))

    columns = tuple(zip(*rows))
    center = tuple(float(statistics.median(column)) for column in columns)
    mad = tuple(
        float(statistics.median(abs(value - midpoint) for value in column))
        for column, midpoint in zip(columns, center)
    )
    scale = tuple(max(1.4826 * value, float(epsilon)) for value in mad)
    sample_ids = tuple(sorted(sample_rows))
    fit_partition_sha256 = _digest(
        {
            "split_manifest_sha256": split_manifest.content_digest,
            "sample_ids": sample_ids,
            "feature_names": names,
            "rows": [list(sample_rows[sample_id]) for sample_id in sample_ids],
            "estimator": "median_and_scaled_mad",
            "epsilon": float(epsilon),
        }
    )
    return RobustNormalizer(
        feature_names=names,
        center=center,
        scale=scale,
        split_manifest_sha256=split_manifest.content_digest,
        fit_sample_ids=sample_ids,
        fit_partition_sha256=fit_partition_sha256,
        epsilon=float(epsilon),
    )


__all__ = [
    "ROBUST_NORMALIZER_SCHEMA_VERSION",
    "RobustNormalizer",
    "fit_train_only_robust_normalizer",
]
