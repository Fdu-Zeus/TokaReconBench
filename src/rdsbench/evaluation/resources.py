"""Auditable resource-measurement primitives.

This module is deliberately a small foundation rather than a formal benchmark
evaluator.  It records raw latency samples together with reproducible summary
statistics and makes missing FLOP or CUDA-memory measurements explicit.  A
future run manifest can bind these receipts to its frozen hardware protocol.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
from typing import Any


RESOURCE_RECEIPT_SCHEMA = "rdsbench.resource-receipt.v1"
RESOURCE_MEASUREMENT_PROTOCOL_ID = "rdsbench.resource-measurement-foundation.v1"
LATENCY_PERCENTILE_METHOD = "nearest-rank-p95-v1"


@dataclass(frozen=True, slots=True)
class ResourceReceipt:
    """Stable, JSON-serializable resource measurements for one run segment."""

    schema_version: str
    measurement_protocol_id: str
    latency_percentile_method: str
    parameter_count: int
    trainable_parameter_count: int
    training_wall_seconds: float
    inference_latency_samples_ms: tuple[float, ...]
    inference_latency_median_ms: float
    inference_latency_p95_ms: float
    gpu_count: int
    training_gpu_hours: float
    cuda_peak_memory_bytes: int | None
    cuda_peak_memory_unavailable_reason: str | None
    flops_per_inference: float | None
    flops_estimator_id: str | None
    flops_unavailable_reason: str | None

    def __post_init__(self) -> None:
        if self.schema_version != RESOURCE_RECEIPT_SCHEMA:
            raise ValueError(
                f"schema_version must be {RESOURCE_RECEIPT_SCHEMA!r}"
            )
        if self.measurement_protocol_id != RESOURCE_MEASUREMENT_PROTOCOL_ID:
            raise ValueError(
                "measurement_protocol_id must identify the supported resource "
                "measurement foundation"
            )
        if self.latency_percentile_method != LATENCY_PERCENTILE_METHOD:
            raise ValueError(
                f"latency_percentile_method must be {LATENCY_PERCENTILE_METHOD!r}"
            )

        parameter_count = _nonnegative_int("parameter_count", self.parameter_count)
        trainable_count = _nonnegative_int(
            "trainable_parameter_count", self.trainable_parameter_count
        )
        if trainable_count > parameter_count:
            raise ValueError(
                "trainable_parameter_count cannot exceed parameter_count"
            )

        training_wall_seconds = _nonnegative_finite_float(
            "training_wall_seconds", self.training_wall_seconds
        )
        gpu_count = _nonnegative_int("gpu_count", self.gpu_count)
        expected_gpu_hours = training_wall_seconds * gpu_count / 3600.0
        if not math.isfinite(expected_gpu_hours):
            raise ValueError("derived training_gpu_hours is not finite")
        training_gpu_hours = _nonnegative_finite_float(
            "training_gpu_hours", self.training_gpu_hours
        )
        if not math.isclose(
            training_gpu_hours,
            expected_gpu_hours,
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        ):
            raise ValueError(
                "training_gpu_hours must equal "
                "training_wall_seconds * gpu_count / 3600"
            )

        samples = _latency_samples(self.inference_latency_samples_ms)
        expected_median = float(statistics.median(samples))
        expected_p95 = _nearest_rank_p95(samples)
        median = _nonnegative_finite_float(
            "inference_latency_median_ms", self.inference_latency_median_ms
        )
        p95 = _nonnegative_finite_float(
            "inference_latency_p95_ms", self.inference_latency_p95_ms
        )
        if not math.isclose(median, expected_median, rel_tol=1.0e-12, abs_tol=1.0e-12):
            raise ValueError(
                "inference_latency_median_ms does not match the raw latency samples"
            )
        if not math.isclose(p95, expected_p95, rel_tol=1.0e-12, abs_tol=1.0e-12):
            raise ValueError(
                "inference_latency_p95_ms does not match the raw latency samples"
            )

        cuda_peak = self.cuda_peak_memory_bytes
        cuda_reason = self.cuda_peak_memory_unavailable_reason
        if cuda_peak is None:
            _nonempty_text(
                "cuda_peak_memory_unavailable_reason",
                cuda_reason,
            )
        else:
            _nonnegative_int("cuda_peak_memory_bytes", cuda_peak)
            if gpu_count == 0:
                raise ValueError(
                    "cuda_peak_memory_bytes cannot be present when gpu_count is zero"
                )
            if cuda_reason is not None:
                raise ValueError(
                    "cuda_peak_memory_unavailable_reason must be None when a peak "
                    "measurement is present"
                )

        flops = self.flops_per_inference
        estimator_id = self.flops_estimator_id
        flops_reason = self.flops_unavailable_reason
        if flops is None:
            if estimator_id is not None:
                raise ValueError(
                    "flops_estimator_id requires a flops_per_inference value"
                )
            _nonempty_text("flops_unavailable_reason", flops_reason)
        else:
            flops = _nonnegative_finite_float("flops_per_inference", flops)
            _nonempty_text("flops_estimator_id", estimator_id)
            if flops_reason is not None:
                raise ValueError(
                    "flops_unavailable_reason must be None when a FLOP estimate "
                    "is present"
                )

        object.__setattr__(self, "parameter_count", parameter_count)
        object.__setattr__(self, "trainable_parameter_count", trainable_count)
        object.__setattr__(self, "training_wall_seconds", training_wall_seconds)
        object.__setattr__(self, "inference_latency_samples_ms", samples)
        object.__setattr__(self, "inference_latency_median_ms", median)
        object.__setattr__(self, "inference_latency_p95_ms", p95)
        object.__setattr__(self, "gpu_count", gpu_count)
        object.__setattr__(self, "training_gpu_hours", training_gpu_hours)
        object.__setattr__(self, "flops_per_inference", flops)

    @classmethod
    def create(
        cls,
        *,
        parameter_count: int,
        trainable_parameter_count: int,
        training_wall_seconds: float,
        inference_latency_samples_ms: Sequence[float],
        gpu_count: int,
        cuda_peak_memory_bytes: int | None,
        cuda_peak_memory_unavailable_reason: str | None,
        flops_per_inference: float | None,
        flops_estimator_id: str | None,
        flops_unavailable_reason: str | None,
    ) -> "ResourceReceipt":
        """Build a receipt and derive summaries from the raw measurements."""

        samples = _latency_samples(inference_latency_samples_ms)
        wall_seconds = _nonnegative_finite_float(
            "training_wall_seconds", training_wall_seconds
        )
        checked_gpu_count = _nonnegative_int("gpu_count", gpu_count)
        return cls(
            schema_version=RESOURCE_RECEIPT_SCHEMA,
            measurement_protocol_id=RESOURCE_MEASUREMENT_PROTOCOL_ID,
            latency_percentile_method=LATENCY_PERCENTILE_METHOD,
            parameter_count=parameter_count,
            trainable_parameter_count=trainable_parameter_count,
            training_wall_seconds=wall_seconds,
            inference_latency_samples_ms=samples,
            inference_latency_median_ms=float(statistics.median(samples)),
            inference_latency_p95_ms=_nearest_rank_p95(samples),
            gpu_count=checked_gpu_count,
            training_gpu_hours=wall_seconds * checked_gpu_count / 3600.0,
            cuda_peak_memory_bytes=cuda_peak_memory_bytes,
            cuda_peak_memory_unavailable_reason=cuda_peak_memory_unavailable_reason,
            flops_per_inference=flops_per_inference,
            flops_estimator_id=flops_estimator_id,
            flops_unavailable_reason=flops_unavailable_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-primitive payload with a stable field set."""

        return {
            "schema_version": self.schema_version,
            "measurement_protocol_id": self.measurement_protocol_id,
            "latency_percentile_method": self.latency_percentile_method,
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": self.trainable_parameter_count,
            "training_wall_seconds": self.training_wall_seconds,
            "inference_latency_samples_ms": list(
                self.inference_latency_samples_ms
            ),
            "inference_latency_median_ms": self.inference_latency_median_ms,
            "inference_latency_p95_ms": self.inference_latency_p95_ms,
            "gpu_count": self.gpu_count,
            "training_gpu_hours": self.training_gpu_hours,
            "cuda_peak_memory_bytes": self.cuda_peak_memory_bytes,
            "cuda_peak_memory_unavailable_reason": (
                self.cuda_peak_memory_unavailable_reason
            ),
            "flops_per_inference": self.flops_per_inference,
            "flops_estimator_id": self.flops_estimator_id,
            "flops_unavailable_reason": self.flops_unavailable_reason,
        }

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize deterministically; non-finite JSON numbers are forbidden."""

        options: dict[str, Any] = {
            "allow_nan": False,
            "ensure_ascii": True,
            "sort_keys": True,
        }
        if indent is None:
            options["separators"] = (",", ":")
        else:
            options["indent"] = indent
        return json.dumps(self.to_dict(), **options)

    @property
    def content_sha256(self) -> str:
        """Digest the canonical compact JSON representation."""

        return sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ResourceReceipt":
        """Load a receipt only when its schema has exactly the expected fields."""

        if not isinstance(payload, Mapping):
            raise TypeError("resource receipt payload must be a mapping")
        expected_keys = frozenset(item.name for item in fields(cls))
        if frozenset(payload) != expected_keys:
            missing = sorted(expected_keys - frozenset(payload), key=repr)
            extra = sorted(frozenset(payload) - expected_keys, key=repr)
            raise ValueError(
                "resource receipt fields do not match the schema; "
                f"missing={missing}, extra={extra}"
            )
        return cls(**dict(payload))

    @classmethod
    def from_json(cls, payload: str) -> "ResourceReceipt":
        """Parse and validate one serialized receipt."""

        if not isinstance(payload, str):
            raise TypeError("resource receipt JSON must be a string")
        decoded = json.loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("resource receipt JSON must encode an object")
        return cls.from_dict(decoded)


class WallClockTimer:
    """One-shot synchronized wall-clock timer for a training region."""

    def __init__(
        self,
        *,
        synchronize: Callable[[], object] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if synchronize is not None and not callable(synchronize):
            raise TypeError("synchronize must be callable or None")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._synchronize = synchronize
        self._clock = clock
        self._started_at: float | None = None
        self._elapsed_seconds: float | None = None

    def __enter__(self) -> "WallClockTimer":
        if self._started_at is not None:
            raise RuntimeError("WallClockTimer instances are one-shot")
        _synchronize(self._synchronize)
        self._started_at = _finite_float("clock reading", self._clock())
        return self

    def __exit__(self, *_exc_info: object) -> bool:
        _synchronize(self._synchronize)
        stopped_at = _finite_float("clock reading", self._clock())
        if self._started_at is None:
            raise RuntimeError("WallClockTimer was not started")
        self._elapsed_seconds = _nonnegative_finite_float(
            "training wall-clock duration",
            stopped_at - self._started_at,
        )
        return False

    @property
    def elapsed_seconds(self) -> float:
        if self._elapsed_seconds is None:
            raise RuntimeError("wall-clock measurement is not complete")
        return self._elapsed_seconds


class CudaPeakMemoryTracker:
    """One-shot CUDA allocator peak tracker with lazy backend loading.

    ``cuda_api`` defaults to ``torch.cuda`` and is injectable so the protocol
    itself can be tested on CPU-only hosts.  It must provide ``is_available``,
    ``synchronize``, ``reset_peak_memory_stats``, and ``max_memory_allocated``.
    """

    def __init__(self, *, device: object = None, cuda_api: object | None = None) -> None:
        self._device = device
        self._cuda_api = cuda_api
        self._started = False
        self._peak_memory_bytes: int | None = None

    def __enter__(self) -> "CudaPeakMemoryTracker":
        if self._started:
            raise RuntimeError("CudaPeakMemoryTracker instances are one-shot")
        cuda_api = self._resolve_cuda_api()
        available = self._cuda_method(cuda_api, "is_available")()
        if type(available) is not bool:
            raise TypeError("cuda_api is_available() must return bool")
        if not available:
            raise RuntimeError("CUDA peak memory requested but CUDA is unavailable")
        self._cuda_method(cuda_api, "synchronize")(self._device)
        self._cuda_method(cuda_api, "reset_peak_memory_stats")(self._device)
        self._started = True
        return self

    def __exit__(self, *_exc_info: object) -> bool:
        if not self._started:
            raise RuntimeError("CudaPeakMemoryTracker was not started")
        cuda_api = self._resolve_cuda_api()
        self._cuda_method(cuda_api, "synchronize")(self._device)
        observed = self._cuda_method(cuda_api, "max_memory_allocated")(self._device)
        self._peak_memory_bytes = _nonnegative_int("CUDA peak memory", observed)
        return False

    @property
    def peak_memory_bytes(self) -> int:
        if self._peak_memory_bytes is None:
            raise RuntimeError("CUDA peak-memory measurement is not complete")
        return self._peak_memory_bytes

    def _resolve_cuda_api(self) -> object:
        if self._cuda_api is None:
            try:
                import torch
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "CUDA peak memory requires PyTorch or an injected cuda_api"
                ) from exc
            self._cuda_api = torch.cuda
        return self._cuda_api

    @staticmethod
    def _cuda_method(cuda_api: object, name: str) -> Callable[..., object]:
        method = getattr(cuda_api, name, None)
        if not callable(method):
            raise TypeError(f"cuda_api must expose callable {name}()")
        return method


def measure_latency_samples_ms(
    operation: Callable[[], object],
    *,
    repeats: int,
    warmup: int = 1,
    synchronize: Callable[[], object] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[float, ...]:
    """Measure synchronized inference latency and retain every raw sample."""

    if not callable(operation):
        raise TypeError("operation must be callable")
    repeats = _positive_int("repeats", repeats)
    warmup = _nonnegative_int("warmup", warmup)
    if synchronize is not None and not callable(synchronize):
        raise TypeError("synchronize must be callable or None")
    if not callable(clock):
        raise TypeError("clock must be callable")

    for _ in range(warmup):
        operation()
        _synchronize(synchronize)

    samples: list[float] = []
    for _ in range(repeats):
        _synchronize(synchronize)
        started_at = _finite_float("clock reading", clock())
        operation()
        _synchronize(synchronize)
        stopped_at = _finite_float("clock reading", clock())
        samples.append(
            _nonnegative_finite_float(
                "inference latency",
                (stopped_at - started_at) * 1000.0,
            )
        )
    return tuple(samples)


def count_model_parameters(model: object) -> tuple[int, int]:
    """Return unique total and trainable parameter counts for a model-like object."""

    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        raise TypeError("model must expose a callable parameters() method")

    total = 0
    trainable = 0
    seen: set[int] = set()
    for index, parameter in enumerate(parameters()):
        identity = id(parameter)
        if identity in seen:
            continue
        seen.add(identity)
        numel = getattr(parameter, "numel", None)
        if not callable(numel):
            raise TypeError(f"parameter {index} must expose a callable numel() method")
        count = _nonnegative_int(f"parameter {index} numel", numel())
        requires_grad = getattr(parameter, "requires_grad", None)
        if type(requires_grad) is not bool:
            raise TypeError(f"parameter {index} requires_grad must be bool")
        total += count
        if requires_grad:
            trainable += count
    return total, trainable


def _latency_samples(values: Sequence[float]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("inference_latency_samples_ms must be a sequence")
    samples = tuple(
        _nonnegative_finite_float(
            f"inference_latency_samples_ms[{index}]",
            value,
        )
        for index, value in enumerate(values)
    )
    if not samples:
        raise ValueError("inference_latency_samples_ms must not be empty")
    return samples


def _nearest_rank_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return float(ordered[rank - 1])


def _positive_int(name: str, value: object) -> int:
    result = _nonnegative_int(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return 0.0 if result == 0.0 else result


def _nonnegative_finite_float(name: str, value: object) -> float:
    result = _finite_float(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _nonempty_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _synchronize(callback: Callable[[], object] | None) -> None:
    if callback is not None:
        callback()


__all__ = [
    "CudaPeakMemoryTracker",
    "LATENCY_PERCENTILE_METHOD",
    "RESOURCE_MEASUREMENT_PROTOCOL_ID",
    "RESOURCE_RECEIPT_SCHEMA",
    "ResourceReceipt",
    "WallClockTimer",
    "count_model_parameters",
    "measure_latency_samples_ms",
]
