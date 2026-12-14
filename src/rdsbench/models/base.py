"""Shared model interface and prediction type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping

from torch import Tensor, nn

from rdsbench.views.batches import GeoFieldBatch, GeoTokenBatch


@dataclass(frozen=True, slots=True)
class FieldPrediction:
    """Canonical flux prediction returned by every trainable baseline."""

    psi: Tensor
    auxiliary: Mapping[str, Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.psi.ndim not in (2, 3):
            raise ValueError(
                "psi must be [batch, query] or [batch, z, r], "
                f"got {tuple(self.psi.shape)}"
            )


class BenchmarkModel(nn.Module, ABC):
    """One device-agnostic forward contract for all neural baselines."""

    input_kind: str

    @abstractmethod
    def forward(self, batch: GeoTokenBatch | GeoFieldBatch) -> FieldPrediction:
        """Predict canonical psi without raw data or device-specific routing."""


def assert_no_batch_norm(module: nn.Module) -> None:
    """Reject batch-dependent running statistics anywhere in a model tree."""

    offenders = [
        name or "<root>"
        for name, child in module.named_modules()
        if isinstance(child, nn.modules.batchnorm._BatchNorm)
    ]
    if offenders:
        raise ValueError(f"BatchNorm is forbidden in benchmark models: {offenders}")

