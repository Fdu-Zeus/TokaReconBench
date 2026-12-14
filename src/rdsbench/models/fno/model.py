"""Thin, version-checked wrapper around NeuralOperator's official FNO."""

from __future__ import annotations

from importlib import import_module
from typing import Type

from torch import Tensor, nn

from rdsbench.models.base import (
    BenchmarkModel,
    FieldPrediction,
    assert_no_batch_norm,
)
from rdsbench.rng import isolated_model_initialization, validate_seed
from rdsbench.views.batches import GeoFieldBatch

from .config import FNOConfig


PINNED_NEURALOPERATOR_VERSION = "2.0.0"


class NeuralOperatorDependencyError(ImportError):
    """The pinned NeuralOperator runtime is absent or incomplete."""


def _load_neuraloperator_fno() -> Type[nn.Module]:
    try:
        neuralop = import_module("neuralop")
        models = import_module("neuralop.models")
    except ModuleNotFoundError as exc:
        missing = exc.name or "an unknown dependency"
        raise NeuralOperatorDependencyError(
            "FNOModel requires the complete neuraloperator==2.0.0 ML "
            f"environment; import failed because {missing!r} is unavailable"
        ) from exc

    version = getattr(neuralop, "__version__", None)
    if version != PINNED_NEURALOPERATOR_VERSION:
        raise NeuralOperatorDependencyError(
            "FNOModel is locked to neuraloperator==2.0.0 "
            f"(found {version!r}); materialize env/ml.lock"
        )
    backend = getattr(models, "FNO", None)
    if backend is None:
        raise NeuralOperatorDependencyError(
            "neuraloperator==2.0.0 does not expose neuralop.models.FNO"
        )
    return backend


class FNOModel(BenchmarkModel):
    """Pass a central GeoField directly through the pinned official FNO."""

    input_kind = "geo_field"

    def __init__(
        self,
        config: FNOConfig | None = None,
        *,
        init_seed: int,
    ) -> None:
        super().__init__()
        self.config = config or FNOConfig()
        self.model_init_seed = validate_seed(init_seed, name="init_seed")
        with isolated_model_initialization(self.model_init_seed):
            backend_type = _load_neuraloperator_fno()
            self.backend = backend_type(
                n_modes=self.config.n_modes,
                in_channels=self.config.in_channels,
                out_channels=1,
                hidden_channels=self.config.hidden_channels,
                n_layers=self.config.n_layers,
                positional_embedding=None,
                norm=None,
            )
        assert_no_batch_norm(self)

    def forward(self, batch: GeoFieldBatch) -> FieldPrediction:
        if not isinstance(batch, GeoFieldBatch):
            raise TypeError("FNOModel requires GeoFieldBatch from the central view builder")
        if batch.features.shape[1] != self.config.in_channels:
            raise ValueError(
                "GeoField channel count does not match the frozen FNO architecture: "
                f"expected {self.config.in_channels}, got {batch.features.shape[1]}"
            )
        if not batch.features.is_floating_point():
            raise TypeError(
                f"GeoField features must be floating point, got {batch.features.dtype}"
            )

        raw: Tensor = self.backend(batch.features)
        expected = (
            batch.features.shape[0],
            1,
            batch.features.shape[2],
            batch.features.shape[3],
        )
        if not isinstance(raw, Tensor) or tuple(raw.shape) != expected:
            shape = tuple(raw.shape) if isinstance(raw, Tensor) else type(raw).__name__
            raise RuntimeError(
                f"neuralop.models.FNO returned {shape}; expected tensor shape {expected}"
            )
        return FieldPrediction(psi=raw[:, 0])
