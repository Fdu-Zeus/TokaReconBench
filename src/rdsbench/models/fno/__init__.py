"""Thin wrapper around the one pinned NeuralOperator FNO implementation."""

from .config import FNOConfig
from .model import (
    FNOModel,
    NeuralOperatorDependencyError,
    PINNED_NEURALOPERATOR_VERSION,
)

__all__ = [
    "FNOConfig",
    "FNOModel",
    "NeuralOperatorDependencyError",
    "PINNED_NEURALOPERATOR_VERSION",
]
