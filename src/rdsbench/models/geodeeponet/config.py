"""Architecture-only configuration for the GeoDeepONet baseline."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class GeoDeepONetConfig:
    """Topology parameters for the geometry-aware DeepONet.

    Input dimensions describe the already-built ``GeoToken-v1`` tensors.  The
    model never selects channels or constructs features from raw observations.
    """

    sensor_input_dim: int = 12
    coil_input_dim: int = 12
    query_input_dim: int = 4
    set_hidden_dim: int = 128
    set_embedding_dim: int = 128
    set_hidden_layers: int = 2
    branch_hidden_dim: int = 256
    branch_hidden_layers: int = 2
    trunk_hidden_dim: int = 256
    trunk_hidden_layers: int = 4
    latent_dim: int = 128

    def __post_init__(self) -> None:
        positive = (
            "sensor_input_dim",
            "coil_input_dim",
            "query_input_dim",
            "set_hidden_dim",
            "set_embedding_dim",
            "set_hidden_layers",
            "branch_hidden_dim",
            "branch_hidden_layers",
            "trunk_hidden_dim",
            "trunk_hidden_layers",
            "latent_dim",
        )
        for name in positive:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GeoDeepONetConfig":
        """Build from either an architecture mapping or a model-config record."""

        architecture = value.get("architecture", value)
        if not isinstance(architecture, Mapping):
            raise TypeError("architecture must be a mapping")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(architecture) - allowed)
        if unknown:
            raise ValueError(f"unknown GeoDeepONet architecture fields: {unknown}")
        return cls(**dict(architecture))
