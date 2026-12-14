"""Architecture-only configuration for the GeoTransformer baseline."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class GeoTransformerConfig:
    """Topology parameters over an already-built ``GeoToken-v1`` batch."""

    sensor_input_dim: int = 12
    coil_input_dim: int = 12
    query_input_dim: int = 4
    d_model: int = 192
    heads: int = 6
    context_layers: int = 4
    latent_tokens: int = 64
    latent_layers: int = 2
    query_layers: int = 3
    feed_forward_expansion: int = 4
    dropout: float = 0.0
    query_chunk: int | None = 1024

    def __post_init__(self) -> None:
        positive = (
            "sensor_input_dim",
            "coil_input_dim",
            "query_input_dim",
            "d_model",
            "heads",
            "context_layers",
            "latent_tokens",
            "latent_layers",
            "query_layers",
            "feed_forward_expansion",
        )
        for name in positive:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.d_model % self.heads:
            raise ValueError("d_model must be divisible by heads")
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool):
            raise TypeError("dropout must be numeric")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.query_chunk is not None and (
            not isinstance(self.query_chunk, int)
            or isinstance(self.query_chunk, bool)
            or self.query_chunk <= 0
        ):
            raise ValueError("query_chunk must be a positive integer or None")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GeoTransformerConfig":
        architecture = value.get("architecture", value)
        if not isinstance(architecture, Mapping):
            raise TypeError("architecture must be a mapping")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(architecture) - allowed)
        if unknown:
            raise ValueError(f"unknown GeoTransformer architecture fields: {unknown}")
        return cls(**dict(architecture))
