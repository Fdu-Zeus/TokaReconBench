"""Architecture-only configuration for the NeuralOperator FNO wrapper."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class FNOConfig:
    """Topology parameters for the pinned two-dimensional FNO."""

    in_channels: int = 18
    n_modes: tuple[int, int] = (20, 20)
    hidden_channels: int = 48
    n_layers: int = 4

    def __post_init__(self) -> None:
        for name in ("in_channels", "hidden_channels", "n_layers"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if (
            not isinstance(self.n_modes, tuple)
            or len(self.n_modes) != 2
            or any(
                not isinstance(mode, int) or isinstance(mode, bool) or mode <= 0
                for mode in self.n_modes
            )
        ):
            raise ValueError("n_modes must be a pair of positive integers")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FNOConfig":
        """Build from either an architecture mapping or a model-config record."""

        architecture = value.get("architecture", value)
        if not isinstance(architecture, Mapping):
            raise TypeError("architecture must be a mapping")
        payload = dict(architecture)
        if "n_modes" in payload:
            modes = payload["n_modes"]
            if not isinstance(modes, (list, tuple)):
                raise TypeError("n_modes must be a two-element sequence")
            payload["n_modes"] = tuple(modes)
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown FNO architecture fields: {unknown}")
        return cls(**payload)
