"""Architecture-only configuration for the compact U-Net baseline."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class UNetConfig:
    """Topology parameters over the frozen Basic or Physics GeoField."""

    in_channels: int = 18
    widths: tuple[int, int, int, int] = (32, 64, 128, 256)
    groups: int = 8

    def __post_init__(self) -> None:
        if self.in_channels not in (18, 19):
            raise ValueError(
                "in_channels must select the 18-channel Basic or "
                "19-channel Physics-Augmented GeoField"
            )
        if (
            not isinstance(self.widths, tuple)
            or len(self.widths) != 4
            or any(
                not isinstance(width, int) or isinstance(width, bool) or width <= 0
                for width in self.widths
            )
        ):
            raise ValueError("widths must be a tuple of four positive integers")
        if self.groups != 8:
            raise ValueError("the benchmark U-Net freezes GroupNorm to 8 groups")
        if any(width % self.groups for width in self.widths):
            raise ValueError("every U-Net width must be divisible by 8")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "UNetConfig":
        architecture = value.get("architecture", value)
        if not isinstance(architecture, Mapping):
            raise TypeError("architecture must be a mapping")
        payload = dict(architecture)
        if "widths" in payload:
            widths = payload["widths"]
            if not isinstance(widths, (list, tuple)):
                raise TypeError("widths must be a four-element sequence")
            payload["widths"] = tuple(widths)
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown U-Net architecture fields: {unknown}")
        return cls(**payload)
