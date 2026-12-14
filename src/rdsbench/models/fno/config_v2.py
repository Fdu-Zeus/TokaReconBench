"""GeoField-v2 topology binding for the unchanged pinned FNO numerical core."""

from dataclasses import dataclass

from .config import FNOConfig


@dataclass(frozen=True, slots=True)
class FNOConfigV2(FNOConfig):
    in_channels: int = 24

    def __post_init__(self) -> None:
        FNOConfig.__post_init__(self)
        if self.in_channels not in (24, 25):
            raise ValueError("v2 FNO requires Basic 24 or Physics-Augmented 25 channels")
