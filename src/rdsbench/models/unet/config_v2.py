"""24/25-channel input binding, retaining all v1 U-Net width/norm constraints."""

from dataclasses import dataclass

from .config import UNetConfig


@dataclass(frozen=True, slots=True)
class UNetConfigV2(UNetConfig):
    in_channels: int = 24

    def __post_init__(self) -> None:
        if type(self.in_channels) is not int or self.in_channels not in (24, 25):
            raise ValueError("v2 U-Net requires Basic 24 or Physics-Augmented 25 channels")
        # Reuse the unchanged v1 width/GroupNorm validation, not its input schema.
        UNetConfig(in_channels=18, widths=self.widths, groups=self.groups)
