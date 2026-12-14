"""Small native-data containers; no training or filesystem dependencies."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PhysicalFrame:
    record: dict
    geometry: Any
    sample: Any
    r: Any
    z: Any
    metric_metadata: dict
    provenance: dict


@dataclass(frozen=True)
class PreparedFrame:
    physical: PhysicalFrame
    views: Any
    r_bar: Any
    z_bar: Any
    area_weights: Any
