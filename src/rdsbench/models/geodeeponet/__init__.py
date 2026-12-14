"""GeoDeepONet plugin: masked set encoders plus an arbitrary-query trunk."""

from .config import GeoDeepONetConfig
from .model import GeoDeepONet

__all__ = ["GeoDeepONet", "GeoDeepONetConfig"]
