"""Explicit-config factory for the four frozen baseline families."""

from __future__ import annotations

from typing import Any, Mapping

from rdsbench.models.base import BenchmarkModel
from rdsbench.models.fno import FNOConfig, FNOModel
from rdsbench.models.geodeeponet import GeoDeepONet, GeoDeepONetConfig
from rdsbench.models.geotransformer import GeoTransformer, GeoTransformerConfig
from rdsbench.models.unet import CompactUNet, UNetConfig
from rdsbench.rng import validate_seed


MODEL_NAMES = ("geodeeponet", "geotransformer", "fno", "unet")

_ALIASES = {
    "geodeeponet": "geodeeponet",
    "geo-deeponet": "geodeeponet",
    "geotransformer": "geotransformer",
    "geo-transformer": "geotransformer",
    "fno": "fno",
    "unet": "unet",
    "u-net": "unet",
}


def normalize_model_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise TypeError("model name must be a non-empty string")
    normalized = _ALIASES.get(name.strip().casefold())
    if normalized is None:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    return normalized


def build_model(
    name: str,
    config: Mapping[str, Any] | object,
    *,
    init_seed: int,
) -> BenchmarkModel:
    """Build one model from explicit architecture and initialization inputs.

    There is intentionally no ``config=None`` path in this shared factory: a
    smoke artifact must record the architecture it actually instantiated.  A
    keyword-only seed is likewise mandatory so model creation order and the
    caller's ambient RNG state cannot affect initial weights.
    """

    normalized = normalize_model_name(name)
    if config is None:
        raise TypeError("an explicit model configuration is required")
    resolved_seed = validate_seed(init_seed, name="init_seed")

    if normalized == "geodeeponet":
        resolved = (
            config
            if isinstance(config, GeoDeepONetConfig)
            else GeoDeepONetConfig.from_mapping(_require_mapping(config))
        )
        return GeoDeepONet(resolved, init_seed=resolved_seed)
    if normalized == "geotransformer":
        resolved = (
            config
            if isinstance(config, GeoTransformerConfig)
            else GeoTransformerConfig.from_mapping(_require_mapping(config))
        )
        return GeoTransformer(resolved, init_seed=resolved_seed)
    if normalized == "fno":
        resolved = (
            config
            if isinstance(config, FNOConfig)
            else FNOConfig.from_mapping(_require_mapping(config))
        )
        return FNOModel(resolved, init_seed=resolved_seed)

    resolved = (
        config
        if isinstance(config, UNetConfig)
        else UNetConfig.from_mapping(_require_mapping(config))
    )
    return CompactUNet(resolved, init_seed=resolved_seed)


def _require_mapping(config: object) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise TypeError("model config must be its typed dataclass or a mapping")
    return config
