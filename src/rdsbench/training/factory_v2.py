"""Explicit v2 dispatch with byte-for-byte unchanged legacy model creation.

The four model IDs stay the same.  A field JSON configuration opts in with
``view_schema`` equal to ``GeoField-v2`` or ``GeoField-v2-PhysicsAugmented``;
the declared input dimension must be 24 or 25 respectively.  Old configs use
the original factory, without rewriting their numerical parameters.
"""

from __future__ import annotations

from typing import Any, Mapping

from rdsbench.models.base import BenchmarkModel
from rdsbench.models.fno.config_v2 import FNOConfigV2
from rdsbench.models.fno.model_v2 import FNOModelV2
from rdsbench.models.unet.config_v2 import UNetConfigV2
from rdsbench.models.unet.model_v2 import CompactUNetV2
from rdsbench.training.factory import MODEL_NAMES, build_model as _build_v1, normalize_model_name


def build_model(
    name: str,
    config: Mapping[str, Any] | object,
    *,
    init_seed: int,
) -> BenchmarkModel:
    normalized = normalize_model_name(name)
    view_schema = config.get("view_schema") if isinstance(config, Mapping) else None
    typed_v2 = isinstance(config, (FNOConfigV2, UNetConfigV2))
    if view_schema in (None, "GeoField-v1", "GeoToken-v1") and not typed_v2:
        return _build_v1(normalized, config, init_seed=init_seed)
    if view_schema == "GeoToken-v1-PhysicsAugmented":
        if normalized not in ("geodeeponet", "geotransformer"):
            raise ValueError("an augmented Token schema requires a Token model")
        architecture = config.get("architecture", config)
        if any(architecture.get(key) != value for key, value in (
            ("sensor_input_dim", 12), ("coil_input_dim", 12), ("query_input_dim", 5),
        )):
            raise ValueError("augmented Token schema requires dimensions 12/12/5")
        return _build_v1(normalized, config, init_seed=init_seed)
    expected = {"GeoField-v2": 24, "GeoField-v2-PhysicsAugmented": 25}.get(view_schema)
    if not typed_v2 and expected is None:
        raise ValueError("unsupported explicit model view_schema")
    if normalized == "fno":
        if isinstance(config, UNetConfigV2):
            raise TypeError("FNO cannot consume a U-Net configuration")
        resolved = config if isinstance(config, FNOConfigV2) else FNOConfigV2.from_mapping(config)
        model_class = FNOModelV2
    elif normalized == "unet":
        if isinstance(config, FNOConfigV2):
            raise TypeError("U-Net cannot consume an FNO configuration")
        resolved = config if isinstance(config, UNetConfigV2) else UNetConfigV2.from_mapping(config)
        model_class = CompactUNetV2
    else:
        raise ValueError("GeoField-v2 configurations require FNO or U-Net")
    if expected is not None and resolved.in_channels != expected:
        raise ValueError("model input channels do not match the explicit view_schema")
    return model_class(resolved, init_seed=init_seed)


__all__ = ["MODEL_NAMES", "normalize_model_name", "build_model"]
