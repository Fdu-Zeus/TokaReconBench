"""Model-facing tensor batches produced only by central view builders.

These containers deliberately contain no device, release, channel-name, path,
or digest fields.  Provenance travels beside a batch in the run manifest and is
never available as a shortcut to a model's forward method.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def _require_rank(name: str, value: Tensor, rank: int) -> None:
    if value.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got shape {tuple(value.shape)}")


def _require_bool_mask(name: str, value: Tensor, shape: tuple[int, ...]) -> None:
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    if value.dtype is not torch.bool:
        raise TypeError(f"{name} must have dtype torch.bool, got {value.dtype}")


def _require_floating(name: str, value: Tensor) -> None:
    if not value.is_floating_point():
        raise TypeError(f"{name} must be floating point, got {value.dtype}")


def _require_same_tensor_context(
    reference_name: str,
    reference: Tensor,
    name: str,
    value: Tensor,
    *,
    same_dtype: bool = True,
) -> None:
    if value.device != reference.device:
        raise ValueError(
            f"{name} must be on {reference_name} device {reference.device}, "
            f"got {value.device}"
        )
    if same_dtype and value.dtype != reference.dtype:
        raise TypeError(
            f"{name} must use {reference_name} dtype {reference.dtype}, got {value.dtype}"
        )


@dataclass(frozen=True, slots=True)
class GeoTokenBatch:
    """Padded physical tokens and arbitrary query points.

    Padding masks use PyTorch attention semantics: ``True`` means ignore.  The
    installed, validity, orientation-valid, and uncertainty values remain
    explicit physical feature columns defined by GeoToken-v1; they are not
    collapsed into the padding mask.
    """

    sensor_features: Tensor
    sensor_padding_mask: Tensor
    coil_features: Tensor
    coil_padding_mask: Tensor
    query_features: Tensor
    query_padding_mask: Tensor
    target_psi: Tensor | None = None
    target_mask: Tensor | None = None

    def __post_init__(self) -> None:
        _require_rank("sensor_features", self.sensor_features, 3)
        _require_rank("coil_features", self.coil_features, 3)
        _require_rank("query_features", self.query_features, 3)
        _require_floating("sensor_features", self.sensor_features)
        _require_floating("coil_features", self.coil_features)
        _require_floating("query_features", self.query_features)
        _require_same_tensor_context(
            "sensor_features", self.sensor_features, "coil_features", self.coil_features
        )
        _require_same_tensor_context(
            "sensor_features", self.sensor_features, "query_features", self.query_features
        )
        batch = self.sensor_features.shape[0]
        if self.coil_features.shape[0] != batch or self.query_features.shape[0] != batch:
            raise ValueError("sensor, coil, and query tensors must share the batch dimension")
        _require_bool_mask(
            "sensor_padding_mask",
            self.sensor_padding_mask,
            (batch, self.sensor_features.shape[1]),
        )
        _require_same_tensor_context(
            "sensor_features",
            self.sensor_features,
            "sensor_padding_mask",
            self.sensor_padding_mask,
            same_dtype=False,
        )
        _require_bool_mask(
            "coil_padding_mask",
            self.coil_padding_mask,
            (batch, self.coil_features.shape[1]),
        )
        _require_same_tensor_context(
            "coil_features",
            self.coil_features,
            "coil_padding_mask",
            self.coil_padding_mask,
            same_dtype=False,
        )
        _require_bool_mask(
            "query_padding_mask",
            self.query_padding_mask,
            (batch, self.query_features.shape[1]),
        )
        _require_same_tensor_context(
            "query_features",
            self.query_features,
            "query_padding_mask",
            self.query_padding_mask,
            same_dtype=False,
        )
        if (self.target_psi is None) != (self.target_mask is None):
            raise ValueError("target_psi and target_mask must be supplied together")
        if self.target_psi is not None:
            _require_rank("target_psi", self.target_psi, 2)
            if tuple(self.target_psi.shape) != (batch, self.query_features.shape[1]):
                raise ValueError("target_psi must align with token queries")
            _require_floating("target_psi", self.target_psi)
            _require_same_tensor_context(
                "query_features", self.query_features, "target_psi", self.target_psi
            )
        if self.target_mask is not None:
            _require_bool_mask(
                "target_mask",
                self.target_mask,
                (batch, self.query_features.shape[1]),
            )
            _require_same_tensor_context(
                "query_features",
                self.query_features,
                "target_mask",
                self.target_mask,
                same_dtype=False,
            )

    @property
    def batch_size(self) -> int:
        return int(self.sensor_features.shape[0])

    @property
    def query_count(self) -> int:
        return int(self.query_features.shape[1])

    def inputs_only(self) -> "GeoTokenBatch":
        """Return the model-facing view with supervision physically removed."""

        return GeoTokenBatch(
            sensor_features=self.sensor_features,
            sensor_padding_mask=self.sensor_padding_mask,
            coil_features=self.coil_features,
            coil_padding_mask=self.coil_padding_mask,
            query_features=self.query_features,
            query_padding_mask=self.query_padding_mask,
        )


@dataclass(frozen=True, slots=True)
class GeoFieldBatch:
    """Central GeoField tensor on the frozen canonical grid."""

    features: Tensor
    target_psi: Tensor | None = None
    target_mask: Tensor | None = None

    def __post_init__(self) -> None:
        _require_rank("features", self.features, 4)
        _require_floating("features", self.features)
        batch, _, height, width = self.features.shape
        if (self.target_psi is None) != (self.target_mask is None):
            raise ValueError("target_psi and target_mask must be supplied together")
        if self.target_psi is not None:
            _require_rank("target_psi", self.target_psi, 3)
            if tuple(self.target_psi.shape) != (batch, height, width):
                raise ValueError("target_psi must align with the GeoField grid")
            _require_floating("target_psi", self.target_psi)
            _require_same_tensor_context(
                "features", self.features, "target_psi", self.target_psi
            )
        if self.target_mask is not None:
            _require_bool_mask("target_mask", self.target_mask, (batch, height, width))
            _require_same_tensor_context(
                "features",
                self.features,
                "target_mask",
                self.target_mask,
                same_dtype=False,
            )

    @property
    def batch_size(self) -> int:
        return int(self.features.shape[0])

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return int(self.features.shape[-2]), int(self.features.shape[-1])

    def inputs_only(self) -> "GeoFieldBatch":
        """Return the model-facing view with supervision physically removed."""

        return GeoFieldBatch(features=self.features)
