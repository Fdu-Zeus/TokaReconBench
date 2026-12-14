"""Compact GroupNorm U-Net for the canonical GeoField view.

The implementation is intentionally independent of the reviewed reference
source.  It keeps the canonical grid as supplied by the view builder, performs
no private physical resampling, and interpolates decoder activations to each
skip tensor's exact shape so odd grids such as 129 x 129 are preserved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from rdsbench.models.base import BenchmarkModel, FieldPrediction, assert_no_batch_norm
from rdsbench.rng import isolated_model_initialization, validate_seed
from rdsbench.views.batches import GeoFieldBatch

from .config import UNetConfig


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values)


class _DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        groups: int,
    ) -> None:
        super().__init__()
        self.fuse = _ConvBlock(in_channels + skip_channels, out_channels, groups)

    def forward(self, values: Tensor, skip: Tensor) -> Tensor:
        values = functional.interpolate(
            values,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.fuse(torch.cat((values, skip), dim=1))


class CompactUNet(BenchmarkModel):
    """Four-level, non-pretrained U-Net producing one raw psi channel."""

    input_kind = "geo_field"
    supported_input_channels = frozenset({18, 19})

    def __init__(
        self,
        config: UNetConfig | None = None,
        *,
        init_seed: int,
    ) -> None:
        super().__init__()
        self.config = config or UNetConfig()
        self.model_init_seed = validate_seed(init_seed, name="init_seed")
        in_channels = self.config.in_channels
        widths = self.config.widths
        groups = self.config.groups
        with isolated_model_initialization(self.model_init_seed):
            self.encoder_blocks = nn.ModuleList(
                (
                    _ConvBlock(in_channels, widths[0], groups),
                    _ConvBlock(widths[0], widths[1], groups),
                    _ConvBlock(widths[1], widths[2], groups),
                    _ConvBlock(widths[2], widths[3], groups),
                )
            )
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.decoder_blocks = nn.ModuleList(
                (
                    _DecoderBlock(widths[3], widths[2], widths[2], groups),
                    _DecoderBlock(widths[2], widths[1], widths[1], groups),
                    _DecoderBlock(widths[1], widths[0], widths[0], groups),
                )
            )
            self.output_head = nn.Conv2d(widths[0], 1, kernel_size=1)
        assert_no_batch_norm(self)

    def forward(self, batch: GeoFieldBatch) -> FieldPrediction:
        if not isinstance(batch, GeoFieldBatch):
            raise TypeError("CompactUNet requires a GeoFieldBatch")
        if batch.features.shape[1] != self.config.in_channels:
            raise ValueError(
                f"GeoField has {batch.features.shape[1]} channels, "
                f"expected {self.config.in_channels}"
            )
        if not batch.features.is_floating_point():
            raise TypeError(
                f"GeoField features must be floating point, got {batch.features.dtype}"
            )

        skip0 = self.encoder_blocks[0](batch.features)
        skip1 = self.encoder_blocks[1](self.pool(skip0))
        skip2 = self.encoder_blocks[2](self.pool(skip1))
        values = self.encoder_blocks[3](self.pool(skip2))
        values = self.decoder_blocks[0](values, skip2)
        values = self.decoder_blocks[1](values, skip1)
        values = self.decoder_blocks[2](values, skip0)
        psi = self.output_head(values).squeeze(1)
        return FieldPrediction(psi=psi)
