"""Geometry-aware latent transformer for the canonical token view.

This is a clean-room implementation informed by the reviewed Set Transformer
and Perceiver IO architectures.  It intentionally contains no channel-index,
device, release, or source-specific embeddings.  Sensor and coil tokens are
projected by separate modules, a fixed latent array summarizes the unordered
context, and every output point cross-attends to that latent array without any
query-to-query attention.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from rdsbench.models.base import BenchmarkModel, FieldPrediction, assert_no_batch_norm
from rdsbench.rng import isolated_model_initialization, validate_seed
from rdsbench.views.batches import GeoTokenBatch

from .config import GeoTransformerConfig


class _FeedForward(nn.Module):
    def __init__(self, width: int, expansion: int, dropout: float) -> None:
        super().__init__()
        hidden = width * expansion
        self.layers = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values)


class _SelfAttentionBlock(nn.Module):
    """Pre-normalized self-attention used only for context or latent tokens."""

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = _FeedForward(width, expansion, dropout)

    def forward(self, values: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        normalized = self.attention_norm(values)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        values = values + self.attention_dropout(attended)
        values = values + self.feed_forward(self.feed_forward_norm(values))
        if padding_mask is not None:
            values = values.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return values


class _CrossAttentionBlock(nn.Module):
    """Pre-normalized cross-attention with no interaction among query rows."""

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = _FeedForward(width, expansion, dropout)

    def forward(
        self,
        queries: Tensor,
        context: Tensor,
        *,
        context_padding_mask: Tensor | None = None,
    ) -> Tensor:
        normalized_queries = self.query_norm(queries)
        normalized_context = self.context_norm(context)
        attended, _ = self.attention(
            normalized_queries,
            normalized_context,
            normalized_context,
            key_padding_mask=context_padding_mask,
            need_weights=False,
        )
        queries = queries + self.attention_dropout(attended)
        return queries + self.feed_forward(self.feed_forward_norm(queries))


class GeoTransformer(BenchmarkModel):
    """Predict flux at arbitrary query points from unordered physical tokens.

    ``query_chunk`` controls memory use only.  Because decoder blocks contain
    query-to-latent cross-attention and point-wise feed-forward layers, but no
    query-to-query operation, full and chunked evaluation are equivalent up to
    floating-point kernel tolerance.
    """

    input_kind = "geo_token"

    def __init__(
        self,
        config: GeoTransformerConfig | None = None,
        *,
        init_seed: int,
    ) -> None:
        super().__init__()
        self.config = config or GeoTransformerConfig()
        self.model_init_seed = validate_seed(init_seed, name="init_seed")
        width = self.config.d_model

        with isolated_model_initialization(self.model_init_seed):
            # Separate projections plus a learned kind embedding retain the
            # sensor/coil distinction without exposing device or channel identity.
            self.sensor_projection = nn.Sequential(
                nn.Linear(self.config.sensor_input_dim, width),
                nn.LayerNorm(width),
            )
            self.coil_projection = nn.Sequential(
                nn.Linear(self.config.coil_input_dim, width),
                nn.LayerNorm(width),
            )
            self.context_type_embedding = nn.Parameter(torch.empty(2, width))
            self.null_context = nn.Parameter(torch.empty(1, 1, width))
            self.context_blocks = nn.ModuleList(
                _SelfAttentionBlock(
                    width,
                    self.config.heads,
                    expansion=self.config.feed_forward_expansion,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.context_layers)
            )
            self.context_output_norm = nn.LayerNorm(width)

            self.latent_tokens = nn.Parameter(
                torch.empty(1, self.config.latent_tokens, width)
            )
            self.context_to_latent = _CrossAttentionBlock(
                width,
                self.config.heads,
                expansion=self.config.feed_forward_expansion,
                dropout=self.config.dropout,
            )
            self.latent_blocks = nn.ModuleList(
                _SelfAttentionBlock(
                    width,
                    self.config.heads,
                    expansion=self.config.feed_forward_expansion,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.latent_layers)
            )
            self.latent_output_norm = nn.LayerNorm(width)

            self.query_projection = nn.Sequential(
                nn.Linear(self.config.query_input_dim, width),
                nn.LayerNorm(width),
            )
            self.query_blocks = nn.ModuleList(
                _CrossAttentionBlock(
                    width,
                    self.config.heads,
                    expansion=self.config.feed_forward_expansion,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.query_layers)
            )
            self.output_head = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, 1)
            )

            nn.init.normal_(self.context_type_embedding, std=0.02)
            nn.init.normal_(self.null_context, std=0.02)
            nn.init.normal_(self.latent_tokens, std=0.02)
        assert_no_batch_norm(self)

    def _check_feature_dimensions(self, batch: GeoTokenBatch) -> None:
        dimensions = (
            (
                "sensor",
                int(batch.sensor_features.shape[-1]),
                self.config.sensor_input_dim,
            ),
            ("coil", int(batch.coil_features.shape[-1]), self.config.coil_input_dim),
            ("query", int(batch.query_features.shape[-1]), self.config.query_input_dim),
        )
        for name, actual, expected in dimensions:
            if actual != expected:
                raise ValueError(
                    f"{name} feature dimension is {actual}, expected {expected}"
                )
        for name, values in (
            ("sensor", batch.sensor_features),
            ("coil", batch.coil_features),
            ("query", batch.query_features),
        ):
            if not values.is_floating_point():
                raise TypeError(f"{name} features must be floating point, got {values.dtype}")

    def _encode_context(self, batch: GeoTokenBatch) -> Tensor:
        batch_size = batch.batch_size
        clean_sensors = batch.sensor_features.masked_fill(
            batch.sensor_padding_mask.unsqueeze(-1), 0.0
        )
        clean_coils = batch.coil_features.masked_fill(
            batch.coil_padding_mask.unsqueeze(-1), 0.0
        )
        sensors = self.sensor_projection(clean_sensors)
        sensors = sensors + self.context_type_embedding[0].view(1, 1, -1)
        coils = self.coil_projection(clean_coils)
        coils = coils + self.context_type_embedding[1].view(1, 1, -1)

        # The always-active null token makes empty or fully padded physical
        # contexts well-defined and prevents all-masked attention rows.
        null_context = self.null_context.expand(batch_size, -1, -1)
        context = torch.cat((sensors, coils, null_context), dim=1)
        null_mask = batch.sensor_padding_mask.new_zeros((batch_size, 1))
        context_padding_mask = torch.cat(
            (batch.sensor_padding_mask, batch.coil_padding_mask, null_mask),
            dim=1,
        )
        context = context.masked_fill(context_padding_mask.unsqueeze(-1), 0.0)
        for block in self.context_blocks:
            context = block(context, context_padding_mask)
        context = self.context_output_norm(context)

        latents = self.latent_tokens.expand(batch_size, -1, -1)
        latents = self.context_to_latent(
            latents,
            context,
            context_padding_mask=context_padding_mask,
        )
        for block in self.latent_blocks:
            latents = block(latents)
        return self.latent_output_norm(latents)

    def _decode_query_chunk(
        self,
        query_features: Tensor,
        query_padding_mask: Tensor,
        latents: Tensor,
    ) -> Tensor:
        clean_queries = query_features.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        queries = self.query_projection(clean_queries)
        for block in self.query_blocks:
            queries = block(queries, latents)
        prediction = self.output_head(queries).squeeze(-1)
        return prediction.masked_fill(query_padding_mask, 0.0)

    def forward(
        self,
        batch: GeoTokenBatch,
        *,
        query_chunk: int | None = None,
    ) -> FieldPrediction:
        if not isinstance(batch, GeoTokenBatch):
            raise TypeError("GeoTransformer requires a GeoTokenBatch")
        self._check_feature_dimensions(batch)
        if batch.query_count == 0:
            return FieldPrediction(
                psi=batch.query_features.new_empty((batch.batch_size, 0))
            )

        latents = self._encode_context(batch)
        effective_chunk = self.config.query_chunk if query_chunk is None else query_chunk
        if effective_chunk is not None and (
            not isinstance(effective_chunk, int)
            or isinstance(effective_chunk, bool)
            or effective_chunk < 0
        ):
            raise ValueError("query_chunk override must be a non-negative integer or None")
        if not effective_chunk or effective_chunk >= batch.query_count:
            psi = self._decode_query_chunk(
                batch.query_features,
                batch.query_padding_mask,
                latents,
            )
            return FieldPrediction(psi=psi)

        chunks: list[Tensor] = []
        for start in range(0, batch.query_count, effective_chunk):
            stop = min(start + effective_chunk, batch.query_count)
            chunks.append(
                self._decode_query_chunk(
                    batch.query_features[:, start:stop],
                    batch.query_padding_mask[:, start:stop],
                    latents,
                )
            )
        return FieldPrediction(psi=torch.cat(chunks, dim=1))
