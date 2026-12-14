"""Clean-room GeoDeepONet over central geometry-token batches."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from rdsbench.models.base import (
    BenchmarkModel,
    FieldPrediction,
    assert_no_batch_norm,
)
from rdsbench.models.common import (
    make_mlp,
    masked_mean_max_sum,
    reset_linear_layers,
)
from rdsbench.rng import isolated_model_initialization, validate_seed
from rdsbench.views.batches import GeoTokenBatch

from .config import GeoDeepONetConfig


class GeoDeepONet(BenchmarkModel):
    """DeepONet with independent permutation-invariant sensor and coil branches.

    Each physical set is encoded element-wise, aggregated with masked
    mean/max/sum statistics, and projected to a shared branch latent.  A
    pointwise trunk maps any number of query features to the same latent space;
    their inner product is the scalar flux prediction.
    """

    input_kind = "geo_token"

    def __init__(
        self,
        config: GeoDeepONetConfig | None = None,
        *,
        init_seed: int,
    ) -> None:
        super().__init__()
        self.config = config or GeoDeepONetConfig()
        self.model_init_seed = validate_seed(init_seed, name="init_seed")

        with isolated_model_initialization(self.model_init_seed):
            self.sensor_encoder = make_mlp(
                self.config.sensor_input_dim,
                self.config.set_hidden_dim,
                self.config.set_embedding_dim,
                hidden_layers=self.config.set_hidden_layers,
            )
            self.coil_encoder = make_mlp(
                self.config.coil_input_dim,
                self.config.set_hidden_dim,
                self.config.set_embedding_dim,
                hidden_layers=self.config.set_hidden_layers,
            )
            branch_input_dim = 6 * self.config.set_embedding_dim
            self.branch_projection = make_mlp(
                branch_input_dim,
                self.config.branch_hidden_dim,
                self.config.latent_dim,
                hidden_layers=self.config.branch_hidden_layers,
            )
            self.query_trunk = make_mlp(
                self.config.query_input_dim,
                self.config.trunk_hidden_dim,
                self.config.latent_dim,
                hidden_layers=self.config.trunk_hidden_layers,
            )
            self.output_bias = nn.Parameter(torch.zeros(()))

            reset_linear_layers(self, seed=self.model_init_seed)
        assert_no_batch_norm(self)

    @staticmethod
    def _require_feature_width(name: str, values: Tensor, expected: int) -> None:
        if values.shape[-1] != expected:
            raise ValueError(
                f"{name} must have feature width {expected}, got {values.shape[-1]}"
            )
        if not values.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {values.dtype}")

    @staticmethod
    def _encode_set(
        features: Tensor,
        padding_mask: Tensor,
        encoder: nn.Module,
        embedding_dim: int,
    ) -> Tensor:
        if features.shape[1] == 0:
            return features.new_zeros((features.shape[0], 3 * embedding_dim))
        # Padding is removed before the MLP as well as during aggregation.  This
        # prevents arbitrary, NaN, or infinite pad payloads from contaminating
        # an otherwise valid sample.
        clean_features = features.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        encoded = encoder(clean_features)
        return masked_mean_max_sum(encoded, padding_mask)

    def forward(self, batch: GeoTokenBatch) -> FieldPrediction:
        if not isinstance(batch, GeoTokenBatch):
            raise TypeError(
                "GeoDeepONet requires GeoTokenBatch from the central view builder"
            )
        self._require_feature_width(
            "sensor_features", batch.sensor_features, self.config.sensor_input_dim
        )
        self._require_feature_width(
            "coil_features", batch.coil_features, self.config.coil_input_dim
        )
        self._require_feature_width(
            "query_features", batch.query_features, self.config.query_input_dim
        )

        sensor_context = self._encode_set(
            batch.sensor_features,
            batch.sensor_padding_mask,
            self.sensor_encoder,
            self.config.set_embedding_dim,
        )
        coil_context = self._encode_set(
            batch.coil_features,
            batch.coil_padding_mask,
            self.coil_encoder,
            self.config.set_embedding_dim,
        )
        branch_latent = self.branch_projection(
            torch.cat((sensor_context, coil_context), dim=-1)
        )

        clean_queries = batch.query_features.masked_fill(
            batch.query_padding_mask.unsqueeze(-1), 0.0
        )
        query_latent = self.query_trunk(clean_queries)
        psi = torch.einsum("bl,bql->bq", branch_latent, query_latent)
        psi = psi + self.output_bias
        psi = psi.masked_fill(batch.query_padding_mask, 0.0)
        return FieldPrediction(psi=psi)
