"""Eleven registered models for the unified physical-view experiment.

Numerical cores are reused from the reviewed T1/upstream implementations. New
code changes the physical tensor interface, never substitutes another operator.
There are no raw-file readers, normalizer fitting, or device-ID branches here.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from rdsbench.models.base import BenchmarkModel, FieldPrediction, assert_no_batch_norm
from rdsbench.models.fno.model_v2 import FNOModelV2
from rdsbench.rng import isolated_model_initialization, validate_seed
from rdsbench.views.batches import GeoFieldBatch, GeoTokenBatch
from tokareconbench.common.upstream import _mlp, _official_module, _replace_batch_norm, _TensorOnlyState

from .views import SummaryBatch, decode_coordinates, decode_to_native

MODEL_NAMES = ("pod_ridge", "pod_mlp", "unet", "fno", "deeponet", "setonet",
               "gino", "gnot", "geodeeponet", "geotransformer", "planet_magnetic")
TOKEN_MODELS = frozenset(("setonet", "gino", "gnot", "geodeeponet", "geotransformer"))
FIELD_MODELS = frozenset(("fno", "unet"))
SUMMARY_MODELS = frozenset(("pod_ridge", "pod_mlp", "deeponet", "planet_magnetic"))
MODEL_VERSION = "rdsbench.unified.models.v1"
TOKEN_FEATURE_DIM = 26


class TensorOnlyFNO(_TensorOnlyState, FNOModelV2):
    """Keep factory-created numerical core and tensor key names unchanged.

    NeuralOperator 2 adds constructor callables under a dict-valued _metadata
    key. Configuration lives in JSON; the weights file must stay weights_only.
    """

    def __init__(self, core: FNOModelV2):
        BenchmarkModel.__init__(self)
        self.config = core.config
        self.backend = core.backend
        self.model_init_seed = core.model_init_seed


def default_model_config(name: str) -> dict[str, Any]:
    """Return the frozen initial topology, to serialize before training."""
    name = normalize_model_name(name)
    if name == "fno":
        return {"view_schema": "GeoField-v2", "architecture": {"in_channels": 24, "n_modes": [20, 20], "hidden_channels": 48, "n_layers": 4}}
    if name == "unet":
        return {"view_schema": "GeoField-v2", "architecture": {"in_channels": 24, "widths": [32, 64, 128, 256], "groups": 8}}
    if name == "geodeeponet":
        return {"view_schema": "GeoToken-v1", "architecture": {"sensor_input_dim": 12, "coil_input_dim": 12, "query_input_dim": 4, "set_hidden_dim": 128, "set_embedding_dim": 128, "set_hidden_layers": 2, "branch_hidden_dim": 256, "branch_hidden_layers": 2, "trunk_hidden_dim": 256, "trunk_hidden_layers": 4, "latent_dim": 128}}
    if name == "geotransformer":
        return {"view_schema": "GeoToken-v1", "architecture": {"sensor_input_dim": 12, "coil_input_dim": 12, "query_input_dim": 4, "d_model": 192, "heads": 6, "context_layers": 4, "latent_tokens": 64, "latent_layers": 2, "query_layers": 3, "feed_forward_expansion": 4, "dropout": 0., "query_chunk": 1024}}
    result = {"width": 32, "rank": 64}
    if name == "gino":
        result.update(latent_size=16, query_chunk=1024)
    return {"view_schema": "GeoToken-v1" if name in TOKEN_MODELS else "GeoField-v2-area-summary-8x8-native-decode-v1", "architecture": result}


def normalize_model_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    normalized = {"u_net": "unet", "geo_deeponet": "geodeeponet", "geo_transformer": "geotransformer"}.get(normalized, normalized)
    if normalized not in MODEL_NAMES:
        raise ValueError(f"unknown unified model {name!r}; expected {MODEL_NAMES}")
    return normalized


def _check_token(batch):
    if not isinstance(batch, GeoTokenBatch):
        raise TypeError("this model requires the central GeoTokenBatch")
    if batch.sensor_features.shape[-1] != 12 or batch.coil_features.shape[-1] != 12 or batch.query_features.shape[-1] != 4:
        raise ValueError("unified Basic token dimensions are 12/12/4")
    for x, padding in ((batch.sensor_features, batch.sensor_padding_mask), (batch.coil_features, batch.coil_padding_mask), (batch.query_features, batch.query_padding_mask)):
        if not torch.isfinite(x[~padding]).all():
            raise ValueError("non-finite unpadded physical token")
    if (~batch.sensor_padding_mask).sum(1).eq(0).any() or (~batch.coil_padding_mask).sum(1).eq(0).any() or (~batch.query_padding_mask).sum(1).eq(0).any():
        raise ValueError("each record needs sensor, coil and query support")


def physical_tokens(batch: GeoTokenBatch) -> tuple[Tensor, Tensor, Tensor]:
    """Preserve all central columns in separate physical sensor/coil blocks.

    [sensor_12, coil_12, is_sensor, is_coil]. Padding is physically removed
    before unmasked upstream cores consume a sample, not represented as data.
    """
    _check_token(batch)
    s, c = batch.sensor_features, batch.coil_features
    sf = torch.cat((s, torch.zeros_like(s), torch.ones_like(s[..., :1]), torch.zeros_like(s[..., :1])), -1)
    cf = torch.cat((torch.zeros_like(c), c, torch.zeros_like(c[..., :1]), torch.ones_like(c[..., :1])), -1)
    return torch.cat((sf, cf), 1), torch.cat((batch.sensor_padding_mask, batch.coil_padding_mask), 1), torch.cat((s[..., 2:4], c[..., 2:4]), 1)


def _summary(batch):
    if not isinstance(batch, SummaryBatch):
        raise TypeError("this model requires the central SummaryBatch (1536), not T1's 201-vector")
    return batch.summary


def _basis(value) -> Tensor:
    if value is None:
        raise ValueError("POD requires an explicitly fitted allowed-pool basis")
    basis = torch.as_tensor(value, dtype=torch.float32).detach().clone()
    if basis.ndim != 2 or basis.shape[1] != 4096 or basis.shape[0] > 64 or not torch.isfinite(basis).all():
        raise ValueError("POD basis must be finite [rank<=64,4096]")
    if basis.shape[0] and not torch.allclose(basis @ basis.T, torch.eye(basis.shape[0], device=basis.device), atol=3e-5, rtol=3e-5):
        raise ValueError("POD rows must be orthonormal")
    return basis


class PODMLP(BenchmarkModel):
    input_kind = "summary"

    def __init__(self, width, basis):
        super().__init__()
        self.width = width
        self.register_buffer("pod_basis", _basis(basis))
        self.coefficients = _mlp(1536, 4 * width, len(self.pod_basis)) if len(self.pod_basis) else None
        self.status = "OK" if len(self.pod_basis) else "DEGENERATE"

    def forward(self, batch):
        x = _summary(batch)
        decoded = x.new_zeros((len(x), 64, 64)) if self.coefficients is None else (self.coefficients(x) @ self.pod_basis).reshape(-1, 64, 64)
        return FieldPrediction(decode_to_native(decoded, batch))


def project_pod_mlp(source: PODMLP, target_basis: Tensor) -> PODMLP:
    """Copy source hidden layers and project only the final weight and bias."""
    if not isinstance(source, PODMLP):
        raise TypeError("source must be unified PODMLP")
    basis = _basis(target_basis).to(source.pod_basis)
    target = deepcopy(source)
    target.pod_basis = basis
    target.status = "OK" if len(basis) else "DEGENERATE"
    target.adaptation = "budget_POD_basis_projection"
    if not len(basis):
        target.coefficients = None
        return target
    if source.coefficients is None:
        raise ValueError("a zero-rank source has no hidden weights to project")
    head = source.coefficients[-1]
    # Constructing a replacement must not disturb the caller's sampler RNG.
    with isolated_model_initialization(0):
        replacement = nn.Linear(head.in_features, len(basis), bias=True).to(head.weight)
    with torch.no_grad():
        projection = source.pod_basis @ basis.T
        replacement.weight.copy_(projection.T @ head.weight)
        replacement.bias.copy_(projection.T @ head.bias)
    target.coefficients[-1] = replacement
    return target


class PODRidge(BenchmarkModel):
    input_kind = "summary"

    def __init__(self, basis, weights=None):
        super().__init__()
        self.register_buffer("pod_basis", _basis(basis))
        self.register_buffer("weights", torch.empty((0, len(self.pod_basis))) if weights is None else torch.as_tensor(weights, dtype=torch.float32).detach().clone())
        if weights is not None and self.weights.shape != (1537, len(self.pod_basis)):
            raise ValueError("Ridge fitted weights must be [1537,rank]")
        if not torch.isfinite(self.weights).all():
            raise ValueError("Ridge fitted weights are non-finite")
        self.status = "DEGENERATE" if not len(self.pod_basis) else ("FITTED" if len(self.weights) else "UNFITTED")

    def forward(self, batch):
        x = _summary(batch)
        if not len(self.pod_basis):
            decoded = x.new_zeros((len(x), 64, 64))
        else:
            if self.weights.shape != (1537, len(self.pod_basis)):
                raise RuntimeError("POD-Ridge must be fitted before evaluation")
            augmented = torch.cat((x, x.new_ones((len(x), 1))), 1)
            decoded = (augmented @ self.weights @ self.pod_basis).reshape(-1, 64, 64)
        return FieldPrediction(decode_to_native(decoded, batch))


class DeepONet(BenchmarkModel):
    input_kind = "summary"

    def __init__(self, width, rank):
        super().__init__()
        self.branch = _mlp(1536, width * 4, rank, layers=4, activation=nn.Tanh)
        self.trunk = _mlp(2, width * 4, rank, layers=4, activation=nn.Tanh)
        self.activation_trunk = nn.Tanh()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, batch):
        x = _summary(batch)
        query = batch.query_features[..., :2].masked_fill(batch.query_padding_mask[..., None], 0)
        value = torch.einsum("br,bqr->bq", self.branch(x), self.activation_trunk(self.trunk(query))) + self.bias
        return FieldPrediction(value.masked_fill(batch.query_padding_mask, 0))


class PlaNetMagnetic(BenchmarkModel):
    input_kind = "summary"

    def __init__(self, rank):
        super().__init__()
        official = _official_module("planet-equil", "planetequil.models.planet")
        self.backend = official.PlaNetCore(hidden_dim=rank, nr=64, nz=64, n_measures=1536)
        _replace_batch_norm(self.backend)

    def forward(self, batch):
        x = _summary(batch)
        r, z = decode_coordinates(batch)
        value = self.backend((x, r, z)).reshape(len(x), 64, 64)
        return FieldPrediction(decode_to_native(value, batch))


class SetONet(BenchmarkModel):
    input_kind = "geo_token"

    def __init__(self, width, rank):
        super().__init__()
        official = _official_module("SetONet", "Models.SetONet")
        self.backend = official.SetONet(input_size_src=26, output_size_src=1, input_size_tgt=2,
            output_size_tgt=1, p=rank, phi_hidden_size=4 * width, rho_hidden_size=4 * width,
            trunk_hidden_size=4 * width, phi_output_size=4 * width, use_positional_encoding=False,
            aggregation_type="mean", branch_head_type="standard")
        del self.backend.opt

    def forward(self, batch):
        features, padding, _ = physical_tokens(batch)
        result = []
        # Unpadding preserves the exact existing mean aggregation at variable N.
        for i in range(batch.batch_size):
            active = ~batch.query_padding_mask[i]
            context = features[i:i + 1, ~padding[i]]
            values = context[..., 7:8] + context[..., 18:19]
            static = context.clone()
            static[..., 7] = 0
            static[..., 18] = 0
            predicted = self.backend(static, values, batch.query_features[i:i + 1, active, :2]).reshape(-1)
            result.append(predicted.new_zeros(batch.query_count).masked_scatter(active, predicted))
        return FieldPrediction(torch.stack(result))


class GNOT(BenchmarkModel):
    input_kind = "geo_token"

    def __init__(self, width):
        super().__init__()
        from tokareconbench.gnot_adapter import official_core, UPSTREAM_COMMIT
        self.backend = official_core().GNOT(trunk_size=2, branch_sizes=[12, 12], space_dim=2,
            output_size=1, n_layers=3, n_hidden=width * 2, n_head=4, n_experts=4,
            n_inner=2, mlp_layers=2, attn_type="linear", act="gelu", ffn_dropout=0.,
            attn_dropout=0., horiz_fourier_dim=0)
        self.upstream_commit = UPSTREAM_COMMIT

    def forward(self, batch):
        _check_token(batch)
        from tokareconbench.gnot_adapter import tensor_forward
        result = []
        for i in range(batch.batch_size):
            active = ~batch.query_padding_mask[i]
            branches = [batch.sensor_features[i:i + 1, ~batch.sensor_padding_mask[i]],
                        batch.coil_features[i:i + 1, ~batch.coil_padding_mask[i]]]
            value = tensor_forward(self.backend, batch.query_features[i:i + 1, active, :2], branches).reshape(-1)
            result.append(value.new_zeros(batch.query_count).masked_scatter(active, value))
        return FieldPrediction(torch.stack(result))


class GINO(_TensorOnlyState, BenchmarkModel):
    input_kind = "geo_token"

    def __init__(self, width, latent_size=16, query_chunk=1024):
        super().__init__()
        import neuralop
        from neuralop.models import GINO as OfficialGINO
        if neuralop.__version__ != "2.0.0":
            raise ImportError("GINO requires neuraloperator==2.0.0")
        self.query_chunk = query_chunk
        # The computational latent grid uses unit coordinates. Model features
        # retain their physical/statistical coordinates; forward maps the full
        # native query rectangle and sensor positions with one isotropic affine
        # transform, including cross-device R0/a0 coordinates outside [-1,1].
        self.output_radius = 1.01 * math.sqrt(2) / (2 * (latent_size - 1)) + 1e-5
        self.latent_coordinate_contract = "full-native-query-isotropic-bounds-to-unit-latent-v3"
        z, r = torch.meshgrid(torch.linspace(0, 1, latent_size), torch.linspace(0, 1, latent_size), indexing="ij")
        self.register_buffer("latent_queries", torch.stack((r, z), -1)[None])
        self.backend = OfficialGINO(in_channels=26, out_channels=1, gno_coord_dim=2, fno_in_channels=26,
            in_gno_radius=1., out_gno_radius=1., in_gno_transform_type="linear",
            out_gno_transform_type="linear", in_gno_pos_embed_type=None, out_gno_pos_embed_type=None,
            fno_n_modes=(min(8, latent_size // 2),) * 2, fno_hidden_channels=width, fno_n_layers=4,
            in_gno_channel_mlp_hidden_layers=[width, width], out_gno_channel_mlp_hidden_layers=[width, width],
            gno_use_open3d=False, gno_use_torch_scatter=False)

    def forward(self, batch):
        features, padding, positions = physical_tokens(batch)
        latent = self.latent_queries.reshape(-1, 2)
        result = []
        for i in range(batch.batch_size):
            active = ~batch.query_padding_mask[i]
            query = batch.query_features[i, active, :2]
            low, high = query.amin(0), query.amax(0)
            extent = (high - low).amax()
            if extent <= 0:
                raise ValueError("GINO requires a nondegenerate native query rectangle")
            center = (low + high) * .5
            pos = (positions[i, ~padding[i]] - center) / extent + .5
            q = (query - center) / extent + .5
            distances = torch.cdist(latent, pos)
            in_radius = 1.01 * max(float(distances.amin(1).amax()), float(distances.amin(0).amax()), 1e-3)
            self.backend.gno_in.radius = in_radius
            self.backend.gno_out.radius = self.output_radius
            # Dict output computes the expensive latent FNO once, while each
            # native-query neighbor search remains bounded by query_chunk*256.
            queries = {str(k): chunk[None] for k, chunk in enumerate(q.split(self.query_chunk))}
            value = self.backend(input_geom=pos[None], latent_queries=self.latent_queries,
                                 output_queries=queries, x=features[i:i + 1, ~padding[i]])
            prediction = torch.cat([value[str(k)].reshape(-1) for k in range(len(queries))])
            result.append(prediction.new_zeros(batch.query_count).masked_scatter(active, prediction))
        return FieldPrediction(torch.stack(result))


def build_model(name: str, config: Mapping[str, Any] | None = None, *, init_seed: int,
                pod_basis: Tensor | None = None, ridge_weights: Tensor | None = None) -> BenchmarkModel:
    """Build registered topology without consuming ambient model/sampler RNG."""
    name = normalize_model_name(name)
    seed = validate_seed(init_seed, name="init_seed")
    resolved = deepcopy(default_model_config(name) if config is None else dict(config))
    if name in FIELD_MODELS or name in ("geodeeponet", "geotransformer"):
        from rdsbench.training.factory_v2 import build_model as core_factory
        model = core_factory(name, resolved, init_seed=seed)
        if name == "fno":
            if not isinstance(model, FNOModelV2):
                raise ValueError("unified FNO requires the central GeoField-v2 factory")
            model = TensorOnlyFNO(model)
    else:
        architecture = resolved.get("architecture", resolved)
        allowed = {"width", "rank"} | ({"latent_size", "query_chunk"} if name == "gino" else set())
        if set(architecture) - allowed:
            raise ValueError(f"unknown unified architecture fields: {set(architecture) - allowed}")
        width, rank = architecture.get("width", 32), architecture.get("rank", 64)
        if type(width) is not int or width < 8 or width % 8 or type(rank) is not int or not 1 <= rank <= 64:
            raise ValueError("width must be a multiple of 8 >=8; rank must be 1..64")
        with isolated_model_initialization(seed):
            if name == "pod_mlp":
                model = PODMLP(width, pod_basis)
            elif name == "pod_ridge":
                model = PODRidge(pod_basis, ridge_weights)
            elif name == "deeponet":
                model = DeepONet(width, rank)
            elif name == "planet_magnetic":
                model = PlaNetMagnetic(rank)
            elif name == "setonet":
                model = SetONet(width, rank)
            elif name == "gnot":
                model = GNOT(width)
            else:
                latent_size, chunk = architecture.get("latent_size", 16), architecture.get("query_chunk", 1024)
                if type(latent_size) is not int or latent_size < 4 or type(chunk) is not int or chunk < 1:
                    raise ValueError("GINO latent_size>=4 and query_chunk>=1 required")
                model = GINO(width, latent_size, chunk)
    assert_no_batch_norm(model)
    model.model_name = name
    model.model_init_seed = seed
    model.unified_version = MODEL_VERSION
    model.unified_config = resolved
    model.trainable_parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if name == "gino":
        from .gino_native_csr import enable_native_csr
        enable_native_csr(model)
    return model
