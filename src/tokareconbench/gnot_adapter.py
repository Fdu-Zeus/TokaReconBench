"""Load the *unchanged* official GNOT numerical core.

Upstream: https://github.com/thu-ml/GNOT at
5ee2e6925a43f9a340a6016bad4da2c82a452cbe. The required original files and authorship notices are retrieved once with
``scripts/fetch_gnot.py``; they are not embedded in this public repository.

The only adaptation is the batch container. T1 already supplies [B,N,F] tensors,
so there is no need for DGL unbatch -> pad -> unpad. We compile the original AST
class bodies without editing a single numerical expression. No alternative
attention, MLP, or expert implementation is used. Hash mismatch fails closed.
"""

from __future__ import annotations

import ast
from functools import lru_cache
import math
import os
from pathlib import Path
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from einops import repeat, rearrange


from .gnot_lock import UPSTREAM_COMMIT, UPSTREAM_FILES, verified


def source_root() -> Path:
    override = os.environ.get("TOKARECON_GNOT_REFERENCE")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2] / "third_party" / "optional" / "GNOT"


def source_trees(root=None):
    """Verify exact original bytes before reading executable class definitions."""
    root = source_root() if root is None else Path(root)
    trees = {}
    for relative in UPSTREAM_FILES:
        path = root / relative
        if not path.is_file():
            raise ImportError(f"required official GNOT source absent: {path}")
        raw = path.read_bytes()
        if not verified(relative, raw):
            raise ImportError(f"official GNOT source hash mismatch: {relative}; review and update the lock explicitly")
        trees[relative] = ast.parse(raw.decode("utf-8-sig"), filename=str(path))
    return trees


def _select(tree, names):
    nodes = []
    found = set()
    for node in tree.body:
        name = None
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            nodes.append(node)
            found.add(name)
    if found != set(names):
        raise ImportError(f"upstream required definitions missing: {set(names) - found}")
    return ast.Module(body=nodes, type_ignores=[])


@lru_cache(maxsize=4)
def _load(root_text):
    trees = source_trees(root_text)
    # Import requirements of the unchanged selected class bodies. Importing
    # upstream plot helpers/data pipelines or its absolute 'models' package
    # would add unrelated side effects; none is needed by the numerical core.
    namespace = dict(__name__="tokarecon_official_gnot_core", math=math, np=np,
                     torch=torch, nn=nn, F=F, GELU=nn.GELU, ReLU=nn.ReLU,
                     Tanh=nn.Tanh, Sigmoid=nn.Sigmoid, repeat=repeat,
                     rearrange=rearrange, pad_sequence=pad_sequence)
    selections = {
        "utils.py": {"MultipleTensors"},
        "models/mlp.py": {"ACTIVATION", "MLP"},
        "models/mmgpt.py": {"MoEGPTConfig", "LinearAttention", "LinearCrossAttention",
                            "horizontal_fourier_embedding", "MIOECrossAttentionBlock", "GNOT"},
    }
    for relative, names in selections.items():
        # Nodes are selected, never transformed: all methods retain their exact
        # upstream AST, including the original (unused here) DGL forward method.
        selected = _select(trees[relative], names)
        exec(compile(selected, str(Path(root_text) / relative), "exec"), namespace)
    return types.SimpleNamespace(**namespace)


def official_core():
    return _load(str(source_root().resolve()))


def tensor_forward(backend, query, branches):
    """Original GNOT.forward numerical sequence, replacing graph packing only.

No global Theta is added in T1: coordinates are the 2-D trunk input, and two
branch tensors contain the 187 diagnostic and 14 coil tokens respectively.
"""
    if query.ndim != 3 or query.shape[-1] != backend.trunk_size:
        raise ValueError("GNOT query shape must be [B,N,trunk_size]")
    if len(branches) != backend.n_inputs:
        raise ValueError("GNOT conditional branch count mismatch")
    core = official_core()
    positions = query[:, :, :backend.space_dim]
    encoded_query = backend.trunk_mlp(query)
    encoded_branches = core.MultipleTensors([
        backend.branch_mlps[i](branches[i]) for i in range(backend.n_inputs)
    ])
    for block in backend.blocks:
        encoded_query = block(encoded_query, encoded_branches, positions)
    return backend.out_mlp(encoded_query)


def upstream_packed_forward(backend, query, branches):
    """Test oracle: execute the untouched upstream forward with its pack/unpack.

This fixture models only dgl.unbatch and graph batch_num_nodes (no graph
message-passing occurs anywhere in GNOT). It is not used by the runtime model.
It permits direct same-weight forward/gradient comparison on hosts without
DGL's separate native libraries. When DGL is available tests also use real
zero-edge DGL graphs. The attention/experts/MLPs always remain official code.
"""
    class _Graph:
        def __init__(self, x):
            self.ndata = {"x": x}
    class _Batch:
        def __init__(self, values):
            self.graphs = [_Graph(x) for x in values]
        def batch_num_nodes(self):
            return [g.ndata["x"].shape[0] for g in self.graphs]
    original = type(backend).forward
    # Clone only function globals to supply the container API; do not mutate
    # the numerical core's global namespace or register a fake dgl module.
    globals_copy = dict(original.__globals__, dgl=types.SimpleNamespace(unbatch=lambda g: g.graphs))
    forward = types.FunctionType(original.__code__, globals_copy, original.__name__, original.__defaults__, original.__closure__)
    empty_theta = query.new_empty((query.shape[0], 0))
    return forward(backend, _Batch(query), empty_theta, official_core().MultipleTensors(branches)).reshape(query.shape[0], query.shape[1], backend.output_size)
