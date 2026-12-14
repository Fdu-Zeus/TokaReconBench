"""Shared helpers for the reviewed numerical model implementations."""

import importlib, os, sys, types
from pathlib import Path
from torch import Tensor, nn

def _mlp(n_in, hidden, n_out, layers=3, activation=nn.GELU):
    modules = []
    for level in range(layers):
        modules.append(nn.Linear(n_in if level == 0 else hidden, n_out if level == layers - 1 else hidden))
        if level != layers - 1:
            modules.append(activation())
    return nn.Sequential(*modules)

class _TensorOnlyState:
    """Exclude NeuralOperator constructor pickles from the weights contract.

Upstream inserts a dictionary item named _metadata into the parent state dict.
It is not a learned tensor and includes Python activation/class objects. The
central run manifest already stores architecture configuration as JSON. Normal
PyTorch OrderedDict._metadata (module version information) remains untouched.
"""
    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        metadata = state.get("_metadata")
        if isinstance(metadata, dict):
            state.pop("_metadata")
        if any(not isinstance(value, Tensor) for value in state.values()):
            raise TypeError("model weights must be tensor-only; record topology in the run manifest")
        return state

def _official_module(repository: str, relative: str):
    """Import an explicitly bundled, reviewed source tree in its own namespace.

No sys.path injection, downloads, training pipeline imports, or pickle loading.
Namespace parents intentionally avoid executing upstream package __init__ files
that import complete training/data pipelines. The requested model module itself
is unmodified upstream code.
"""
    root = Path(os.environ.get("TOKARECON_REFERENCE_ROOT", Path(__file__).resolve().parents[3] / "third_party" / "sources"))
    source = root / repository
    if not (source / (relative.replace(".", "/") + ".py")).is_file():
        raise ImportError(f"missing reviewed {repository} source in {source}; materialize third_party first")
    namespace = "_tokarecon_upstream_" + repository.replace("-", "_")
    parts = relative.split(".")
    for depth in range(len(parts)):
        name = ".".join([namespace] + parts[:depth])
        location = source.joinpath(*parts[:depth])
        if name in sys.modules:
            if list(getattr(sys.modules[name], "__path__", [])) != [str(location)]:
                raise RuntimeError(f"reference namespace {name} is already bound to another source")
        else:
            module = types.ModuleType(name)
            module.__path__ = [str(location)]
            sys.modules[name] = module
    return importlib.import_module(namespace + "." + relative)

def _replace_batch_norm(module):
    """Explicit PlaNet task adaptation: no batch-size-dependent statistics."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm1d):
            setattr(module, name, nn.LayerNorm(child.num_features))
        elif isinstance(child, nn.BatchNorm2d):
            channels = child.num_features
            # Leave enough channels/spatial values per group even on small tests.
            groups = max(1, min(8, channels // 2))
            while channels % groups:
                groups -= 1
            setattr(module, name, nn.GroupNorm(groups, channels))
        else:
            _replace_batch_norm(child)
