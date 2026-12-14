"""Central, explicit random-number and deterministic-runtime contracts.

Model construction is isolated from process-global Python, NumPy, and Torch
random state.  Training smoke runs additionally apply a strict CUDA policy and
restore every ambient setting when the run finishes.
"""

from __future__ import annotations

import importlib
import json
import os
import random
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any, Iterator, Mapping

import torch
from torch import nn


RNG_CONTRACT_SCHEMA = "rdsbench.rng-contract.v1"
MODEL_INITIALIZATION_SCHEMA = "rdsbench.model-initialization.v1"
DEFAULT_MODEL_INIT_SEED = 1729
DEFAULT_DATA_SEED = 20260904
DEFAULT_SAMPLER_SEED = 314159
_MAX_SEED = (1 << 63) - 1
_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_RNG_LOCK = threading.RLock()
_MISSING = object()


def validate_seed(seed: int, *, name: str) -> int:
    """Return a portable non-negative Torch seed or fail closed."""

    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"{name} must be an integer in [0, {_MAX_SEED}]")
    return seed


@dataclass(frozen=True, slots=True)
class CUDADeterministicPolicy:
    """Strict policy used by every training and track smoke run."""

    deterministic_algorithms: bool = True
    deterministic_algorithms_warn_only: bool = False
    cudnn_deterministic: bool = True
    cudnn_benchmark: bool = False
    matmul_allow_tf32: bool = False
    cudnn_allow_tf32: bool = False
    flash_sdp_enabled: bool = False
    memory_efficient_sdp_enabled: bool = False
    math_sdp_enabled: bool = True
    fill_uninitialized_memory: bool = True
    cublas_workspace_config: str = _CUBLAS_WORKSPACE_CONFIG

    def __post_init__(self) -> None:
        expected = {
            "deterministic_algorithms": True,
            "deterministic_algorithms_warn_only": False,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "flash_sdp_enabled": False,
            "memory_efficient_sdp_enabled": False,
            "math_sdp_enabled": True,
            "fill_uninitialized_memory": True,
            "cublas_workspace_config": _CUBLAS_WORKSPACE_CONFIG,
        }
        observed = asdict(self)
        if observed != expected:
            raise ValueError(
                "CUDA deterministic policy is frozen to strict error-on-"
                "nondeterminism settings"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RunRNGContract:
    """All run-level seeds; architecture configs intentionally contain none."""

    model_init_seed: int = DEFAULT_MODEL_INIT_SEED
    data_seed: int = DEFAULT_DATA_SEED
    sampler_seed: int = DEFAULT_SAMPLER_SEED
    cuda_deterministic_policy: CUDADeterministicPolicy = CUDADeterministicPolicy()

    def __post_init__(self) -> None:
        validate_seed(self.model_init_seed, name="model_init_seed")
        validate_seed(self.data_seed, name="data_seed")
        validate_seed(self.sampler_seed, name="sampler_seed")
        if not isinstance(self.cuda_deterministic_policy, CUDADeterministicPolicy):
            raise TypeError(
                "cuda_deterministic_policy must be CUDADeterministicPolicy"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RNG_CONTRACT_SCHEMA,
            "model_init_seed": self.model_init_seed,
            "data_seed": self.data_seed,
            "sampler_seed": self.sampler_seed,
            "model_init_rng_state_sha256": seeded_rng_state_sha256(
                self.model_init_seed
            ),
            "data_rng_state_sha256": seeded_rng_state_sha256(self.data_seed),
            "sampler_rng_state_sha256": seeded_rng_state_sha256(
                self.sampler_seed
            ),
            "cuda_deterministic_policy": (
                self.cuda_deterministic_policy.to_dict()
            ),
        }


DEFAULT_RNG_CONTRACT = RunRNGContract()


def make_data_generator(contract: RunRNGContract) -> torch.Generator:
    """Create the independent CPU generator reserved for data materialization."""

    if not isinstance(contract, RunRNGContract):
        raise TypeError("contract must be RunRNGContract")
    return torch.Generator(device="cpu").manual_seed(contract.data_seed)


def seeded_rng_state_sha256(seed: int) -> str:
    """Digest the canonical Python/Torch RNG state at the start of a seed."""

    resolved = validate_seed(seed, name="seed")
    digest = sha256()
    digest.update(b"python.random/MT19937\0")
    digest.update(repr(random.Random(resolved).getstate()).encode("ascii"))
    digest.update(b"\0torch.Generator/cpu\0")
    generator_state = torch.Generator(device="cpu").manual_seed(resolved).get_state()
    digest.update(_tensor_bytes(generator_state))
    numpy = _optional_numpy()
    if numpy is not None:
        digest.update(b"\0numpy.random/MT19937\0")
        numpy_state = numpy.random.RandomState(resolved % (1 << 32)).get_state()
        digest.update(_numpy_state_bytes(numpy_state))
    return digest.hexdigest()


@contextmanager
def isolated_model_initialization(seed: int) -> Iterator[None]:
    """Seed model constructors without consuming or changing ambient RNG state."""

    resolved = validate_seed(seed, name="init_seed")
    with _isolated_rng(resolved, cuda_device=None):
        yield


@contextmanager
def deterministic_runtime(
    contract: RunRNGContract,
    *,
    device: str | torch.device,
) -> Iterator[Mapping[str, Any]]:
    """Apply the strict deterministic policy and an isolated sampler RNG stream."""

    if not isinstance(contract, RunRNGContract):
        raise TypeError("contract must be RunRNGContract")
    resolved_device = torch.device(device)
    cuda_device = (
        resolved_device
        if resolved_device.type == "cuda" and torch.cuda.is_available()
        else None
    )
    policy = contract.cuda_deterministic_policy
    with _RNG_LOCK:
        previous = _capture_deterministic_settings()
        previous_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG", _MISSING)
        try:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = policy.cublas_workspace_config
            _apply_deterministic_policy(policy)
            with _isolated_rng(contract.sampler_seed, cuda_device=cuda_device):
                yield policy.to_dict()
        finally:
            _restore_deterministic_settings(previous)
            if previous_workspace is _MISSING:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            else:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(previous_workspace)


def model_initialization_payload(
    model: nn.Module,
    *,
    expected_seed: int,
) -> dict[str, Any]:
    """Return a content-bound description of a newly constructed model."""

    seed = validate_seed(expected_seed, name="expected_seed")
    observed_seed = getattr(model, "model_init_seed", None)
    if observed_seed != seed:
        raise RuntimeError(
            "model constructor did not retain the explicit model_init_seed "
            f"(expected {seed}, found {observed_seed!r})"
        )
    state = _model_state_summary(model)
    return {
        "schema_version": MODEL_INITIALIZATION_SCHEMA,
        "model_init_seed": seed,
        "rng_state_sha256": seeded_rng_state_sha256(seed),
        "state_dict_sha256": state["state_dict_sha256"],
        "state_tensor_count": state["state_tensor_count"],
        "state_numel": state["state_numel"],
        "ambient_rng_preserved": True,
    }


def model_state_sha256(model: nn.Module) -> str:
    """Hash logical tensor state, independent of checkpoint container bytes."""

    return str(_model_state_summary(model)["state_dict_sha256"])


def _model_state_summary(model: nn.Module) -> dict[str, int | str]:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be torch.nn.Module")
    digest = sha256()
    tensor_count = 0
    numel = 0
    for name, value in sorted(model.state_dict().items()):
        # NeuralOperator 2.0.0 exposes framework metadata as a non-tensor
        # ``_metadata`` entry.  It is intentionally excluded here for the same
        # reason it is excluded from the tensor-only smoke checkpoint.
        if name == "_metadata" and isinstance(value, Mapping):
            continue
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise TypeError("model state_dict must map string names to tensors")
        tensor = value.detach()
        if tensor.device.type == "meta":
            raise ValueError(f"cannot digest meta tensor {name!r}")
        if tensor.layout != torch.strided:
            tensor = tensor.to_dense()
        tensor = tensor.cpu().contiguous()
        header = json.dumps(
            {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        raw = _tensor_bytes(tensor)
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
        tensor_count += 1
        numel += tensor.numel()
    return {
        "state_dict_sha256": digest.hexdigest(),
        "state_tensor_count": tensor_count,
        "state_numel": numel,
    }


@contextmanager
def _isolated_rng(
    seed: int,
    *,
    cuda_device: torch.device | None,
) -> Iterator[None]:
    with _RNG_LOCK:
        python_state = random.getstate()
        torch_state = torch.get_rng_state()
        numpy = _optional_numpy()
        numpy_state = numpy.random.get_state() if numpy is not None else None
        cuda_state = None
        if cuda_device is not None:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA deterministic runtime requested but CUDA is unavailable"
                )
            cuda_state = torch.cuda.get_rng_state(cuda_device)
        try:
            random.seed(seed)
            torch.set_rng_state(
                torch.Generator(device="cpu").manual_seed(seed).get_state()
            )
            if numpy is not None:
                numpy.random.seed(seed % (1 << 32))
            if cuda_device is not None:
                cuda_generator = torch.Generator(device=cuda_device).manual_seed(seed)
                torch.cuda.set_rng_state(cuda_generator.get_state(), cuda_device)
            yield
        finally:
            random.setstate(python_state)
            torch.set_rng_state(torch_state)
            if numpy is not None and numpy_state is not None:
                numpy.random.set_state(numpy_state)
            if cuda_device is not None and cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, cuda_device)


def _capture_deterministic_settings() -> dict[str, Any]:
    settings: dict[str, Any] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }
    deterministic = getattr(torch.utils, "deterministic", None)
    if deterministic is not None and hasattr(
        deterministic, "fill_uninitialized_memory"
    ):
        settings["fill_uninitialized_memory"] = (
            deterministic.fill_uninitialized_memory
        )
    for key, getter_name in (
        ("flash_sdp_enabled", "flash_sdp_enabled"),
        ("memory_efficient_sdp_enabled", "mem_efficient_sdp_enabled"),
        ("math_sdp_enabled", "math_sdp_enabled"),
    ):
        getter = getattr(torch.backends.cuda, getter_name, None)
        if getter is not None:
            settings[key] = getter()
    return settings


def _apply_deterministic_policy(policy: CUDADeterministicPolicy) -> None:
    torch.use_deterministic_algorithms(
        policy.deterministic_algorithms,
        warn_only=policy.deterministic_algorithms_warn_only,
    )
    torch.backends.cudnn.deterministic = policy.cudnn_deterministic
    torch.backends.cudnn.benchmark = policy.cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = policy.matmul_allow_tf32
    torch.backends.cudnn.allow_tf32 = policy.cudnn_allow_tf32
    deterministic = getattr(torch.utils, "deterministic", None)
    if deterministic is not None and hasattr(
        deterministic, "fill_uninitialized_memory"
    ):
        deterministic.fill_uninitialized_memory = policy.fill_uninitialized_memory
    _set_sdp("enable_flash_sdp", policy.flash_sdp_enabled)
    _set_sdp("enable_mem_efficient_sdp", policy.memory_efficient_sdp_enabled)
    _set_sdp("enable_math_sdp", policy.math_sdp_enabled)


def _restore_deterministic_settings(settings: Mapping[str, Any]) -> None:
    torch.use_deterministic_algorithms(
        bool(settings["deterministic_algorithms"]),
        warn_only=bool(settings["warn_only"]),
    )
    torch.backends.cudnn.deterministic = bool(settings["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(settings["cudnn_benchmark"])
    torch.backends.cuda.matmul.allow_tf32 = bool(settings["matmul_allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(settings["cudnn_allow_tf32"])
    deterministic = getattr(torch.utils, "deterministic", None)
    if "fill_uninitialized_memory" in settings and deterministic is not None:
        deterministic.fill_uninitialized_memory = bool(
            settings["fill_uninitialized_memory"]
        )
    if "flash_sdp_enabled" in settings:
        _set_sdp("enable_flash_sdp", bool(settings["flash_sdp_enabled"]))
    if "memory_efficient_sdp_enabled" in settings:
        _set_sdp(
            "enable_mem_efficient_sdp",
            bool(settings["memory_efficient_sdp_enabled"]),
        )
    if "math_sdp_enabled" in settings:
        _set_sdp("enable_math_sdp", bool(settings["math_sdp_enabled"]))


def _set_sdp(setter_name: str, enabled: bool) -> None:
    setter = getattr(torch.backends.cuda, setter_name, None)
    if setter is not None:
        setter(enabled)


def _optional_numpy() -> Any | None:
    try:
        return importlib.import_module("numpy")
    except ModuleNotFoundError:
        return None


def _numpy_state_bytes(state: tuple[Any, ...]) -> bytes:
    algorithm, keys, position, has_gauss, cached_gaussian = state
    header = json.dumps(
        {
            "algorithm": algorithm,
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return header + b"\0" + keys.tobytes(order="C")


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    # Reshape first because PyTorch cannot reinterpret a zero-dimensional
    # scalar as a differently sized dtype directly.
    byte_view = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return byte_view.numpy().tobytes()


__all__ = [
    "DEFAULT_DATA_SEED",
    "DEFAULT_MODEL_INIT_SEED",
    "DEFAULT_RNG_CONTRACT",
    "DEFAULT_SAMPLER_SEED",
    "MODEL_INITIALIZATION_SCHEMA",
    "RNG_CONTRACT_SCHEMA",
    "CUDADeterministicPolicy",
    "RunRNGContract",
    "deterministic_runtime",
    "isolated_model_initialization",
    "make_data_generator",
    "model_initialization_payload",
    "model_state_sha256",
    "seeded_rng_state_sha256",
    "validate_seed",
]
