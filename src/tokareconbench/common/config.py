"""One numerical recipe per task; host files only relocate data and outputs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

TASKS = {
    "T1": {"source": "ITER", "target": "ITER", "mode": "within_device"},
    "T2": {"source": "SIM", "target": "SIM", "mode": "within_device"},
    "T3": {"source": "SIM", "target": "REAL", "mode": "within_device"},
    "T4": {"source": "MAST", "target": "REAL", "mode": "cross_device"},
    "T5": {"source": "ITER", "target": "SIM", "mode": "cross_device"},
}
MODEL_NAMES = ("POD-Ridge", "POD-MLP", "U-Net", "FNO", "DeepONet", "SetONet",
               "GINO", "GNOT", "GeoDeepONet", "GeoTransformer", "PlaNet-Magnetic")
LOSS_DEFAULTS = {"field_weight": 1.0, "gradient_weight": .05, "gs_weight": 0.0,
                 "gs_mode": "operator", "gs_scale": 1.0,
                 "probe_weight": 0.0, "probe_scale": 1.0}
DEFAULTS = {
    "seed": 1101, "batch_size": 32, "microbatch_size": 8,
    "learning_rate": 3e-4, "weight_decay": 1e-4, "grad_clip": 1.0,
    "warmup_fraction": .05, "min_lr_ratio": .1,
    "validation_every": 1000, "checkpoint_every": 1000,
    "cache_frames": 128, "cpu_threads": 4, "device": "cuda:0",
    "augmentation": {"sign": False, "amplitude": [1.0, 1.0]},
    "loss": LOSS_DEFAULTS,
}


def resolve_loss(options=None):
    """Resolve a loss recipe once; GS scale is a frozen physical scale in T."""
    options = options or {}
    if not isinstance(options, dict) or set(options) - set(LOSS_DEFAULTS):
        raise ValueError("unknown loss option; expected " + ", ".join(LOSS_DEFAULTS))
    result = {**LOSS_DEFAULTS, **options}
    for key in ("field_weight", "gradient_weight", "gs_weight", "gs_scale", "probe_weight", "probe_scale"):
        value = result[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("loss." + key + " must be finite and nonnegative")
    if result["gs_scale"] <= 0:
        raise ValueError("loss.gs_scale must be positive (physical T)")
    if result["probe_scale"] <= 0:
        raise ValueError("loss.probe_scale must be positive (physical T)")
    if result["gs_mode"] not in ("operator", "equation"):
        raise ValueError("loss.gs_mode must be operator or equation")
    if not any(result[k] > 0 for k in ("field_weight", "gradient_weight", "gs_weight", "probe_weight")):
        raise ValueError("at least one loss weight must be positive")
    return result


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def load_config(path, overrides=None):
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    config = {**DEFAULTS, **raw, **(overrides or {})}
    config["loss"] = resolve_loss(config.get("loss"))
    task = config.get("task")
    if task not in TASKS:
        raise ValueError("task must be T1, T2, T3, T4 or T5")
    config.setdefault("phase", "source" if task in ("T4", "T5") else "train")
    if config["phase"] not in (("source", "target", "zero_shot") if task in ("T4", "T5") else ("train",)):
        raise ValueError("T1--T3 use train; T4--T5 use source, target or zero_shot")
    for key in ("prepared", "normalizer", "output", "parent", "scales"):
        if config.get(key) and isinstance(config[key], str):
            value = Path(config[key]).expanduser()
            config[key] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    if config.get("prepare"):
        def resolve(value):
            p = Path(value).expanduser()
            return str(p.resolve() if p.is_absolute() else (path.parent / p).resolve())
        options = dict(config["prepare"])
        if isinstance(options.get("bundle"), str): options["bundle"] = resolve(options["bundle"])
        if options.get("real"):
            options["real"] = dict(options["real"])
            for name in ("root", "inventory", "mapping", "geometry"):
                if options["real"].get(name): options["real"][name] = resolve(options["real"][name])
        config["prepare"] = options
    if config.get("normalization", TASKS[task]["mode"]) != TASKS[task]["mode"]:
        raise ValueError("physical nondimensionalization is used only by T4/T5")
    config["normalization"] = TASKS[task]["mode"]
    if task in ("T1", "T2", "T3") and config.get("scales"):
        raise ValueError("T1--T3 must not enable physical scales")
    for name in ("batch_size", "microbatch_size", "cpu_threads"):
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(name + " must be a positive integer")
    config["microbatch_size"] = min(config["batch_size"], config["microbatch_size"])
    if config.get("updates") is not None and config["updates"] < 1:
        raise ValueError("updates must be positive")
    if config["phase"] in ("target", "zero_shot") and not config.get("parent"):
        raise ValueError("target/zero_shot needs a source checkpoint (scratch shares its normalizer)")
    config.setdefault("arm", "none" if config["phase"] in ("train", "source") else "transfer")
    if config["arm"] not in ("none", "transfer", "scratch"):
        raise ValueError("arm must be none, transfer or scratch")
    if config["phase"] == "zero_shot" and config["arm"] != "transfer":
        raise ValueError("zero_shot has no scratch arm")
    return config


def training_identity(config, *, dataset_ids, normalizer_id, model_config, train_ids):
    # Exclude host paths and throughput knobs, retain every numerical choice.
    keys = ("task", "phase", "model", "seed", "batch_size", "updates", "learning_rate",
            "weight_decay", "grad_clip", "warmup_fraction", "min_lr_ratio",
            "validation_every", "selection", "arm", "budget", "draw", "augmentation", "loss", "physics_sources")
    source_root = Path(__file__).resolve().parents[2]
    source = hashlib.sha256()
    numerical = list((source_root / "tokareconbench/common").glob("*.py"))
    numerical += [source_root / "rdsbench/unified" / f for f in ("models.py", "views.py", "pod.py", "gino_native_csr.py")]
    numerical += list((source_root / "rdsbench/views").glob("*.py"))
    for path in sorted(numerical):
        source.update(str(path.relative_to(source_root)).replace("\\", "/").encode())
        source.update(path.read_bytes())
    return {"version": "common-t1-t5-v1", "numerical_source_sha256": source.hexdigest(),
            "sampler": "fixed_seed_order_cyclic_full_batch_group_weighted_v1", **{k: config.get(k) for k in keys},
            "dataset_ids": dataset_ids, "normalizer_id": normalizer_id,
            "model_config": model_config, "train_ids_digest": digest(train_ids)}
