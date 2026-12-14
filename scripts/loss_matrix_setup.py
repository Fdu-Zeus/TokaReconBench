#!/usr/bin/env python3
"""Fit once, freeze four loss recipes, and run the local T1--T5 task queue.

Usage: python scripts/loss_matrix_setup.py --inputs host-inputs.json
All datasets, raw physics sources and checkpoints are local to this host.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from tokareconbench.common.cli import normalize
from tokareconbench.common.config import DEFAULTS, TASKS
from loss_matrix_calibrate import calibrate
from tokareconbench.common.data import PreparedDataset

MODELS = ("FNO", "GNOT", "U-Net")
LOSSES = {"default": (0., 0.), "probe": (0.05, 0.),
          "gs": (0., 0.05), "full": (0.05, 0.05)}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("frozen manifest differs: " + str(path))
    path.write_text(content, encoding="utf-8")


def build(inputs, calibration):
    task, root = inputs["task"], Path(inputs["output"])
    cross = task in ("T4", "T5")
    base = {**DEFAULTS, "task": task, "prepared": inputs["prepared"],
            "normalizer": inputs["normalizer"], "physics_sources": inputs["physics_sources"],
            "batch_size": 32, "microbatch_size": inputs.get("microbatch_size", 16),
            "cpu_threads": 2, "cache_frames": 64,
            "checkpoint_every": 1000, "validation_every": 5000,
            "augmentation": {"sign": False, "amplitude": [1., 1.]}}
    jobs = []
    for seed in (1101, 1102, 1103):
        for loss_name in inputs.get("loss_names", list(LOSSES)):
            probe_weight, gs_weight = LOSSES[loss_name]
            for model in MODELS:
                phases = ("source", "target") if cross else ("train",)
                source_job = None
                for phase in phases:
                    domain = TASKS[task]["target" if phase == "target" else "source"]
                    scale = calibration["scales_by_domain"][domain]
                    identity = f"{task}-{model}-{loss_name}-s{seed}-{phase}"
                    config = {**base, "model": model, "seed": seed, "phase": phase,
                        "output": str(root / "runs" / identity),
                        "updates": 2000 if phase == "target" else 20000,
                        "learning_rate": 0.0003 if phase == "target" or model == "U-Net" else 0.003,
                        "selection": "source_validation_min" if phase == "source" or task == "T1" else "last",
                        "arm": "transfer" if phase == "target" else "none",
                        "loss": {"field_weight": 1., "gradient_weight": .05,
                                 "probe_weight": probe_weight, "gs_weight": gs_weight,
                                 "gs_mode": "equation", "probe_scale": scale["probe_scale"],
                                 "gs_scale": scale["gs_scale"]}}
                    job = {"id": identity, "seed": seed, "phase": phase,
                           "config": str(root / "configs" / (identity + ".json"))}
                    if phase == "target":
                        config.update(budget="Full", draw=4101,
                                      parent=str(root / "runs" / source_job / "best.pt"))
                        job.update(dependencies=[source_job], parent_dependency=source_job)
                        if inputs.get("target_required_files"):
                            job["required_files"] = inputs["target_required_files"]
                    else:
                        source_job = identity
                    if phase != "source":
                        job["evaluation"] = {"split": "test", "geometry": True}
                    write(job["config"], config)
                    jobs.append(job)
    manifest = {"schema": "tokareconbench.loss-matrix-queue.v1", "task": task,
        "code": inputs["code"], "python": sys.executable,
        "gpus": inputs["gpus"], "output": str(root / "queue"), "poll_seconds": 30,
        "environment": inputs.get("environment", {}), "jobs": jobs}
    for name in ("shared_gpu_process_patterns", "max_shared_memory_mib"):
        if name in inputs:
            manifest[name] = inputs[name]
    path = root / "QUEUE.json"
    write(path, manifest)
    return path, len(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    root = Path(inputs["output"])
    root.mkdir(parents=True, exist_ok=True)
    task = inputs["task"]
    config = {**DEFAULTS, **inputs, "phase": "source" if task in ("T4", "T5") else "train"}
    if not Path(inputs["normalizer"]).is_file():
        print(json.dumps({"stage": "normalize", "task": task}), flush=True)
        print(json.dumps(normalize(config)), flush=True)
    calibration_path = root / "LOSS_SCALES.json"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    else:
        print(json.dumps({"stage": "calibrate", "task": task}), flush=True)
        with PreparedDataset(config["prepared"], TASKS[task]["source"], "train", task=task) as dataset:
            calibration = calibrate(config, dataset, limit=256)
        write(calibration_path, calibration)
    queue_path, count = build(inputs, calibration)
    print(json.dumps({"stage": "queue_ready", "jobs": count, "manifest": str(queue_path)}), flush=True)
    if not args.prepare_only:
        return subprocess.call([sys.executable, str(Path(inputs["code"]) / "scripts/loss_matrix_queue.py"), str(queue_path)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
