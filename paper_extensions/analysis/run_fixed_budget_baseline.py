#!/usr/bin/env python3
"""Run isolated GeoTransformer/U-Net Exp4/Exp5 fixed-budget campaigns.

The scientific analysis contract is inherited from completed FNO condition
configs. Only the baseline-specific training fields and output namespace are
changed. Each 1k boundary is copied to an immutable checkpoint before resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import uuid


PROTOCOL_PREFIX = "analysis-multi-machine-expansion-20260920"
FINAL_UPDATE = 8000
BOUNDARY = 1000
CONDITIONS = {
    "exp4": ("clean", "noise", "gain", "joint"),
    "exp5": ("full", "minus-flux", "minus-mpt", "minus-mpn", "minus-coil-current"),
}
BASELINES = {
    "GeoTransformer": {
        "slug": "geotransformer",
        "model_config": {
            "view_schema": "GeoToken-v1",
            "architecture": {
                "coil_input_dim": 12, "context_layers": 4, "d_model": 192,
                "dropout": 0.0, "feed_forward_expansion": 4, "heads": 6,
                "latent_layers": 2, "latent_tokens": 64,
                "query_chunk": 1024, "query_input_dim": 4,
                "query_layers": 3, "sensor_input_dim": 12,
            },
        },
        "learning_rate": 0.001,
        "microbatch_size": 8,
    },
    "U-Net": {
        "slug": "unet",
        "model_config": {
            "view_schema": "GeoField-v2",
            "architecture": {"groups": 8, "in_channels": 24, "widths": [32, 64, 128, 256]},
        },
        "learning_rate": 0.0003,
        "microbatch_size": 16,
    },
}
COMMON_FIELDS = {
    "seed": 1101, "batch_size": 32, "weight_decay": 0.0001,
    "grad_clip": 1.0, "warmup_fraction": 0.05, "min_lr_ratio": 0.1,
    "checkpoint_every": 1000, "validation_every": 1000,
    "selection": "last", "cache_frames": 128, "prefetch_batches": 1,
    "pin_memory": True, "cpu_threads": 4, "device": "cuda:0",
}
EXPECTED_MANIFEST_SHA = "1b3c0cab8a8a1fbfbd0aa7a7feaf9c5f58c9c5d5c947e04ea9ff45fd5e359401"
EXPECTED_IDS_SHA = "94fc3985e3ef7c73f650cd5ab3ad41aa835106b2a56005bb41df89121dc69a45"


def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def freeze_json(path: Path, value) -> None:
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"immutable JSON collision: {path}")
        return
    atomic_json(path, value)


def copy_immutable(source: Path, destination: Path) -> str:
    source_hash = sha256(source)
    if destination.exists():
        if sha256(destination) != source_hash:
            raise RuntimeError(f"immutable file collision: {destination}")
        return source_hash
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp-" + uuid.uuid4().hex)
    shutil.copy2(source, temporary)
    if sha256(temporary) != source_hash:
        raise RuntimeError(f"copy verification failed: {destination}")
    os.replace(temporary, destination)
    return source_hash


def baseline_spec(args) -> dict:
    return BASELINES[args.baseline]


def baseline_slug(args) -> str:
    return baseline_spec(args)["slug"]


def protocol_id(args) -> str:
    return f"{PROTOCOL_PREFIX}-{baseline_slug(args)}"


def control_root(args) -> Path:
    return args.root / "control" / f"{args.campaign}-{baseline_slug(args)}-{args.instance}"


def environment(code: Path, gpu: int | None = None) -> dict:
    result = os.environ.copy()
    result.update(
        PYTHONPATH=str(code / "src"),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    if gpu is not None:
        result["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return result


def parse_sources(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        condition, separator, path = value.partition("=")
        if not separator or condition in result:
            raise ValueError(f"invalid source config mapping: {value}")
        result[condition] = Path(path).resolve(strict=True)
    return result


def condition_root(root: Path, campaign: str, condition: str) -> Path:
    name = "exp4-fixed-budget-8k-real10k-v1" if campaign == "exp4" else "exp5-fixed-budget-8k-v1"
    return root / "runs" / name / condition / "seed-1101"


def build_config(args, condition: str, *, output: Path) -> tuple[dict, dict]:
    source_path = args.sources[condition]
    source = read_json(source_path)
    if source.get("model") != "FNO" or int(source.get("seed", -1)) != 1101:
        raise RuntimeError(f"{condition}: source is not the frozen FNO seed-1101 config")
    if source.get("task") != "T3" or source.get("phase") != "train":
        raise RuntimeError(f"{condition}: source is not a T3 training config")
    if source.get("augmentation") != {"sign": False, "amplitude": [1.0, 1.0]}:
        raise RuntimeError(f"{condition}: augmentation contract changed")
    analysis = source.get("analysis") or {}
    if analysis.get("analysis_condition") != condition:
        raise RuntimeError(f"{condition}: analysis condition mismatch")
    spec = baseline_spec(args)
    fields = dict(COMMON_FIELDS)
    fields.update(model=args.baseline, learning_rate=spec["learning_rate"],
                  microbatch_size=spec["microbatch_size"])
    config = json.loads(json.dumps(source))
    config.update(fields)
    normalizer = args.normalizer.resolve(strict=True) if args.normalizer else Path(source["normalizer"]).resolve(strict=True)
    config.update(
        model_config=spec["model_config"],
        prepared=str(args.prepared),
        normalizer=str(normalizer),
        output=str(output),
    )
    # Keep the completed FNO campaign's 20k-indexed LR schedule. The outer
    # matched-budget protocol imposes an immutable hard stop at update 8k.
    if int(config.get("updates", -1)) != 20000:
        raise RuntimeError(f"{condition}: frozen schedule horizon is not 20k")
    inherited = {
        "source_config": str(source_path),
        "source_config_sha256": sha256(source_path),
        "analysis": source["analysis"],
        "analysis_sha256": hashlib.sha256(
            json.dumps(source["analysis"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "normalizer_in_source": source["normalizer"],
        "normalizer": str(normalizer),
        "normalizer_sha256": sha256(normalizer),
        "prepared_in_source": source["prepared"],
    }
    return config, inherited


def validate_assets(args) -> dict:
    manifest = read_json(args.subset_manifest)
    if (
        manifest.get("manifest_sha256") != EXPECTED_MANIFEST_SHA
        or manifest.get("sample_ids_sha256") != EXPECTED_IDS_SHA
        or int(manifest.get("selected_records", -1)) != 10000
        or int(manifest.get("population_records", -1)) != 34537
    ):
        raise RuntimeError("frozen REAL-10k manifest identity mismatch")
    prepared = read_json(args.prepared)
    result = {
        "prepared": str(args.prepared),
        "prepared_file_sha256": sha256(args.prepared),
        "prepared_release": prepared.get("release"),
        "real10k_manifest": str(args.subset_manifest),
        "real10k_manifest_file_sha256": sha256(args.subset_manifest),
        "real10k_manifest_sha256": manifest["manifest_sha256"],
        "selected_ids_sha256": manifest["sample_ids_sha256"],
    }
    if args.layouts is not None:
        layouts = read_json(args.layouts)
        names = tuple((layouts.get("layouts") or {}).keys())
        expected = (
            "dispersed-5101", "dispersed-5102", "dispersed-5103",
            "gap-outer", "gap-upper", "gap-inner", "gap-lower",
        )
        if len(names) != len(expected) or set(names) != set(expected):
            raise RuntimeError(f"frozen Exp6 layout IDs changed: {names}")
        result.update(
            exp6_layouts=str(args.layouts),
            exp6_layouts_sha256=sha256(args.layouts),
            exp6_layout_ids=list(names),
        )
    return result


def run_logged(command, log: Path, *, cwd: Path, env: dict) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(f"\n[{timestamp()}] {json.dumps(list(map(str, command)))}\n")
        result = subprocess.run(
            list(map(str, command)), cwd=cwd, env=env,
            stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    if result.returncode:
        raise RuntimeError(f"command exited {result.returncode}; inspect {log}")


def checkpoint_payload(path: Path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def checkpoint_update(path: Path) -> int:
    return int(checkpoint_payload(path).get("completed_updates", -1))


def preflight(args) -> None:
    condition = args.jobs[0][0]
    spec = baseline_spec(args)
    receipt_path = control_root(args) / "PREFLIGHT_RECEIPT.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "PASS":
            raise RuntimeError("existing baseline preflight did not pass")
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return
    assets = validate_assets(args)
    preflight_root = args.root / "preflight" / f"{args.campaign}-{baseline_slug(args)}-{args.instance}-formal-microbatch"
    training = preflight_root / "training"
    config, inherited = build_config(args, condition, output=training)
    config_path = preflight_root / "config.json"
    freeze_json(config_path, config)
    check = subprocess.run(
        [
            str(args.python), "-c",
            "from rdsbench.unified.models import default_model_config; "
            f"assert default_model_config({args.baseline!r}) == {spec['model_config']!r}; "
            "print('BASELINE_IMPORT_PASS')",
        ],
        cwd=args.code, env=environment(args.code, args.gpu),
        text=True, capture_output=True, check=False,
    )
    if check.returncode:
        raise RuntimeError("baseline import/config smoke failed: " + check.stderr[-2000:])
    run_logged(
        [
            args.python, "-m", "tokareconbench", "train", "--config", config_path,
            "--stop-after", "1",
        ],
        preflight_root / "formal-minibatch.log",
        cwd=args.code, env=environment(args.code, args.gpu),
    )
    history = [json.loads(line) for line in (training / "history.jsonl").read_text().splitlines() if line]
    checkpoint = checkpoint_payload(training / "last.pt")
    if (
        len(history) != 1
        or int(history[0].get("update", -1)) != 1
        or not math.isfinite(float(history[0].get("loss", float("nan"))))
        or checkpoint.get("model") != args.baseline
        or int(checkpoint.get("completed_updates", -1)) != 1
        or (training / "validation").exists()
    ):
        raise RuntimeError("formal baseline mini-batch did not satisfy the preflight contract")
    receipt = {
        "schema": "tokareconbench.analysis-baseline-preflight.v1",
        "status": "PASS",
        "protocol_id": protocol_id(args),
        "baseline": args.baseline,
        "campaign": args.campaign,
        "condition": condition,
        "gpu": args.gpu,
        "baseline_import": "PASS",
        "model_config": spec["model_config"],
        "optimizer": "AdamW",
        "hyperparameters": {**COMMON_FIELDS, "model": args.baseline,
                            "learning_rate": spec["learning_rate"],
                            "microbatch_size": spec["microbatch_size"]},
        "formal_minibatch": {
            "logical_batch": 32,
            "microbatch": spec["microbatch_size"],
            "forward_backward_updates": 1,
            "loss": history[0]["loss"],
            "oom": False,
            "checkpoint_sha256": sha256(training / "last.pt"),
        },
        "inherited_contract": inherited,
        "assets": assets,
        "created_at": timestamp(),
    }
    freeze_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def worker(args) -> None:
    root = condition_root(args.root, args.campaign, args.condition)
    training = root / "training"
    state = root / "WORKER_STATE.json"
    try:
        config, inherited = build_config(args, args.condition, output=training)
        freeze_json(root / "PROTOCOL.json", read_json(args.protocol))
        freeze_json(root / "training-config.json", config)
        freeze_json(root / "ANALYSIS_BASELINE_IDENTITY.json", {
            "schema": "tokareconbench.analysis-baseline-identity.v1",
            "protocol_id": protocol_id(args),
            "baseline": args.baseline,
            "campaign": args.campaign,
            "condition": args.condition,
            "seed": 1101,
            "inherited_fno_contract": inherited,
            "hard_stop_update": FINAL_UPDATE,
            "selection": "fixed_budget_endpoint",
            "created_at": timestamp(),
        })
        current = None
        for target in range(BOUNDARY, FINAL_UPDATE + 1, BOUNDARY):
            destination = training / "checkpoints" / f"update-{target:08d}.pt"
            if destination.exists():
                if checkpoint_update(destination) != target:
                    raise RuntimeError(f"checkpoint collision at update {target}")
                current = destination
                continue
            if target == BOUNDARY and training.exists() and any(training.iterdir()):
                raise RuntimeError("nonempty fresh training directory without immutable 1k checkpoint")
            atomic_json(state, {
                "status": "TRAINING_TO_BOUNDARY",
                "protocol_id": protocol_id(args),
                "baseline": args.baseline,
                "campaign": args.campaign,
                "condition": args.condition,
                "gpu": args.gpu,
                "pid": os.getpid(),
                "current_update": 0 if current is None else checkpoint_update(current),
                "target_update": target,
                "updated_at": timestamp(),
            })
            command = [
                args.python, "-m", "tokareconbench", "train",
                "--config", root / "training-config.json",
            ]
            if current is not None:
                command.extend(["--resume", current])
            command.extend(["--stop-after", str(target)])
            run_logged(
                command, root / "logs" / f"train-to-{target:08d}.log",
                cwd=args.code, env=environment(args.code, args.gpu),
            )
            rolling = training / "last.pt"
            if checkpoint_update(rolling) != target:
                raise RuntimeError(f"training stopped at wrong update {target}")
            checkpoint_hash = copy_immutable(rolling, destination)
            copy_immutable(training / "preprocessor.json", training / "checkpoints" / "preprocessor.json")
            if (training / "validation").exists():
                raise RuntimeError("fixed-budget worker created forbidden validation output")
            freeze_json(root / f"CHECKPOINT_{target:08d}_RECEIPT.json", {
                "schema": "tokareconbench.fixed-budget-checkpoint-receipt.v1",
                "status": "PASS",
                "protocol_id": protocol_id(args),
                "baseline": args.baseline,
                "campaign": args.campaign,
                "condition": args.condition,
                "global_update": target,
                "checkpoint": str(destination.resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "validation_executed": False,
                "created_at": timestamp(),
            })
            current = destination
        final_dir = root / "final-selected"
        final_checkpoint = final_dir / "fixed-budget-update-00008000.pt"
        final_hash = copy_immutable(current, final_checkpoint)
        copy_immutable(training / "preprocessor.json", final_dir / "preprocessor.json")
        freeze_json(final_dir / "FIXED_BUDGET_SELECTION_RECEIPT.json", {
            "schema": "tokareconbench.fixed-budget-selection-receipt.v1",
            "status": "PASS",
            "protocol_id": protocol_id(args),
            "baseline": args.baseline,
            "campaign": args.campaign,
            "condition": args.condition,
            "seed": 1101,
            "selection": "fixed_budget_endpoint",
            "selected_global_update": FINAL_UPDATE,
            "selected_checkpoint": str(final_checkpoint.resolve()),
            "selected_checkpoint_sha256": final_hash,
            "validation_used": False,
            "sim_evaluation_allowed": False,
            "created_at": timestamp(),
        })
        atomic_json(state, {
            "status": "TRAINING_COMPLETE_AWAITING_REAL10K_FIELD",
            "protocol_id": protocol_id(args),
            "baseline": args.baseline,
            "campaign": args.campaign,
            "condition": args.condition,
            "gpu": args.gpu,
            "pid": os.getpid(),
            "current_update": FINAL_UPDATE,
            "checkpoint": str(final_checkpoint.resolve()),
            "checkpoint_sha256": final_hash,
            "updated_at": timestamp(),
        })
    except BaseException as error:
        atomic_json(state, {
            "status": "FAILED", "protocol_id": protocol_id(args), "baseline": args.baseline,
            "campaign": args.campaign, "condition": args.condition, "gpu": args.gpu,
            "pid": os.getpid(), "error": type(error).__name__ + ": " + str(error),
            "traceback": traceback.format_exc(), "updated_at": timestamp(),
        })
        raise


def launch_worker(args, condition: str, gpu: int) -> int:
    command = [
        str(args.python), str(Path(__file__).resolve()),
        "--mode", "worker", "--campaign", args.campaign,
        "--baseline", args.baseline, "--instance", args.instance,
        "--root", str(args.root), "--code", str(args.code),
        "--python", str(args.python), "--protocol", str(args.protocol),
        "--prepared", str(args.prepared), "--subset-manifest", str(args.subset_manifest),
        "--condition", condition, "--gpu", str(gpu),
    ]
    if args.layouts is not None:
        command.extend(["--layouts", str(args.layouts)])
    if args.normalizer is not None:
        command.extend(["--normalizer", str(args.normalizer)])
    for name, path in args.sources.items():
        command.extend(["--source-config", f"{name}={path}"])
    log = args.root / "logs" / f"{args.campaign}-{baseline_slug(args)}-{condition}-launcher.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    stream = log.open("a", encoding="utf-8", buffering=1)
    process = subprocess.Popen(
        command, stdout=stream, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True,
    )
    stream.close()
    return process.pid


def supervisor(args) -> None:
    control = control_root(args)
    state = control / "SUPERVISOR_STATE.json"
    lock = control / "SUPERVISOR.lock"
    control.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, (str(os.getpid()) + "\n").encode())
    os.close(descriptor)
    try:
        assets = validate_assets(args)
        jobs = [
            {"condition": condition, "gpu": gpu, "pid": launch_worker(args, condition, gpu)}
            for condition, gpu in args.jobs
        ]
        while True:
            states = {}
            for job in jobs:
                path = condition_root(args.root, args.campaign, job["condition"]) / "WORKER_STATE.json"
                worker_state = read_json(path) if path.exists() else {"status": "STARTING"}
                try:
                    os.kill(job["pid"], 0)
                except ProcessLookupError:
                    if worker_state.get("status") not in ("TRAINING_COMPLETE_AWAITING_REAL10K_FIELD", "FAILED"):
                        worker_state = {**worker_state, "status": "FAILED", "error": "worker exited without terminal state"}
                states[job["condition"]] = worker_state
            status = "RUNNING_FIXED_BUDGET_TRAINING"
            if any(row.get("status") == "FAILED" for row in states.values()):
                status = "FAILED"
            elif all(row.get("status") == "TRAINING_COMPLETE_AWAITING_REAL10K_FIELD" for row in states.values()):
                status = "TRAINING_COMPLETE_AWAITING_REAL10K_FIELD"
            atomic_json(state, {
                "status": status, "protocol_id": protocol_id(args), "baseline": args.baseline,
                "campaign": args.campaign, "pid": os.getpid(), "jobs": jobs,
                "workers": states, "assets": assets, "updated_at": timestamp(),
            })
            if status != "RUNNING_FIXED_BUDGET_TRAINING":
                return
            time.sleep(60)
    finally:
        lock.unlink(missing_ok=True)


def checkpoint_watcher(args) -> None:
    state = control_root(args) / "CHECKPOINT_1K_WATCHER_STATE.json"
    expected = {condition for condition, _ in args.jobs}
    pending = set(expected)
    while pending:
        for condition in list(pending):
            root = condition_root(args.root, args.campaign, condition)
            checkpoint = root / "training" / "checkpoints" / "update-00001000.pt"
            if not checkpoint.exists():
                continue
            if checkpoint_update(checkpoint) != 1000:
                raise RuntimeError(f"{condition}: invalid 1k checkpoint")
            if (root / "training" / "validation").exists():
                raise RuntimeError(f"{condition}: unexpected validation directory")
            pending.remove(condition)
        atomic_json(state, {
            "status": "COMPLETE" if not pending else "WAITING",
            "protocol_id": protocol_id(args), "baseline": args.baseline, "campaign": args.campaign,
            "pid": os.getpid(), "pending": sorted(pending),
            "confirmed": sorted(expected - pending),
            "validation_evaluator": False, "updated_at": timestamp(),
        })
        if pending:
            time.sleep(60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "supervisor", "worker", "checkpoint-watcher"), required=True)
    parser.add_argument("--campaign", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--baseline", choices=tuple(BASELINES), required=True)
    parser.add_argument("--instance", default="default")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--layouts", type=Path)
    parser.add_argument("--source-config", action="append", default=[])
    parser.add_argument("--job", action="append", default=[])
    parser.add_argument("--condition")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    for name in ("root", "code", "python", "protocol", "prepared", "subset_manifest"):
        setattr(args, name, getattr(args, name).resolve())
    if args.layouts is not None:
        args.layouts = args.layouts.resolve(strict=True)
    args.protocol = args.protocol.resolve(strict=True)
    args.prepared = args.prepared.resolve(strict=True)
    args.subset_manifest = args.subset_manifest.resolve(strict=True)
    args.sources = parse_sources(args.source_config)
    if args.job:
        jobs = []
        for value in args.job:
            condition, separator, gpu = value.partition("=")
            if not separator or condition not in CONDITIONS[args.campaign]:
                parser.error(f"invalid job mapping: {value}")
            jobs.append((condition, int(gpu)))
        if len({condition for condition, _ in jobs}) != len(jobs):
            parser.error("duplicate condition in --job")
        args.jobs = jobs
    else:
        args.jobs = [(condition, gpu) for gpu, condition in enumerate(CONDITIONS[args.campaign])]
    missing = set(CONDITIONS[args.campaign]) - set(args.sources)
    if missing:
        parser.error(f"missing source configs: {sorted(missing)}")
    if args.mode == "preflight":
        preflight(args)
    elif args.mode == "supervisor":
        supervisor(args)
    elif args.mode == "checkpoint-watcher":
        checkpoint_watcher(args)
    else:
        if args.condition not in CONDITIONS[args.campaign]:
            parser.error("worker requires a valid condition")
        worker(args)


if __name__ == "__main__":
    main()
