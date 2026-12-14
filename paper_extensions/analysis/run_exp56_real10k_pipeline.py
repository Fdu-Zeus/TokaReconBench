#!/usr/bin/env python3
"""Detached REAL-10k Field/cache/EXL-v3 pipelines for Exp5 and Exp6."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import uuid


EXP5_CONDITIONS = (
    "full", "minus-flux", "minus-mpt", "minus-mpn", "minus-coil-current"
)


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"immutable JSON collision: {path}")
        return
    atomic_json(path, value)


def env(code, gpu=None, geometry_dir=None, gnot_reference=None):
    result = os.environ.copy()
    roots = [str(code / "src")]
    if geometry_dir is not None:
        roots.insert(0, str(geometry_dir))
    result.update(
        PYTHONPATH=os.pathsep.join(roots),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1" if geometry_dir else "6",
        MKL_NUM_THREADS="1" if geometry_dir else "6",
    )
    if gpu is not None:
        result["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if gnot_reference is not None:
        result["TOKARECON_GNOT_REFERENCE"] = str(gnot_reference)
    return result


def run(command, log, *, cwd, environment):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(f"\n[{timestamp()}] {json.dumps(list(map(str, command)))}\n")
        result = subprocess.run(list(map(str, command)), cwd=cwd, env=environment,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"command exited {result.returncode}; inspect {log}")


def exp5_root(root, condition):
    return root / "runs" / "exp5-fixed-budget-8k-v1" / condition / "seed-1101"


def exp6_root(root, condition):
    return root / "runs" / "exp6-full8k-real10k-v1" / condition / "seed-1101"


def pipeline_worker(args):
    run_root = (exp5_root(args.root, args.condition) if args.campaign == "exp5"
                else exp6_root(args.root, args.condition))
    state = run_root / "EVALUATION_STATE.json"
    output = run_root / "evaluation" / "REAL-10k"
    field = output / "field"
    geometry = output / "geometry-v3"
    checkpoint = args.checkpoint.resolve(strict=True)
    log = run_root / "logs" / "real10k-pipeline.log"
    try:
        atomic_json(state, {"status": "RUNNING_REAL10K_FIELD_CACHE", "pid": os.getpid(),
                            "gpu": args.gpu, "checkpoint": str(checkpoint),
                            "condition": args.condition, "updated_at": timestamp()})
        command = [args.python, args.tool_root / "run_real10k_field_cache.py",
                   "--checkpoint", checkpoint, "--prepared", args.prepared,
                   "--subset-manifest", args.subset_manifest, "--output", field,
                   "--condition", args.condition, "--device", "cuda:0"]
        if args.evaluation_analysis:
            command.extend(["--evaluation-analysis", args.evaluation_analysis])
        run(command, log, cwd=args.code,
            environment=env(args.code, args.gpu, gnot_reference=args.gnot_reference))
        atomic_json(state, {"status": "RUNNING_CACHED_EXL_GEOMETRY_V3", "pid": os.getpid(),
                            "gpu": args.gpu, "checkpoint": str(checkpoint),
                            "condition": args.condition, "updated_at": timestamp()})
        run([
            args.python, args.tool_root / "run_cached_geometry_v3.py",
            "--field-output", field, "--prepared", args.prepared,
            "--subset-manifest", args.subset_manifest,
            "--reference-store", args.reference_store,
            "--reference-store-sha256", args.reference_store_sha256,
            "--qualification-gate", args.qualification_gate,
            "--frozen-config", args.frozen_config,
            "--frozen-config-sha256", args.frozen_config_sha256,
            "--frozen-protocol-sha256", args.frozen_protocol_sha256,
            "--output", geometry, "--workers", "4",
        ], log, cwd=args.geometry_dir,
            environment=env(args.code, geometry_dir=args.geometry_dir))
        atomic_json(state, {"status": "COMPLETE", "pid": os.getpid(), "gpu": args.gpu,
                            "checkpoint": str(checkpoint), "condition": args.condition,
                            "field_receipt": str(field / "REAL10K_FIELD_CACHE_RECEIPT.json"),
                            "geometry_receipt": str(geometry / "REAL10K_GEOMETRY_V3_RECEIPT.json"),
                            "updated_at": timestamp()})
    except BaseException as error:
        atomic_json(state, {"status": "FAILED", "pid": os.getpid(), "gpu": args.gpu,
                            "condition": args.condition,
                            "error": type(error).__name__ + ": " + str(error),
                            "traceback": traceback.format_exc(), "updated_at": timestamp()})
        raise


def worker_command(args, campaign, condition, gpu, checkpoint, analysis=None):
    command = [str(args.python), str(Path(__file__).resolve()), "--mode", "worker",
               "--campaign", campaign, "--condition", condition, "--gpu", str(gpu),
               "--checkpoint", str(checkpoint), "--root", str(args.root),
               "--code", str(args.code), "--python", str(args.python),
               "--tool-root", str(args.tool_root), "--prepared", str(args.prepared),
               "--subset-manifest", str(args.subset_manifest),
               "--geometry-dir", str(args.geometry_dir),
               "--reference-store", str(args.reference_store),
               "--reference-store-sha256", args.reference_store_sha256,
               "--qualification-gate", str(args.qualification_gate),
               "--frozen-config", str(args.frozen_config),
               "--frozen-config-sha256", args.frozen_config_sha256,
               "--frozen-protocol-sha256", args.frozen_protocol_sha256]
    if args.gnot_reference is not None:
        command.extend(["--gnot-reference", str(args.gnot_reference)])
    if analysis:
        command.extend(["--evaluation-analysis", str(analysis)])
    return command


def launch(command, log):
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    stream = Path(log).open("a", encoding="utf-8", buffering=1)
    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                               start_new_session=True, close_fds=True)
    stream.close()
    return process.pid


def supervise(args):
    campaign = args.campaign
    control = args.root / "control" / ("exp5-fixed-budget-8k-v1" if campaign == "exp5"
                                        else "exp6-full8k-real10k-v1")
    state = control / ("EXP5_REAL10K_PIPELINE_STATE.json" if campaign == "exp5"
                       else "EXP6_REAL10K_PIPELINE_STATE.json")
    if state.exists():
        previous = read_json(state)
        if previous.get("status") == "COMPLETE":
            print(json.dumps(previous, indent=2, sort_keys=True))
            return
        previous_pid = int(previous.get("pid", -1))
        if previous_pid > 1:
            try:
                os.kill(previous_pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f"{campaign} REAL-10k supervisor already alive: {previous_pid}")
    jobs = []
    if campaign == "exp5":
        pending = list(EXP5_CONDITIONS)
        while pending:
            for condition in list(pending):
                checkpoint = exp5_root(args.root, condition) / "final-selected" / "fixed-budget-update-00008000.pt"
                if not checkpoint.is_file():
                    continue
                gpu = args.exp5_gpu_offset + EXP5_CONDITIONS.index(condition)
                command = worker_command(args, campaign, condition, gpu, checkpoint)
                pid = launch(command, args.root / "logs" / f"exp5-real10k-{condition}.log")
                jobs.append({"condition": condition, "gpu": gpu, "pid": pid})
                pending.remove(condition)
            atomic_json(state, {"status": "WAITING_FOR_8K_OR_RUNNING", "pid": os.getpid(),
                                "pending": pending, "jobs": jobs, "updated_at": timestamp()})
            if pending:
                time.sleep(60)
    else:
        dependency = exp5_root(args.root, "full") / "evaluation" / "REAL-10k" / "EXL_GEOMETRY_V3_COMPLETE.json"
        while not dependency.is_file():
            atomic_json(state, {"status": "WAITING_FOR_EXP5_FULL_8K_REAL10K_FIELD_GEOMETRY_V3",
                                "pid": os.getpid(), "dependency": str(dependency),
                                "updated_at": timestamp()})
            time.sleep(60)
        layouts_path = args.root / "manifests" / "exp6-probe-layouts.json"
        layouts = read_json(layouts_path)["layouts"]
        full_checkpoint = exp5_root(args.root, "full") / "final-selected" / "fixed-budget-update-00008000.pt"
        pending = list(layouts.items())
        gpu_pool = [int(value) for value in args.exp6_gpus.split(",")]
        if not gpu_pool or len(set(gpu_pool)) != len(gpu_pool):
            raise ValueError("--exp6-gpus must contain unique comma-separated GPU IDs")
        active = {}
        completed = []
        while pending or active:
            for gpu in gpu_pool:
                if gpu in active or not pending:
                    continue
                condition, layout = pending.pop(0)
                analysis = exp6_root(args.root, condition) / "evaluation-analysis.json"
                freeze_json(analysis, {"experiment": "exp6", "condition": "clean",
                    "analysis_condition": condition, "layout_manifest": str(layouts_path.resolve()),
                    "layout_id": condition, "masked_channel_ids": layout["masked_channel_ids"]})
                command = worker_command(args, campaign, condition, gpu, full_checkpoint, analysis)
                pid = launch(command, args.root / "logs" / f"exp6-real10k-{condition}.log")
                job = {"condition": condition, "gpu": gpu, "pid": pid}
                jobs.append(job)
                active[gpu] = job
            statuses = {}
            for gpu, job in list(active.items()):
                path = exp6_root(args.root, job["condition"]) / "EVALUATION_STATE.json"
                row = read_json(path) if path.exists() else {"status": "STARTING"}
                statuses[job["condition"]] = row
                if row.get("status") in ("COMPLETE", "FAILED"):
                    completed.append(row)
                    del active[gpu]
            atomic_json(state, {"status": "RUNNING", "pid": os.getpid(),
                                "pending": [condition for condition, _ in pending],
                                "active": list(active.values()), "jobs": jobs,
                                "workers": statuses, "updated_at": timestamp()})
            if pending or active:
                time.sleep(60)
        final = "COMPLETE" if all(row["status"] == "COMPLETE" for row in completed) else "FAILED"
        atomic_json(state, {"status": final, "pid": os.getpid(), "jobs": jobs,
                            "updated_at": timestamp()})
        return
    while True:
        statuses = {}
        for job in jobs:
            root = exp5_root(args.root, job["condition"]) if campaign == "exp5" else exp6_root(args.root, job["condition"])
            path = root / "EVALUATION_STATE.json"
            statuses[job["condition"]] = read_json(path) if path.exists() else {"status": "STARTING"}
        if all(row.get("status") in ("COMPLETE", "FAILED") for row in statuses.values()):
            final = "COMPLETE" if all(row["status"] == "COMPLETE" for row in statuses.values()) else "FAILED"
            atomic_json(state, {"status": final, "pid": os.getpid(), "jobs": jobs,
                                "workers": statuses, "updated_at": timestamp()})
            return
        atomic_json(state, {"status": "RUNNING", "pid": os.getpid(), "jobs": jobs,
                            "workers": statuses, "updated_at": timestamp()})
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("supervisor", "worker"), required=True)
    parser.add_argument("--campaign", choices=("exp5", "exp6"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--tool-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--geometry-dir", type=Path, required=True)
    parser.add_argument("--reference-store", type=Path, required=True)
    parser.add_argument("--reference-store-sha256", required=True)
    parser.add_argument("--qualification-gate", type=Path, required=True)
    parser.add_argument("--frozen-config", type=Path, required=True)
    parser.add_argument("--frozen-config-sha256", required=True)
    parser.add_argument("--frozen-protocol-sha256", required=True)
    parser.add_argument("--gnot-reference", type=Path)
    parser.add_argument("--exp5-gpu-offset", type=int, default=0)
    parser.add_argument("--exp6-gpus", default="0,1,2,3,4,5,6")
    parser.add_argument("--condition")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evaluation-analysis", type=Path)
    args = parser.parse_args()
    for name in ("root", "code", "python", "tool_root", "prepared", "subset_manifest",
                 "geometry_dir", "reference_store", "qualification_gate", "frozen_config"):
        setattr(args, name, getattr(args, name).resolve())
    if args.gnot_reference is not None:
        args.gnot_reference = args.gnot_reference.resolve(strict=True)
    if args.mode == "worker":
        if args.condition is None or args.gpu is None or args.checkpoint is None:
            parser.error("worker requires condition, gpu and checkpoint")
        pipeline_worker(args)
    else:
        supervise(args)


if __name__ == "__main__":
    main()
