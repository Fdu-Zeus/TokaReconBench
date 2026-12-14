#!/usr/bin/env python3
"""Run one SHA-gated full T1 geometry protocol v3 evaluation."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import torch

from protocol import EXTRACTOR_ID, PATCH_ID, PROTOCOL_ID, sha256, topology_v2_summary


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def selected_row(plan: dict, baseline: str) -> dict:
    snapshot = read_json(Path(plan["registry_snapshot"]).resolve(strict=True))
    matches = [row for row in snapshot["rows"]
               if row["task"] == plan["task"] and row["baseline"] == baseline]
    if len(matches) != 1 or matches[0].get("status") != "SELECTED":
        raise RuntimeError(f"{baseline} does not have one selected registry row")
    row = matches[0]
    checkpoint = Path(row["checkpoint_path"]).resolve(strict=True)
    if sha256(checkpoint) != row["checkpoint_sha256"]:
        raise RuntimeError("selected checkpoint SHA mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if int(payload["completed_updates"]) != int(row["selected_step"]):
        raise RuntimeError("selected checkpoint step mismatch")
    receipt_path = row.get("field_receipt_path")
    if not receipt_path:
        raise RuntimeError("selected row lacks formal field receipt")
    field = read_json(Path(receipt_path).resolve(strict=True))
    if field.get("checkpoint_sha256") != row["checkpoint_sha256"]:
        raise RuntimeError("selected SHA != field SHA")
    return row


def endpoint(value: dict, total: int) -> dict:
    counts = value.get("counts", {})
    passed, failed = int(counts.get("PASS", 0)), int(counts.get("FAIL", 0))
    excluded = int(counts.get("EXCLUDED", 0)) + int(counts.get("NOT_REQUESTED", 0))
    metric = value.get("conditional_success_group_macro", value.get("value"))
    return {"metric": metric, "total": total, "eligible": passed + failed,
            "success": passed, "failed": failed, "ineligible": excluded,
            "endpoint_status": value.get("status")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--reference-store", required=True)
    parser.add_argument("--reference-store-sha256", required=True)
    parser.add_argument("--qualification-gate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-records", required=True, type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be 1..4")

    patch_root = Path(__file__).resolve().parent
    implementation_sha = sha256(patch_root / "protocol.py")
    store = Path(args.reference_store).resolve(strict=True)
    if sha256(store) != args.reference_store_sha256:
        raise RuntimeError("reference sidecar SHA mismatch")
    gate_path = Path(args.qualification_gate).resolve(strict=True)
    gate = read_json(gate_path)
    if (gate.get("status") != "PASS"
            or gate.get("protocol") != PROTOCOL_ID
            or gate.get("extractor") != EXTRACTOR_ID
            or gate.get("implementation_sha256") != implementation_sha
            or gate.get("sidecar_sha256") != args.reference_store_sha256
            or int(gate.get("population_records", -1)) != args.expected_records):
        raise RuntimeError("T1 geometry v3 qualification gate mismatch")

    plan_path = Path(args.plan).resolve(strict=True)
    plan = read_json(plan_path)
    if plan.get("task") != "T1":
        raise RuntimeError("v3 runner is T1-only")
    jobs = [job for job in plan["jobs"] if job["baseline"] == args.baseline]
    if not jobs:
        raise RuntimeError("baseline absent from evaluation plan")
    job = next((value for value in jobs if not value.get("preflight_only")), jobs[0])
    row = selected_row(plan, args.baseline)
    prepared = Path(plan["prepared"]).resolve(strict=True)
    if sha256(prepared) != plan["prepared_sha256"]:
        raise RuntimeError("prepared manifest SHA mismatch")
    wall = Path(plan["geometry_wall_source"]).resolve(strict=True)
    if sha256(wall) != plan["geometry_wall_sha256"]:
        raise RuntimeError("T1 wall SHA mismatch")

    output = Path(args.output).resolve()
    receipt_name = "GEOMETRY_EVALUATION_V3_RECEIPT.json"
    if output.exists():
        prior_path = output / receipt_name
        if not prior_path.is_file():
            raise RuntimeError("nonempty/conflicting geometry v3 output")
        prior = read_json(prior_path)
        if (prior.get("checkpoint_sha256") != row["checkpoint_sha256"]
                or prior.get("reference_store_sha256") != args.reference_store_sha256
                or prior.get("implementation_sha256") != implementation_sha
                or int(prior.get("total_samples", -1)) != args.expected_records):
            raise RuntimeError("existing geometry v3 receipt conflicts")
        print(json.dumps(prior, sort_keys=True), flush=True)
        return
    working = output.with_name(output.name + ".tmp-" + uuid.uuid4().hex)

    command = [
        plan["python"], "-m", "tokareconbench", "evaluate",
        "--checkpoint", row["checkpoint_path"], "--output", str(working),
        "--device", args.device, "--prepared", str(prepared),
        "--microbatch-size", str(job.get("eval_microbatch_size", 16)),
        "--cpu-threads", str(job.get("cpu_threads", 4)),
        "--prefetch-batches", "1", "--split", "test", "--geometry",
        "--metric-workers", str(args.workers), "--metric-executor", "process",
        "--progress-every", str(job.get("progress_every", 500)),
    ]
    if plan.get("domain"):
        command.extend(["--domain", plan["domain"]])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(patch_root), str(Path(plan["code_root"]) / "src")))
    environment["PYTHONUNBUFFERED"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    environment["TOKARECONBENCH_GEOMETRY_PROTOCOL"] = PROTOCOL_ID
    environment["TOKARECONBENCH_GEOMETRY_V2_REFERENCE_STORE"] = str(store)
    environment["TOKARECONBENCH_GEOMETRY_V2_REFERENCE_SHA256"] = args.reference_store_sha256
    environment["TOKARECONBENCH_GEOMETRY_V2_REFERENCE_MODE"] = "cache"
    environment["TOKARECONBENCH_GEOMETRY_WALL_SOURCE"] = str(wall)
    environment["TOKARECONBENCH_GEOMETRY_WALL_SHA256"] = plan["geometry_wall_sha256"]

    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_name(output.name + ".log")
    started = time.monotonic()
    with log.open("x", encoding="utf-8", buffering=1) as stream:
        stream.write("[" + timestamp() + "] " + json.dumps(command) + "\n")
        result = subprocess.run(command, cwd=plan["code_root"], env=environment,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    elapsed = time.monotonic() - started
    if result.returncode:
        raise RuntimeError(f"geometry v3 evaluator failed; inspect {log}")
    metrics_path = working / "metrics.json"
    records_path = working / "records.jsonl"
    metrics = read_json(metrics_path)
    if metrics.get("status") != "PASS" or int(metrics.get("records", -1)) != args.expected_records:
        raise RuntimeError("geometry v3 result population contract failed")
    context = metrics.get("context", {})
    if (context.get("task") != "T1" or context.get("model") != args.baseline
            or int(context.get("completed_updates", -1)) != int(row["selected_step"])):
        raise RuntimeError("geometry v3 context/checkpoint identity mismatch")
    topology = topology_v2_summary(records_path)
    geometry = metrics["geometry"]
    receipt = {
        "schema": "tokareconbench.geometry-evaluation-receipt.v3",
        "status": "PASS", "created_at": timestamp(),
        "evaluation": "geometry_v3", "task": "T1", "baseline": args.baseline,
        "training_extent": row.get("training_extent"),
        "selected_step": row["selected_step"],
        "selected_checkpoint_path": row["checkpoint_path"],
        "checkpoint_sha256": row["checkpoint_sha256"],
        "field_checkpoint_sha256": row["checkpoint_sha256"],
        "geometry_checkpoint_sha256": row["checkpoint_sha256"],
        "reference_protocol": PROTOCOL_ID, "patch_id": PATCH_ID,
        "extractor": EXTRACTOR_ID,
        "implementation_path": str(patch_root / "protocol.py"),
        "implementation_sha256": implementation_sha,
        "qualification_gate_path": str(gate_path),
        "qualification_gate_sha256": sha256(gate_path),
        "reference_store_path": str(store),
        "reference_store_sha256": args.reference_store_sha256,
        "prepared_path": str(prepared), "prepared_sha256": plan["prepared_sha256"],
        "test_ids_sha256": metrics.get("test_ids_sha256"),
        "total_samples": args.expected_records,
        "runtime_seconds": elapsed, "metric_workers": args.workers,
        "lcfs_hd95": endpoint(geometry["lcfs_hd95_m"], args.expected_records),
        "magnetic_axis_error": endpoint(geometry["axis_error_m"], args.expected_records),
        "x_point_error": endpoint(geometry["x_error_m"], args.expected_records),
        "topology_v2": topology,
        "metrics_path": str(output / "metrics.json"), "metrics_sha256": sha256(metrics_path),
        "records_path": str(output / "records.jsonl"), "records_sha256": sha256(records_path),
        "log_path": str(log), "output_path": str(output),
    }
    atomic_json(working / receipt_name, receipt)
    os.replace(working, output)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

