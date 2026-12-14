#!/usr/bin/env python3
"""Qualify the T1 v3 prediction extractor on frozen true-psi test records."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import uuid

import numpy as np
import pyarrow.parquet as pq


MIN_COVERAGE = 0.98
MIN_DIVERTED_RECALL = 0.98
MIN_LIMITER_RECALL = 0.98
MIN_BALANCED_ACCURACY = 0.98
MIN_XPOINT_SUCCESS_RATE = 0.98
MAX_XPOINT_P95_M = 0.20


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def selected_rows(sidecar: Path, limit_per_class: int | None):
    with sqlite3.connect(sidecar) as connection:
        if limit_per_class is None:
            rows = connection.execute(
                "SELECT sample_id,is_diverted,xpoint_r,xpoint_z,source_file,source_row "
                "FROM t1_reference ORDER BY source_file,source_row"
            ).fetchall()
        else:
            rows = []
            for label in (1, 0):
                rows.extend(connection.execute(
                    "SELECT sample_id,is_diverted,xpoint_r,xpoint_z,source_file,source_row "
                    "FROM t1_reference WHERE is_diverted=? "
                    "ORDER BY CAST(SUBSTR(sample_id,6) AS INTEGER) LIMIT ?",
                    (label, limit_per_class),
                ).fetchall())
    return rows


def audit_source_file(args):
    source_file, wanted, raw_root, r, z, wall, protocol_root, code_root = args
    sys.path.insert(0, protocol_root)
    sys.path.insert(1, str(Path(code_root) / "src"))
    from protocol import extract_geometry_v3
    from tokareconbench import metrics as backend

    wanted_by_row = {int(row[5]): row for row in wanted}
    parquet = Path(raw_root) / f"train-{source_file:05d}-of-00012.parquet"
    records = []
    offset = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=128, columns=["flux"]):
        stop = offset + batch.num_rows
        for source_row in sorted(index for index in wanted_by_row if offset <= index < stop):
            sample_id, is_diverted, xpoint_r, xpoint_z, _, _ = wanted_by_row[source_row]
            psi = np.asarray(batch.column(0)[source_row - offset].as_py(), dtype=float)
            geometry = extract_geometry_v3(psi, r, z, wall)
            topology, contract_status, xpoint_count = backend._topology_contract(geometry)
            truth = "diverted" if bool(is_diverted) else "limiter"
            extracted = contract_status == "ok"
            topology_correct = extracted and topology == truth
            xpoint_distance = None
            xpoint_success = False
            if bool(is_diverted) and topology_correct and xpoint_count == 1:
                point = np.asarray(geometry["xpoints"][0], dtype=float)
                xpoint_distance = float(np.linalg.norm(
                    point - np.asarray([xpoint_r, xpoint_z], dtype=float)))
                xpoint_success = math.isfinite(xpoint_distance)
            records.append({
                "sample_id": sample_id,
                "truth": truth,
                "prediction_status": geometry.get("status"),
                "prediction_topology": topology,
                "prediction_contract_status": contract_status,
                "prediction_xpoint_count": xpoint_count,
                "extracted": extracted,
                "topology_correct": topology_correct,
                "xpoint_success": xpoint_success,
                "xpoint_distance_m": xpoint_distance,
                "critical_points": geometry.get("critical_points"),
                "eligible_saddles": geometry.get("eligible_saddles"),
            })
        offset = stop
    if len(records) != len(wanted):
        raise RuntimeError(f"source file {source_file} row count mismatch")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--sidecar-sha256", required=True)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--wall", required=True, type=Path)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit-per-class", type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be 1..8")
    if sha256(args.sidecar) != args.sidecar_sha256:
        raise RuntimeError("sidecar SHA mismatch")
    if args.output.exists():
        raise RuntimeError("qualification output already exists")

    protocol_root = str(Path(__file__).resolve().parent)
    sys.path.insert(0, protocol_root)
    sys.path.insert(1, str(args.code_root / "src"))
    from protocol import EXTRACTOR_ID, PROTOCOL_ID

    grid = json.loads(args.grid.read_text(encoding="utf-8"))
    wall_json = json.loads(args.wall.read_text(encoding="utf-8"))
    r = np.asarray(grid["r"], dtype=float)[0]
    z = np.asarray(grid["z"], dtype=float)[:, 0]
    wall = np.column_stack((wall_json["r"], wall_json["z"]))
    rows = selected_rows(args.sidecar, args.limit_per_class)
    by_file = {}
    for row in rows:
        by_file.setdefault(int(row[4]), []).append(row)
    tasks = [
        (source_file, wanted, str(args.raw_root), r, z, wall,
         protocol_root, str(args.code_root))
        for source_file, wanted in sorted(by_file.items())
    ]

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(audit_source_file, task) for task in tasks]
        for future in as_completed(futures):
            records.extend(future.result())
    records.sort(key=lambda row: int(row["sample_id"].split(":")[1]))
    if len(records) != len(rows):
        raise RuntimeError("qualification population mismatch")

    truth_counts = Counter(row["truth"] for row in records)
    status_counts = Counter(str(row["prediction_status"]) for row in records)
    topology_counts = Counter(str(row["prediction_topology"]) for row in records)
    confusion = {truth: Counter() for truth in ("diverted", "limiter")}
    for row in records:
        prediction = (row["prediction_topology"] if row["extracted"] else "unextracted")
        confusion[row["truth"]][str(prediction)] += 1

    extracted = sum(row["extracted"] for row in records)
    diverted_correct = sum(row["truth"] == "diverted" and row["topology_correct"] for row in records)
    limiter_correct = sum(row["truth"] == "limiter" and row["topology_correct"] for row in records)
    extracted_truth_counts = Counter(
        row["truth"] for row in records if row["extracted"]
    )
    diverted_recall = diverted_correct / extracted_truth_counts["diverted"]
    limiter_recall = limiter_correct / extracted_truth_counts["limiter"]
    diverted_end_to_end_recall = diverted_correct / truth_counts["diverted"]
    limiter_end_to_end_recall = limiter_correct / truth_counts["limiter"]
    coverage = extracted / len(records)
    balanced_accuracy = (diverted_recall + limiter_recall) / 2
    xpoint_success = sum(row["truth"] == "diverted" and row["xpoint_success"] for row in records)
    xpoint_success_rate = xpoint_success / truth_counts["diverted"]
    xpoint_distances = np.asarray([
        row["xpoint_distance_m"] for row in records
        if row["xpoint_distance_m"] is not None
    ], dtype=float)
    xpoint_p95 = float(np.percentile(xpoint_distances, 95)) if xpoint_distances.size else None
    gates = {
        "coverage": coverage >= MIN_COVERAGE,
        "diverted_recall": diverted_recall >= MIN_DIVERTED_RECALL,
        "limiter_recall": limiter_recall >= MIN_LIMITER_RECALL,
        "balanced_accuracy": balanced_accuracy >= MIN_BALANCED_ACCURACY,
        "xpoint_success_rate": xpoint_success_rate >= MIN_XPOINT_SUCCESS_RATE,
        "xpoint_p95_m": xpoint_p95 is not None and xpoint_p95 <= MAX_XPOINT_P95_M,
    }
    passed = all(gates.values())

    args.output.mkdir(parents=True, exist_ok=False)
    records_path = args.output / "qualification_records.jsonl"
    with records_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    receipt = {
        "schema": "tokareconbench.t1-geometry-protocol-qualification.v3",
        "status": "PASS" if passed else "FAIL",
        "created_at": timestamp(),
        "protocol": PROTOCOL_ID,
        "extractor": EXTRACTOR_ID,
        "implementation_path": str(Path(__file__).resolve().parent / "protocol.py"),
        "implementation_sha256": sha256(Path(__file__).resolve().parent / "protocol.py"),
        "population": "frozen_t1_test_true_psi" if args.limit_per_class is None else "fixed_class_preflight",
        "records": len(records),
        "truth_counts": dict(truth_counts),
        "extracted_truth_counts": dict(extracted_truth_counts),
        "prediction_status": dict(status_counts),
        "prediction_topology": dict(topology_counts),
        "confusion": {key: dict(value) for key, value in confusion.items()},
        "coverage": coverage,
        "diverted_recall": diverted_recall,
        "limiter_recall": limiter_recall,
        "balanced_accuracy": balanced_accuracy,
        "diverted_end_to_end_recall": diverted_end_to_end_recall,
        "limiter_end_to_end_recall": limiter_end_to_end_recall,
        "xpoint_success": xpoint_success,
        "xpoint_eligible": truth_counts["diverted"],
        "xpoint_success_rate": xpoint_success_rate,
        "xpoint_distance_m": {
            "mean": float(xpoint_distances.mean()) if xpoint_distances.size else None,
            "median": float(np.median(xpoint_distances)) if xpoint_distances.size else None,
            "p95": xpoint_p95,
            "max": float(xpoint_distances.max()) if xpoint_distances.size else None,
        },
        "thresholds": {
            "recall_scope": "conditional_on_successful_extraction",
            "min_coverage": MIN_COVERAGE,
            "min_diverted_recall": MIN_DIVERTED_RECALL,
            "min_limiter_recall": MIN_LIMITER_RECALL,
            "min_balanced_accuracy": MIN_BALANCED_ACCURACY,
            "min_xpoint_success_rate": MIN_XPOINT_SUCCESS_RATE,
            "max_xpoint_p95_m": MAX_XPOINT_P95_M,
        },
        "gates": gates,
        "sidecar_path": str(args.sidecar.resolve()),
        "sidecar_sha256": args.sidecar_sha256,
        "grid_path": str(args.grid.resolve()),
        "grid_sha256": sha256(args.grid),
        "wall_path": str(args.wall.resolve()),
        "wall_sha256": sha256(args.wall),
        "records_path": str(records_path),
        "records_sha256": sha256(records_path),
        "prediction_sidecar_access": "FORBIDDEN_AND_NOT_USED",
    }
    atomic_json(args.output / "QUALIFICATION_RECEIPT.json", receipt)
    if passed:
        atomic_json(args.output / "T1_GEOMETRY_PROTOCOL_V3_QUALIFICATION_PASS", {
            "schema": "tokareconbench.t1-geometry-protocol-qualification-gate.v3",
            "status": "PASS",
            "protocol": PROTOCOL_ID,
            "extractor": EXTRACTOR_ID,
            "population_records": len(records),
            "implementation_sha256": receipt["implementation_sha256"],
            "sidecar_sha256": args.sidecar_sha256,
            "receipt_sha256": sha256(args.output / "QUALIFICATION_RECEIPT.json"),
        })
    print(json.dumps(receipt, sort_keys=True), flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
