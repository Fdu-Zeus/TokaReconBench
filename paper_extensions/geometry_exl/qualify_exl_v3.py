#!/usr/bin/env python3
"""Qualify the frozen EXL geometry v3 prediction extractor on reference psi."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
import uuid

import numpy as np


EXPECTED = {
    "T2": {"domain": "SIM", "total": 60331, "axis": 60331,
           "lcfs": 33771, "topology": 33771, "xpoint": 295,
           "preflight_diverted": 50, "preflight_limiter": 50},
    "T3": {"domain": "REAL", "total": 34537, "axis": 34537,
           "lcfs": 30175, "topology": 30175, "xpoint": 64,
           "preflight_diverted": 64, "preflight_limiter": 64},
}
THRESHOLDS = {
    "min_axis_success_rate": 0.98,
    "max_axis_error_p95_m": 0.20,
    "min_lcfs_extraction_rate": 0.98,
    "max_lcfs_hd95_p95_m": 0.20,
    "min_diverted_recall": 0.98,
    "min_limiter_recall": 0.98,
    "min_conditional_balanced_accuracy": 0.98,
    "min_end_to_end_balanced_accuracy": 0.98,
    "min_xpoint_success_rate": 0.98,
    "max_xpoint_error_p95_m": 0.20,
}
CONTROL_COUNT = 25
_BACKEND = None
_EXTRACTOR = None
_FROZEN_CONFIG = None


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def canonical_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, default=json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False, default=json_default) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def init_worker(code_root: str, protocol_dir: str, config_path: str) -> None:
    global _BACKEND, _EXTRACTOR, _FROZEN_CONFIG
    sys.path.insert(0, str(Path(code_root) / "src"))
    sys.path.insert(0, protocol_dir)
    from tokareconbench import metrics
    from protocol import extract_geometry_v3, load_config
    _BACKEND = metrics
    _EXTRACTOR = extract_geometry_v3
    _FROZEN_CONFIG = load_config(config_path)


def finite_stats(values) -> dict:
    array = np.asarray([value for value in values
                        if value is not None and math.isfinite(float(value))], dtype=float)
    if not array.size:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {"count": int(array.size), "mean": float(array.mean()),
            "median": float(np.median(array)), "p95": float(np.percentile(array, 95)),
            "max": float(array.max())}


def evaluate_job(job: dict) -> dict:
    backend = _BACKEND
    psi = np.asarray(job["psi"], dtype=float)
    r = np.asarray(job["r"], dtype=float)
    z = np.asarray(job["z"], dtype=float)
    wall = np.asarray(job["wall"], dtype=float)

    # Qualification boundary: extraction finishes before the reference-cache
    # payload is parsed. Only psi/grid/wall and the frozen config enter it.
    try:
        prediction = _EXTRACTOR(psi, r, z, wall, config=_FROZEN_CONFIG)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        prediction = {"status": "prediction_extractor:" + type(exc).__name__,
                      "axis": None, "xpoints": [], "lcfs": None, "topology": None,
                      "prediction_reference_leakage": False,
                      "candidate_diagnostics": {}}

    reference = json.loads(job["reference_geometry_json"])
    ref_axis, pred_axis = reference.get("axis"), prediction.get("axis")
    axis_eligible = job["axis_status"] == "PASS"
    axis_success = bool(axis_eligible and pred_axis is not None)
    axis_error = (float(np.linalg.norm(np.asarray(pred_axis) - np.asarray(ref_axis)))
                  if axis_success else None)

    ref_curve = backend._available_curve(reference)
    pred_curve = backend._available_curve(prediction)
    lcfs_eligible = job["lcfs_status"] == "PASS"
    lcfs_success = bool(lcfs_eligible and pred_curve is not None)
    lcfs_hd95 = (float(backend.closed_curve_hd95(pred_curve, ref_curve))
                 if lcfs_success else None)

    ref_topology, ref_contract, ref_xcount = backend._topology_contract(reference)
    pred_topology, pred_contract, pred_xcount = backend._topology_contract(prediction)
    topology_eligible = job["topology_status"] == "PASS"
    topology_extracted = bool(topology_eligible and pred_contract == "ok")
    topology_correct = bool(topology_extracted and pred_topology == ref_topology)
    if not topology_eligible:
        topology_outcome = "ineligible"
    elif prediction.get("status") != "ok":
        topology_outcome = "extraction_failure"
    elif pred_contract != "ok":
        topology_outcome = "ambiguous"
    else:
        topology_outcome = str(pred_topology)

    xpoint_eligible = job["xpoint_status"] == "PASS"
    xpoint_success, xpoint_error, xpoint_failure = False, None, None
    if xpoint_eligible:
        if prediction.get("status") != "ok":
            xpoint_failure = str(prediction.get("status"))
        elif pred_contract != "ok":
            xpoint_failure = "contract:" + str(pred_contract)
        elif pred_topology != "diverted":
            xpoint_failure = "wrong_topology:" + str(pred_topology)
        elif pred_xcount != ref_xcount:
            xpoint_failure = ("missing_xpoint" if (pred_xcount or 0) < (ref_xcount or 0)
                              else "extra_xpoint")
        else:
            a = np.asarray(prediction.get("xpoints"), dtype=float)
            b = np.asarray(reference.get("xpoints"), dtype=float)
            if a.ndim == 2 and b.ndim == 2 and len(a) and len(b):
                distances = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))
                value = float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))
                if math.isfinite(value):
                    xpoint_success, xpoint_error = True, value
                else:
                    xpoint_failure = "nonfinite_localization"
            else:
                xpoint_failure = "invalid_xpoint_array"

    axis_failure = ("success" if axis_success else str(prediction.get("status"))
                    if pred_axis is None else "invalid_axis")
    lcfs_failure = ("success" if lcfs_success else str(prediction.get("status"))
                    if prediction.get("status") != "ok" else "missing_or_invalid_lcfs")
    diagnostics = prediction.get("candidate_diagnostics") or {}
    candidate = {
        "seed_count": diagnostics.get("seed_count", 0),
        "seed_source_counts": diagnostics.get("seed_source_counts", {}),
        "boundary_or_flat_seed_count": diagnostics.get("boundary_or_flat_seed_count", 0),
        "root_attempts": diagnostics.get("root_attempts", 0),
        "root_rejection_taxonomy": diagnostics.get("root_rejection_taxonomy", {}),
        "deduplicated_critical_points": diagnostics.get("deduplicated_critical_points", 0),
        "positive_hessian_o_points": diagnostics.get("positive_hessian_o_points", 0),
        "negative_hessian_saddles": diagnostics.get("negative_hessian_saddles", 0),
        "selector_failure_taxonomy": diagnostics.get("selector_failure_taxonomy", {}),
    }
    return {
        "sample_id": job["sample_id"], "group_id": job["group_id"],
        "reference": {"axis_eligible": axis_eligible, "lcfs_eligible": lcfs_eligible,
                      "topology_eligible": topology_eligible,
                      "xpoint_eligible": xpoint_eligible,
                      "topology": ref_topology if topology_eligible else None,
                      "failure_reason": job["failure_reason"]},
        "prediction": {"status": prediction.get("status"),
                       "topology": pred_topology, "contract_status": pred_contract,
                       "xpoint_count": pred_xcount},
        "axis": {"success": axis_success, "error_m": axis_error,
                 "failure": axis_failure},
        "lcfs": {"success": lcfs_success, "hd95_m": lcfs_hd95,
                 "failure": lcfs_failure},
        "topology": {"extracted": topology_extracted, "correct": topology_correct,
                     "outcome": topology_outcome},
        "xpoint": {"success": xpoint_success, "error_m": xpoint_error,
                   "failure": xpoint_failure},
        "candidate_diagnostics": candidate,
        "prediction_reference_leakage": bool(
            prediction.get("prediction_reference_leakage", True)),
    }


def cache_connection(path: Path):
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)


def cache_counts(connection) -> dict:
    def count(where="1"):
        return int(connection.execute(
            "SELECT COUNT(*) FROM reference_geometry WHERE " + where).fetchone()[0])
    return {"total": count(), "axis": count("axis_status='PASS'"),
            "lcfs": count("lcfs_status='PASS'"),
            "topology": count("topology_status='PASS'"),
            "xpoint": count("xpoint_status='PASS'")}


def preflight_ids(connection, expected: dict) -> tuple[list[str], dict]:
    def select(where, limit):
        return [row[0] for row in connection.execute(
            "SELECT sample_id FROM reference_geometry WHERE " + where
            + " ORDER BY sample_id LIMIT ?", (limit,))]
    diverted = select("xpoint_status='PASS'", expected["preflight_diverted"])
    limiter = select("topology_status='PASS' AND xpoint_status='INELIGIBLE'",
                     expected["preflight_limiter"])
    controls = select("failure_reason='no_closed_lcfs'", CONTROL_COUNT)
    ids = diverted + limiter + controls
    if len(ids) != len(set(ids)):
        raise RuntimeError("preflight selection is not unique")
    if (len(diverted) != expected["preflight_diverted"]
            or len(limiter) != expected["preflight_limiter"]
            or len(controls) != CONTROL_COUNT):
        raise RuntimeError("preflight class/control population incomplete")
    return ids, {"diverted": diverted, "limiter": limiter,
                 "no_closed_lcfs_control": controls}


def aggregate(task: str, mode: str, rows: list[dict], cache_denominators: dict,
              identity: dict) -> dict:
    axis_rows = [row for row in rows if row["reference"]["axis_eligible"]]
    lcfs_rows = [row for row in rows if row["reference"]["lcfs_eligible"]]
    topo_rows = [row for row in rows if row["reference"]["topology_eligible"]]
    x_rows = [row for row in rows if row["reference"]["xpoint_eligible"]]
    axis_success = sum(row["axis"]["success"] for row in axis_rows)
    lcfs_success = sum(row["lcfs"]["success"] for row in lcfs_rows)
    x_success = sum(row["xpoint"]["success"] for row in x_rows)

    confusion = {truth: Counter() for truth in ("diverted", "limiter")}
    truth_counts, extracted_truth, correct_truth = Counter(), Counter(), Counter()
    ambiguous, extraction_failure = 0, 0
    for row in topo_rows:
        truth = row["reference"]["topology"]
        outcome = row["topology"]["outcome"]
        truth_counts[truth] += 1
        confusion[truth][outcome] += 1
        if row["topology"]["extracted"]:
            extracted_truth[truth] += 1
        if row["topology"]["correct"]:
            correct_truth[truth] += 1
        ambiguous += outcome == "ambiguous"
        extraction_failure += outcome == "extraction_failure"
    conditional_recall = {
        truth: (correct_truth[truth] / extracted_truth[truth]
                if extracted_truth[truth] else None)
        for truth in ("diverted", "limiter")}
    end_to_end_recall = {
        truth: (correct_truth[truth] / truth_counts[truth]
                if truth_counts[truth] else None)
        for truth in ("diverted", "limiter")}
    conditional_values = [v for v in conditional_recall.values() if v is not None]
    e2e_values = [v for v in end_to_end_recall.values() if v is not None]
    topology_coverage = sum(row["topology"]["extracted"] for row in topo_rows) / len(topo_rows)
    conditional_balanced = (sum(conditional_values) / 2
                            if len(conditional_values) == 2 else None)
    e2e_balanced = sum(e2e_values) / 2 if len(e2e_values) == 2 else None

    candidate_rows = [row["candidate_diagnostics"] for row in rows]
    seed_sources, root_taxonomy, selector_taxonomy = Counter(), Counter(), Counter()
    for trace in candidate_rows:
        seed_sources.update(trace["seed_source_counts"])
        root_taxonomy.update(trace["root_rejection_taxonomy"])
        selector_taxonomy.update(trace["selector_failure_taxonomy"])
    total_attempts = sum(trace["root_attempts"] for trace in candidate_rows)
    converged_roots = sum(
        trace["deduplicated_critical_points"]
        + trace["root_rejection_taxonomy"].get("duplicate_root", 0)
        + trace["root_rejection_taxonomy"].get("degenerate_hessian", 0)
        for trace in candidate_rows)
    candidate_summary = {
        "records": len(candidate_rows),
        "seed_count": finite_stats(trace["seed_count"] for trace in candidate_rows),
        "seed_source_counts": dict(sorted(seed_sources.items())),
        "boundary_or_flat_seed_count": sum(
            trace["boundary_or_flat_seed_count"] for trace in candidate_rows),
        "root_attempts": total_attempts,
        "root_convergence_rate": (
            converged_roots / total_attempts if total_attempts else None),
        "root_rejection_taxonomy": dict(sorted(root_taxonomy.items())),
        "deduplicated_critical_points": finite_stats(
            trace["deduplicated_critical_points"] for trace in candidate_rows),
        "positive_hessian_o_points": finite_stats(
            trace["positive_hessian_o_points"] for trace in candidate_rows),
        "negative_hessian_saddles": finite_stats(
            trace["negative_hessian_saddles"] for trace in candidate_rows),
        "selector_failure_taxonomy": dict(sorted(selector_taxonomy.items())),
    }

    axis_rate = axis_success / len(axis_rows) if axis_rows else None
    lcfs_rate = lcfs_success / len(lcfs_rows) if lcfs_rows else None
    x_rate = x_success / len(x_rows) if x_rows else None
    axis_stats = finite_stats(row["axis"]["error_m"] for row in axis_rows)
    lcfs_stats = finite_stats(row["lcfs"]["hd95_m"] for row in lcfs_rows)
    x_stats = finite_stats(row["xpoint"]["error_m"] for row in x_rows)
    axis_taxonomy = Counter(row["axis"]["failure"] for row in axis_rows
                            if not row["axis"]["success"])
    lcfs_taxonomy = Counter(row["lcfs"]["failure"] for row in lcfs_rows
                            if not row["lcfs"]["success"])
    x_taxonomy = Counter(row["xpoint"]["failure"] for row in x_rows
                         if not row["xpoint"]["success"])
    result = {
        "schema": "tokareconbench.exl-v3-prediction-extractor-qualification.v1",
        "created_at": timestamp(), "task": task, "mode": mode,
        "population_records": len(rows), "cache_denominators": cache_denominators,
        "identity": identity,
        "prediction_input_contract": {
            "allowed": ["psi", "R_grid", "Z_grid", "public_static_wall"],
            "forbidden_accessed": [],
            "reference_cache_use": "parsed only after frozen extractor output",
            "prediction_reference_leakage": any(
                row["prediction_reference_leakage"] for row in rows),
        },
        "axis": {"eligible": len(axis_rows), "success": axis_success,
                 "success_rate": axis_rate, "error_m": axis_stats,
                 "failure_taxonomy": dict(sorted(axis_taxonomy.items()))},
        "lcfs": {"eligible": len(lcfs_rows), "success": lcfs_success,
                 "extraction_rate": lcfs_rate, "hd95_m": lcfs_stats,
                 "failure_taxonomy": dict(sorted(lcfs_taxonomy.items()))},
        "topology": {"eligible": len(topo_rows),
                     "coverage": topology_coverage,
                     "confusion": {k: dict(sorted(v.items())) for k, v in confusion.items()},
                     "truth_counts": dict(truth_counts),
                     "extracted_truth_counts": dict(extracted_truth),
                     "correct_truth_counts": dict(correct_truth),
                     "conditional_recall": conditional_recall,
                     "end_to_end_recall": end_to_end_recall,
                     "conditional_balanced_accuracy": conditional_balanced,
                     "end_to_end_balanced_accuracy": e2e_balanced,
                     "ambiguous": ambiguous,
                     "extraction_failure": extraction_failure},
        "xpoint": {"eligible": len(x_rows), "success": x_success,
                   "success_rate": x_rate, "localization_error_m": x_stats,
                   "failure_taxonomy": dict(sorted(x_taxonomy.items()))},
        "candidate_diagnostics": candidate_summary,
        "prediction_status": dict(sorted(Counter(
            str(row["prediction"]["status"]) for row in rows).items())),
        "reference_failure_controls": dict(sorted(Counter(
            str(row["reference"]["failure_reason"]) for row in rows
            if not row["reference"]["topology_eligible"]).items())),
        "thresholds": THRESHOLDS,
    }
    if mode == "full":
        gates = {
            "axis_success_rate": axis_rate is not None and axis_rate >= THRESHOLDS["min_axis_success_rate"],
            "axis_error_p95_m": axis_stats["p95"] is not None and axis_stats["p95"] <= THRESHOLDS["max_axis_error_p95_m"],
            "lcfs_extraction_rate": lcfs_rate is not None and lcfs_rate >= THRESHOLDS["min_lcfs_extraction_rate"],
            "lcfs_hd95_p95_m": lcfs_stats["p95"] is not None and lcfs_stats["p95"] <= THRESHOLDS["max_lcfs_hd95_p95_m"],
            "diverted_recall": conditional_recall["diverted"] is not None and conditional_recall["diverted"] >= THRESHOLDS["min_diverted_recall"],
            "limiter_recall": conditional_recall["limiter"] is not None and conditional_recall["limiter"] >= THRESHOLDS["min_limiter_recall"],
            "conditional_balanced_accuracy": conditional_balanced is not None and conditional_balanced >= THRESHOLDS["min_conditional_balanced_accuracy"],
            "end_to_end_balanced_accuracy": e2e_balanced is not None and e2e_balanced >= THRESHOLDS["min_end_to_end_balanced_accuracy"],
            "xpoint_success_rate": x_rate is not None and x_rate >= THRESHOLDS["min_xpoint_success_rate"],
            "xpoint_error_p95_m": x_stats["p95"] is not None and x_stats["p95"] <= THRESHOLDS["max_xpoint_error_p95_m"],
        }
        passed = all(gates.values())
        result["gates"] = gates
        result["status"] = "PASS" if passed else "FAIL"
        result["decision"] = f"{task}_EXL_V3_QUALIFICATION_{result['status']}"
    else:
        result["status"] = "PREFLIGHT_COMPLETE"
    return result


def fmt(value, percent=False) -> str:
    if value is None:
        return "N/A"
    return f"{100 * value:.4f}%" if percent else f"{value:.6g}"


def markdown(result: dict) -> str:
    task = result["task"]
    axis, lcfs, topo, xpoint = (result[k] for k in ("axis", "lcfs", "topology", "xpoint"))
    lines = [f"# {task} EXL V3 Prediction Extractor Qualification", "",
             f"Decision: **{result['decision']}**", "",
             "The frozen EXL v3 prediction-side extractor was evaluated on prepared reference psi. "
             "Its call received only psi, R/Z, and the adjusted public/static wall. "
             "The frozen reference cache was parsed only after extractor output for scoring.", "",
             "| Endpoint | Eligible | Success | Rate | Mean | Median | P95 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
             f"| Axis | {axis['eligible']} | {axis['success']} | {fmt(axis['success_rate'], True)} | {fmt(axis['error_m']['mean'])} | {fmt(axis['error_m']['median'])} | {fmt(axis['error_m']['p95'])} |",
             f"| LCFS | {lcfs['eligible']} | {lcfs['success']} | {fmt(lcfs['extraction_rate'], True)} | {fmt(lcfs['hd95_m']['mean'])} | {fmt(lcfs['hd95_m']['median'])} | {fmt(lcfs['hd95_m']['p95'])} |",
             f"| X-point | {xpoint['eligible']} | {xpoint['success']} | {fmt(xpoint['success_rate'], True)} | {fmt(xpoint['localization_error_m']['mean'])} | {fmt(xpoint['localization_error_m']['median'])} | {fmt(xpoint['localization_error_m']['p95'])} |",
             "", "## Topology", "",
             f"Coverage: `{fmt(topo['coverage'], True)}`  ",
             f"Diverted recall (conditional): `{fmt(topo['conditional_recall']['diverted'], True)}`  ",
             f"Limiter recall (conditional): `{fmt(topo['conditional_recall']['limiter'], True)}`  ",
             f"Conditional balanced accuracy: `{fmt(topo['conditional_balanced_accuracy'], True)}`  ",
             f"End-to-end balanced accuracy: `{fmt(topo['end_to_end_balanced_accuracy'], True)}`  ",
             f"Ambiguous: `{topo['ambiguous']}`; extraction failure: `{topo['extraction_failure']}`", "",
             "| Truth | Pred diverted | Pred limiter | Ambiguous | Extraction failure |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for truth in ("diverted", "limiter"):
        row = topo["confusion"][truth]
        lines.append(f"| {truth} | {row.get('diverted', 0)} | {row.get('limiter', 0)} | {row.get('ambiguous', 0)} | {row.get('extraction_failure', 0)} |")
    lines += ["", "## Failure Taxonomy", "",
              f"Axis: `{json.dumps(axis['failure_taxonomy'], sort_keys=True, default=json_default)}`", "",
              f"LCFS: `{json.dumps(lcfs['failure_taxonomy'], sort_keys=True, default=json_default)}`", "",
              f"X-point: `{json.dumps(xpoint['failure_taxonomy'], sort_keys=True, default=json_default)}`", "",
              "## Candidate Diagnostics", "",
              "```json", json.dumps(result["candidate_diagnostics"], indent=2, sort_keys=True,
                                      default=json_default), "```", "",
              "## Gates", "",
              "```json", json.dumps(result["gates"], indent=2, sort_keys=True,
                                      default=json_default), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("T2", "T3"), required=True)
    parser.add_argument("--mode", choices=("preflight", "full"), required=True)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--reference-cache", required=True, type=Path)
    parser.add_argument("--reference-cache-sha256", required=True)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--frozen-config", required=True, type=Path)
    parser.add_argument("--frozen-config-sha256", required=True)
    parser.add_argument("--expected-test-ids-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    expected = EXPECTED[args.task]
    if not 1 <= args.workers <= 16:
        raise ValueError("workers must be 1..16")
    for path in (args.prepared, args.reference_cache, args.protocol,
                 args.frozen_config):
        path.resolve(strict=True)
    if sha256(args.prepared) != args.prepared_sha256:
        raise RuntimeError("prepared SHA mismatch")
    if sha256(args.reference_cache) != args.reference_cache_sha256:
        raise RuntimeError("reference cache SHA mismatch")
    if sha256(args.protocol) != args.protocol_sha256:
        raise RuntimeError("frozen EXL geometry v3 implementation SHA mismatch")
    if sha256(args.frozen_config) != args.frozen_config_sha256:
        raise RuntimeError("frozen EXL geometry v3 config SHA mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.task
    state_name = (f"{prefix}_EXL_V3_PREFLIGHT_STATE.json"
                  if args.mode == "preflight"
                  else f"{prefix}_EXL_V3_QUALIFICATION_STATE.json")
    state_path = args.output / state_name
    records_final = args.output / f"{prefix}_EXL_V3_reference_psi_records.jsonl"
    records_path = (records_final if args.mode == "preflight"
                    else records_final.with_suffix(".jsonl.partial"))
    if args.mode == "preflight":
        records_path = args.output / f"{prefix}_EXL_V3_preflight_reference_psi_records.jsonl"
        result_path = args.output / f"{prefix}_EXL_V3_PREFLIGHT.json"
    else:
        result_path = args.output / f"{prefix}_EXL_V3_QUALIFICATION.json"
    for path in (records_path, result_path):
        if path.exists():
            raise RuntimeError("qualification output already exists: " + str(path))

    sys.path.insert(0, str(args.code_root / "src"))
    sys.path.insert(0, str(args.protocol.parent))
    from tokareconbench.common.data import PreparedDataset
    from protocol import adjusted_wall

    connection = cache_connection(args.reference_cache)
    denominators = cache_counts(connection)
    for key in ("total", "axis", "lcfs", "topology", "xpoint"):
        if denominators[key] != expected[key]:
            raise RuntimeError(f"frozen denominator mismatch for {key}: {denominators[key]}")
    cache_ids = [str(row[0]) for row in connection.execute(
        "SELECT sample_id FROM reference_geometry ORDER BY sample_id")]
    if (len(cache_ids) != expected["total"]
            or canonical_digest(cache_ids) != args.expected_test_ids_sha256):
        raise RuntimeError("reference-cache population gate failed")
    selection = None
    if args.mode == "preflight":
        ids, selection = preflight_ids(connection, expected)
    else:
        ids = None

    started = time.monotonic()
    state = {"schema": "tokareconbench.exl-v3-prediction-extractor-qualification-state.v1",
             "task": args.task, "mode": args.mode, "status": "RUNNING",
             "pid": os.getpid(), "started_at": timestamp(), "completed": 0,
             "expected": (len(ids) if ids is not None else expected["total"]),
             "records_path": str(records_path), "result_path": str(result_path)}
    atomic_json(state_path, state)
    try:
        rows = []
        with PreparedDataset(args.prepared, expected["domain"], "test", task=args.task) as dataset:
            dataset_ids = [str(sample_id) for sample_id in dataset.ids]
            if (len(dataset_ids) != expected["total"]
                    or canonical_digest(sorted(dataset_ids)) != args.expected_test_ids_sha256
                    or set(dataset_ids) != set(cache_ids)):
                raise RuntimeError("prepared population gate failed")
            selected_ids = ids if ids is not None else dataset_ids
            missing = set(selected_ids) - set(dataset_ids)
            if missing:
                raise RuntimeError(f"selected IDs missing from prepared dataset: {len(missing)}")

            def jobs():
                for start in range(0, len(selected_ids), 32):
                    batch_ids = selected_ids[start:start + 32]
                    placeholders = ",".join("?" for _ in batch_ids)
                    cache_rows = {row[0]: row for row in connection.execute(
                        "SELECT sample_id,group_id,geometry_json,axis_status,lcfs_status,"
                        "xpoint_status,topology_status,failure_reason FROM reference_geometry "
                        f"WHERE sample_id IN ({placeholders})", batch_ids)}
                    frames = dataset.read_batch(batch_ids)
                    for frame in frames:
                        sample_id = str(frame.record["sample_id"])
                        row = cache_rows[sample_id]
                        r, z = np.asarray(frame.r, float), np.asarray(frame.z, float)
                        psi = np.asarray(frame.sample.target_psi, float).reshape(len(z), len(r))
                        metadata = frame.metric_metadata or {}
                        wall = metadata.get("wall", metadata.get("wall_rz"))
                        if wall is None:
                            raise RuntimeError("public/static wall missing: " + sample_id)
                        yield {"sample_id": sample_id,
                               "group_id": str(frame.record["group_id"]),
                               "psi": psi, "r": r, "z": z,
                               "wall": adjusted_wall(wall, r, z),
                               "reference_geometry_json": row[2],
                               "axis_status": row[3], "lcfs_status": row[4],
                               "xpoint_status": row[5], "topology_status": row[6],
                               "failure_reason": row[7]}

            with records_path.open("x", encoding="utf-8", newline="\n") as stream:
                with ProcessPoolExecutor(max_workers=args.workers,
                                         initializer=init_worker,
                                         initargs=(str(args.code_root),
                                                   str(args.protocol.parent),
                                                   str(args.frozen_config))) as pool:
                    pending = deque()
                    completed = 0

                    def consume(future):
                        nonlocal completed
                        row = future.result()
                        rows.append(row)
                        stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                                allow_nan=False,
                                                default=json_default) + "\n")
                        stream.flush()
                        completed += 1
                        if completed % 100 == 0 or completed == state["expected"]:
                            elapsed = time.monotonic() - started
                            state.update(completed=completed, updated_at=timestamp(),
                                         records_per_second=completed / elapsed,
                                         runtime_seconds=elapsed)
                            atomic_json(state_path, state)
                            print(json.dumps({"event": "qualification_progress",
                                              "task": args.task, "mode": args.mode,
                                              "completed": completed,
                                              "expected": state["expected"],
                                              "records_per_second": completed / elapsed},
                                             default=json_default), flush=True)

                    for job in jobs():
                        pending.append(pool.submit(evaluate_job, job))
                        if len(pending) >= 2 * args.workers:
                            consume(pending.popleft())
                    while pending:
                        consume(pending.popleft())
        connection.close()
        if len(rows) != state["expected"]:
            raise RuntimeError("qualification record count mismatch")
        identity = {"prepared_path": str(args.prepared.resolve()),
                    "prepared_sha256": args.prepared_sha256,
                    "reference_cache_path": str(args.reference_cache.resolve()),
                    "reference_cache_sha256": args.reference_cache_sha256,
                    "frozen_protocol_path": str(args.protocol.resolve()),
                    "frozen_protocol_sha256": args.protocol_sha256,
                    "frozen_config_path": str(args.frozen_config.resolve()),
                    "frozen_config_sha256": args.frozen_config_sha256,
                    "scoring_backend_path": str((args.code_root / "src/tokareconbench/metrics.py").resolve()),
                    "scoring_backend_sha256": sha256(args.code_root / "src/tokareconbench/metrics.py"),
                    "test_ids_sha256": args.expected_test_ids_sha256,
                    "preflight_selection": selection}
        result = aggregate(args.task, args.mode, rows, denominators, identity)
        result["records_path"] = str(records_final if args.mode == "full" else records_path)
        result["records_sha256"] = sha256(records_path)
        atomic_json(result_path, result)
        if args.mode == "full":
            os.replace(records_path, records_final)
            result["records_sha256"] = sha256(records_final)
            atomic_json(result_path, result)
            (args.output / f"{prefix}_EXL_V3_QUALIFICATION.md").write_text(
                markdown(result) + "\n", encoding="utf-8")
        state.update(status="COMPLETE", completed=len(rows), completed_at=timestamp(),
                     runtime_seconds=time.monotonic() - started,
                     decision=result.get("decision", result["status"]))
        atomic_json(state_path, state)
        print(json.dumps(result, sort_keys=True, default=json_default), flush=True)
        if args.mode == "full" and result["status"] != "PASS":
            raise SystemExit(2)
    except SystemExit:
        raise
    except BaseException as exc:
        state.update(status="FAILED", failed_at=timestamp(),
                     error=type(exc).__name__ + ": " + str(exc))
        atomic_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
