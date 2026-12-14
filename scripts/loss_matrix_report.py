#!/usr/bin/env python3
"""Export one row per final loss-matrix job, including unfinished/failed jobs.

python scripts/loss_matrix_report.py --queue campaign/QUEUE.json --output report

Reads current job configs and their evaluation outputs; source-training jobs
are excluded. Values retain their recorded units. No seed aggregation, loss
selection, prediction filtering, or training dependencies are required.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path


SCHEMA = "tokareconbench.loss-matrix-report.v1"
CORE_METRICS = ("field_relative_l2", "Rel-L2", "field_rmse", "gradient_relative_l2",
                "gradient_rmse", "E_psi_axis_boundary", "gs_operator_relative_l2", "E_GS")


def _path(value, base):
    path = Path(value)
    return path if path.is_absolute() else base / path


def _read(path, notes):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        notes.append(f"{path}: {type(error).__name__}: {error}")
        return None


def _endpoint_columns(name, endpoint):
    columns = {name: endpoint.get("value"), name + "_status": endpoint.get("status")}
    for key, value in endpoint.items():
        if key == "counts":
            columns[name + "_counts"] = value
            for status, count in value.items():
                columns[name + "_count_" + status] = count
        elif key not in ("value", "status"):
            # Preserve every recorded coverage/failure/conditional field.
            columns[name + "_" + key] = value
    return columns


def collect(queue_path):
    queue_path = Path(queue_path).resolve()
    manifest = json.loads(queue_path.read_text(encoding="utf-8"))
    queue_root = _path(manifest.get("output", "."), queue_path.parent)
    code_root = _path(manifest.get("code", "."), queue_path.parent)
    rows = []
    for job in manifest["jobs"]:
        if job.get("phase") == "source":
            continue
        notes = []
        config_path = _path(job["config"], queue_path.parent)
        frozen = _read(config_path, notes)
        phase = job.get("phase", (frozen or {}).get("phase"))
        if phase not in ("train", "target"):
            continue
        job_root = queue_root / "jobs" / job["id"]
        status = _read(job_root / "status.json", notes) or {"status": "QUEUED"}
        effective_path = job_root / "effective_config.json"
        effective = _read(effective_path, notes)
        config, used_path = frozen or {}, config_path
        # A requeued GS job may still have the old worker's effective config.
        # Never follow that stale output directory after QUEUE/config changes.
        if effective and frozen and all(effective.get(k) == v for k, v in frozen.items()
                                        if k not in ("device", "parent", "cpu_threads")):
            config, used_path = effective, effective_path
        elif effective:
            notes.append("Ignored effective_config from a different frozen run configuration")
        seed = config.get("seed", job.get("seed"))
        loss_name = next((name for name in ("default", "probe", "gs", "full")
                          if f"-{name}-s{seed}-" in job["id"]), None)
        row = {"job_id": job["id"], "task": config.get("task", manifest.get("task")),
               "model": config.get("model"), "loss_name": loss_name, "seed": seed,
               "phase": phase, "queue_status": status.get("status", "QUEUED"),
               "queue_stage": status.get("stage"), "queue_reason": status.get("reason"),
               "config_status": "PRESENT" if frozen else "MISSING", "config_path": str(used_path),
               "frozen_config_path": str(config_path), "run_output": config.get("output"),
               "parent_checkpoint": config.get("parent"),
               "selected_checkpoint": status.get("selected_checkpoint"),
               "planned_updates": config.get("updates"),
               "completed_updates": status.get("completed_updates"),
               "loss_recipe": config.get("loss"), "evaluation_status": "MISSING"}
        for name in ("field_weight", "gradient_weight", "probe_weight", "gs_weight", "probe_scale", "gs_scale", "gs_mode"):
            row[name] = config.get("loss", {}).get(name)
        summary = None
        if config.get("output"):
            # Config paths follow the CLI's config-relative convention. The
            # output itself is always taken from this current frozen config.
            run_root = _path(config["output"], config_path.parent)
            result = _read(run_root / "result.json", notes)
            if result:
                row["training_status"] = result.get("status")
                row["training_reason"] = result.get("reason")
                row["completed_updates"] = result.get("completed_updates", row["completed_updates"])
                row["training_gs_coverage"] = result.get("gs_coverage")
            evaluation = job.get("evaluation") or {}
            if evaluation.get("output"):
                evaluation_root = _path(evaluation["output"], code_root)
            else:
                split = evaluation.get("split", "test")
                prefix = "evaluation-SIM-" if config.get("task") == "T3" and evaluation.get("domain") == "SIM" else "evaluation-"
                name = prefix + split + "-metrics-v3" + ("-geometry-v2" if evaluation.get("geometry") else "")
                evaluation_root = run_root / name
            metrics_path = evaluation_root / "metrics.json"
            row["metrics_path"] = str(metrics_path)
            summary = _read(metrics_path, notes)
            if metrics_path.exists() and summary is None:
                row["evaluation_status"] = "READ_ERROR"
        if summary:
            row.update(evaluation_status=summary.get("status"), metric_version=summary.get("metric_version", summary.get("schema")),
                       records=summary.get("records"), groups=summary.get("groups"),
                       test_ids_sha256=summary.get("test_ids_sha256"), evaluation_context=summary.get("context"))
            for name, endpoint in summary.get("metrics", {}).items():
                row.update(_endpoint_columns(name, endpoint))
            for name, endpoint in summary.get("geometry", {}).items():
                row.update(_endpoint_columns(name, endpoint))
            row["topology_accuracy_group_macro"] = summary.get("geometry", {}).get("topology_error", {}).get("accuracy_group_macro")
        for name in CORE_METRICS:
            row.setdefault(name, None)
            row.setdefault(name + "_status", "MISSING")
        row.setdefault("topology_accuracy_group_macro", None)
        row["notes"] = notes
        rows.append(row)
    return {"schema": SCHEMA, "generated_at": datetime.now(timezone.utc).isoformat(),
            "queue": str(queue_path), "code": manifest.get("code"),
            "source_jobs_excluded": True, "values": "original units; no percent conversion or seed aggregation",
            "rows": rows}


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return str(value)


def write_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = report["rows"]
    names = list(dict.fromkeys(key for row in rows for key in row)) or ["job_id", "queue_status", "evaluation_status"]
    paths = [output / "loss_matrix.csv", output / "loss_matrix.json", output / "loss_matrix.md"]
    with paths[0].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({key: _cell(row.get(key)) for key in names} for row in rows)
    paths[1].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    columns = ("task", "model", "loss_name", "seed", "phase", "queue_status", "evaluation_status",
               "field_relative_l2", "field_relative_l2_status", "E_GS", "E_GS_status", "topology_accuracy_group_macro")
    markdown = ["# Loss matrix", "", "Original units; no percent conversion, seed aggregation, or loss selection.",
                "Missing and failed rows are retained. Full metric statuses, counts and coverage are in CSV/JSON.", "",
                "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        markdown.append("| " + " | ".join((_cell(row.get(key)) or "N/A").replace("|", "\\|").replace("\n", " ") for key in columns) + " |")
    paths[2].write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = collect(args.queue)
    paths = write_report(report, args.output)
    print(json.dumps({"rows": len(report["rows"]), "outputs": [str(path) for path in paths]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
