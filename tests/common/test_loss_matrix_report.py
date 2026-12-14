import csv
import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location("loss_matrix_report",
    Path(__file__).resolve().parents[2] / "scripts" / "loss_matrix_report.py")
reporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporter)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def queue(tmp_path, jobs):
    path = tmp_path / "QUEUE.json"
    write(path, {"task": "T5", "code": str(tmp_path / "code"), "output": str(tmp_path / "queue"), "jobs": jobs})
    return path


def job(tmp_path, name="T5-FNO-gs-s1101-target", phase="target", status="COMPLETE"):
    cfg = {"task": "T5", "model": "FNO", "seed": 1101, "phase": phase, "updates": 2000,
           "output": str(tmp_path / "runs-gs-cache-v3" / name),
           "loss": {"field_weight": 1., "gradient_weight": .05, "probe_weight": 0., "gs_weight": .05}}
    config_path = tmp_path / "configs-v3" / (name + ".json")
    write(config_path, cfg)
    if status is not None:
        write(tmp_path / "queue/jobs" / name / "status.json", {"status": status, "completed_updates": 2000 if status == "COMPLETE" else 12})
    return {"id": name, "seed": 1101, "phase": phase, "config": str(config_path),
            "evaluation": {"split": "test", "geometry": True}}, cfg


def metrics(cfg, status="PASS", value=.125):
    endpoint = {"value": value, "status": status, "counts": {"PASS": 3, "FAIL": int(status == "FAIL"), "EXCLUDED": 1},
                "eligible_records": 4, "successful_records": 3, "success_coverage": .75,
                "failure_rate_group_macro": .25}
    summary = {"status": status, "metric_version": "example-v3", "records": 5, "groups": 2,
               "test_ids_sha256": "frozen-test", "metrics": {"field_relative_l2": endpoint, "E_GS": dict(endpoint, value=.4)},
               "geometry": {"topology_error": dict(endpoint, value=None, status="FAIL", accuracy_group_macro=.625,
                                                   conditional_success_group_macro=0.)}}
    write(Path(cfg["output"]) / "evaluation-test-metrics-v3-geometry-v2/metrics.json", summary)


def test_success_export_keeps_original_values_counts_coverage_and_topology(tmp_path):
    item, cfg = job(tmp_path)
    metrics(cfg)
    report = reporter.collect(queue(tmp_path, [item]))
    row = report["rows"][0]
    assert row["field_relative_l2"] == .125
    assert row["field_relative_l2_count_EXCLUDED"] == 1
    assert row["field_relative_l2_success_coverage"] == .75
    assert row["topology_accuracy_group_macro"] == .625
    assert row["topology_error_status"] == "FAIL"
    paths = reporter.write_report(report, tmp_path / "report")
    with paths[0].open(newline="", encoding="utf-8") as stream:
        exported = list(csv.DictReader(stream))[0]
    assert exported["field_relative_l2"] == "0.125"
    assert json.loads(exported["field_relative_l2_counts"])["EXCLUDED"] == 1
    assert json.loads(paths[1].read_text())["rows"][0]["topology_error"] is None


def test_failed_metric_null_and_failed_job_remain_separate_and_visible(tmp_path):
    item, cfg = job(tmp_path, status="FAIL")
    metrics(cfg, status="FAIL", value=None)
    row = reporter.collect(queue(tmp_path, [item]))["rows"][0]
    assert row["queue_status"] == row["evaluation_status"] == "FAIL"
    assert row["field_relative_l2"] is None
    assert row["field_relative_l2_count_FAIL"] == 1
    assert row["field_relative_l2_status"] == "FAIL"


def test_queued_running_and_missing_config_rows_remain_but_sources_are_excluded(tmp_path):
    queued, _ = job(tmp_path, "T5-FNO-default-s1101-target", status=None)
    running, _ = job(tmp_path, "T5-GNOT-gs-s1101-target", status="RUNNING")
    source, _ = job(tmp_path, "T5-FNO-default-s1101-source", phase="source")
    missing = {"id": "T2-U-Net-full-s1101-train", "seed": 1101, "phase": "train", "config": str(tmp_path / "missing.json")}
    rows = reporter.collect(queue(tmp_path, [queued, running, source, missing]))["rows"]
    assert len(rows) == 3
    assert [r["queue_status"] for r in rows] == ["QUEUED", "RUNNING", "QUEUED"]
    assert all(r["evaluation_status"] == "MISSING" and r["field_relative_l2"] is None for r in rows)
    assert rows[-1]["config_status"] == "MISSING"


def test_requeued_gs_ignores_stale_effective_output_and_old_results(tmp_path):
    item, cfg = job(tmp_path, status=None)
    old = dict(cfg, output=str(tmp_path / "old-run"))
    write(tmp_path / "queue/jobs" / item["id"] / "effective_config.json", old)
    metrics(old, value=.001)
    q = queue(tmp_path, [item])
    row = reporter.collect(q)["rows"][0]
    assert row["run_output"] == cfg["output"]
    assert row["evaluation_status"] == "MISSING" and row["field_relative_l2"] is None
    metrics(cfg, value=.25)
    effective = dict(cfg, parent="selected-source/last.pt", device="cuda:0")
    write(tmp_path / "queue/jobs" / item["id"] / "effective_config.json", effective)
    row = reporter.collect(q)["rows"][0]
    assert row["field_relative_l2"] == .25
    assert row["parent_checkpoint"] == "selected-source/last.pt"
    assert row["config_path"].endswith("effective_config.json")


def test_partial_metrics_json_does_not_drop_row_or_import_training(tmp_path):
    item, cfg = job(tmp_path, status="RUNNING")
    path = Path(cfg["output"]) / "evaluation-test-metrics-v3-geometry-v2/metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"status":')
    report = reporter.collect(queue(tmp_path, [item]))
    assert len(report["rows"]) == 1
    assert report["rows"][0]["evaluation_status"] == "READ_ERROR"
    assert report["rows"][0]["notes"]
    # The standalone exporter only imports Python's standard library.
    assert "torch" not in reporter.__dict__
