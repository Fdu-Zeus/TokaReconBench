import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tokareconbench.common.evaluation import evaluate_predictions
from tokareconbench.common.plotting import plot_comparison, plot_results


def make_result(path, context, *, failed=False):
    r = np.linspace(0.5, 2, 5)
    z = np.linspace(-1, 1, 5)
    rr, zz = np.meshgrid(r, z)
    psi = rr ** 2 + zz ** 2
    frame = SimpleNamespace(record={"sample_id": "fixed-first", "group_id": "shot1"}, r=r, z=z,
                            sample=SimpleNamespace(target_psi=psi, target_mask=np.ones_like(psi, dtype=bool)),
                            metric_metadata={})
    summary = evaluate_predictions([(frame, None if failed else psi * 1.1)], path, context)
    (path / "history.jsonl").write_text("\n".join(json.dumps(row) for row in
        [{"update": 1, "loss": 1.0}, {"update": 2, "loss": None}, {"update": 3, "loss": 0.5}]))
    return summary


def test_full_shared_plot_exports_preserve_failure_rows(tmp_path):
    base = {"task": "T5", "phase": "test", "dataset_id": "SIM", "population_id": "test",
            "normalization_contract_id": "n1", "model": "FNO", "seed": 1101, "Q": 10}
    a, b = tmp_path / "transfer", tmp_path / "scratch"
    make_result(a, dict(base, arm="transfer"))
    make_result(b, dict(base, arm="scratch"), failed=True)
    files = plot_results([a, b], tmp_path / "plots")
    assert files and all(path.exists() and path.stat().st_size > 0 for path in files)
    assert any(path.name.endswith("comparison.svg") for path in files)
    assert any(path.name.endswith("budget.png") for path in files)
    csv = next(path for path in files if path.name.endswith("comparison.csv"))
    assert "FAIL" in csv.read_text()
    assert "scratch" in csv.read_text()
    assert len(list((tmp_path / "plots").glob("*-examples/000.svg"))) == 2


def test_comparison_rejects_mixed_populations_and_plot_results_separates(tmp_path):
    a = make_result(tmp_path / "a", {"task": "T2", "population_id": "sim-v1", "model": "FNO"})
    b = copy.deepcopy(a)
    b["context"]["population_id"] = "sim-v2"
    with pytest.raises(ValueError, match="contracts"):
        plot_comparison([a, b], tmp_path / "mixed")
    c = make_result(tmp_path / "b", {"task": "T2", "population_id": "sim-v2", "model": "FNO"})
    files = plot_results([tmp_path / "a", tmp_path / "b"], tmp_path / "plots")
    assert len([p for p in files if p.name.endswith("comparison.svg")]) == 2


def test_geometry_csv_exports_actual_status_and_overall_topology_accuracy(tmp_path):
    import csv
    a = make_result(tmp_path / "a", {"task": "T5", "model": "FNO"})
    a["geometry"]["axis_error_m"].update(status="PASS", value=.003,
        eligible_records=4, success_coverage=1., conditional_success_group_macro=.003)
    a["geometry"]["topology_error"].update(status="FAIL", value=None,
        eligible_records=4, success_coverage=.5, conditional_success_group_macro=0., accuracy_group_macro=1/3)
    a["geometry"]["topology_error"]["counts"]["FAIL"] = 2
    files = plot_comparison([a], tmp_path / "comparison")
    with next(p for p in files if p.suffix == ".csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["axis_error_m_status"] == "PASS"
    assert float(row["axis_error_m"]) == .003
    assert row["topology_error_status"] == "FAIL" and row["topology_error"] == ""
    assert float(row["topology_accuracy_group_macro"]) == pytest.approx(1/3)
    assert row["topology_error_failed_records"] == "2"


def test_models_seeds_arms_and_budgets_compare_under_shared_recipe(tmp_path):
    runs = []
    base = {"task": "T5", "phase": "target", "dataset_id": "SIM", "population_id": "fixed-test",
            "normalization_contract_id": "shared-source-statistics", "training_recipe_id": "fixed-2000-updates"}
    for index, (model, seed, arm, q) in enumerate([
            ("FNO", 1, "transfer", 10), ("FNO", 1, "scratch", 10),
            ("U-Net", 2, "transfer", 50), ("U-Net", 2, "scratch", 50)]):
        path = tmp_path / str(index)
        make_result(path, {**base, "model": model, "seed": seed, "arm": arm, "Q": q,
                           "training_contract_id": f"unique-model-seed-train-ids-{index}"})
        runs.append(path)
    files = plot_results(runs, tmp_path / "plots")
    assert len([p for p in files if p.name.endswith("comparison.svg")]) == 1
    assert len([p for p in files if p.name.endswith("budget.svg")]) == 1
    csv = next(p for p in files if p.name.endswith("budget.csv")).read_text()
    assert "FNO,transfer,1" in csv and "U-Net,scratch,2" in csv


def test_different_effective_training_recipes_get_separate_figures(tmp_path):
    runs = []
    for updates in (2000, 20000):
        path = tmp_path / str(updates)
        make_result(path, {"task": "T2", "phase": "train", "population_id": "same-test",
                           "normalization_contract_id": "same-norm", "model": "FNO",
                           "training_recipe_id": f"updates-{updates}"})
        runs.append(path)
    files = plot_results(runs, tmp_path / "plots")
    assert len([p for p in files if p.name.endswith("comparison.svg")]) == 2


def test_t4_budget_axis_is_shots_not_frames(tmp_path):
    run = tmp_path / "t4"
    make_result(run, {"task": "T4", "phase": "adaptation", "population_id": "v586-test",
                      "model": "FNO", "arm": "transfer", "Q": 5, "budget_unit": "shot"})
    files = plot_results([run], tmp_path / "plots")
    svg = next(p for p in files if p.name.endswith("budget.svg")).read_text()
    assert "K (distinct target shots)" in svg
    assert "Q (distinct target records)" not in svg
    csv = next(p for p in files if p.name.endswith("budget.csv")).read_text()
    assert "budget_unit" in csv and "shot" in csv
