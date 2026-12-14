"""Independent paper-formula checks on masked, nonuniform native grids."""
import copy
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tokareconbench.common.evaluation import aggregate_rows, evaluate_predictions, score_frame
from tokareconbench.common.plotting import plot_comparison


def frame():
    r = np.array([0.5, 0.8, 1.4, 2.0, 2.8])
    z = np.array([-1.0, -0.6, 0.0, 0.4, 1.2])
    rr, zz = np.meshgrid(r, z)
    y = rr ** 2 + 0.7 * zz ** 2 + rr * zz
    return SimpleNamespace(record={"sample_id": "one", "group_id": "a"}, r=r, z=z,
        sample=SimpleNamespace(target_psi=y, target_mask=np.ones_like(y, dtype=bool)), metric_metadata={})


def area_weights(f):
    def widths(axis):
        d = np.diff(axis)
        return np.r_[d[0] / 2, (d[:-1] + d[1:]) / 2, d[-1] / 2]
    return np.outer(widths(f.z), widths(f.r))


def test_paper_rel_l2_and_absolute_numerator_match_masked_quadrature(tmp_path):
    f = frame()
    y = f.sample.target_psi
    mask = f.sample.target_mask
    prediction = 1.3 * y + 19.0
    mask[0, 0] = False
    y[0, 0] = prediction[0, 0] = np.nan
    w = area_weights(f)[mask]
    w /= w.sum()
    delta = prediction[mask] - y[mask]
    expected_rmse = np.sqrt(np.dot(w, (delta - np.dot(w, delta)) ** 2))
    expected_amplitude = np.sqrt(np.dot(w, (y[mask] - np.dot(w, y[mask])) ** 2))
    row = score_frame(f, prediction)
    assert row["field_rmse"]["value"] == pytest.approx(expected_rmse, abs=1e-13)
    assert row["Rel-L2"] == row["field_relative_l2"]
    assert row["Rel-L2"]["value"] == pytest.approx(expected_rmse / (expected_amplitude + 1e-12))
    result = evaluate_predictions([(f, prediction)], tmp_path, {}, example_count=0)
    assert result["metrics"]["Rel-L2"] == result["metrics"]["field_relative_l2"]
    stored = json.loads((tmp_path / "records.jsonl").read_text())
    assert stored["Rel-L2"] == stored["field_relative_l2"]


def test_gradient_rmse_uses_affine_coordinates_and_vector_norm():
    f = frame()
    rr, zz = np.meshgrid(f.r, f.z)
    # Error linear in physical coordinates, so the three-point stencil is exact.
    prediction = f.sample.target_psi + 2 * rr + 3 * zz + 19
    # d/dRhat = (Rmax-Rmin)/2 d/dR, and likewise for Zhat.
    expected = np.hypot(f.r[-1] - f.r[0], 1.5 * (f.z[-1] - f.z[0]))
    assert score_frame(f, prediction)["gradient_rmse"]["value"] == pytest.approx(expected)


def test_absolute_errors_are_defined_for_constant_reference():
    f = frame()
    f.sample.target_psi[:] = 7.0
    row = score_frame(f, f.sample.target_psi + 11.0)
    assert row["Rel-L2"]["status"] == "EXCLUDED"
    assert row["gradient_relative_l2"]["status"] == "EXCLUDED"
    for name in ("field_rmse", "gradient_rmse"):
        assert row[name]["status"] == "PASS"
        assert row[name]["value"] == 0.0
    failed = score_frame(f, None)
    for name in ("field_rmse", "gradient_rmse"):
        assert failed[name]["status"] == "FAIL"


def test_absolute_errors_respect_reference_exclusion_and_empty_support():
    f = frame()
    f.metric_metadata = {"reference_qc": {"status": "EXCLUDED", "reason": "provider_qc"}}
    row = score_frame(f, None)
    for name in ("field_rmse", "gradient_rmse"):
        assert row[name]["status"] == "EXCLUDED"
        assert row[name]["reason"] == "caller_reference_qc:provider_qc"
    f.metric_metadata = {}
    f.sample.target_mask[:] = False
    f.sample.target_mask[0, :] = True
    row = score_frame(f, f.sample.target_psi + 5)
    assert row["field_rmse"]["value"] == pytest.approx(0.0)
    assert row["gradient_rmse"]["status"] == "EXCLUDED"


def test_missing_gs_rhs_excludes_equation_metric_and_preserves_failure_counts():
    f = frame()
    success = score_frame(f, f.sample.target_psi)
    failed = score_frame(f, None)
    failed["sample_id"] = "missing"
    result = aggregate_rows([success, failed])
    assert result["metrics"]["E_GS"]["status"] == "EXCLUDED"
    assert result["metrics"]["E_GS"]["eligible_records"] == 0
    assert result["metrics"]["E_GS"]["counts"]["EXCLUDED"] == 2
    for name in ("Rel-L2", "field_rmse", "gradient_rmse", "gs_operator_relative_l2"):
        endpoint = result["metrics"][name]
        assert endpoint["status"] == "FAIL"
        assert endpoint["value"] is None
        assert endpoint["counts"]["FAIL"] == 1
        assert endpoint["mathematical_error"] == "positive_infinity"
    corrupted = copy.deepcopy(success)
    corrupted["E_GS"] = {"status": "PASS", "value": None}
    assert aggregate_rows([corrupted])["metrics"]["E_GS"]["status"] == "FAIL"


def test_comparison_csv_exports_paper_names_and_missing_gs_status(tmp_path):
    f = frame()
    result = evaluate_predictions([(f, 1.3 * f.sample.target_psi)], tmp_path / "run", {}, example_count=0)
    paths = plot_comparison([result], tmp_path / "comparison")
    with next(path for path in paths if path.suffix == ".csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["Rel-L2"] == row["field_relative_l2"]
    assert float(row["Rel-L2"]) == pytest.approx(.3)
    assert row["Rel-L2_status"] == "PASS"
    assert float(row["field_rmse"]) > 0.0
    assert float(row["gradient_rmse"]) > 0.0
    assert row["E_GS"] == "" and row["E_GS_status"] == "EXCLUDED"
    assert row["E_GS_excluded_records"] == "1"
    assert "Rel-L2" in next(path for path in paths if path.suffix == ".svg").read_text()
