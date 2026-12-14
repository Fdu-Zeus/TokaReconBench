import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tokareconbench.common.evaluation import aggregate_rows, evaluate_predictions, score_frame, resolve_evaluation_scope, cached_static_wall


def frame(sample_id="one", group_id="a", metadata=None):
    r, z = np.array([0.5, 0.8, 1.4, 2.0, 2.8]), np.array([-1.0, -0.6, 0.0, 0.4, 1.2])
    rr, zz = np.meshgrid(r, z)
    y = rr ** 2 + 0.7 * zz ** 2 + rr * zz
    return SimpleNamespace(record={"sample_id": sample_id, "group_id": group_id}, r=r, z=z,
                           sample=SimpleNamespace(target_psi=y, target_mask=np.ones_like(y, dtype=bool)),
                           metric_metadata=metadata or {})


def test_same_metric_for_all_tasks_and_gauge():
    f = frame(metadata={"psi_axis": 0.0, "psi_boundary": 10.0})
    for scale, error in ((1.0, 0.0), (1.3, 0.3), (0.0, 1.0)):
        row = score_frame(f, scale * f.sample.target_psi + 123)
        assert row["field_relative_l2"]["value"] == pytest.approx(error, abs=1e-12)
        assert row["gradient_relative_l2"]["value"] == pytest.approx(error, abs=1e-12)
        assert row["E_psi_axis_boundary"]["status"] == "PASS"
    assert score_frame(frame(), f.sample.target_psi)["E_psi_axis_boundary"]["status"] == "EXCLUDED"


def test_physical_area_weighting_and_mask():
    f = frame()
    p = f.sample.target_psi.copy()
    p[1, 1] += 2
    mask = f.sample.target_mask
    mask[0, 0] = False
    p[0, 0] = np.nan
    f.sample.target_psi[0, 0] = np.nan
    def weights(axis):
        d = np.diff(axis)
        return np.r_[d[0]/2, (d[:-1] + d[1:])/2, d[-1]/2]
    w = np.outer(weights(f.z), weights(f.r))[mask]
    w /= w.sum()
    residual = p[mask] - f.sample.target_psi[mask]
    residual -= np.dot(w, residual)
    y = f.sample.target_psi[mask]
    expected = np.sqrt(np.dot(w, residual ** 2)) / (np.sqrt(np.dot(w, (y - np.dot(w, y)) ** 2)) + 1e-12)
    row = score_frame(f, p)
    assert row["field_relative_l2"]["value"] == pytest.approx(expected, abs=1e-14)


def test_group_macro_is_not_frame_mean():
    rows = []
    for identity, group, factor in (("a1", "a", 1.1), ("a2", "a", 1.1), ("b1", "b", 1.5)):
        f = frame(identity, group)
        rows.append(score_frame(f, factor * f.sample.target_psi))
    result = aggregate_rows(iter(rows))
    assert result["metrics"]["field_relative_l2"]["value"] == pytest.approx(0.3, abs=1e-12)
    assert result["groups"] == 2


def test_failed_prediction_and_null_cannot_disappear_from_mean(tmp_path):
    a, b = frame("a", "a"), frame("b", "b")
    result = evaluate_predictions(iter([(a, a.sample.target_psi), (b, None)]), tmp_path,
                                  {"task": "T5", "population_id": "test", "normalization_contract_id": "n1"})
    endpoint = result["metrics"]["field_relative_l2"]
    assert result["status"] == "FAIL"
    assert endpoint["value"] is None
    assert endpoint["counts"]["FAIL"] == 1
    assert endpoint["failure_rate"] == 0.5
    assert endpoint["mathematical_error"] == "positive_infinity"
    text = (tmp_path / "records.jsonl").read_text()
    assert "NaN" not in text and "Infinity" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[1]["field_relative_l2"]["value"] is None
    assert (tmp_path / "examples" / "001.npz").exists()
    corrupted = copy.deepcopy(rows[0])
    corrupted["field_relative_l2"]["value"] = None
    assert aggregate_rows([corrupted])["status"] == "FAIL"


def test_reference_exclusions_do_not_count_as_prediction_failures():
    f = frame()
    f.sample.target_psi[:] = 1.0
    result = aggregate_rows([score_frame(f, None)])
    assert result["status"] == "EXCLUDED"
    assert result["metrics"]["field_relative_l2"]["eligible_records"] == 0
    assert result["metrics"]["field_relative_l2"]["failure_rate"] is None


def test_geometry_missing_wall_and_conditional_failure(monkeypatch):
    f = frame()
    row = score_frame(f, f.sample.target_psi, geometry=True)
    assert row["status"] == "PASS"
    assert row["geometry"]["reason"] == "reference_wall_unavailable"
    row["geometry"]["metrics"]["axis_error_m"] = {"status": "PASS", "value": 0.2}
    other = copy.deepcopy(row)
    other.update(sample_id="two", group_id="b")
    other["geometry"]["metrics"]["axis_error_m"] = {"status": "FAIL", "value": None}
    endpoint = aggregate_rows([row, other])["geometry"]["axis_error_m"]
    assert endpoint["status"] == "FAIL"
    assert endpoint["value"] is None
    assert endpoint["conditional_success_group_macro"] == 0.2
    assert endpoint["success_coverage"] == 0.5


def test_geometry_calls_same_extractor_on_native_prediction_and_reference(monkeypatch):
    import tokareconbench.metrics as backend
    calls = []
    def extract(psi, r, z, wall, mask=None):
        calls.append((psi.copy(), r.copy(), z.copy(), mask.copy()))
        return {"status": "no_axis", "axis": None, "lcfs": None, "xpoints": [], "topology": None}
    monkeypatch.setattr(backend, "extract_geometry", extract)
    f = frame(metadata={"wall": [[0.5, -1], [2.8, -1], [2.8, 1.2], [0.5, 1.2]]})
    prediction = f.sample.target_psi * 1.2
    score_frame(f, prediction, geometry=True)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], f.sample.target_psi)
    np.testing.assert_array_equal(calls[1][0], prediction)
    for _, r, z, mask in calls:
        np.testing.assert_array_equal(r, f.r)
        np.testing.assert_array_equal(z, f.z)
        np.testing.assert_array_equal(mask, f.sample.target_mask)


def test_contract_mixing_and_duplicate_ids_rejected():
    f = frame()
    a = score_frame(f, f.sample.target_psi)
    b = copy.deepcopy(a)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_rows([a, b])
    a["context"] = {"task": "T2", "normalization_contract_id": "a"}
    b.update(sample_id="two", context={"task": "T5", "normalization_contract_id": "b"})
    with pytest.raises(ValueError, match="contracts"):
        aggregate_rows([a, b])


def test_older_metric_records_are_not_silently_relabelled():
    f = frame()
    old = score_frame(f, f.sample.target_psi)
    old["schema"] = "tokareconbench.common-native-evaluation.v1"
    with pytest.raises(ValueError, match="older evaluation"):
        aggregate_rows([old])


def test_old_iter_cache_recovers_its_bound_wall_without_other_device_fallback(tmp_path):
    import hashlib
    wall = [[3., -4.], [9., -4.], [9., 5.], [3., 5.]]
    path = tmp_path / "mapping.json"
    raw = json.dumps({"wall_rz": wall}).encode()
    path.write_bytes(raw)
    dataset = SimpleNamespace(domain="ITER", index_path=tmp_path / "PREPARED.json",
        description={"source": {"mapping_reference": {"path": "mapping.json", "sha256": hashlib.sha256(raw).hexdigest()}}})
    assert cached_static_wall(dataset) == wall
    dataset.domain = "SIM"
    assert cached_static_wall(dataset) is None
    dataset.domain = "ITER"
    path.write_text(json.dumps({"wall_rz": wall[::-1]}))
    with pytest.raises(ValueError, match="checksum"):
        cached_static_wall(dataset)


def test_legacy_geometry_adapter_requires_explicit_mask_instead_of_guessing_zeros():
    from rdsbench.evaluation import ref_metrics as numeric
    f = frame()
    with pytest.raises(ValueError, match="explicit reference mask"):
        numeric._geometry(f.sample.target_psi, f.sample.target_psi, f.r, f.z,
            numeric._weights(f.r, f.z), [[.5, -1.], [2.8, -1.], [2.8, 1.2], [.5, 1.2]], True)


def test_topology_accuracy_includes_failures_and_equal_group_weights():
    rows = []
    # Group a: 2/3 correct. Group b: 0/1 correct. Excluded reference c
    # does not enter the denominator. Successful topology errors are all 0.
    for sid, group, status in (("a1", "a", "PASS"), ("a2", "a", "PASS"),
                               ("a3", "a", "FAIL"), ("b1", "b", "FAIL"),
                               ("c1", "c", "EXCLUDED")):
        f = frame(sid, group)
        row = score_frame(f, f.sample.target_psi)
        row["geometry"]["metrics"]["topology_error"] = {"status": status, "value": 0. if status == "PASS" else None}
        rows.append(row)
    endpoint = aggregate_rows(rows)["geometry"]["topology_error"]
    assert endpoint["status"] == "FAIL"
    assert endpoint["value"] is None
    assert endpoint["conditional_success_group_macro"] == 0.
    assert endpoint["accuracy_group_macro"] == pytest.approx(1 / 3)
    assert endpoint["eligible_records"] == 4
    assert endpoint["counts"] == {"PASS": 2, "FAIL": 2, "EXCLUDED": 1, "NOT_REQUESTED": 0}


def test_empty_evaluation_is_incomplete(tmp_path):
    assert evaluate_predictions([], tmp_path, {}, example_count=0)["status"] == "INCOMPLETE"


@pytest.mark.parametrize("domain,expected,scope", [
    (None, "REAL", "t3_real_reference"),
    ("REAL", "REAL", "t3_real_reference"),
    ("SIM", "SIM", "t3_source_diagnostic"),
])
def test_t3_evaluation_domain_is_explicit_diagnostic(domain, expected, scope):
    assert resolve_evaluation_scope({"task": "T3", "phase": "train"}, domain) == (expected, scope)


def test_other_task_evaluation_defaults_remain_unchanged():
    for task, phase, expected in (("T1", "train", "ITER"), ("T2", "train", "SIM"),
                                  ("T4", "source", "MAST"), ("T4", "target", "REAL"),
                                  ("T5", "source", "ITER"), ("T5", "zero_shot", "SIM")):
        config = {"task": task, "phase": phase}
        assert resolve_evaluation_scope(config)[0] == expected
        with pytest.raises(ValueError, match="only supported for T3"):
            resolve_evaluation_scope(config, "SIM")


def test_diagnostic_and_reference_scopes_never_aggregate_as_one_population():
    f = frame()
    a = score_frame(f, f.sample.target_psi)
    a["context"] = {"task": "T3", "evaluation_scope": "t3_source_diagnostic"}
    b = copy.deepcopy(a)
    b["sample_id"] = "two"
    b["context"]["evaluation_scope"] = "t3_real_reference"
    with pytest.raises(ValueError, match="contracts"):
        aggregate_rows([a, b])


def diverted_frame():
    # Analytic single-null field: axis at (3, 0), active saddle at (3, 0.7).
    r, z = np.linspace(1.5, 4.5, 81), np.linspace(-1, 1.5, 81)
    rr, zz = np.meshgrid(r, z)
    y = (rr - 3) ** 2 / 2 + zz ** 2 / 2 - zz ** 3 / (3 * .7)
    wall = [[1.6, -.9], [4.4, -.9], [4.4, 1.4], [1.6, 1.4]]
    # Deliberately incompatible provider metadata must not define one side of
    # the common symmetric score, including an extra non-active X point.
    metadata = {"wall": wall, "ra": 999., "za": 999., "surfs": [[999., 999.]],
                "rx": [3., 3.], "zx": [.7, -.7], "diverted": False}
    return SimpleNamespace(record={"sample_id": "analytic", "group_id": "a"}, r=r, z=z,
        sample=SimpleNamespace(target_psi=y, target_mask=np.ones_like(y, dtype=bool)),
        metric_metadata=metadata)


@pytest.mark.parametrize("offset", [0., 17.])
def test_real_extractor_reference_self_consistency_ignores_all_provider_xpoints(offset):
    f = diverted_frame()
    row = score_frame(f, f.sample.target_psi + offset, geometry=True)
    g = row["geometry"]
    assert g["status"] == "PASS"
    assert g["provider_contour_used"] is False
    assert g["reference_topology"] == g["prediction_topology"] == "diverted"
    assert g["reference_xpoint_count"] == g["prediction_xpoint_count"] == 1
    for name in ("axis_error_m", "x_error_m", "lcfs_hd95_m", "topology_error"):
        assert g["metrics"][name]["status"] == "PASS"
        assert g["metrics"][name]["value"] == pytest.approx(0., abs=1e-8)
    assert g["metrics"]["lcfs_iou"]["value"] == pytest.approx(1.)


def test_real_extractor_missing_prediction_preserves_geometry_failures():
    f = diverted_frame()
    passed = score_frame(f, f.sample.target_psi, geometry=True)
    failed = score_frame(f, None, geometry=True)
    failed["sample_id"] = "missing"
    result = aggregate_rows([passed, failed])
    assert result["status"] == "FAIL"
    for name in ("axis_error_m", "x_error_m", "lcfs_hd95_m", "topology_error"):
        endpoint = result["geometry"][name]
        assert endpoint["status"] == "FAIL" and endpoint["value"] is None
        assert endpoint["counts"]["FAIL"] == 1
        assert endpoint["conditional_success_group_macro"] == pytest.approx(0.)
        assert endpoint["success_coverage"] == .5
