import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tokareconbench.common.types import PhysicalFrame


spec = importlib.util.spec_from_file_location("loss_matrix_calibrate",
    Path(__file__).resolve().parents[2] / "scripts/loss_matrix_calibrate.py")
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


def test_selection_is_order_seed_model_independent_and_capped():
    ids = ["sample:" + str(i) for i in range(400)]
    selected = calibration.selected_ids(ids)
    assert len(selected) == 256
    assert selected == calibration.selected_ids(ids[::-1])
    assert calibration.selected_ids(ids, 8) == selected[:8]
    with pytest.raises(ValueError, match="256"):
        calibration.selected_ids(ids, 257)


class Dataset:
    domain = "ITER"
    roles = ("train",)
    identity = {"domain": "ITER", "roles": ["train"], "population": "manufactured"}
    ids = ["a", "b"]

    def __init__(self):
        self.requested = []

    def read_batch(self, ids):
        self.requested.extend(ids)
        return [PhysicalFrame({"sample_id": sid, "role": "train"}, None,
            SimpleNamespace(target_mask=np.ones((5, 5), bool), target_psi=np.zeros((5, 5)),
                sensors=[SimpleNamespace(value=2. if sid == "a" else 4.,
                    sensor_type=calibration.SensorType.MAGNETIC_PROBE,
                    installed=True, valid=True, orientation_valid=True)]),
            np.linspace(.5, 1.5, 5), np.linspace(-1., 1., 5),
            {"gs": {"rhs": np.ones((5, 5)) * (3. if sid == "a" else 6.),
                    "plasma_mask": np.ones((5, 5), bool), "rhs_units": "T", "provenance": "manufactured"}}, {})
                for sid in ids]


def test_scales_are_source_only_and_transfer_via_fixed_b0(monkeypatch):
    monkeypatch.setattr(calibration, "build_probe_plan", lambda frame: SimpleNamespace(sensor_indices=(0,)))
    dataset = Dataset()
    config = {"task": "T5", "scales": {"ITER": {"b0": 2.}, "SIM": {"b0": .5}}}
    result = calibration.calibrate(config, dataset)
    assert set(dataset.requested) == {"a", "b"}
    assert result["source_physical_scales_T"]["gs_scale"] == pytest.approx(np.sqrt(22.5))
    assert result["source_physical_scales_T"]["probe_scale"] == pytest.approx(np.sqrt(10))
    for key in ("gs_scale", "probe_scale"):
        assert result["scales_by_domain"]["SIM"][key] == pytest.approx(result["scales_by_domain"]["ITER"][key] / 4)
    assert result["coverage"]["gs_nodes_total"] == 18
    assert result["coverage"]["probe_channels_total"] == 2
    assert not result["target_observations_used"]
    assert not result["validation_or_test_used"]


def test_non_training_and_empty_probe_are_not_silently_removed(monkeypatch):
    dataset = Dataset()
    dataset.roles = ("test",)
    with pytest.raises(ValueError, match="TRAIN"):
        calibration.calibrate({"task": "T1"}, dataset)
    dataset.roles = ("train",)
    monkeypatch.setattr(calibration, "build_probe_plan", lambda frame: SimpleNamespace(sensor_indices=()))
    with pytest.raises(ValueError, match="probe support"):
        calibration.calibrate({"task": "T1"}, dataset)


def test_cross_reference_must_be_positive_but_within_uses_no_nondimensionalization():
    assert calibration.field_references({"task": "T3"}) == {"SIM": 1., "REAL": 1.}
    with pytest.raises(ValueError, match="B0"):
        calibration.field_references({"task": "T5", "reference_field_t": 0.})


def test_explicit_measurement_only_calibration_never_invents_probe_forward(monkeypatch):
    monkeypatch.setattr(calibration, "build_probe_plan", lambda frame: pytest.fail("probe calibration was disabled"))
    result = calibration.calibrate({"task": "T1", "loss_calibration_probe": False}, Dataset())
    assert result["scales_by_domain"]["ITER"]["probe_scale"] == pytest.approx(np.sqrt(10))
    assert result["coverage"]["probe_channels_total"] == 2
    assert result["coverage"]["legal_forward_probe_channels_total"] == 0
    assert result["source_physical_scales_T"]["gs_scale"] > 0
    assert not result["probe_calibration"]["probe_forward_supported"]


def test_declared_missing_gs_keeps_fixed_ids_and_probe_scale(monkeypatch):
    from tokareconbench.common.gs_sources import GSReferenceUnavailable
    monkeypatch.setattr(calibration, "build_probe_plan", lambda frame: SimpleNamespace(sensor_indices=(0,)))
    original = calibration.physical_source
    def partial(frame):
        if frame.record["sample_id"] == "a":
            raise GSReferenceUnavailable("gs_mast_lcfs_missing")
        return original(frame)
    monkeypatch.setattr(calibration, "physical_source", partial)
    result = calibration.calibrate({"task": "T1"}, Dataset())
    assert set(result["source_ids"]) == {"a", "b"}
    assert result["record_count"] == 2
    assert result["coverage"]["gs_eligible_records"] == result["coverage"]["gs_excluded_records"] == 1
    assert result["source_physical_scales_T"] == {"gs_scale": 6., "probe_scale": pytest.approx(np.sqrt(10))}
    excluded = next(row for row in result["coverage"]["records"] if row["sample_id"] == "a")
    assert excluded["gs_status"] == "EXCLUDED" and excluded["gs_reason"] == "gs_mast_lcfs_missing"


def test_calibration_does_not_swallow_bad_binding_or_accept_all_missing(monkeypatch):
    from tokareconbench.common.gs_sources import GSReferenceUnavailable
    monkeypatch.setattr(calibration, "build_probe_plan", lambda frame: SimpleNamespace(sensor_indices=(0,)))
    def malformed(frame):
        raise ValueError("gs_source_units_differ")
    monkeypatch.setattr(calibration, "physical_source", malformed)
    with pytest.raises(ValueError, match="units_differ"):
        calibration.calibrate({"task": "T1"}, Dataset())
    def missing(frame):
        raise GSReferenceUnavailable("gs_mast_lcfs_missing")
    monkeypatch.setattr(calibration, "physical_source", missing)
    with pytest.raises(ValueError, match="no eligible GS"):
        calibration.calibrate({"task": "T1"}, Dataset())
