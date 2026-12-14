"""GS recipes traverse the real prepared-reader, transform, optimizer and resume."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tokareconbench.common import training
from tokareconbench.common.config import load_config, resolve_loss
from tokareconbench.common.data import PreparedDataset, prepare_frames
from test_training import prepared_run, load


def equation_data(config, tmp_path):
    with PreparedDataset(config["prepared"], "SIM", ("train", "validation", "test"), task="T2") as dataset:
        frames = list(dataset.iter_frames())
    bound = []
    for frame in frames:
        # Analytic source for the fixture psi = .1*(i+1)*(Rbar + Zbar**2),
        # Rbar=(R-3)/2, Zbar=Z/2: Dpsi=.05*(i+1)*(1-1/R).
        index = int(frame.record["sample_id"].split(":")[-1])
        rr, _ = np.meshgrid(frame.r, frame.z)
        rhs = .05 * (index + 1) * (1 - 1 / rr)
        mask = np.asarray(frame.sample.target_mask).reshape(rhs.shape)
        source = {"rhs": rhs.tolist(), "rhs_units": "T", "plasma_mask": mask.tolist(),
                  "provenance": "analytic-manufactured-fixture"}
        bound.append(replace(frame, metric_metadata={**frame.metric_metadata, "gs": source}))
    config["prepared"] = str(prepare_frames(bound, tmp_path / "gs-prepared", domain="SIM", release="fixture"))
    return bound


@pytest.mark.parametrize("mode", ["operator", "equation"])
def test_gs_training_resume_and_evaluation_keep_recipe_and_exact_updates(tmp_path, mode):
    config = prepared_run(tmp_path, updates=4)
    if mode == "equation":
        equation_data(config, tmp_path)
    config["loss"] = {"gs_weight": .2, "gs_mode": mode, "gs_scale": .5}
    full = {**config, "output": str(tmp_path / "full")}
    resumed = {**config, "output": str(tmp_path / "resumed")}
    assert training.train(full)["status"] == "COMPLETE"
    assert training.train(resumed, stop_after=2)["status"] == "PAUSED"
    checkpoint = Path(resumed["output"]) / "last.pt"
    assert training.train(resumed, resume=checkpoint)["completed_updates"] == 4
    a, b = load(Path(full["output"]) / "last.pt"), load(checkpoint)
    assert b["contract"]["loss"] == resolve_loss(config["loss"])
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
    histories = [[json.loads(s) for s in (Path(c["output"]) / "history.jsonl").read_text().splitlines()]
                 for c in (full, resumed)]
    assert [(r["loss"], r["gs_loss"], r["sample_ids_sha256"]) for r in histories[0]] == [
        (r["loss"], r["gs_loss"], r["sample_ids_sha256"]) for r in histories[1]]
    assert all(np.isfinite(r["gs_loss"]) and r["gs_loss"] > 0 for r in histories[0])
    scores = training.evaluate(checkpoint)
    assert scores["metrics"]["Rel-L2"] == scores["metrics"]["field_relative_l2"]
    assert scores["metrics"]["E_GS"]["status"] == ("PASS" if mode == "equation" else "EXCLUDED")
    changed = {**resumed, "loss": {**config["loss"], "gs_weight": .3}}
    with pytest.raises(ValueError, match="resume changes"):
        training.train(changed, resume=checkpoint)


def test_equation_missing_source_fails_run_instead_of_falling_back(tmp_path):
    config = prepared_run(tmp_path, updates=1)
    config["loss"] = {"gs_weight": 1., "gs_mode": "equation"}
    with pytest.raises(ValueError):
        training.train(config)
    result = json.loads((Path(config["output"]) / "result.json").read_text())
    assert result["status"] == "FAIL" and result["completed_updates"] == 0


def test_declared_missing_auxiliary_keeps_training_ids_coverage_and_resume(tmp_path, monkeypatch):
    from tokareconbench.common.gs_sources import GSReferenceUnavailable
    config = prepared_run(tmp_path, updates=4)
    equation_data(config, tmp_path)
    config["loss"] = {"gs_weight": .2, "gs_mode": "equation", "gs_scale": .5}
    original = training.physical_source
    def partial(frame):
        if int(frame.record["sample_id"].split(":")[-1]) % 2 == 0:
            raise GSReferenceUnavailable("gs_mast_lcfs_missing")
        return original(frame)
    monkeypatch.setattr(training, "physical_source", partial)
    full = {**config, "output": str(tmp_path / "full")}
    resumed = {**config, "output": str(tmp_path / "resumed")}
    a = training.train(full)
    training.train(resumed, stop_after=2)
    b = training.train(resumed, resume=Path(resumed["output"]) / "last.pt")
    assert a["status"] == b["status"] == "COMPLETE"
    assert a["gs_coverage"] == b["gs_coverage"]
    assert 0 < a["gs_coverage"]["excluded_presentations"] < 4 * config["batch_size"]
    assert sum(a["gs_coverage"].values()) == 4 * config["batch_size"]
    with PreparedDataset(config["prepared"], "SIM", "train", task="T2") as dataset:
        assert set(json.loads((Path(full["output"]) / "train_ids.json").read_text())) == set(dataset.ids)
    left, right = load(Path(full["output"]) / "last.pt"), load(Path(resumed["output"]) / "last.pt")
    assert left["gs_coverage"] == right["gs_coverage"]
    for name in left["model_state"]:
        torch.testing.assert_close(left["model_state"][name], right["model_state"][name], rtol=0, atol=0)
    rows = [json.loads(s) for s in (Path(full["output"]) / "history.jsonl").read_text().splitlines()]
    for row in rows:
        assert row["gs_eligible_records"] + row["gs_excluded_records"] == config["batch_size"]
        assert row["gs_excluded_records"] == len(row.get("gs_reference_exclusions", []))
    assert all(item["reason"] == "gs_mast_lcfs_missing" for row in rows for item in row.get("gs_reference_exclusions", []))


def test_all_declared_missing_auxiliaries_do_not_claim_a_completed_gs_comparison(tmp_path, monkeypatch):
    from tokareconbench.common.gs_sources import GSReferenceUnavailable
    config = prepared_run(tmp_path, updates=2)
    config["loss"] = {"gs_weight": .2, "gs_mode": "equation"}
    def missing(frame):
        raise GSReferenceUnavailable("gs_mast_lcfs_missing")
    monkeypatch.setattr(training, "physical_source", missing)
    result = training.train(config)
    assert result["completed_updates"] == 2  # Field losses and all samples still trained.
    assert result["status"] == "FAIL" and result["selected_checkpoint"] is None
    assert result["reason"] == "no_eligible_gs_reference_presentations"
    assert result["gs_coverage"]["excluded_presentations"] == 2 * config["batch_size"]


def test_rhs_follows_amplitude_and_sign_augmentation_without_mutating_cache(tmp_path):
    config = prepared_run(tmp_path, updates=1)
    physical = equation_data(config, tmp_path)[0]
    before = np.array(physical.metric_metadata["gs"]["rhs"])
    loader = training.PreparedLoader(None, None, "SIM", augmentation={"amplitude": [2., 2.]})
    augmented = loader._augment(physical)
    np.testing.assert_array_equal(physical.metric_metadata["gs"]["rhs"], before)
    np.testing.assert_allclose(augmented.metric_metadata["gs"]["rhs"], 2 * before)
    # A j_phi binding must transform identically to its equivalent RHS.
    source = {**physical.metric_metadata["gs"], "j_phi": before.tolist(), "j_phi_units": "A/m^2"}
    source.pop("rhs"); source.pop("rhs_units")
    current_frame = replace(physical, metric_metadata={"gs": source})
    np.testing.assert_allclose(loader._augment(current_frame).metric_metadata["gs"]["j_phi"], 2 * before)


def test_cross_device_gs_uses_physical_axes_and_inverse_psi_slope(tmp_path):
    from tokareconbench.common.preprocessing import Preprocessor
    from tokareconbench.common.gs import gs_operator
    config = prepared_run(tmp_path, "T5", updates=1)
    processor = Preprocessor.load(config["normalizer"])
    with PreparedDataset(config["prepared"], "ITER", "train", task="T5") as dataset:
        prepared = [processor.prepare(dataset[0], "ITER")]
    p = prepared[0]
    target, mask = p.views.field.target_psi, p.views.field.target_mask
    rr, zz = np.meshgrid(p.physical.r, p.physical.z)
    physical_error = .2 * rr ** 2 + .3 * zz ** 2 + .1 * rr
    physical_unit = processor.inverse_psi(np.array([0., 1.]), "ITER")
    prediction = (target + target.new_tensor(physical_error)[None] / np.diff(physical_unit).item()).requires_grad_()
    recipe = resolve_loss({"field_weight": 0., "gradient_weight": 0., "gs_weight": 1., "gs_scale": .7})
    total, gs = training._training_losses(prediction, target, mask, prepared, processor, "ITER", recipe)
    # Analytic D(error)=.6-.1/R, with identical native five-point support.
    _, support = gs_operator(target, p.physical.r, p.physical.z, mask)
    expected = torch.sqrt(1 + target.new_tensor((.6 - .1 / rr[1:-1, 1:-1]) / .7).square()) - 1
    torch.testing.assert_close(gs[0], expected[support[0]].mean(), rtol=2e-5, atol=2e-6)
    total.sum().backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.abs().sum() > 0


def test_loss_config_is_resolved_from_public_json_and_rejects_bad_scale(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"task": "T2", "loss": {"gs_weight": .5, "gs_mode": "operator"}}))
    assert load_config(path)["loss"] == resolve_loss({"gs_weight": .5})
    for bad in ({"gs_scale": 0}, {"gs_weight": -1}, {"gs_mode": "vacuum"}, {"gs_scale": float("nan")}):
        with pytest.raises(ValueError):
            resolve_loss(bad)
    config = prepared_run(tmp_path / "ridge", updates=1)
    config.update(model="POD-Ridge", loss={"gs_weight": 1.})
    with pytest.raises(ValueError, match="closed-form"):
        training.train(config)


@pytest.mark.parametrize("task", ["T2", "T5"])
def test_probe_loss_runs_through_common_training_and_records_component(tmp_path, task):
    config = prepared_run(tmp_path, task, updates=2)
    config["loss"] = {"probe_weight": .2, "probe_scale": .05}
    result = training.train(config)
    assert result["status"] == "COMPLETE"
    rows = [json.loads(line) for line in (Path(config["output"]) / "history.jsonl").read_text().splitlines()]
    assert all(row["probe_loss"] > 0 and np.isfinite(row["probe_loss"]) for row in rows)
    saved = load(Path(config["output"]) / "last.pt")
    assert saved["contract"]["loss"]["probe_weight"] == .2
