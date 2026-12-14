"""Real diagnostic loop: isolated statistics, native views and exact resume."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from tokareconbench.common import diagnostics
from tokareconbench.common.data import PreparedDataset, prepare_frames
from tokareconbench.common.preprocessing import Preprocessor
from test_preprocessing import frame
from test_training import tiny_config


def control_config(tmp_path, *, updates=2, sensor_count=211):
    directory = tmp_path / "prepared"
    for domain, offset in (("SIM", 0), ("REAL", 40)):
        frames = []
        for role, groups, per_group in (("train", 3, 3), ("validation", 2, 2), ("test", 1, 1)):
            for g in range(groups):
                for i in range(per_group):
                    item = frame(offset + g * 3 + i, group=f"{domain}-{role}-{g}", role=role, loops=True)
                    loops = (item.sample.sensors[-1],) * 47
                    probes = tuple(item.sample.sensors[i % 2] for i in range(164))
                    item.sample = replace(item.sample, sensors=(loops + probes)[:sensor_count])
                    frames.append(item)
        prepare_frames(frames, directory, domain=domain, release="V58.6" if domain == "REAL" else "fixture")
    return {"prepared": str(directory / "PREPARED.json"), "output": str(tmp_path / "run"),
        "models": ["DeepONet"], "model_configs": {"DeepONet": tiny_config("DeepONet")},
        "updates": updates, "train_groups": 2, "validation_groups": 2, "frames_per_group": 2,
        "batch_size": 3, "microbatch_size": 2, "validation_every": 10, "checkpoint_every": 10,
        "device": "cpu", "cpu_threads": 1}


def test_controls_fit_only_each_train_pool_and_preload_before_updates(tmp_path, monkeypatch):
    config = control_config(tmp_path)
    fit_calls, read_calls = [], []
    original_fit = Preprocessor.fit.__func__
    original_read = PreparedDataset.read_batch

    def fit(cls, factory, task, **kwargs):
        frames = list(factory())
        fit_calls.append((kwargs["source_domain"], [f.record for f in frames]))
        return original_fit(cls, lambda: iter(frames), task, **kwargs)

    def read(dataset, ids):
        read_calls.append((dataset.domain, dataset.roles, tuple(ids)))
        return original_read(dataset, ids)

    monkeypatch.setattr(Preprocessor, "fit", classmethod(fit))
    monkeypatch.setattr(PreparedDataset, "read_batch", read)
    result = diagnostics.run_controls(config)
    assert result["status"] == "COMPLETE", result
    assert len(read_calls) == 5  # SIM train/val + REAL val; REAL train/val, never per update.
    assert [source for source, _ in fit_calls] == ["SIM", "REAL"]
    for source, records in fit_calls:
        assert len(records) == 4
        assert all(r["role"] == "train" and r["sample_id"].startswith(source) for r in records)
    assert all("test" not in roles for _, roles, _ in read_calls)
    root = Path(config["output"])
    sim = json.loads((root / "SIM/deeponet/result.json").read_text())
    real = json.loads((root / "REAL/deeponet/result.json").read_text())
    assert sim["normalizer_id"] != real["normalizer_id"]
    assert set(sim["curves"][-1]["evaluation"]) == {"train", "SIM_validation", "REAL_validation"}
    assert set(real["curves"][-1]["evaluation"]) == {"train", "REAL_validation"}
    for source in ("SIM", "REAL"):
        payload = torch.load(root / source / "deeponet/last.pt", weights_only=True)
        assert payload["scope"] == "diagnostic" and not payload["formal_checkpoint_eligible"]
        assert payload["phase"] == "diagnostic" and payload["config"]["source_roles"] == ["train"]
        assert not (root / source / "deeponet/best.pt").exists()


def test_diagnostic_20_updates_equal_10_resume_10_without_statistics_refit(tmp_path, monkeypatch):
    config = control_config(tmp_path, updates=20)
    config["source_domains"] = ["SIM"]
    full_config = {**config, "output": str(tmp_path / "continuous")}
    split_config = {**config, "output": str(tmp_path / "resumed")}
    assert diagnostics.run_controls(full_config)["status"] == "COMPLETE"
    assert diagnostics.run_controls(split_config, stop_after=10)["status"] == "PAUSED"
    monkeypatch.setattr(Preprocessor, "fit", lambda *args, **kwargs: pytest.fail("resume refitted statistics"))
    resumed = diagnostics.run_controls(split_config, resume=True)
    assert resumed["status"] == "COMPLETE", resumed
    a = torch.load(tmp_path / "continuous/SIM/deeponet/last.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/SIM/deeponet/last.pt", weights_only=True)
    assert a["contract"] == b["contract"] and a["completed_updates"] == b["completed_updates"] == 20
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
    assert a["optimizer_state"]["param_groups"] == b["optimizer_state"]["param_groups"]
    histories = [[json.loads(line) for line in (tmp_path / name / "SIM/deeponet/history.jsonl").read_text().splitlines()]
                 for name in ("continuous", "resumed")]
    assert histories[0] == histories[1]


def test_diagnostics_require_211_inputs_and_never_fold_validation_into_training(tmp_path):
    config = control_config(tmp_path, sensor_count=147)
    with pytest.raises(ValueError, match="211-sensor"):
        diagnostics.run_controls(config)
    with pytest.raises(ValueError, match="only source train"):
        diagnostics.run_controls({**config, "source_roles": ["train", "validation"]})


def test_diagnostic_failure_is_kept_with_completed_update_and_no_selected_checkpoint(tmp_path, monkeypatch):
    config = control_config(tmp_path)
    config["source_domains"] = ["SIM"]
    original = diagnostics._training_losses
    def nonfinite_loss(*args, **kwargs):
        losses, gs = original(*args, **kwargs)
        return losses * float("nan"), gs
    monkeypatch.setattr(diagnostics, "_training_losses", nonfinite_loss)
    result = diagnostics.run_controls(config)
    assert result["status"] == "FAIL"
    receipt = json.loads((Path(config["output"]) / "SIM/deeponet/result.json").read_text())
    assert receipt["status"] == "FAIL" and receipt["completed_updates"] == 0
    assert receipt["selected_checkpoint"] is None


def test_diagnostic_runs_configured_gs_operator_and_logs_unweighted_term(tmp_path):
    config = control_config(tmp_path, updates=2)
    config["source_domains"] = ["SIM"]
    config["loss"] = {"field_weight": 0., "gradient_weight": 0., "gs_weight": .25,
                      "gs_mode": "operator", "gs_scale": 1.0}
    result = diagnostics.run_controls(config)
    assert result["status"] == "COMPLETE", result
    directory = Path(config["output"]) / "SIM/deeponet"
    history = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
    updates = [row for row in history if row["update"] > 0]
    assert len(updates) == 2
    for row in updates:
        assert row["gs_loss"] > 0
        assert row["loss"] == pytest.approx(.25 * row["gs_loss"], rel=1e-6)
    saved = json.loads((directory / "config.json").read_text())
    from tokareconbench.common.config import resolve_loss
    assert saved["loss"] == resolve_loss(config["loss"])
    metrics = json.loads((directory / "evaluation/train/update-000002/metrics.json").read_text())
    keys = ("updates", "batch_size", "learning_rate", "weight_decay", "grad_clip", "warmup_fraction", "min_lr_ratio", "loss")
    assert metrics["context"]["training_recipe_id"] == diagnostics.digest({key: saved[key] for key in keys})
