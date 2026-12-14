"""Exercise real common training/resume/evaluation and all eleven model cores."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tokareconbench.common import training
from tokareconbench.common.config import DEFAULTS, TASKS, MODEL_NAMES
from tokareconbench.common.data import prepare_frames, PreparedDataset
from tokareconbench.common.preprocessing import Preprocessor
from rdsbench.unified.models import build_model, default_model_config, normalize_model_name
from test_preprocessing import frame as sample_frame, SCALES


def tiny_config(name):
    name = normalize_model_name(name)
    config = default_model_config(name)
    a = config["architecture"]
    if name == "fno":
        a.update(n_modes=[4, 4], hidden_channels=8, n_layers=2)
    elif name == "unet":
        a.update(widths=[8, 16, 32, 64], groups=8)
    elif name == "geodeeponet":
        a.update(set_hidden_dim=16, set_embedding_dim=16, branch_hidden_dim=16,
                 trunk_hidden_dim=16, latent_dim=8)
    elif name == "geotransformer":
        a.update(d_model=24, heads=4, context_layers=1, latent_tokens=8,
                 latent_layers=1, query_layers=1, feed_forward_expansion=2,
                 query_chunk=128)
    else:
        a.update(width=8, rank=8)
        if name == "gino": a.update(latent_size=4, query_chunk=128)
    return config


def prepared_run(tmp_path, task="T2", *, updates=20, selection="last"):
    source, target = TASKS[task]["source"], TASKS[task]["target"]
    train = [sample_frame(i, group=f"g{i // 3}") for i in range(7)]
    val = [sample_frame(i + 10, group=f"v{i}", role="validation") for i in range(2)]
    test = [sample_frame(i + 20, group=f"t{i}", role="test") for i in range(2)]
    directory = tmp_path / "prepared"
    index = prepare_frames(train + val + test, directory, domain=source,
                           release="V58.6" if source == "REAL" else "fixture", chunk_frames=3)
    if target != source:
        prepare_frames(train + val + test, directory, domain=target,
                       release="V58.6" if target == "REAL" else "fixture", chunk_frames=3)
    scales = {"ITER": SCALES["ITER"], "MAST": SCALES["ITER"],
              "SIM": SCALES["EXL"], "REAL": SCALES["EXL"]} if task in ("T4", "T5") else None
    normalization_train = train
    if task == "T3":
        normalization_train = train + [type(f)(**{**vars(f), "record": {**f.record, "role": "train"}}) for f in val]
    processor = Preprocessor.fit(lambda: iter(normalization_train), task, scales, source_domain=source)
    normalizer = tmp_path / "normalizer.json"
    processor.save(normalizer)
    return {**DEFAULTS, "task": task, "phase": "source" if task in ("T4", "T5") else "train",
            "model": "DeepONet", "model_config": tiny_config("DeepONet"),
            "seed": 1101, "updates": updates, "selection": selection,
            "prepared": str(index), "normalizer": str(normalizer), "output": str(tmp_path / "run"),
            "batch_size": 4, "microbatch_size": 2, "checkpoint_every": 5,
            "validation_every": 5, "cache_frames": 8, "cpu_threads": 1,
            "device": "cpu", "arm": "none"}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_training_numerical_failure_is_recorded(tmp_path, monkeypatch):
    config = prepared_run(tmp_path, updates=2)
    original = training.native_loss
    monkeypatch.setattr(training, "native_loss", lambda *args, **kwargs: original(*args, **kwargs) * float("nan"))
    with pytest.raises(FloatingPointError, match="nonfinite"):
        training.train(config)
    result = json.loads((Path(config["output"]) / "result.json").read_text())
    assert result["status"] == "FAIL" and result["selected_checkpoint"] is None
    assert result["completed_updates"] == 0


@pytest.mark.parametrize("name", ("POD-MLP", "POD-Ridge"))
def test_pod_resume_reuses_saved_basis_without_scanning_labels(tmp_path, monkeypatch, name):
    config = prepared_run(tmp_path, updates=2)
    config.update(model=name, model_config=tiny_config(name))
    training.train(config, stop_after=1)
    def no_refit(*args, **kwargs):
        raise AssertionError("resume must reuse the saved POD/Ridge state")
    monkeypatch.setattr(training, "_pod_fit", no_refit)
    monkeypatch.setattr(training, "_ridge_fit", no_refit)
    result = training.train(config, resume=Path(config["output"]) / "last.pt")
    assert result["status"] == "COMPLETE"


def test_zero_rank_ridge_remains_loadable_evaluable_and_resumable(tmp_path, monkeypatch):
    from types import SimpleNamespace
    config = prepared_run(tmp_path, updates=2)
    config.update(model="POD-Ridge", model_config=tiny_config("POD-Ridge"))
    monkeypatch.setattr(training, "_pod_fit", lambda *args: SimpleNamespace(rank=0, basis=torch.empty(0, 4096)))
    assert training.train(config)["status"] == "DEGENERATE"
    checkpoint = Path(config["output"]) / "last.pt"
    assert training.evaluate(checkpoint)["status"] == "PASS"
    assert training.train(config, resume=checkpoint)["status"] == "DEGENERATE"


def test_continuous_20_matches_exit10_resume10_samples_lr_updates_weights(tmp_path, monkeypatch):
    config = prepared_run(tmp_path)
    observed = []
    original = training.PreparedLoader.get
    def get(loader, ids):
        observed.extend(ids)
        return original(loader, ids)
    monkeypatch.setattr(training.PreparedLoader, "get", get)
    full_config = {**config, "output": str(tmp_path / "continuous")}
    full = training.train(full_config)
    full_ids, observed[:] = list(observed), []
    split_config = {**config, "output": str(tmp_path / "resumed")}
    stopped = training.train(split_config, stop_after=10)
    assert stopped["status"] == "PAUSED" and stopped["completed_updates"] == 10
    resumed = training.train(split_config, resume=tmp_path / "resumed" / "last.pt")
    assert full["completed_updates"] == resumed["completed_updates"] == 20
    assert full_ids == observed and len(observed) == 20 * config["batch_size"]
    a, b = load(tmp_path / "continuous" / "last.pt"), load(tmp_path / "resumed" / "last.pt")
    assert a["contract"] == b["contract"]
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
    assert a["optimizer_state"]["param_groups"] == b["optimizer_state"]["param_groups"]
    for state_a, state_b in zip(a["optimizer_state"]["state"].values(), b["optimizer_state"]["state"].values()):
        for key in state_a:
            torch.testing.assert_close(state_a[key], state_b[key], rtol=0, atol=0)
    history_a = [json.loads(line) for line in (tmp_path / "continuous" / "history.jsonl").read_text().splitlines()]
    history_b = [json.loads(line) for line in (tmp_path / "resumed" / "history.jsonl").read_text().splitlines()]
    assert [(r["update"], r["learning_rate"], r["loss"]) for r in history_a] == [
        (r["update"], r["learning_rate"], r["loss"]) for r in history_b]


def test_source_checkpoint_selected_only_by_source_validation(tmp_path):
    config = prepared_run(tmp_path, "T5", updates=10, selection="source_validation_min")
    result = training.train(config)
    history = [json.loads(line) for line in (Path(config["output"]) / "history.jsonl").read_text().splitlines()]
    measured = [r for r in history if r.get("validation") is not None]
    expected = min(measured, key=lambda r: r["validation"])["update"]
    assert result["selected_checkpoint"] == "best.pt"
    selected = load(Path(config["output"]) / "best.pt")
    assert selected["completed_updates"] == expected
    assert selected["best_validation"] == min(row["validation"] for row in measured)


def test_all_failed_source_validation_keeps_failure_without_selecting_last(tmp_path, monkeypatch):
    config = prepared_run(tmp_path, "T5", updates=2, selection="source_validation_min")
    def failed(rows):
        list(rows)  # Exercise the evaluator input consumption before failure injection.
        return {"status": "FAIL", "metrics": {"field_relative_l2": {"status": "FAIL", "value": None}}}
    monkeypatch.setattr(training, "aggregate_rows", failed)
    result = training.train(config)
    assert result["status"] == "FAIL" and result["selected_checkpoint"] is None
    assert result["reason"] == "all_source_validation_failed"
    assert (Path(config["output"]) / "last.pt").is_file()
    assert not (Path(config["output"]) / "best.pt").exists()


@pytest.mark.parametrize("task", ["T1", "T2", "T3", "T4", "T5"])
def test_each_task_trains_and_evaluates_native_intended_domain(tmp_path, task):
    config = prepared_run(tmp_path, task, updates=2)
    result = training.train(config)
    assert result["status"] == "COMPLETE"
    # T5 source must never consume the sealed T1 ITER test partition.
    score = training.evaluate(Path(config["output"]) / "last.pt",
                              split="validation" if task in ("T4", "T5") else "test", geometry=False)
    assert score["status"] == "PASS"
    if task in ("T4", "T5"):
        target = {**config, "phase": "target", "arm": "scratch", "budget": 1,
                  "parent": str(Path(config["output"]) / "last.pt"), "output": str(tmp_path / "scratch")}
        target_result = training.train(target)
        assert target_result["status"] == "COMPLETE"
        assert load(Path(target["output"]) / "last.pt")["normalizer_id"] == load(Path(config["output"]) / "last.pt")["normalizer_id"]
        assert training.evaluate(Path(target["output"]) / "last.pt", split="test")["status"] == "PASS"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_all_eleven_real_model_cores_forward_and_backward_on_cross_coordinates(name):
    torch.set_num_threads(1)
    frames = [sample_frame(i) for i in range(3)]
    processor = Preprocessor.fit(lambda: iter(frames), "T5", SCALES, source_domain="ITER")
    prepared = [processor.prepare(f, "ITER") for f in frames[:2]]
    assert float(prepared[0].r_bar.abs().max()) > 1.  # Exercise actual R0/a0 coordinates.
    name_key = normalize_model_name(name)
    kwargs = {}
    if name_key in ("pod_mlp", "pod_ridge"):
        generator = torch.Generator().manual_seed(812)
        basis = torch.linalg.qr(torch.randn(4096, 4, generator=generator)).Q.T.contiguous()
        kwargs["pod_basis"] = basis
        if name_key == "pod_ridge": kwargs["ridge_weights"] = torch.zeros(1537, 4)
    model = build_model(name, tiny_config(name), init_seed=1101, **kwargs)
    prediction = training._model_predictions(model, prepared, "cpu", 2)
    assert set(prediction) == {0, 1}
    assert all(value.shape == (9, 9) and torch.isfinite(value).all() for value in prediction.values())
    if any(p.requires_grad for p in model.parameters()):
        loss = sum(value.square().mean() for value in prediction.values())
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
