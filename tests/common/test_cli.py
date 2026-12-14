"""Small end-to-end public CLI checks across shared task and plot contracts."""
from dataclasses import replace
import csv
import json
from pathlib import Path

import pytest

from tokareconbench.common.cli import main
from tokareconbench.common.config import TASKS
from tokareconbench.common.data import PreparedDataset
from tokareconbench.common.preprocessing import Preprocessor
from test_training import prepared_run, tiny_config


def write_config(path, config):
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def test_t3_cli_normalize_train_evaluate_plot_compares_models_and_seeds(tmp_path):
    config = prepared_run(tmp_path, "T3", updates=2)
    # The model flag must override the file while the shared width/rank schema
    # remains valid. The source train+validation pool is specific to T3.
    config["model"] = "POD-MLP"
    config_path = write_config(tmp_path / "t3.json", config)
    normalized = main(["normalize", "--config", config_path])
    processor = Preprocessor.load(config["normalizer"])
    assert processor.manifest["fit"]["records"] == 9
    assert processor.manifest["fit"]["source_domains"] == ["SIM"]
    assert processor.manifest["physical_scales"] == {}
    assert normalized["identity"] == processor.identity

    output_a, output_b = tmp_path / "deeponet", tmp_path / "setonet"
    result_a = main(["train", "--config", config_path, "--model", "DeepONet",
                     "--output", str(output_a)])
    assert result_a["status"] == "COMPLETE"
    actual = json.loads((output_a / "config.json").read_text())
    assert actual["model"] == "DeepONet" and Path(actual["output"]) == output_a

    config_b = {**config, "model": "SetONet", "model_config": tiny_config("SetONet"), "seed": 1102}
    path_b = write_config(tmp_path / "t3-other-model.json", config_b)
    repeated = main(["normalize", "--config", path_b])
    assert repeated["identity"] == normalized["identity"]  # Seed/model do not fit a different transform.
    main(["train", "--config", path_b, "--output", str(output_b)])

    evaluation_a, evaluation_b = output_a / "evaluation", output_b / "evaluation"
    scores = [main(["evaluate", "--checkpoint", str(run / "last.pt"), "--output", str(output)])
              for run, output in ((output_a, evaluation_a), (output_b, evaluation_b))]
    assert all(score["status"] == "PASS" for score in scores)
    assert all(score["context"]["dataset_id"]["domain"] == "REAL" for score in scores)
    assert all(score["context"]["evaluation_scope"] == "t3_real_reference" for score in scores)
    assert scores[0]["context"]["normalization_contract_id"] == scores[1]["context"]["normalization_contract_id"]
    assert scores[0]["context"]["training_recipe_id"] == scores[1]["context"]["training_recipe_id"]
    assert scores[0]["context"]["training_contract_id"] != scores[1]["context"]["training_contract_id"]
    figures = main(["plot", "--runs", str(evaluation_a), str(evaluation_b), "--output", str(tmp_path / "figures")])
    comparisons = [Path(path) for path in figures if path.endswith("-comparison.csv")]
    assert len(comparisons) == 1  # A new seed/model is a series, not an incompatible panel.
    with comparisons[0].open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    assert any(path.endswith("-comparison.svg") for path in figures)
    assert any(path.endswith("-comparison.png") for path in figures)


@pytest.mark.parametrize("task", ("T4", "T5"))
def test_cross_cli_explicit_reference_field_uses_geometry_and_target_flag(tmp_path, monkeypatch, task):
    config = prepared_run(tmp_path, task, updates=2)
    config["reference_field_t"] = 1.
    config_path = write_config(tmp_path / f"{task}.json", config)
    first = main(["normalize", "--config", config_path])
    processor = Preprocessor.load(config["normalizer"])
    source, target = TASKS[task]["source"], TASKS[task]["target"]
    assert processor.manifest["mode"] == "cross_device"
    assert processor.manifest["fit"]["source_domains"] == [source]
    assert processor.manifest["fit"]["records"] == 7
    for scale in processor.manifest["physical_scales"].values():
        assert scale["b0_t"] == 1. and scale["a0_m"] == 1.
        assert scale["r0_m"] == 3. and scale["z0_m"] == 0.

    # Poison only target physical values. Its registered native grid is allowed
    # when constructing reference scales, but target values must not fit stats.
    original_getitem = PreparedDataset.__getitem__
    original_iter = PreparedDataset.iter_frames
    def getitem(dataset, index):
        frame = original_getitem(dataset, index)
        if dataset.domain != target:
            return frame
        sample = frame.sample
        changed = replace(sample,
            sensors=tuple(replace(s, value=s.value * 1e8 + 12345.) for s in sample.sensors),
            coils=tuple(replace(c, ampere_turn=c.ampere_turn * 1e8 + 12345.) for c in sample.coils),
            target_psi=tuple(value * 1e8 + 12345. for value in sample.target_psi))
        return replace(frame, sample=changed)
    def iterate(dataset, *args, **kwargs):
        assert dataset.domain != target, "normalize must not iterate the target data pool"
        return original_iter(dataset, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(PreparedDataset, "__getitem__", getitem)
        patch.setattr(PreparedDataset, "iter_frames", iterate)
        second = main(["normalize", "--config", config_path])
    assert first["identity"] == second["identity"]
    trained = main(["train", "--config", config_path])
    assert trained["status"] == "COMPLETE"
    checkpoint = Path(config["output"]) / "last.pt"
    result = main(["evaluate", "--checkpoint", str(checkpoint), "--target",
                   "--output", str(tmp_path / "zero-shot")])
    assert result["status"] == "PASS"
    assert result["context"]["dataset_id"]["domain"] == target
    assert result["context"]["actual_phase"] == "zero_shot"
    assert result["context"]["arm"] == "transfer" and result["context"]["Q"] == 0


def test_t3_cli_source_splits_use_saved_transform_and_separate_outputs(tmp_path, monkeypatch):
    config = prepared_run(tmp_path, "T3", updates=2)
    path = write_config(tmp_path / "t3.json", config)
    main(["train", "--config", path])
    run = Path(config["output"])
    checkpoint = run / "last.pt"

    def no_refit(*args, **kwargs):
        raise AssertionError("evaluation must reuse the checkpoint's transform")
    monkeypatch.setattr(Preprocessor, "fit", no_refit)
    real = main(["evaluate", "--checkpoint", str(checkpoint)])
    real_bytes = (run / "evaluation-test-metrics-v3" / "metrics.json").read_bytes()
    outputs = [run / "evaluation-test-metrics-v3"]
    for split, count in (("train", 7), ("validation", 2), ("test", 2)):
        result = main(["evaluate", "--checkpoint", str(checkpoint), "--domain", "SIM", "--split", split])
        assert result["status"] == "PASS" and result["records"] == count
        context = result["context"]
        assert context["task"] == "T3" and context["evaluation_domain"] == "SIM"
        assert context["evaluation_scope"] == "t3_source_diagnostic"
        assert context["evaluation_split"] == split
        assert context["normalization_contract_id"] == real["context"]["normalization_contract_id"]
        assert context["training_contract_id"] == real["context"]["training_contract_id"]
        output = run / ("evaluation-SIM-" + split + "-metrics-v3")
        rows = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
        assert all(row["context"]["evaluation_domain"] == "SIM" for row in rows)
        outputs.append(output)
    assert real["context"]["evaluation_domain"] == "REAL"
    assert (run / "evaluation-test-metrics-v3" / "metrics.json").read_bytes() == real_bytes
    figures = main(["plot", "--runs", *map(str, outputs), "--output", str(tmp_path / "figures")])
    assert len([path for path in figures if path.endswith("-comparison.csv")]) == 4
