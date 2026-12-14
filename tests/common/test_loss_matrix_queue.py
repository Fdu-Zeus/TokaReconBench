"""Queue decisions and CLI bindings without GPU or training dependencies."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


spec = importlib.util.spec_from_file_location("loss_matrix_queue",
    Path(__file__).resolve().parents[2] / "scripts" / "loss_matrix_queue.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_seed_priority_and_dependencies():
    jobs = [{"seed": s, "id": str(s)} for s in (1103, 1101, 1102)]
    assert [j["seed"] for j in sorted(jobs, key=queue.priority)] == [1101, 1102, 1103]
    job = {"dependencies": ["source"]}
    assert queue.dependency_state(job, {"source": {"status": "COMPLETE"}})[0] == "READY"
    assert queue.dependency_state(job, {"source": {"status": "RUNNING"}})[0] == "WAIT"
    assert queue.dependency_state(job, {"source": {"status": "FAIL"}})[0] == "BLOCKED"
    assert queue.dependency_state(job, {})[0] == "BLOCKED"
    assert queue.dependency_state({"enabled": False, "reason": "no physical RHS"}, {}) == ("BLOCKED", "no physical RHS")


def test_required_files_wait_until_all_local_receipts_exist(tmp_path):
    prepared, raw = tmp_path / "TRANSFER_REAL_RECEIPT.json", tmp_path / "RAW_REAL_READY"
    job = {"dependencies": ["source"], "required_files": [str(prepared), str(raw)]}
    statuses = {"source": {"status": "COMPLETE"}}
    state, reason = queue.dependency_state(job, statuses)
    assert state == "WAIT" and "required files unavailable:" in reason
    prepared.write_text("presence only; deliberately not JSON")
    assert queue.dependency_state(job, statuses)[0] == "WAIT"
    raw.touch()
    assert queue.dependency_state(job, statuses) == ("READY", None)


def test_explicit_parent_uses_actual_selected_checkpoint_without_rewriting_config(tmp_path):
    checkpoint = tmp_path / "source" / "last.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    original = tmp_path / "frozen.json"
    original.write_text(json.dumps({"parent": "/wrong/best.pt", "output": "/output"}))
    before = original.read_bytes()
    job = {"config": str(original), "dependencies": ["source"]}
    effective = queue.effective_config(job, {"source": {"status": "COMPLETE", "selected_checkpoint": str(checkpoint)}}, tmp_path / "effective.json")
    assert effective["parent"] == str(checkpoint)
    assert effective["device"] == "cuda:0"
    assert original.read_bytes() == before
    with pytest.raises(ValueError, match="not available"):
        queue.effective_config(job, {"source": {"status": "FAIL"}}, tmp_path / "bad.json")


def test_commands_and_gpu_namespace():
    manifest = {"python": "/env/python", "code": "/code", "environment": {"TOKARECON_GNOT_REFERENCE": "/gnot"}}
    job = {"evaluation": {"split": "test", "geometry": True, "target": True, "domain": "REAL"}}
    assert queue.commands(manifest, job, "/config.json") == ["/env/python", "-m", "tokareconbench", "train", "--config", "/config.json", "--device", "cuda:0"]
    evaluation = queue.commands(manifest, job, "/config.json", "/source/last.pt")
    assert evaluation[3] == "evaluate"
    assert "--geometry" in evaluation and "--target" in evaluation
    assert evaluation[evaluation.index("--checkpoint") + 1] == "/source/last.pt"
    assert queue.commands(manifest, {}, "/config.json", "/source/last.pt") is None
    env = queue.environment(manifest, job, 6)
    assert env["CUDA_VISIBLE_DEVICES"] == "6"
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["TOKARECON_GNOT_REFERENCE"] == "/gnot"


def test_gpu_compute_occupancy_uses_uuid_not_utilization():
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout="0, GPU-a, 1600\n1, GPU-b, 0\n" if "--query-gpu=index,uuid,memory.used" in args else "GPU-a, 2345\n")
    inventory, occupied = queue.gpu_inventory(run)
    assert inventory == {0: "GPU-a", 1: "GPU-b"}
    assert occupied == {"GPU-a"}
    assert len(calls) == 2


def test_shared_gpu_requires_all_commands_and_total_memory_under_explicit_cap():
    devices = "0, GPU-a, 1695\n1, GPU-b, 5000\n2, GPU-c, 1000\n3, GPU-d, N/A\n"
    apps = "GPU-a, 11\nGPU-a, 12\nGPU-b, 13\nGPU-c, 14\nGPU-d, 15\n"
    def run(args, **kwargs):
        return SimpleNamespace(stdout=devices if "--query-gpu=index,uuid,memory.used" in args else apps)
    commands = {"11": "python -m tokareconbench evaluate --checkpoint /old/one.pt",
                "12": "python -m tokareconbench evaluate --checkpoint /old/two.pt",
                "13": "python -m tokareconbench evaluate --checkpoint /old/three.pt",
                "14": "python -m tokareconbench train --config /new/run.json",
                "15": "python -m tokareconbench evaluate --checkpoint /old/four.pt"}
    _, occupied = queue.gpu_inventory(run, shared_gpu_process_patterns=[" -m tokareconbench evaluate "],
                                     max_shared_memory_mib=4096, read_command=commands.get)
    assert occupied == {"GPU-b", "GPU-c", "GPU-d"}
    # An unknown/replaced process prevents sharing even when another matches.
    commands["12"] = ""
    _, occupied = queue.gpu_inventory(run, shared_gpu_process_patterns=[" -m tokareconbench evaluate "],
                                     max_shared_memory_mib=4096, read_command=commands.get)
    assert occupied == {"GPU-a", "GPU-b", "GPU-c", "GPU-d"}


def test_process_start_token_rejects_reused_pid(monkeypatch):
    monkeypatch.setattr(queue, "process_token", lambda pid: "new-start")
    assert not queue.process_alive({"pid": 123, "process_start": "old-start"})
    assert queue.process_alive({"pid": 123, "process_start": "new-start"})


def test_worker_train_then_evaluate_selected_checkpoint(tmp_path, monkeypatch):
    train_output = tmp_path / "run"
    train_output.mkdir()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"output": str(train_output)}))
    manifest_path = tmp_path / "manifest.json"
    manifest = {"python": "python", "code": str(tmp_path), "gpus": [3], "jobs": [
        {"id": "one", "config": str(config_path), "evaluation": {"geometry": True}}]}
    manifest_path.write_text(json.dumps(manifest))
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        if args[3] == "train":
            (train_output / "last.pt").touch()
            queue.atomic_json(train_output / "result.json", {"status": "COMPLETE", "selected_checkpoint": "last.pt", "completed_updates": 20000})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(queue.subprocess, "run", run)
    assert queue.worker(manifest_path, "one", 3) == 0
    state = queue.read_json(queue.status_path(tmp_path, "one"))
    assert state["status"] == "COMPLETE"
    assert state["selected_checkpoint"] == str(train_output / "last.pt")
    assert [c[0][3] for c in calls] == ["train", "evaluate"]
    assert all(c[1]["env"]["CUDA_VISIBLE_DEVICES"] == "3" for c in calls)


def test_worker_preserves_failure_and_skips_evaluation(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"output": str(tmp_path / "run")}))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"python": "python", "code": str(tmp_path), "jobs": [
        {"id": "bad", "config": str(config_path), "evaluation": {"geometry": True}}]}))
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        raise queue.subprocess.CalledProcessError(2, args)
    monkeypatch.setattr(queue.subprocess, "run", run)
    assert queue.worker(manifest_path, "bad", 0) == 1
    state = queue.read_json(queue.status_path(tmp_path, "bad"))
    assert state["status"] == "FAIL" and state["stage"] == "train"
    assert len(calls) == 1
