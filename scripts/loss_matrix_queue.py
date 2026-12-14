#!/usr/bin/env python3
"""Small persistent Linux GPU queue for the frozen loss-matrix manifests.

Usage: python scripts/loss_matrix_queue.py /absolute/manifest.json
Create OUTPUT/PAUSE to stop new launches while current workers finish.
Remove PAUSE and start the same command again to continue queued work.
FAIL jobs are retained and are never automatically retried.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback


TERMINAL = {"COMPLETE", "FAIL", "BLOCKED_DEPENDENCY"}


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def output_root(manifest, manifest_path):
    return Path(manifest.get("output", Path(manifest_path).parent))


def status_path(root, job_id):
    return Path(root) / "jobs" / job_id / "status.json"


def priority(job):
    seed = int(job.get("seed", 1101))
    return ({1101: 0, 1102: 1, 1103: 2}.get(seed, 3), seed)


def dependency_state(job, statuses):
    """Return READY, WAIT, or a durable blocked reason."""
    if not job.get("enabled", True):
        return "BLOCKED", job.get("reason", "disabled in manifest")
    for dep in job.get("dependencies", []):
        state = statuses.get(dep)
        if state is None:
            return "BLOCKED", f"missing dependency: {dep}"
        if state["status"] in {"FAIL", "BLOCKED_DEPENDENCY"}:
            return "BLOCKED", f"dependency {dep}: {state['status']}"
    if any(statuses[dep]["status"] != "COMPLETE" for dep in job.get("dependencies", [])):
        return "WAIT", None
    missing = [str(path) for path in job.get("required_files", []) if not Path(path).is_file()]
    if missing:
        return "WAIT", "required files unavailable: " + ", ".join(missing)
    return "READY", None


def process_token(pid):
    """Linux process start tick prevents PID reuse from looking like a worker."""
    try:
        suffix = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return None if suffix[0] == "Z" else suffix[19]
    except (FileNotFoundError, ProcessLookupError, PermissionError, TypeError, ValueError):
        return None


def process_alive(status):
    token = process_token(status.get("pid"))
    return token is not None and token == status.get("process_start")


def process_command(pid):
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return ""


def gpu_inventory(run=subprocess.run, *, shared_gpu_process_patterns=(), max_shared_memory_mib=0,
                  read_command=process_command):
    """Return physical indices and blocked UUIDs; sharing is explicitly opt-in.

    A GPU with CUDA holders is reusable only when EVERY command matches an
    allowed regular expression and TOTAL used GPU memory is within the cap.
    Unknown memory/commands stay blocked. Default behaviour forbids sharing.
    """
    devices = run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, check=True, timeout=20).stdout
    apps = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
               capture_output=True, text=True, check=True, timeout=20).stdout
    inventory, memory = {}, {}
    for row in csv.reader(devices.splitlines()):
        if len(row) < 2:
            continue
        uuid = row[1].strip()
        inventory[int(row[0].strip())] = uuid
        try:
            memory[uuid] = float(row[2])
        except (IndexError, ValueError):
            memory[uuid] = float("inf")
    processes = {}
    for row in csv.reader(apps.splitlines()):
        if len(row) >= 2:
            processes.setdefault(row[0].strip(), []).append(row[1].strip())
    occupied = set(processes)
    patterns = [re.compile(pattern) for pattern in shared_gpu_process_patterns]
    if patterns and max_shared_memory_mib > 0:
        for uuid, pids in processes.items():
            if memory.get(uuid, float("inf")) <= max_shared_memory_mib and all(
                    any(pattern.search(read_command(pid)) for pattern in patterns) for pid in pids):
                occupied.discard(uuid)
    return inventory, occupied


def acquire_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


def effective_config(job, statuses, destination):
    """Bind the selected source checkpoint without changing the frozen config."""
    config = read_json(job["config"])
    if config is None:
        raise ValueError(f"missing config: {job['config']}")
    parent_job = job.get("parent_dependency")
    dependencies = job.get("dependencies", [])
    if parent_job is None and config.get("parent") and len(dependencies) == 1:
        parent_job = dependencies[0]
    if parent_job is not None:
        state = statuses.get(parent_job, {})
        selected = state.get("selected_checkpoint")
        if state.get("status") != "COMPLETE" or not selected or not Path(selected).is_file():
            raise ValueError(f"source checkpoint is not available from {parent_job}")
        config["parent"] = selected
    config["device"] = "cuda:0"
    config.setdefault("cpu_threads", 2)
    atomic_json(destination, config)
    return config


def environment(manifest, job, gpu):
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in manifest.get("environment", {}).items()})
    env.update({str(k): str(v) for k, v in job.get("environment", {}).items()})
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    source = str(Path(manifest["code"]) / "src")
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def commands(manifest, job, config_path, checkpoint=None):
    prefix = [manifest["python"], "-m", "tokareconbench"]
    if checkpoint is None:
        result = prefix + ["train", "--config", str(config_path), "--device", "cuda:0"]
        if job.get("resume"):
            result += ["--resume", job["resume"]]
        return result
    evaluation = job.get("evaluation")
    if evaluation is None:
        return None
    result = prefix + ["evaluate", "--checkpoint", str(checkpoint), "--config", str(config_path),
                       "--device", "cuda:0", "--split", evaluation.get("split", "test")]
    for name in ("domain", "output", "max_records"):
        if name in evaluation:
            result += ["--" + name.replace("_", "-"), str(evaluation[name])]
    for name in ("geometry", "target"):
        if evaluation.get(name):
            result.append("--" + name)
    return result


def worker(manifest_path, job_id, gpu):
    manifest = read_json(manifest_path)
    root = output_root(manifest, manifest_path)
    job = next(j for j in manifest["jobs"] if j["id"] == job_id)
    path = status_path(root, job_id)
    status = {"id": job_id, "status": "RUNNING", "gpu": gpu, "pid": os.getpid(),
              "process_start": process_token(os.getpid()), "started_at": time.time(), "stage": "prepare"}
    atomic_json(path, status)
    try:
        states = {j["id"]: read_json(status_path(root, j["id"]), {"status": "QUEUED"}) for j in manifest["jobs"]}
        state, reason = dependency_state(job, states)
        if state != "READY":
            raise ValueError(f"worker dependency is {state}: {reason}")
        config_path = path.parent / "effective_config.json"
        config = effective_config(job, states, config_path)
        result_path = Path(config["output"]) / "result.json"
        env = environment(manifest, job, gpu)
        result = read_json(result_path)
        if not job.get("reuse_existing_result", False):
            status.update(stage="train")
            atomic_json(path, status)
            subprocess.run(commands(manifest, job, config_path), cwd=manifest["code"], env=env, check=True)
            result = read_json(result_path)
        if not result or result.get("status") != "COMPLETE" or not result.get("selected_checkpoint"):
            raise ValueError(f"training has no completed selected checkpoint: {result_path}")
        checkpoint = Path(result["selected_checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = result_path.parent / checkpoint
        if not checkpoint.is_file():
            raise ValueError(f"selected checkpoint does not exist: {checkpoint}")
        status.update(selected_checkpoint=str(checkpoint), completed_updates=result.get("completed_updates"))
        evaluation = commands(manifest, job, config_path, checkpoint)
        if evaluation:
            status.update(stage="evaluate")
            atomic_json(path, status)
            subprocess.run(evaluation, cwd=manifest["code"], env=env, check=True)
        status.update(status="COMPLETE", stage="finished", finished_at=time.time())
        atomic_json(path, status)
        return 0
    except Exception as error:
        status.update(status="FAIL", reason=str(error), finished_at=time.time())
        atomic_json(path, status)
        traceback.print_exc()
        return 1


def scheduler(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    root = output_root(manifest, manifest_path)
    root.mkdir(parents=True, exist_ok=True)
    master = acquire_lock(root / "queue.lock")
    if master is None:
        raise RuntimeError(f"another scheduler owns {root}")
    children = {}
    try:
        while True:
            manifest = read_json(manifest_path)
            jobs = manifest["jobs"]
            ids = [j["id"] for j in jobs]
            if len(set(ids)) != len(ids) or any(not i or Path(i).name != i or i in {".", ".."} for i in ids):
                raise ValueError("job ids must be unique filename components")
            states = {}
            for job in jobs:
                state = read_json(status_path(root, job["id"]), {"id": job["id"], "status": "QUEUED"})
                # Explicitly changing enabled=false to true releases a held
                # job. Failed runs and failed dependencies are never retried.
                if state.get("blocked_by") == "disabled" and job.get("enabled", True):
                    state = {"id": job["id"], "status": "QUEUED"}
                    atomic_json(status_path(root, job["id"]), state)
                if state["status"] == "RUNNING" and not process_alive(state):
                    child = children.get(job["id"])
                    starting = child is not None and child.poll() is None
                    grace = not state.get("pid") and time.time() - state.get("started_at", 0) < 60
                    if not starting and not grace:
                        state.update(status="FAIL", reason="worker exited without a terminal result", finished_at=time.time())
                        atomic_json(status_path(root, job["id"]), state)
                states[job["id"]] = state
            # Reap completed children; persisted statuses remain the authority.
            children = {key: child for key, child in children.items() if child.poll() is None}
            ready, waiting_for_files = [], False
            for job in sorted(jobs, key=priority):
                if states[job["id"]]["status"] != "QUEUED":
                    continue
                dependency, reason = dependency_state(job, states)
                if dependency == "BLOCKED":
                    state = {"id": job["id"], "status": "BLOCKED_DEPENDENCY", "reason": reason}
                    if not job.get("enabled", True):
                        state["blocked_by"] = "disabled"
                    states[job["id"]] = state
                    atomic_json(status_path(root, job["id"]), state)
                elif dependency == "READY":
                    ready.append(job)
                elif reason and reason.startswith("required files unavailable:"):
                    waiting_for_files = True
            paused = (root / "PAUSE").exists()
            if ready and not paused:
                try:
                    inventory, occupied = gpu_inventory(
                        shared_gpu_process_patterns=manifest.get("shared_gpu_process_patterns", ()),
                        max_shared_memory_mib=manifest.get("max_shared_memory_mib", 0))
                except (subprocess.SubprocessError, OSError) as error:
                    # A failed nvidia-smi query is not evidence of idle GPUs.
                    inventory, occupied = {}, set()
                    print(f"GPU inventory unavailable: {error}", flush=True)
                for gpu in manifest["gpus"]:
                    gpu = int(gpu)
                    uuid = inventory.get(gpu)
                    if not ready or not uuid or uuid in occupied:
                        continue
                    if any(s["status"] == "RUNNING" and s.get("gpu") == gpu for s in states.values()):
                        continue
                    lease = acquire_lock(Path("/tmp") / ("tokareconbench-gpu-" + uuid + ".lock"))
                    if lease is None:
                        continue
                    job = ready.pop(0)
                    log_path = root / "logs" / (job["id"] + ".log")
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    state = {"id": job["id"], "status": "RUNNING", "gpu": gpu,
                             "started_at": time.time(), "pid": None, "stage": "launch"}
                    states[job["id"]] = state
                    atomic_json(status_path(root, job["id"]), state)
                    try:
                        with log_path.open("ab") as log:
                            child = subprocess.Popen([manifest["python"], str(Path(__file__).resolve()),
                                str(manifest_path), "--worker", job["id"], "--gpu", str(gpu)],
                                cwd=manifest["code"], env=environment(manifest, job, gpu),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                pass_fds=(lease.fileno(),))
                        children[job["id"]] = child
                        print(f"launched {job['id']} on physical GPU {gpu} (pid {child.pid})", flush=True)
                    except Exception as error:
                        state.update(status="FAIL", reason=f"launch failed: {error}")
                        atomic_json(status_path(root, job["id"]), state)
                    finally:
                        # The worker inherited this descriptor and retains the
                        # GPU lease until it exits, even after master restart.
                        lease.close()
            snapshot = {"updated_at": time.time(), "paused": paused, "jobs": states,
                        "counts": {s: sum(v["status"] == s for v in states.values())
                                   for s in ("QUEUED", "RUNNING", "COMPLETE", "FAIL", "BLOCKED_DEPENDENCY")}}
            atomic_json(root / "queue_status.json", snapshot)
            if all(s["status"] in TERMINAL for s in states.values()):
                return 0
            if paused and not any(s["status"] == "RUNNING" for s in states.values()):
                return 0
            if not ready and not waiting_for_files and not any(s["status"] == "RUNNING" for s in states.values()):
                # All remaining queued jobs must be in a dependency cycle.
                for job_id, state in states.items():
                    if state["status"] == "QUEUED":
                        state.update(status="BLOCKED_DEPENDENCY", reason="dependency cycle or unresolved dependency")
                        atomic_json(status_path(root, job_id), state)
                continue
            time.sleep(max(1., float(manifest.get("poll_seconds", 30))))
    finally:
        master.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--worker")
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    return worker(args.manifest, args.worker, args.gpu) if args.worker else scheduler(args.manifest)


if __name__ == "__main__":
    sys.exit(main())
