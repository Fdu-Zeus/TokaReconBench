"""Small, isolated T3 repair controls; never a formal T3 checkpoint selector.

SIM/train -> SIM/validation and REAL/validation share one SIM-trained model.
REAL/train -> REAL/validation uses separate weights and normalization. All
samples and views are preloaded once; the optimizer loop opens no data files.
Even 2,000 updates remain diagnostic because these are bounded subsets.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from rdsbench.unified.models import build_model, default_model_config, normalize_model_name
from rdsbench.views.schema import SensorType
from .config import DEFAULTS, digest, training_identity, resolve_loss
from .data import PreparedDataset
from .evaluation import evaluate_predictions
from .preprocessing import Preprocessor
from .training import _collate, _inputs, _json, _order, _save, _training_losses, learning_rate

VERSION = "t3-repair-controls.v1"
MODELS = ("FNO", "GNOT", "DeepONet")


def select_group_subset(records, groups, frames_per_group, seed):
    """Stable group-first sampling, independent of index order and labels."""
    grouped = defaultdict(list)
    for row in records:
        grouped[row.group_id].append(row)
    chosen = sorted(grouped, key=lambda g: _order(g, seed))[:groups]
    return [row for group in chosen for row in
            sorted(grouped[group], key=lambda r: _order(r.record_id, seed))[:frames_per_group]]


def _pool(index, domain, role, config):
    dataset = PreparedDataset(index, domain, role, task="T3")
    try:
        rows = select_group_subset(dataset.records, config["train_groups" if role == "train" else "validation_groups"],
                                   config["frames_per_group"], config["sample_seed"])
        if not rows:
            raise ValueError(f"no {domain}/{role} records")
        frames = dataset.read_batch([r.record_id for r in rows])
        # EXL Common211 = 47 loops + 84 tangential + 80 normal probes.
        if any(len(f.sample.sensors) != 211 or
               sum(s.sensor_type == SensorType.FLUX_LOOP for s in f.sample.sensors) != 47
               for f in frames):
            raise ValueError(f"{domain}/{role} requires the full 211-sensor V58.6/SIM input")
        return frames, {"domain": domain, "role": role, "dataset_identity": dataset.identity,
            "available_records": len(dataset.records), "selected_records": len(rows),
            "selected_groups": len({r.group_id for r in rows}),
            "records": [{"sample_id": r.record_id, "group_id": r.group_id} for r in rows]}
    finally:
        dataset.close()


def _pairs(model, prepared, inputs, processor, domain, device, batch_size):
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(prepared), batch_size):
            positions = list(range(start, min(start + batch_size, len(prepared))))
            by_shape = defaultdict(list)
            for i in positions:
                by_shape[prepared[i].physical.geometry.spatial_shape].append(i)
            predictions = {}
            for shape, indices in by_shape.items():
                output = model(_collate([inputs[i] for i in indices], device)).psi.reshape(len(indices), *shape)
                predictions.update((i, value.detach().cpu().numpy()) for i, value in zip(indices, output))
            for i in positions:
                yield prepared[i].physical, processor.inverse_psi(predictions[i], domain)


def _control(config, source, processor, pools, selections, model_name, *, resume, stop_after):
    output = Path(config["output"]) / source / normalize_model_name(model_name)
    output.mkdir(parents=True, exist_ok=True)
    model_config = config.get("model_configs", {}).get(model_name, default_model_config(model_name))
    recipe = {**config, "model": model_name, "task": "T3", "phase": "diagnostic",
              "selection": "last", "arm": "supervised_control", "source_domain": source,
              "source_roles": ["train"]}
    ids = [p.physical.record["sample_id"] for p in pools["train"]]
    contract = training_identity(recipe, dataset_ids=selections, normalizer_id=digest(processor.identity),
                                 model_config=model_config, train_ids=ids)
    contract.update(protocol=VERSION, scope="diagnostic", source_domain=source,
                    source_roles=["train"], input_sensor_count=211, formal_checkpoint_eligible=False)
    checkpoint = output / "last.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True) if resume and checkpoint.exists() else None
    if payload and payload["contract"] != contract:
        raise ValueError("diagnostic resume changes the sample IDs, code, recipe or normalization")
    if not resume and any(output.iterdir()):
        raise ValueError("diagnostic model output already exists; use --resume or a new output")
    processor.save(output / "preprocessor.json")
    _json(output / "run.json", contract)
    _json(output / "config.json", recipe)
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    model = build_model(model_name, model_config, init_seed=config["seed"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    cursor = 0
    if payload:
        model.load_state_dict(payload["model_state"]); optimizer.load_state_dict(payload["optimizer_state"])
        cursor = payload["completed_updates"]
        torch.set_rng_state(payload["rng_torch"]); random.setstate(payload["rng_python"])
        state = payload["rng_numpy"]
        np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
        if device.type == "cuda" and payload["rng_cuda"]:
            torch.cuda.set_rng_state_all(payload["rng_cuda"])
    inputs = {name: [_inputs(p, model) for p in pp] for name, pp in pools.items()}
    ordered = sorted(range(len(ids)), key=lambda i: _order(ids[i], config["seed"]))
    counts = Counter(p.physical.record["group_id"] for p in pools["train"])
    weights = [len(ids) / (len(counts) * counts[p.physical.record["group_id"]]) for p in pools["train"]]
    history_path = output / "history.jsonl"
    history = [json.loads(line) for line in history_path.read_text().splitlines()] if payload and history_path.exists() else []
    history = [row for row in history if row["update"] <= cursor]
    end = min(config["updates"], stop_after) if stop_after is not None else config["updates"]
    if end < cursor:
        raise ValueError("stop_after precedes the restored update")
    started = time.time()

    def save(step):
        _save(checkpoint, {"version": "common-checkpoint-v1", "protocol": VERSION, "scope": "diagnostic",
            "formal_checkpoint_eligible": False, "task": "T3", "phase": "diagnostic", "model": model_name,
            "model_config": model_config, "seed": config["seed"], "completed_updates": step,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "normalizer_id": digest(processor.identity), "contract": contract, "config": recipe,
            "rng_torch": torch.get_rng_state(), "rng_python": random.getstate(),
            "rng_numpy": [np.random.get_state()[0], np.random.get_state()[1].tolist(), *np.random.get_state()[2:]],
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})

    def measure(step):
        results = {}
        for name, pp in pools.items():
            domain = source if name == "train" else name.split("_")[0]
            context = {"task": "T3", "phase": "diagnostic", "scope": "diagnostic", "model": model_name,
                "source_domain": source, "source_roles": ["train"], "evaluation_domain": domain,
                "evaluation_split": "train" if name == "train" else "validation",
                "dataset_id": digest(selections[name]["dataset_identity"]),
                "population_id": digest(selections[name]["records"]),
                "normalization_contract_id": digest(processor.identity), "training_contract_id": digest(contract),
                "training_recipe_id": digest({key: recipe[key] for key in
                    ("updates", "batch_size", "learning_rate", "weight_decay", "grad_clip", "warmup_fraction", "min_lr_ratio", "loss")}),
                "seed": config["seed"], "completed_updates": step, "formal_checkpoint_eligible": False,
                "checkpoint_selection": "fixed_last; validation_never_selects_checkpoint"}
            result = evaluate_predictions(_pairs(model, pp, inputs[name], processor, domain, device, config["microbatch_size"]),
                output / "evaluation" / name / f"update-{step:06d}", context, geometry=False,
                example_count=3 if step == end else 0)
            results[name] = {"status": result["status"], "records": result["records"],
                             "groups": result["groups"], "metrics": result["metrics"]}
        return results

    try:
        if not payload:
            history.append({"update": 0, "evaluation": measure(0)})
        with history_path.open("w", encoding="utf-8", buffering=1) as log:
            for row in history:
                log.write(json.dumps(row, allow_nan=False) + "\n")
            for update in range(cursor + 1, end + 1):
                offset = (update - 1) * config["batch_size"]
                batch = [ordered[(offset + j) % len(ordered)] for j in range(config["batch_size"])]
                model.train(); optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(update, config)
                total = 0.
                component_totals = defaultdict(float)
                for start in range(0, len(batch), config["microbatch_size"]):
                    by_shape = defaultdict(list)
                    for i in batch[start:start + config["microbatch_size"]]:
                        by_shape[pools["train"][i].physical.geometry.spatial_shape].append(i)
                    for shape, indices in by_shape.items():
                        pp = [pools["train"][i] for i in indices]
                        prediction = model(_collate([inputs["train"][i] for i in indices], device)).psi.reshape(len(pp), *shape)
                        target = torch.cat([p.views.field.target_psi for p in pp]).to(device)
                        mask = torch.cat([p.views.field.target_mask for p in pp]).to(device)
                        losses, components = _training_losses(prediction, target, mask, pp, processor, source, recipe["loss"], return_components=True)
                        w = losses.new_tensor([weights[i] for i in indices])
                        loss = (losses * w).sum() / len(batch)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("nonfinite diagnostic training loss")
                        loss.backward(); total += loss.detach().item()
                        for name, value in components.items():
                            component_totals[name] += (value.detach() * w).sum().item() / len(batch)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
                optimizer.step(); cursor = update
                row = {"update": update, "loss": total, "learning_rate": optimizer.param_groups[0]["lr"],
                    "sample_ids": [ids[i] for i in batch], "presented_records": len(batch)}
                row.update({name + "_loss": value for name, value in component_totals.items()})
                if update % config["validation_every"] == 0 or update == end:
                    row["evaluation"] = measure(update)
                history.append(row); log.write(json.dumps(row, allow_nan=False) + "\n")
                if update % config["checkpoint_every"] == 0 or update == end:
                    save(update)
                if update == 1 or update % 50 == 0 or update == end:
                    print(json.dumps({"source": source, "model": model_name, **row}), flush=True)
        result = {"status": "COMPLETE" if cursor == config["updates"] else "PAUSED", "scope": "diagnostic",
            "formal_checkpoint_eligible": False, "source_domain": source, "source_roles": ["train"],
            "model": model_name, "completed_updates": cursor, "planned_updates": config["updates"],
            "selected_checkpoint": "last.pt", "checkpoint_selection": "fixed_last",
            "normalizer_id": digest(processor.identity), "curves": history, "wall_seconds": time.time() - started}
        _json(output / "result.json", result)
        return result
    except Exception as error:
        _json(output / "result.json", {"status": "FAIL", "scope": "diagnostic", "model": model_name,
            "source_domain": source, "completed_updates": cursor, "selected_checkpoint": None,
            "reason": type(error).__name__ + ": " + str(error), "curves": history})
        raise


def run_controls(config, *, resume=False, stop_after=None):
    """Run bounded supervised controls with explicit train-only source roles.

    ``updates=2000, stop_after=200`` gives a resumable first 200 updates under
    the 2,000-update LR schedule. Changing the planned schedule on resume is
    rejected. ``source_domains`` can select SIM or REAL for separate workers.
    """
    config = {**DEFAULTS, "batch_size": 8, "microbatch_size": 2, "cpu_threads": 2,
        "models": list(MODELS), "updates": 200, "train_groups": 32,
        "validation_groups": 16, "frames_per_group": 2, "sample_seed": 4101,
        "source_domains": ["SIM", "REAL"], "validation_every": 50, "checkpoint_every": 50, **config}
    config["loss"] = resolve_loss(config.get("loss"))
    for name in ("updates", "train_groups", "validation_groups", "frames_per_group", "batch_size",
                 "microbatch_size", "cpu_threads", "validation_every", "checkpoint_every"):
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    if not config["source_domains"] or not set(config["source_domains"]) <= {"SIM", "REAL"}:
        raise ValueError("source_domains must select SIM and/or REAL")
    if not config["models"] or any(normalize_model_name(m) not in ("fno", "gnot", "deeponet") for m in config["models"]):
        raise ValueError("repair controls use FNO, GNOT and DeepONet")
    if config.get("source_roles", ["train"]) != ["train"]:
        raise ValueError("repair controls fit/train only source train records")
    if config.get("scales") or config["augmentation"] != DEFAULTS["augmentation"]:
        raise ValueError("these within-device controls use no physical scaling or augmentation")
    torch.set_num_threads(config["cpu_threads"])
    root = Path(config["output"]); root.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for source in config["source_domains"]:
        raw, selections = {}, {}
        raw["train"], selections["train"] = _pool(config["prepared"], source, "train", config)
        for domain in (["SIM", "REAL"] if source == "SIM" else ["REAL"]):
            name = domain + "_validation"
            raw[name], selections[name] = _pool(config["prepared"], domain, "validation", config)
        train_groups = {f.record["group_id"] for f in raw["train"]}
        if train_groups & {f.record["group_id"] for f in raw[source + "_validation"]}:
            raise ValueError("related source groups cross diagnostic train/validation")
        folder = root / source; folder.mkdir(exist_ok=True)
        frozen = {"protocol": VERSION, "scope": "diagnostic", "source_domain": source,
            "source_roles": ["train"], "sample_seed": config["sample_seed"], "input_sensor_count": 211,
            "formal_checkpoint_eligible": False, "pools": selections}
        selection_path = folder / "selection.json"
        if resume and selection_path.exists() and json.loads(selection_path.read_text()) != json.loads(json.dumps(frozen)):
            raise ValueError("diagnostic resume changes the frozen sample selection")
        if not resume and any(folder.iterdir()):
            raise ValueError("diagnostic source output already exists; use --resume or a new output")
        _json(selection_path, frozen)
        normalizer = folder / "preprocessor.json"
        if resume and normalizer.exists():
            processor = Preprocessor.load(normalizer)
        else:
            processor = Preprocessor.fit(lambda: iter(raw["train"]), "T3", source_domain=source,
                calibration_seed=config["sample_seed"], postview_limit=None)
            processor.save(normalizer)
        prepared = {name: [processor.prepare(frame, source if name == "train" else name.split("_")[0], device="cpu")
                           for frame in frames] for name, frames in raw.items()}
        for model in config["models"]:
            try:
                result = _control(config, source, processor, prepared, selections, model,
                                  resume=resume, stop_after=stop_after)
                outcomes.append({key: value for key, value in result.items() if key != "curves"})
            except Exception as error:
                outcomes.append({"status": "FAIL", "source_domain": source, "model": model,
                                 "reason": type(error).__name__ + ": " + str(error)})
        del prepared, raw
    result = {"protocol": VERSION, "scope": "diagnostic", "formal_checkpoint_eligible": False,
        "status": "FAIL" if any(r["status"] == "FAIL" for r in outcomes) else
                  "PAUSED" if any(r["status"] == "PAUSED" for r in outcomes) else "COMPLETE", "runs": outcomes}
    _json(root / "result.json", result)
    return result
