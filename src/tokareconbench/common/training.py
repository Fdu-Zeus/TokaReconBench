"""Direct, finite T1--T5 training with shared preprocessing and evaluation.

Data preparation and normalization fitting are separate commands. This loop
opens the prepared index once, uses bounded RAM caching, batches model forwards,
and saves just the latest and best checkpoints. It never scans raw data.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rdsbench.unified.models import build_model, default_model_config, normalize_model_name, project_pod_mlp
from rdsbench.unified.pod import fit_pod_from_gram, fit_weighted_pod, solve_ridge_statistics, project_ridge_prior
from rdsbench.unified.views import make_summary_batch, SummaryBatch, project_targets_to_decode
from rdsbench.views.batches import GeoFieldBatch, GeoTokenBatch
from .config import TASKS, digest, training_identity, resolve_loss
from .data import PreparedDataset
from .evaluation import score_frame, aggregate_rows, evaluate_predictions, resolve_evaluation_scope, cached_static_wall
from .loss import native_loss
from .gs import gs_loss, physical_source
from .probe import probe_loss
from .preprocessing import Preprocessor


def _json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _save(path, value):
    path = Path(path); temporary = path.with_suffix(".tmp")
    torch.save(value, temporary); temporary.replace(path)


def _row_id(row):
    return row.record_id if hasattr(row, "record_id") else row["sample_id"]


def _group(row):
    return row.group_id if hasattr(row, "group_id") else row["group_id"]


def _order(value, seed):
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def select_records(records, task, budget=None, draw=4101):
    rows = list(records)
    if budget is None or str(budget).lower() == "full": return rows
    budget = int(budget)
    if budget <= 0: raise ValueError("positive target budget required; use zero_shot for Q/K=0")
    if task == "T4":
        groups = sorted({_group(r) for r in rows}, key=lambda g: _order(g, draw))
        if budget > len(groups): raise ValueError("K exceeds the available V58.6 training shots")
        chosen = set(groups[:budget]); return [r for r in rows if _group(r) in chosen]
    if budget > len(rows): raise ValueError("Q exceeds the available SIM training frames")
    return sorted(rows, key=lambda r: _order(_row_id(r), draw))[:budget]


def learning_rate(step, config):
    warmup = max(1., config["updates"] * config["warmup_fraction"])
    if step <= warmup: return config["learning_rate"] * step / warmup
    span = max(1., config["updates"] - warmup)
    factor = config["min_lr_ratio"] + (1 - config["min_lr_ratio"]) * .5 * (1 + math.cos(math.pi * (step - warmup) / span))
    return config["learning_rate"] * factor


def _inputs(prepared, model):
    if model.input_kind == "geo_field": return prepared.views.field.inputs_only()
    if model.input_kind == "geo_token": return prepared.views.token.inputs_only()
    return make_summary_batch(prepared.views.field, prepared.views.token, prepared.r_bar,
                              prepared.z_bar, prepared.area_weights).inputs_only()


def _collate(inputs, device):
    one = inputs[0]
    if isinstance(one, GeoFieldBatch):
        return GeoFieldBatch(features=torch.cat([i.features for i in inputs]).to(device))
    if isinstance(one, SummaryBatch):
        return SummaryBatch(**{name: torch.cat([getattr(i, name) for i in inputs]).to(device)
            for name in ("summary", "query_features", "query_padding_mask", "native_r", "native_z")})
    result = {}
    for feature, mask in (("sensor_features", "sensor_padding_mask"), ("coil_features", "coil_padding_mask"),
                          ("query_features", "query_padding_mask")):
        result[feature] = pad_sequence([getattr(i, feature)[0] for i in inputs], batch_first=True).to(device)
        result[mask] = pad_sequence([getattr(i, mask)[0] for i in inputs], batch_first=True, padding_value=True).to(device)
    return GeoTokenBatch(**result)


class PreparedLoader:
    def __init__(self, dataset, processor, domain, capacity=128, augmentation=None, seed=1101, physics_sources=None):
        self.dataset, self.processor, self.domain = dataset, processor, domain
        self.capacity, self.cache = max(0, capacity), OrderedDict()
        self.augmentation, self.seed = augmentation or {}, seed
        self.physics_sources = physics_sources or {}

    def _bind_physics(self, frame):
        if self.domain in self.physics_sources:
            from .gs_sources import attach_native_source
            frame = attach_native_source(frame, self.domain, self.physics_sources[self.domain])
        return frame

    def _augment(self, frame):
        lo, hi = self.augmentation.get("amplitude", [1., 1.])
        sign = self.augmentation.get("sign", False)
        if not sign and lo == hi == 1.: return frame
        if not 0 < lo <= hi: raise ValueError("augmentation amplitude must be positive increasing bounds")
        rng = random.Random(int.from_bytes(_order(frame.record["sample_id"], self.seed)[:8], "big"))
        gain = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        if sign and rng.random() < .5: gain = -gain
        sample = frame.sample
        sensors = tuple(replace(s, value=s.value * gain,
            sigma=None if s.sigma is None else s.sigma * abs(gain)) for s in sample.sensors)
        coils = tuple(replace(c, ampere_turn=c.ampere_turn * gain) for c in sample.coils)
        metadata = frame.metric_metadata
        if "gs" in metadata:
            source = dict(metadata["gs"])
            if "native_source" in source:
                rhs, plasma = physical_source(frame)
                source = {"rhs": rhs.tolist(), "rhs_units": "T", "plasma_mask": plasma.tolist(),
                          "provenance": "amplitude_augmentation_of:" + str(source["native_source"])}
            for key in ("rhs", "j_phi"):
                if key in source:
                    source[key] = (np.asarray(source[key], dtype=np.float64) * gain).tolist()
            metadata = {**metadata, "gs": source}
        return replace(frame, sample=replace(sample, sensors=sensors, coils=coils,
            target_psi=tuple(float(x) * gain for x in sample.target_psi)), metric_metadata=metadata)

    def get(self, ids):
        missing = [sid for sid in ids if sid not in self.cache]
        fresh = {f.record["sample_id"]: self.processor.prepare(self._augment(self._bind_physics(f)), self.domain, device="cpu")
                 for f in self.dataset.read_batch(missing)} if missing else {}
        result = []
        for sid in ids:
            item = self.cache.pop(sid) if sid in self.cache else fresh[sid]
            result.append(item)
            if self.capacity:
                self.cache[sid] = item
                if len(self.cache) > self.capacity: self.cache.popitem(last=False)
        return result


def _model_predictions(model, prepared, device, microbatch):
    # Native resolutions may differ; only compatible shapes share a forward.
    groups = defaultdict(list)
    for index, item in enumerate(prepared): groups[item.physical.geometry.spatial_shape].append(index)
    predictions = {}
    for shape, indices in groups.items():
        for start in range(0, len(indices), microbatch):
            subset = indices[start:start + microbatch]
            batch = _collate([_inputs(prepared[i], model) for i in subset], device)
            value = model(batch).psi.reshape(len(subset), *shape)
            predictions.update(zip(subset, value))
    return predictions


def _training_losses(prediction, target, mask, prepared, processor, domain, recipe, *, return_components=False,
                     gs_exclusions=None):
    """Use normalized field losses and physical GS, with one common group weighting."""
    device = prediction.device
    r = torch.stack([p.r_bar for p in prepared]).to(device)
    z = torch.stack([p.z_bar for p in prepared]).to(device)
    base = native_loss(prediction, target, mask, r, z,
                       field_weight=recipe["field_weight"], gradient_weight=recipe["gradient_weight"])
    terms = {}
    if recipe["gs_weight"] == 0 and recipe.get("probe_weight", 0) == 0:
        return base, terms if return_components else None
    # The affine inverse offset has zero GS derivative. The slope includes
    # source statistics and, for T4/T5, this domain's B0*a0**2 factor.
    physical_unit = processor.inverse_psi(np.array([0., 1.]), domain)
    psi_scale = float(physical_unit[1] - physical_unit[0])
    if recipe["gs_weight"]:
        kwargs = {}
        rows = list(range(len(prepared)))
        if recipe["gs_mode"] == "equation":
            from .gs_sources import GSReferenceUnavailable
            sources, rows = [], []
            for index, item in enumerate(prepared):
                try:
                    source = physical_source(item.physical)
                except GSReferenceUnavailable as error:
                    if gs_exclusions is None:
                        raise  # A caller must retain the explicit exclusion receipt.
                    gs_exclusions.append({"sample_id": item.physical.record["sample_id"],
                                          "status": "EXCLUDED", "reason": str(error)})
                    continue
                sources.append(source)
                rows.append(index)
            if sources:
                kwargs = {"rhs": prediction.new_tensor(np.stack([s[0] for s in sources])),
                          "plasma_mask": torch.as_tensor(np.stack([s[1] for s in sources]), device=device)}
        terms["gs"] = prediction.new_zeros(len(prepared))
        if rows:
            indices = torch.tensor(rows, dtype=torch.long, device=device)
            values = gs_loss(prediction[indices], target[indices], mask[indices],
                r=prediction.new_tensor(np.stack([prepared[i].physical.r for i in rows])),
                z=prediction.new_tensor(np.stack([prepared[i].physical.z for i in rows])),
                psi_scale=psi_scale, scale=recipe["gs_scale"], mode=recipe["gs_mode"], **kwargs)
            terms["gs"] = terms["gs"].index_copy(0, indices, values)
        base = base + recipe["gs_weight"] * terms["gs"]
    if recipe.get("probe_weight", 0):
        terms["probe"] = probe_loss(prediction, prepared, psi_scale=psi_scale, scale=recipe["probe_scale"])
        base = base + recipe["probe_weight"] * terms["probe"]
    return base, terms if return_components else terms.get("gs")


def prediction_pairs(model, loader, records, device, microbatch=8):
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(records), microbatch):
            ids = [_row_id(r) for r in records[start:start + microbatch]]
            prepared = loader.get(ids)
            predictions = _model_predictions(model, prepared, device, microbatch)
            for index, item in enumerate(prepared):
                value = predictions[index].detach().cpu().numpy()
                yield item.physical, loader.processor.inverse_psi(value, loader.domain)


def _load_model(checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload["model_state"]
    kwargs = {}
    if normalize_model_name(payload["model"]) in ("pod_mlp", "pod_ridge"): kwargs["pod_basis"] = state["pod_basis"]
    if normalize_model_name(payload["model"]) == "pod_ridge" and len(state["pod_basis"]):
        kwargs["ridge_weights"] = state["weights"]
    model = build_model(payload["model"], payload["model_config"], init_seed=payload["seed"], **kwargs).to(device)
    model.load_state_dict(state)
    return model, payload


def _pod_fit(loader, records, device):
    counts = Counter(_group(r) for r in records); groups = len(counts)
    small = len(records) <= 64
    gram = torch.zeros(4096, 4096, dtype=torch.float64, device=device) if not small else None
    ys, ws = [], []
    for start in range(0, len(records), 32):
        rows = records[start:start + 32]
        prepared = loader.get([_row_id(r) for r in rows])
        y = torch.stack([project_targets_to_decode(p.views.field.target_psi, p.views.field.target_mask,
                        p.r_bar, p.z_bar)[0].flatten() for p in prepared]).to(device)
        w = torch.tensor([1. / (groups * counts[_group(r)]) for r in rows], dtype=torch.float64, device=device)
        if small: ys.append(y); ws.append(w)
        else: gram.addmm_(y.double().T, y.double() * w[:, None])
    return fit_weighted_pod(torch.cat(ys), torch.cat(ws)) if small else fit_pod_from_gram(gram, record_count=len(records))


def _ridge_fit(model, loader, records, device, prior=None):
    counts = Counter(_group(r) for r in records); groups = len(counts)
    gram = torch.zeros(1537, 1537, dtype=torch.float64, device=device)
    rhs = torch.zeros(1537, len(model.pod_basis), dtype=torch.float64, device=device)
    for start in range(0, len(records), 32):
        rows = records[start:start + 32]; prepared = loader.get([_row_id(r) for r in rows])
        x = torch.cat([_inputs(p, model).summary for p in prepared]).to(device=device, dtype=torch.float64)
        x = torch.cat((x, torch.ones(len(x), 1, device=device, dtype=torch.float64)), 1)
        y = torch.stack([project_targets_to_decode(p.views.field.target_psi, p.views.field.target_mask,
                        p.r_bar, p.z_bar)[0].flatten() for p in prepared]).to(device=device, dtype=torch.float64)
        c = y @ model.pod_basis.to(dtype=torch.float64).T
        w = x.new_tensor([1. / (groups * counts[_group(r)]) for r in rows])
        gram.addmm_(x.T, w[:, None] * x); rhs.addmm_(x.T, w[:, None] * c)
    model.weights = solve_ridge_statistics(gram, rhs, prior=prior).float()
    model.status = "FITTED"


def _normalizer_path(config):
    if config["phase"] in ("target", "zero_shot"):
        return Path(config["parent"]).parent / "preprocessor.json"
    return Path(config["normalizer"])


def _dataset_id(dataset):
    return getattr(dataset, "dataset_id", getattr(dataset, "identity", "prepared"))


def _context(config, dataset, processor, contract):
    keys = ("batch_size", "updates", "learning_rate", "weight_decay", "grad_clip",
            "warmup_fraction", "min_lr_ratio", "selection", "augmentation", "loss", "physics_sources")
    recipe = {k: config.get(k) for k in keys}
    recipe["numerical_source_sha256"] = contract.get("numerical_source_sha256")
    cross_target = config["phase"] in ("target", "zero_shot")
    return {"task": config["task"], "model": config["model"], "seed": config["seed"],
        "phase": "adaptation" if cross_target else config["phase"], "actual_phase": config["phase"],
        "arm": config["arm"], "Q": config.get("actual_budget"), "budget_unit": "shot" if config["task"] == "T4" else "frame",
        "draw": config.get("draw"), "dataset_id": _dataset_id(dataset),
        "population_id": digest([_row_id(r) for r in dataset.records]),
        "normalization_contract_id": digest(processor.identity), "training_recipe_id": digest(recipe),
        "training_contract_id": digest(contract), "planned_updates": config["updates"]}


def train(config, *, resume=None, stop_after=None):
    progress = {"owned_output": False, "completed_updates": 0, "readers": []}
    try:
        return _train(config, resume=resume, stop_after=stop_after, progress=progress)
    except Exception as error:
        if progress["owned_output"]:
            _json(Path(config["output"]) / "result.json", {"status": "FAIL",
                "completed_updates": progress["completed_updates"], "selected_checkpoint": None,
                "reason": type(error).__name__ + ": " + str(error)})
        raise
    finally:
        for reader in progress["readers"]: reader.close()


def _train(config, *, resume=None, stop_after=None, progress):
    config = dict(config)
    config["loss"] = resolve_loss(config.get("loss"))
    if normalize_model_name(config["model"]) == "pod_ridge" and any(config["loss"][k] for k in ("gs_weight", "probe_weight")):
        raise ValueError("POD-Ridge uses a closed-form fit and cannot optimize GS/probe losses")
    task, phase = config["task"], config["phase"]
    if phase == "zero_shot": return evaluate(config["parent"], config, output=Path(config["output"]), split="test")
    torch.set_num_threads(config["cpu_threads"])
    device = torch.device(config["device"])
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    if device.type == "cuda": torch.cuda.manual_seed_all(config["seed"])
    domain = TASKS[task]["target"] if phase == "target" else TASKS[task]["source"]
    roles = ("train", "validation") if task == "T3" else "train"
    dataset = PreparedDataset(config["prepared"], domain, roles, task=task)
    progress["readers"].append(dataset)
    records = select_records(dataset.records, task, config.get("budget") if phase == "target" else None, config.get("draw", 4101))
    if not records: raise ValueError("no training records in the selected task/budget")
    n_full = len(dataset.records)
    if config.get("updates") is None:
        config["updates"] = max(20000 if phase == "source" or task == "T1" else 2000, math.ceil(n_full / config["batch_size"]))
    config.setdefault("selection", "source_validation_min" if phase == "source" or task == "T1" else "last")
    if phase == "target": config["actual_budget"] = len({_group(r) for r in records}) if task == "T4" else len(records)
    processor = Preprocessor.load(_normalizer_path(config))
    if getattr(processor, "task", task) != task: raise ValueError("normalizer belongs to a different task")
    output = Path(config["output"])
    if output.exists() and any(output.iterdir()) and not resume: raise ValueError("output already contains a run; choose a new output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    model_config = config.get("model_config", default_model_config(config["model"]))
    ids = [_row_id(r) for r in records]
    contract = training_identity(config, dataset_ids={domain: _dataset_id(dataset)}, normalizer_id=digest(processor.identity),
                                 model_config=model_config, train_ids=ids)
    if config.get("parent"):
        contract["parent_checkpoint_sha256"] = hashlib.sha256(Path(config["parent"]).read_bytes()).hexdigest()
    resumed = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if resumed and resumed["contract"] != contract:
        raise ValueError("resume changes the training recipe, data or normalization")
    processor.save(output / "preprocessor.json")
    _json(output / "config.json", config); _json(output / "run.json", contract)
    progress["owned_output"] = True
    progress["completed_updates"] = resumed["completed_updates"] if resumed else 0
    _json(output / "train_ids.json", ids)
    loader = PreparedLoader(dataset, processor, domain, config["cache_frames"], config["augmentation"], config["seed"], config.get("physics_sources"))
    normalized_name = normalize_model_name(config["model"])
    parent, parent_payload = _load_model(config["parent"], device) if phase == "target" else (None, None)
    if parent_payload and (parent_payload["task"] != task or normalize_model_name(parent_payload["model"]) != normalized_name):
        raise ValueError("source parent must have the same task and model")
    if parent_payload and parent_payload.get("phase") != "source": raise ValueError("each target budget must start from a source checkpoint")
    if parent_payload and parent_payload["normalizer_id"] != digest(processor.identity):
        raise ValueError("source checkpoint and its saved normalizer differ")
    pod = None
    if normalized_name in ("pod_mlp", "pod_ridge"):
        if resumed:
            basis = resumed["model_state"]["pod_basis"].to(device)
            pod = SimpleNamespace(basis=basis, rank=len(basis))
        else:
            pod = _pod_fit(loader, records, device)
    kwargs = {"pod_basis": pod.basis} if pod is not None else {}
    if resumed and normalized_name == "pod_ridge" and pod.rank:
        kwargs["ridge_weights"] = resumed["model_state"]["weights"].to(device)
    if parent is not None and config["arm"] == "transfer":
        model = project_pod_mlp(parent, pod.basis) if normalized_name == "pod_mlp" else parent
        if normalized_name == "pod_ridge": model = build_model(config["model"], model_config, init_seed=config["seed"], **kwargs).to(device)
    else: model = build_model(config["model"], model_config, init_seed=config["seed"], **kwargs).to(device)
    if parent_payload and parent_payload["model_config"] != model_config: raise ValueError("source and target model configurations differ")
    gs_coverage = dict(resumed.get("gs_coverage", {}) if resumed else {})
    gs_coverage.setdefault("eligible_presentations", resumed["completed_updates"] * config["batch_size"] if resumed and config["loss"]["gs_weight"] else 0)
    gs_coverage.setdefault("excluded_presentations", 0)
    def base_payload(step):
        return {"version": "common-checkpoint-v1", "task": task, "phase": phase, "model": config["model"],
                "model_config": model_config, "seed": config["seed"], "completed_updates": step,
                "model_state": model.state_dict(), "contract": contract, "normalizer_id": digest(processor.identity),
                "config": config, "gs_coverage": dict(gs_coverage)}
    started = time.time()
    degenerate = pod is not None and pod.rank == 0
    if normalized_name == "pod_ridge" or degenerate:
        if resumed:
            model.load_state_dict(resumed["model_state"])
        elif not degenerate:
            prior = project_ridge_prior(parent.weights, parent.pod_basis, pod.basis) if parent is not None and config["arm"] == "transfer" else None
            _ridge_fit(model, loader, records, device, prior)
        _save(output / "last.pt", base_payload(0))
        result = {"status": "DEGENERATE" if degenerate else "COMPLETE", "completed_updates": 0,
                  "fit_records": len(records), "pod_rank": pod.rank, "selected_checkpoint": "last.pt",
                  "wall_seconds": time.time() - started, "training_contract_id": digest(contract)}
        _json(output / "result.json", result); return result
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    ordered = sorted(ids, key=lambda sid: _order(sid, config["seed"]))
    groups = Counter(_group(r) for r in records)
    weights = {_row_id(r): len(records) / (len(groups) * groups[_group(r)]) for r in records}
    cursor, best = 0, float("inf")
    if resume:
        payload = resumed
        model.load_state_dict(payload["model_state"]); optimizer.load_state_dict(payload["optimizer_state"])
        cursor, best = payload["completed_updates"], payload["best_validation"]
        torch.set_rng_state(payload["rng_torch"])
        if device.type == "cuda" and payload.get("rng_cuda"): torch.cuda.set_rng_state_all(payload["rng_cuda"])
        random.setstate(payload["rng_python"])
        state = payload["rng_numpy"]
        np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    def save_checkpoint(step, path):
        payload = base_payload(step)
        payload.update(optimizer_state=optimizer.state_dict(), best_validation=best,
            rng_torch=torch.get_rng_state(), rng_python=random.getstate(),
            rng_numpy=[np.random.get_state()[0], np.random.get_state()[1].tolist(), *np.random.get_state()[2:]],
            rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        _save(path, payload)
    validation = None
    if config["selection"] == "source_validation_min":
        validation = PreparedDataset(config["prepared"], domain, "validation", task=task)
        progress["readers"].append(validation)
        if not len(validation): raise ValueError("source selection requires source validation records")
    end = min(config["updates"], stop_after) if stop_after else config["updates"]
    history = output / "history.jsonl"
    with history.open("a" if resume else "w", encoding="utf-8", buffering=1) as log:
        for update in range(cursor + 1, end + 1):
            offset = ((update - 1) * config["batch_size"]) % len(ordered)
            batch_ids = [ordered[(offset + j) % len(ordered)] for j in range(config["batch_size"])]
            model.train(); optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups: group["lr"] = learning_rate(update, config)
            loss_sum = 0.
            component_sums = defaultdict(float)
            gs_exclusions = []
            # Do not keep all microbatch graphs alive while accumulating gradients.
            for start in range(0, len(batch_ids), config["microbatch_size"]):
                selected = batch_ids[start:start + config["microbatch_size"]]
                prepared = loader.get(selected)
                by_shape = defaultdict(list)
                for i, p in enumerate(prepared): by_shape[p.physical.geometry.spatial_shape].append(i)
                for shape, indices in by_shape.items():
                    pp = [prepared[i] for i in indices]
                    prediction = model(_collate([_inputs(p, model) for p in pp], device)).psi.reshape(len(pp), *shape)
                    target = torch.cat([p.views.field.target_psi for p in pp]).to(device)
                    mask = torch.cat([p.views.field.target_mask for p in pp]).to(device)
                    losses, components = _training_losses(prediction, target, mask, pp, processor, domain, config["loss"],
                                                          return_components=True, gs_exclusions=gs_exclusions)
                    w = losses.new_tensor([weights[selected[i]] for i in indices])
                    loss = (losses * w).sum() / config["batch_size"]
                    if not torch.isfinite(loss): raise FloatingPointError(f"nonfinite training loss at update {update}")
                    loss.backward(); loss_sum += loss.detach().item()
                    for name, value in components.items():
                        component_sums[name] += (value.detach() * w).sum().item() / config["batch_size"]
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            progress["completed_updates"] = update
            row = {"update": update, "loss": loss_sum, "learning_rate": optimizer.param_groups[0]["lr"],
                   "sample_ids_sha256": digest(batch_ids), "presented_records": len(batch_ids),
                   "wall_seconds": time.time() - started}
            row.update({name + "_loss": value for name, value in component_sums.items()})
            if config["loss"]["gs_weight"]:
                eligible = len(batch_ids) - len(gs_exclusions)
                gs_coverage["eligible_presentations"] += eligible
                gs_coverage["excluded_presentations"] += len(gs_exclusions)
                row.update(gs_eligible_records=eligible, gs_excluded_records=len(gs_exclusions))
                if gs_exclusions:
                    row["gs_reference_exclusions"] = gs_exclusions
            if validation is not None and (update % config["validation_every"] == 0 or update == config["updates"]):
                val_loader = PreparedLoader(validation, processor, domain, 0, physics_sources=config.get("physics_sources"))
                scores = aggregate_rows(score_frame(f, p) for f, p in prediction_pairs(model, val_loader, list(validation.records), device, config["microbatch_size"]))
                endpoint = scores["metrics"]["field_relative_l2"]
                value = endpoint.get("value")
                row["validation"] = value
                if value is not None and math.isfinite(value) and value < best:
                    best = value; save_checkpoint(update, output / "best.pt")
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if update % config["checkpoint_every"] == 0 or update == end: save_checkpoint(update, output / "last.pt")
            if update == 1 or update % 100 == 0 or update == end: print(json.dumps(row), flush=True)
    selected = "best.pt" if config["selection"] == "source_validation_min" and (output / "best.pt").exists() else "last.pt"
    result = {"status": "COMPLETE" if end == config["updates"] else "PAUSED", "completed_updates": end,
              "planned_updates": config["updates"], "selected_checkpoint": selected, "train_records": len(records),
              "wall_seconds": time.time() - started, "training_contract_id": digest(contract), "normalizer_id": digest(processor.identity)}
    if config["loss"]["gs_weight"]:
        result["gs_coverage"] = dict(gs_coverage)
        if end == config["updates"] and gs_coverage["eligible_presentations"] == 0:
            result.update(status="FAIL", selected_checkpoint=None, reason="no_eligible_gs_reference_presentations")
    if validation is not None and end == config["updates"] and not math.isfinite(best):
        result.update(status="FAIL", selected_checkpoint=None, reason="all_source_validation_failed")
    _json(output / "result.json", result)
    return result


def evaluate(checkpoint, config=None, *, output=None, split="test", geometry=False, max_records=None, domain=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = {**payload["config"], **(config or {})}
    if config["task"] != payload["task"] or normalize_model_name(config["model"]) != normalize_model_name(payload["model"]):
        raise ValueError("evaluation config must name the checkpoint's task and model")
    if config["phase"] in ("target", "zero_shot") and config["task"] not in ("T4", "T5"):
        raise ValueError("--target is used only for T4/T5")
    domain, scope = resolve_evaluation_scope(config, domain)
    torch.set_num_threads(config["cpu_threads"])
    model, payload = _load_model(checkpoint, config["device"])
    processor = Preprocessor.load(Path(checkpoint).parent / "preprocessor.json")
    if payload["normalizer_id"] != digest(processor.identity):
        raise ValueError("checkpoint and its saved normalizer differ")
    dataset = PreparedDataset(config["prepared"], domain, split, task=config["task"])
    records = list(dataset.records)
    if max_records is not None: records = records[:max_records]
    if config["phase"] == "zero_shot": config["actual_budget"] = 0
    context = _context(config, dataset, processor, payload["contract"])
    context.update(completed_updates=payload["completed_updates"], evaluation_split=split,
                   evaluation_domain=domain, evaluation_scope=scope,
                   evaluation_subset="all" if max_records is None else max_records)
    loader = PreparedLoader(dataset, processor, domain, config["cache_frames"], physics_sources=config.get("physics_sources"))
    default_output = "evaluation-SIM-" + split if scope == "t3_source_diagnostic" else "evaluation-" + split
    default_output += "-metrics-v3"
    if geometry:
        default_output += "-geometry-v2"
    output = Path(output) if output else Path(checkpoint).parent / default_output
    try:
        wall = cached_static_wall(dataset) if geometry else None
        if wall is not None:
            context["geometry_static_wall_sha256"] = digest(wall)
        def pairs():
            for frame, prediction in prediction_pairs(model, loader, records, config["device"], config["microbatch_size"]):
                if wall is not None and frame.metric_metadata.get("wall", frame.metric_metadata.get("wall_rz")) is None:
                    frame = replace(frame, metric_metadata={**frame.metric_metadata, "wall": wall})
                yield frame, prediction
        return evaluate_predictions(pairs(), output, context, geometry=geometry)
    finally: dataset.close()
