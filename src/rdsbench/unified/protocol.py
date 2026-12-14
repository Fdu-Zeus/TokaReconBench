"""Immutable numerical rules for the eleven-method all-frame protocols."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping

MODELS = ("POD-Ridge", "POD-MLP", "U-Net", "FNO", "DeepONet", "SetONet",
          "GINO", "GNOT", "GeoDeepONet", "GeoTransformer", "PlaNet-Magnetic")
NEURAL_MODELS = tuple(name for name in MODELS if name != "POD-Ridge")
SEEDS = (1101, 1102, 1103)
PROTOCOLS = {task: f"{task}-UNIFIED-ALLFRAME-v1" for task in ("T2", "T3", "T4", "T5")}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


@dataclass(frozen=True)
class Recipe:
    task: str
    phase: str
    n_full: int
    n_source_train: int | None
    seed: int
    total_updates: int
    mode: str = "research"
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.
    precision: str = "fp32"
    validation_every: int | None = None
    selection: str = "final_last_step"
    delta_psi: float = 1.
    delta_grad: float = 1.
    lambda_grad: float = .05

    @property
    def protocol_id(self):
        if self.mode == "engineering":
            return f"{self.task}-UNIFIED-PIPELINE-VALIDATION-v1"
        return PROTOCOLS[self.task]

    def to_dict(self):
        return {"protocol_id": self.protocol_id, **asdict(self)}


def make_recipe(task, phase, *, n_full, n_source_train=None, seed=1101,
                mode="research", fixture_updates=None, engineering_updates=None, engineering_batch_size=None):
    if task not in PROTOCOLS or phase not in ("train", "source", "target"):
        raise ValueError("unknown unified task or phase")
    if (task in ("T2", "T3")) != (phase == "train"):
        raise ValueError("T2/T3 train; T4/T5 source or target")
    if type(n_full) is not int or n_full <= 0 or type(seed) is not int:
        raise ValueError("positive full pool and integer seed required")
    if phase == "source" and (type(n_source_train) is not int or n_source_train <= 0):
        raise ValueError("actual source-train count required")
    if mode not in ("research", "fixture", "engineering"):
        raise ValueError("explicit research, fixture or engineering mode required")
    if engineering_updates is not None and mode != "engineering":
        raise ValueError("engineering updates cannot override research or fixture budgets")
    if engineering_batch_size is not None and mode != "engineering":
        raise ValueError("engineering batch size cannot override research or fixture batches")
    batch_size = 32 if engineering_batch_size is None else engineering_batch_size
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("engineering batch size must be 1..32")
    count = n_source_train if phase == "source" else n_full
    updates = max(20000 if phase == "source" else 2000, math.ceil(count / 32))
    if mode == "engineering":
        if type(engineering_updates) is not int or not 1 <= engineering_updates <= 500:
            raise ValueError("engineering update count must be explicitly 1..500")
        if fixture_updates is not None:
            raise ValueError("engineering and fixture overrides cannot be combined")
        updates = engineering_updates
    elif mode == "fixture":
        if type(fixture_updates) is not int or not 1 <= fixture_updates <= 20:
            raise ValueError("fixture update count must be 1..20")
        updates = fixture_updates
    elif fixture_updates is not None:
        raise ValueError("cannot override research budget with fixture updates")
    return Recipe(task, phase, n_full, n_source_train, seed, updates, mode, batch_size=batch_size,
                  validation_every=(1000 if mode == "research" else
                                    min(100, updates) if mode == "engineering" else max(1, updates // 2))
                  if phase == "source" else None,
                  selection="source_field_min" if phase == "source" else "final_last_step")


def validate_recipe(recipe):
    expected = make_recipe(recipe.task, recipe.phase, n_full=recipe.n_full,
        n_source_train=recipe.n_source_train, seed=recipe.seed, mode=recipe.mode,
        fixture_updates=recipe.total_updates if recipe.mode == "fixture" else None,
        engineering_updates=recipe.total_updates if recipe.mode == "engineering" else None,
        engineering_batch_size=recipe.batch_size if recipe.mode == "engineering" else None)
    if recipe != expected:
        raise ValueError("unified frozen recipe was changed")


def result_scope(recipe):
    """Label bounded engineering artifacts without changing research identities."""
    if recipe.mode == "engineering":
        return {"mode": "engineering", "result_scope": "pipeline_validation",
                "formal_readiness": "nonformal", "eligible_for_formal_reuse": False}
    return {}


def learning_rate(update, recipe):
    if type(update) is not int or not 1 <= update <= recipe.total_updates:
        raise ValueError("update outside frozen budget")
    warmup = .05 * recipe.total_updates
    factor = update / warmup if update <= warmup else .1 + .45 * (
        1 + math.cos(math.pi * (update - warmup) / (recipe.total_updates - warmup)))
    return recipe.learning_rate * factor


def reachable_budgets(task, full_count):
    if task not in ("T4", "T5") or type(full_count) is not int or full_count <= 0:
        raise ValueError("T4/T5 require a positive complete target pool")
    requests = (0, 1, 5, 20, 100) if task == "T4" else (0, 1, 10, 100, 1000, 10000)
    return tuple(sorted({q for q in requests if q <= full_count} | {full_count}))


# A result cannot be reused on the strength of its renamed protocol identifier.
TRAIN_CONTRACT_FIELDS = ("release", "split", "train_ids", "validation_ids", "view",
    "normalizer", "model_config", "code", "loss", "sampler", "recipe",
    "initialization", "source_parent", "selection", "training_exposure")
EVAL_CONTRACT_FIELDS = ("test_ids", "evaluator", "evaluation_mask", "evaluation_groups")


def classify_reuse(previous: Mapping, current: Mapping):
    required = TRAIN_CONTRACT_FIELDS + EVAL_CONTRACT_FIELDS
    missing = [key for key in required if key not in previous or key not in current]
    changed = [key for key in required if key in previous and key in current
               and previous[key] != current[key]]
    train_changes = [key for key in changed if key in TRAIN_CONTRACT_FIELDS]
    decision = "retrain" if missing or train_changes else "reevaluate" if changed else "reuse"
    return {"decision": decision, "missing_fields": missing, "changed_fields": changed,
            "previous_contract_sha256": digest(dict(previous)),
            "current_contract_sha256": digest(dict(current))}
