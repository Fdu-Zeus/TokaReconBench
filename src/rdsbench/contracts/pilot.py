"""Machine-enforced boundary between development pilots and formal runs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


DEVELOPMENT_PILOT_POLICY_SCHEMA = "rdsbench.development-pilot-policy.v1"
DEVELOPMENT_PILOT_RECEIPT_SCHEMA = "rdsbench.development-pilot-receipt.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _digest(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _strings(name: str, values: object, *, non_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(
        isinstance(item, str) and item.strip() for item in values
    ):
        raise ValueError(f"{name} must be a list of non-empty strings")
    result = tuple(item.strip() for item in values)
    if non_empty and not result:
        raise ValueError(f"{name} must not be empty")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


@dataclass(frozen=True, slots=True, kw_only=True)
class DevelopmentPilotPolicy:
    stage_name: str
    next_stage: str
    minimum_training_seeds: int
    independent_unit: tuple[str, ...]
    required_controls: tuple[str, ...]
    required_labels: tuple[str, ...]
    prohibited_claims: tuple[str, ...]
    formal_p0_gates: Mapping[str, str]
    schema_version: str = DEVELOPMENT_PILOT_POLICY_SCHEMA
    formal: bool = False
    paper_evidence: bool = False
    leaderboard_eligible: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != DEVELOPMENT_PILOT_POLICY_SCHEMA:
            raise ValueError(f"schema_version must be {DEVELOPMENT_PILOT_POLICY_SCHEMA}")
        for name in ("stage_name", "next_stage"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if type(self.minimum_training_seeds) is not int or self.minimum_training_seeds < 3:
            raise ValueError("minimum_training_seeds must be at least 3")
        for name in (
            "independent_unit",
            "required_controls",
            "required_labels",
            "prohibited_claims",
        ):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values) or not all(
                isinstance(item, str) and item for item in values
            ):
                raise ValueError(f"{name} must contain unique non-empty strings")
            object.__setattr__(self, name, values)
        if set(self.independent_unit) != {"shot", "state"}:
            raise ValueError("independent_unit must be exactly shot and state")
        if self.formal is not False or self.paper_evidence is not False:
            raise ValueError("development pilot policy is permanently non-formal/non-paper")
        if self.leaderboard_eligible is not False:
            raise ValueError("development pilot policy can never be leaderboard eligible")
        gates = dict(self.formal_p0_gates)
        if len(gates) != 5 or set(gates.values()) != {"blocked"}:
            raise ValueError("all five formal P0 gates must remain explicitly blocked")
        object.__setattr__(self, "formal_p0_gates", gates)

    @property
    def content_digest(self) -> str:
        return _digest(asdict(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class PilotPreflightResult:
    status: str
    executable: bool
    formal: bool
    paper_evidence: bool
    leaderboard_eligible: bool
    policy_sha256: str
    missing_controls: tuple[str, ...]
    missing_labels: tuple[str, ...]
    blockers: tuple[str, ...]


def load_development_pilot_policy(path: str | Path) -> DevelopmentPilotPolicy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("development pilot policy must be a JSON object")
    return DevelopmentPilotPolicy(
        schema_version=str(payload.get("schema_version")),
        stage_name=str(payload.get("stage_name")),
        next_stage=str(payload.get("next_stage")),
        formal=payload.get("formal"),
        paper_evidence=payload.get("paper_evidence"),
        leaderboard_eligible=payload.get("leaderboard_eligible"),
        minimum_training_seeds=payload.get("minimum_training_seeds"),
        independent_unit=_strings("independent_unit", payload.get("independent_unit")),
        required_controls=_strings("required_controls", payload.get("required_controls")),
        required_labels=_strings("required_labels", payload.get("required_labels")),
        prohibited_claims=_strings("prohibited_claims", payload.get("prohibited_claims")),
        formal_p0_gates=dict(payload.get("formal_p0_gates", {})),
    )


def evaluate_development_pilot_receipt(
    policy: DevelopmentPilotPolicy,
    receipt: Mapping[str, Any],
) -> PilotPreflightResult:
    """Validate required control receipts without promoting formal readiness."""

    if not isinstance(policy, DevelopmentPilotPolicy):
        raise TypeError("policy must be DevelopmentPilotPolicy")
    if not isinstance(receipt, Mapping):
        raise TypeError("receipt must be a mapping")
    if receipt.get("schema_version") != DEVELOPMENT_PILOT_RECEIPT_SCHEMA:
        raise ValueError("unsupported development pilot receipt schema")
    if receipt.get("policy_sha256") != policy.content_digest:
        raise ValueError("development pilot receipt does not bind this policy digest")
    if receipt.get("formal") is not False or receipt.get("paper_evidence") is not False:
        raise ValueError("development pilot receipt must remain formal=false, paper_evidence=false")

    raw_controls = receipt.get("control_receipts")
    if not isinstance(raw_controls, Mapping):
        raise ValueError("control_receipts must be an object")
    valid_controls = {
        str(name)
        for name, digest in raw_controls.items()
        if isinstance(digest, str) and _SHA256_RE.fullmatch(digest) is not None
    }
    missing_controls = tuple(
        sorted(set(policy.required_controls).difference(valid_controls))
    )

    raw_labels = receipt.get("labels")
    labels = set(_strings("labels", raw_labels))
    missing_labels = tuple(sorted(set(policy.required_labels).difference(labels)))

    raw_seed_count = receipt.get("training_seed_count")
    seed_count_ok = (
        type(raw_seed_count) is int and raw_seed_count >= policy.minimum_training_seeds
    )
    raw_block_count = receipt.get("independent_block_count")
    independent_blocks_ok = type(raw_block_count) is int and raw_block_count > 0

    blockers = list(missing_controls)
    blockers.extend(f"missing_label:{item}" for item in missing_labels)
    if not seed_count_ok:
        blockers.append("insufficient_training_seeds")
    if not independent_blocks_ok:
        blockers.append("no_independent_shot_or_state_blocks")
    executable = not blockers
    return PilotPreflightResult(
        status="go_development_pilot" if executable else "blocked_development_pilot",
        executable=executable,
        formal=False,
        paper_evidence=False,
        leaderboard_eligible=False,
        policy_sha256=policy.content_digest,
        missing_controls=missing_controls,
        missing_labels=missing_labels,
        blockers=tuple(blockers),
    )


__all__ = [
    "DEVELOPMENT_PILOT_POLICY_SCHEMA",
    "DEVELOPMENT_PILOT_RECEIPT_SCHEMA",
    "DevelopmentPilotPolicy",
    "PilotPreflightResult",
    "evaluate_development_pilot_receipt",
    "load_development_pilot_policy",
]
