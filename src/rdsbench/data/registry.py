from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any


class RegistryError(ValueError):
    """Raised when a dataset registry is unsafe or internally inconsistent."""


READINESS_STATES = {
    "registered",
    "download_or_integrity_pending",
    "downloaded",
    "integrity_ready",
    "phase1_schema_ready",
    "phase2_geometry_ready",
    "split_ready",
}
IMMUTABLE_REVISION_KINDS = {"git_commit", "content_manifest_sha256"}
HEX_RE = re.compile(r"^[0-9a-f]+$")


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise RegistryError(f"{where}: missing required field {key!r}")
    return mapping[key]


def _validate_relative_path(value: str, where: str) -> None:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not value.strip():
        raise RegistryError(f"{where}: target_relpath must be a safe relative POSIX path")


def validate_registry(registry: dict[str, Any]) -> dict[str, Any]:
    if registry.get("schema_version") != "rds-dataset-registry-v1":
        raise RegistryError("registry: unsupported or missing schema_version")
    datasets = _require(registry, "datasets", "registry")
    if not isinstance(datasets, dict) or not datasets:
        raise RegistryError("registry.datasets must be a non-empty object")

    for dataset_id, entry in datasets.items():
        where = f"dataset {dataset_id!r}"
        if not isinstance(entry, dict):
            raise RegistryError(f"{where}: entry must be an object")
        if _require(entry, "canonical_id", where) != dataset_id:
            raise RegistryError(f"{where}: canonical_id must equal its registry key")
        if _require(entry, "provider", where) not in {"huggingface", "modelscope", "local"}:
            raise RegistryError(f"{where}: unsupported provider")
        for key in ("source_url", "raw_format", "target_relpath", "readiness", "license"):
            _require(entry, key, where)
        _validate_relative_path(str(entry["target_relpath"]), where)
        if dataset_id in {"iterlike_sample", "iterlike_full"}:
            evidence_manifest = _require(entry, "public_evidence_manifest", where)
            if not isinstance(evidence_manifest, str):
                raise RegistryError(
                    f"{where}.public_evidence_manifest must be a relative POSIX path"
                )
            _validate_relative_path(evidence_manifest, where)
        if entry["readiness"] not in READINESS_STATES:
            raise RegistryError(f"{where}: invalid readiness state {entry['readiness']!r}")
        expected = _require(entry, "expected", where)
        if not isinstance(expected, dict):
            raise RegistryError(f"{where}.expected must be an object")
        for number_key in ("bytes", "objects"):
            value = _require(expected, number_key, f"{where}.expected")
            if not isinstance(value, int) or value < 0:
                raise RegistryError(f"{where}.expected.{number_key} must be a non-negative integer")

        revision = _require(entry, "revision", where)
        if not isinstance(revision, dict):
            raise RegistryError(f"{where}.revision must be an object")
        kind = _require(revision, "kind", f"{where}.revision")
        value = revision.get("value")
        if kind in {"branch", "tag"}:
            raise RegistryError(f"{where}: mutable revision kind {kind!r} is forbidden")
        if kind == "pending_content_manifest":
            if entry["readiness"] not in {"registered", "download_or_integrity_pending"}:
                raise RegistryError(f"{where}: unresolved revision cannot advance readiness")
        elif kind in IMMUTABLE_REVISION_KINDS:
            if not isinstance(value, str) or len(value) not in {40, 64} or not HEX_RE.fullmatch(value):
                raise RegistryError(f"{where}: immutable revision must be a 40- or 64-hex digest")
        else:
            raise RegistryError(f"{where}: unsupported revision kind {kind!r}")

        auth = _require(entry, "auth", where)
        if not isinstance(auth, dict) or "token_env" not in auth:
            raise RegistryError(f"{where}.auth.token_env is required (use an empty string for public data)")
        token_env = auth["token_env"]
        if not isinstance(token_env, str) or (token_env and not token_env.replace("_", "").isalnum()):
            raise RegistryError(f"{where}.auth.token_env must be an environment-variable name")

    return registry


def load_registry(path: str | Path) -> dict[str, Any]:
    registry_path = Path(path)
    with registry_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return validate_registry(data)
