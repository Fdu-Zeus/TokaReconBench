#!/usr/bin/env python3
"""Freeze shared probe/GS scales using at most 256 source TRAIN records.

python scripts/loss_matrix_calibrate.py --config source.json --output scales.json

Selection is independent of model, loss arm and training seed. Nothing is
fitted from target data or evaluation records; cross-device scales reuse the
source dimensionless value with each configured device's fixed B0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokareconbench.common.config import TASKS, digest, load_config
from tokareconbench.common.gs import physical_source
from tokareconbench.common.gs_sources import attach_native_source, GSReferenceUnavailable
from tokareconbench.common.probe import build_probe_plan
from rdsbench.views.schema import SensorType


VERSION = "tokareconbench.loss-matrix-source-calibration.v1"


def selected_ids(ids, limit=256):
    """Choose one fixed subset across models/arms/seeds and database ordering."""
    if not isinstance(limit, int) or not 1 <= limit <= 256:
        raise ValueError("calibration limit must be between 1 and 256")
    return sorted(ids, key=lambda sid: (
        hashlib.sha256((VERSION + ":" + sid).encode()).digest(), sid))[:limit]


def field_references(config):
    """Read fixed B0 choices only, never estimate target observations."""
    task = config["task"]
    domains = set(TASKS[task][key] for key in ("source", "target"))
    if task not in ("T4", "T5"):
        return {domain: 1. for domain in domains}
    scales = config.get("scales")
    if isinstance(scales, str):
        scales = json.loads(Path(scales).read_text(encoding="utf-8"))
    if not scales and config.get("normalizer") and Path(config["normalizer"]).is_file():
        scales = json.loads(Path(config["normalizer"]).read_text(encoding="utf-8"))["physical_scales"]
    result = {}
    for domain in domains:
        row = (scales or {}).get(domain, {})
        value = row.get("b0", row.get("b0_t", config.get("reference_field_t")))
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError("positive fixed B0 required for " + domain)
        result[domain] = float(value)
    return result


def _gs_support(frame, plasma):
    shape = (len(frame.z), len(frame.r))
    mask = np.asarray(frame.sample.target_mask, dtype=bool).reshape(shape)
    mask = mask & np.isfinite(np.asarray(frame.sample.target_psi).reshape(shape))
    mask = mask & (np.asarray(frame.r)[None, :] > 0)
    support = (mask[1:-1, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
               & mask[:-2, 1:-1] & mask[2:, 1:-1])
    return support & plasma[1:-1, 1:-1]


def calibrate(config, dataset, limit=256):
    """Return serializable frozen scales; dataset must expose only source train."""
    task, source = config["task"], TASKS[config["task"]]["source"]
    if dataset.domain != source or tuple(dataset.roles) != ("train",):
        raise ValueError("loss calibration requires source TRAIN only")
    ids = selected_ids(dataset.ids, limit)
    if not ids:
        raise ValueError("empty source training pool")
    settings = config.get("physics_sources", {}).get(source)
    include_probe = config.get("loss_calibration_probe", True)
    if type(include_probe) is not bool:
        raise ValueError("loss_calibration_probe must be explicitly true or false")
    gs_means, probe_means, counts, provenance = [], [], [], set()
    for offset in range(0, len(ids), 16):
        for original in dataset.read_batch(ids[offset:offset + 16]):
            if original.record.get("role") != "train":
                raise ValueError("non-training record reached loss calibration")
            frame = attach_native_source(original, source, settings)
            gs_reason = None
            try:
                rhs, plasma = physical_source(frame)
                support = _gs_support(frame, plasma)
                values = rhs[1:-1, 1:-1][support]
                if not values.size or not np.isfinite(values).all():
                    raise ValueError("empty/nonfinite GS support: " + frame.record["sample_id"])
            except GSReferenceUnavailable as error:
                values, gs_reason = np.empty(0), str(error)
            forward_count = 0
            if include_probe:
                plan = build_probe_plan(frame)
                observations = np.asarray([frame.sample.sensors[i].value for i in plan.sensor_indices], float)
                forward_count = len(plan.sensor_indices)
            else:
                # A source can have measured probes outside its native psi
                # grid. Their source-train statistics remain legitimate for
                # a target-domain probe loss; no source forward loss is made.
                observations = np.asarray([sensor.value for sensor in frame.sample.sensors
                    if sensor.sensor_type == SensorType.MAGNETIC_PROBE and sensor.installed
                    and sensor.valid and sensor.orientation_valid], float)
            if not observations.size or not np.isfinite(observations).all():
                raise ValueError("empty/nonfinite probe support: " + frame.record["sample_id"])
            if values.size:
                gs_means.append(float(np.mean(values**2)))
            probe_means.append(float(np.mean(observations**2)))
            counts.append({"sample_id": frame.record["sample_id"], "gs_nodes": int(values.size),
                           "gs_status": "EXCLUDED" if gs_reason else "PASS", "gs_reason": gs_reason,
                           "probe_channels": int(observations.size), "legal_forward_probe_channels": forward_count})
            provenance.add(frame.metric_metadata["gs"].get("provenance", "explicit native physical source"))
    if not gs_means:
        raise ValueError("no eligible GS references in the fixed calibration IDs")
    raw = {"gs_scale": float(np.sqrt(np.mean(gs_means))),
           "probe_scale": float(np.sqrt(np.mean(probe_means)))}
    if not all(np.isfinite(value) and value > 0 for value in raw.values()):
        raise ValueError("source calibration produced empty/zero/nonfinite scale")
    b0 = field_references(config)
    normalized = {key: value / b0[source] for key, value in raw.items()}
    result = {"schema": VERSION, "task": task, "source_domain": source,
        "source_role": "train", "source_dataset": dataset.identity,
        "selection": "smallest SHA256(version + ':' + sample_id); independent of model/loss/seed",
        "limit": limit, "source_ids": ids, "source_ids_sha256": digest(ids),
        "record_count": len(ids), "aggregation": "sqrt(mean_over_records(mean_squared_over_valid_nodes_or_probes))",
        "source_physical_scales_T": raw, "source_scales_divided_by_B0": normalized,
        "scales_by_domain": {domain: {**{key: value * field for key, value in normalized.items()},
                                      "b0_t": field} for domain, field in sorted(b0.items())},
        "coverage": {"gs_eligible_records": len(gs_means), "gs_excluded_records": len(ids) - len(gs_means),
                     "gs_nodes_total": sum(row["gs_nodes"] for row in counts),
                     "gs_nodes_min": min(row["gs_nodes"] for row in counts),
                     "probe_channels_total": sum(row["probe_channels"] for row in counts),
                     "probe_channels_min": min(row["probe_channels"] for row in counts),
                     "probe_channels_max": max(row["probe_channels"] for row in counts),
                     "legal_forward_probe_channels_total": sum(row["legal_forward_probe_channels"] for row in counts),
                     "legal_forward_probe_channels_min": min(row["legal_forward_probe_channels"] for row in counts),
                     "records": counts},
        "source_provenance": sorted(provenance), "target_observations_used": False,
        "probe_calibration": {"probe_forward_supported": include_probe,
                              "measurements": "legal_forward_channels" if include_probe else "all_valid_source_train_magnetic_probes",
                              "reason": None if include_probe else "explicit_loss_calibration_probe_false; measurement scale only, source probe forward loss remains disabled"},
        "validation_or_test_used": False, "model_input_fields_changed": False,
        "missing_reference_policy": "declared_unavailable_MAST_GS_reference_excludes_only_GS_term; all_fixed_IDs_and_other_terms_retained"}
    result["calibration_sha256"] = digest(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    from tokareconbench.common.data import PreparedDataset
    source = TASKS[config["task"]]["source"]
    with PreparedDataset(config["prepared"], source, "train", task=config["task"]) as dataset:
        result = calibrate(config, dataset, args.limit)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous != result:
            raise ValueError("frozen loss calibration differs; choose a new output path")
    else:
        with output.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    print(json.dumps({"output": str(output), "calibration_sha256": result["calibration_sha256"],
                      "records": result["record_count"], "coverage": {
                          key: value for key, value in result["coverage"].items() if key != "records"},
                      "scales_by_domain": result["scales_by_domain"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
