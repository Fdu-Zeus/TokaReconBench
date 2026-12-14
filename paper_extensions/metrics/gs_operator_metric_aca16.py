#!/usr/bin/env python3
"""Inference-only GS operator metric sidecar from commit aca16a3."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

EPSILON = 1e-12
SOURCE_COMMIT = "aca16a380c66ab177d6e34300f28b17ca4c98950"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def operator(field, r, z, mask):
    valid = mask & (r[None, :] > 0)
    support = (valid[1:-1, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
               & valid[:-2, 1:-1] & valid[2:, 1:-1])
    f = np.where(valid, field, 0.0)
    center = f[1:-1, 1:-1]
    rl, rr = r[1:-1] - r[:-2], r[2:] - r[1:-1]
    zl, zr = z[1:-1] - z[:-2], z[2:] - z[1:-1]
    dr_left = (center - f[1:-1, :-2]) / rl[None, :]
    dr_right = (f[1:-1, 2:] - center) / rr[None, :]
    dr = (rr[None, :] * dr_left + rl[None, :] * dr_right) / (rl + rr)[None, :]
    drr = 2 * (dr_right - dr_left) / (rl + rr)[None, :]
    dzz = 2 * ((f[2:, 1:-1] - center) / zr[:, None]
               - (center - f[:-2, 1:-1]) / zl[:, None]) / (zl + zr)[:, None]
    value = drr - dr / r[None, 1:-1] + dzz
    return np.where(support, value, 0.0), support


def weights(r, z):
    wr = np.empty_like(r, dtype=float); wz = np.empty_like(z, dtype=float)
    wr[0], wr[-1] = (r[1] - r[0]) / 2, (r[-1] - r[-2]) / 2
    wz[0], wz[-1] = (z[1] - z[0]) / 2, (z[-1] - z[-2]) / 2
    wr[1:-1] = (r[2:] - r[:-2]) / 2; wz[1:-1] = (z[2:] - z[:-2]) / 2
    return wz[:, None] * wr[None, :]


def score(frame, prediction):
    r, z = np.asarray(frame.r, float), np.asarray(frame.z, float)
    shape = (len(z), len(r))
    reference = np.asarray(frame.sample.target_psi, float).reshape(shape)
    mask = np.asarray(frame.sample.target_mask, bool).reshape(shape)
    if not mask.any() or not np.isfinite(reference[mask]).all():
        return {"status": "EXCLUDED", "value": None, "reason": "invalid_reference_mask_or_values"}
    dref, support = operator(reference, r, z, mask)
    if not support.any() or not np.isfinite(dref[support]).all():
        return {"status": "EXCLUDED", "value": None, "reason": "gs_no_valid_stencil"}
    area = weights(r, z)[1:-1, 1:-1][support]
    area = area / area.sum()
    amplitude = math.sqrt(float(np.sum(area * dref[support] ** 2)))
    if amplitude <= EPSILON:
        return {"status": "EXCLUDED", "value": None, "reason": "gs_reference_operator_amplitude_zero"}
    pred = np.asarray(prediction, float)
    if pred.shape != shape or not np.isfinite(pred[mask]).all():
        return {"status": "FAIL", "value": None, "reason": "prediction_shape_or_nonfinite"}
    delta, _ = operator(pred - reference, r, z, mask)
    value = math.sqrt(float(np.sum(area * delta[support] ** 2))) / (amplitude + EPSILON)
    return ({"status": "PASS", "value": value} if math.isfinite(value)
            else {"status": "FAIL", "value": None, "reason": "gs_operator_error_nonfinite"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()
    entry = json.loads(args.entry.read_text())
    checkpoint = Path(entry["checkpoint_path"])
    if sha256(checkpoint) != entry["checkpoint_sha256"]:
        raise RuntimeError("checkpoint SHA mismatch")
    import torch
    from tokareconbench.common.data import PreparedDataset
    from tokareconbench.common.training import Preprocessor, PreparedLoader, _load_model, prediction_pairs
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = dict(payload["config"]); config["device"] = args.device
    domain = {"T1": "ITER", "T2": "SIM", "T3": "REAL"}[entry["task"]]
    processor_path = checkpoint.parent / "preprocessor.json"
    if not processor_path.exists() and (checkpoint.parent.parent / "preprocessor.json").exists():
        processor_path = checkpoint.parent.parent / "preprocessor.json"
    processor = Preprocessor.load(processor_path)
    dataset = PreparedDataset(config["prepared"], domain, "test", task=entry["task"])
    records = list(dataset.records)
    expected = entry["field_dataset_identity"]
    if len(records) != int(expected["records"]):
        raise RuntimeError("formal test record count mismatch")
    if args.max_records is not None:
        records = records[:args.max_records]
    model, _ = _load_model(checkpoint, args.device)
    loader = PreparedLoader(dataset, processor, domain, config.get("cache_frames", 128))
    args.output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(lambda: [0.0, 0, False])
    counts = defaultdict(int)
    records_path = args.output / "records.jsonl"
    with records_path.open("x", encoding="utf-8", buffering=1) as stream:
        for index, (frame, prediction) in enumerate(prediction_pairs(
                model, loader, records, args.device, config.get("microbatch_size", 8),
                prefetch_batches=config.get("prefetch_batches", 0),
                pin_memory=config.get("pin_memory", False)), 1):
            endpoint = score(frame, prediction)
            group = str(frame.record["group_id"]); status = endpoint["status"]
            counts[status] += 1
            if status == "PASS":
                groups[group][0] += endpoint["value"]; groups[group][1] += 1
            elif status == "FAIL":
                groups[group][2] = True
            stream.write(json.dumps({"sample_id": str(frame.record["sample_id"]),
                "group_id": group, "gs_operator_relative_l2": endpoint}, sort_keys=True) + "\n")
            if index % 1000 == 0:
                (args.output / "PROGRESS.json").write_text(json.dumps({"records": index,
                    "total": len(records), "updated_at": time.time()}, indent=2) + "\n")
    dataset.close()
    per_group = [total / count for total, count, _ in groups.values() if count]
    failed = counts["FAIL"]
    metric = {"status": "FAIL" if failed else "PASS" if counts["PASS"] else "EXCLUDED",
              "value": None if failed or not per_group else math.fsum(per_group) / len(per_group),
              "counts": {name: counts[name] for name in ("PASS", "FAIL", "EXCLUDED")},
              "eligible_records": counts["PASS"] + failed, "successful_records": counts["PASS"],
              "eligible_groups": len(groups), "failed_groups": sum(row[2] for row in groups.values())}
    summary = {"schema": "tokareconbench.gs-operator-metric-sidecar.v1",
        "source_commit": SOURCE_COMMIT, "metric": "gs_operator_relative_l2",
        "aggregation": "equal_group_macro_of_frame_means; any_eligible_failure_is_FAIL",
        "task": entry["task"], "baseline": entry["baseline"], "records": len(records),
        "checkpoint": str(checkpoint), "checkpoint_sha256": entry["checkpoint_sha256"],
        "selected_step": entry["selected_step"], "test_identity": expected, "result": metric}
    (args.output / "GS_OPERATOR_METRIC_RECEIPT.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
