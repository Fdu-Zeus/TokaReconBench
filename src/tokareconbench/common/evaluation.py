"""One streaming, native SI evaluator for T1--T5.

Predictions have already passed the inverse training transform. The primary
metric uses physical area quadrature, the supplied reference mask, and an
optimal additive flux offset. The same denominator applies to every device.
Geometry is optional and extracts prediction/reference independently with the
same native-grid backend. No test statistic is fitted here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rdsbench.evaluation import ref_metrics as numeric

VERSION = "tokareconbench.common-native-evaluation.v3"
SCALAR_METRICS = (
    "field_relative_l2", "field_rmse", "gradient_relative_l2", "gradient_rmse",
    "E_psi_axis_boundary", "gs_operator_relative_l2", "E_GS",
)
METRIC_DEFINITION = {
    "primary": "field_relative_l2",
    "paper_name": "Rel-L2",
    "aliases": {"Rel-L2": "field_relative_l2"},
    "numerator": "area_weighted_RMS(prediction-reference-optimal_additive_offset)",
    "denominator": "area_weighted_centered_reference_RMS + 1e-12",
    "quadrature": "native_RZ_tensor_product_trapezoid_restricted_to_reference_mask",
    "gradient": "relative_RMS_on_three_point_eroded_stencils_in_affine_RZ_minus1_plus1",
    "field_rmse": "gauge_aligned_area_weighted_RMS_in_Wb_per_rad",
    "gradient_rmse": "area_weighted_vector_RMS_in_affine_RZ_minus1_plus1; units_Wb_per_rad",
    "gs_operator_relative_l2": "RMS(Delta_star_prediction-Delta_star_reference)/(RMS(Delta_star_reference)+1e-12); reference_supervised",
    "E_GS": "RMS(Delta_star_prediction-GS_RHS)/(RMS(GS_RHS)+1e-12); explicit_physical_RHS_and_plasma_mask_required",
    "secondary": "E_psi_axis_boundary: same numerator / (abs(psi_boundary-psi_axis)+1e-12)",
    "aggregation": "equal_group_macro_of_frame_means; any_eligible_field_failure_is_FAIL",
    "geometry": "independent_same_extractor_explicit_native_support; fixed_local_cubic_roots; boundary_cubic_with_geometry_rank_quadratic_fallback; no_internal_hole_filling",
    "geometry_iou": "native_area_restricted_to_reference_mask",
    "units": "SI_native; psi_Wb_per_rad; R_Z_m",
}
COMPATIBILITY_KEYS = (
    "task", "phase", "evaluation_domain", "evaluation_scope", "evaluation_split",
    "dataset_id", "population_id", "normalization_contract_id",
    "training_recipe_id", "evaluation_contract_id", "test_ids_sha256", "geometry_static_wall_sha256",
)
SERIES_KEYS = COMPATIBILITY_KEYS + ("model", "model_id", "arm", "seed", "draw", "Q", "training_contract_id")


def resolve_evaluation_scope(config, domain=None):
    """Select a data domain without changing the checkpoint's task or transform.

    T3 defaults to REAL. Explicit SIM evaluation is a source diagnostic, including
    its original validation role (which is part of T3's training pool).
    """
    from .config import TASKS
    task = config["task"]
    if domain is not None and (task != "T3" or domain not in ("SIM", "REAL")):
        raise ValueError("--domain is only supported for T3, with SIM or REAL")
    if task == "T3":
        domain = domain or "REAL"
        return domain, "t3_source_diagnostic" if domain == "SIM" else "t3_real_reference"
    target = config["phase"] in ("target", "zero_shot")
    return TASKS[task]["target" if target else "source"], "target_evaluation" if target else "source_evaluation"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _endpoint(status, value=None, reason=None):
    return numeric._endpoint(status, value, reason=reason,
                             eligible=status not in ("EXCLUDED", "NOT_REQUESTED"),
                             infinity=status == "FAIL")


def cached_static_wall(dataset):
    """Read ITER's bound static wall once when evaluating an older cache.

    Old ITER chunks omitted this metadata. This is the same mapping used to
    build their native grid/mask; no raw arrays or target statistics are read.
    Other devices keep their own per-frame wall.
    """
    if dataset.domain != "ITER":
        return None
    ref = dataset.description.get("source", {}).get("mapping_reference")
    if not ref:
        return None
    path = Path(ref["path"] if isinstance(ref, dict) else ref)
    if not path.is_absolute():
        path = dataset.index_path.parent / path
    raw = path.read_bytes()
    if isinstance(ref, dict) and ref.get("sha256") and hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("ITER static wall mapping checksum differs")
    return json.loads(raw)["wall_rz"]


def _absolute_errors(p, y, r, z, mask, metadata):
    """Paper RMSE numerators remain meaningful for a constant reference.

    The legacy relative scores exclude a degenerate reference denominator;
    that exclusion must not remove a valid absolute error measurement.
    """
    qc = metadata.get("reference_qc", {"status": "PASS"})
    reason = None
    if qc["status"] == "EXCLUDED":
        reason = "caller_reference_qc:" + qc["reason"]
    elif not mask.any():
        reason = "empty_reference_mask"
    elif not np.isfinite(y[mask]).all():
        reason = "nonfinite_reference_in_mask"
    if reason:
        return {name: _endpoint("EXCLUDED", reason=reason) for name in ("field_rmse", "gradient_rmse")}
    w = numeric._weights(r, z)
    ws = w[mask] / float(w[mask].sum())
    support = (mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1]
               & mask[1:-1, :-2] & mask[1:-1, 2:])
    gradient = _endpoint("EXCLUDED", reason="no_eroded_gradient_support")
    if not np.isfinite(p[mask]).all():
        failure = _endpoint("FAIL", reason="nonfinite_prediction_in_mask")
        return {"field_rmse": failure, "gradient_rmse": failure if support.any() else gradient}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Separate anchors preserve gauge invariance with large finite offsets.
        delta = np.where(mask, (p - p[mask][0]) - (y - y[mask][0]), 0.0)
        residual = delta[mask] - float(np.dot(ws, delta[mask]))
        error = numeric._rms(residual, ws)
        field = _endpoint("PASS", error) if math.isfinite(error) else _endpoint("FAIL", reason="nonfinite_field_metric")
        if support.any():
            rn = 2 * (r - r[0]) / (r[-1] - r[0]) - 1
            zn = 2 * (z - z[0]) / (z[-1] - z[0]) - 1
            wg = w[1:-1, 1:-1][support]
            wg = wg / float(wg.sum())
            derivatives = numeric._gradients(delta, rn, zn)
            error = numeric._rms(np.concatenate([d[support] for d in derivatives]), np.tile(wg, 2))
            gradient = (_endpoint("PASS", error) if math.isfinite(error)
                        else _endpoint("FAIL", reason="nonfinite_gradient_metric"))
    return {"field_rmse": field, "gradient_rmse": gradient}


def score_frame(frame, prediction, *, geometry=False):
    """Score a physical frame and a native [Z,R] SI prediction; keep failures.

Only malformed reference grids raise. Missing/nonfinite/wrong-shaped model
outputs become FAIL rows, and absent reference endpoints become EXCLUDED.
"""
    r, z = np.asarray(frame.r, dtype=float), np.asarray(frame.z, dtype=float)
    shape = (len(z), len(r))
    if min(shape) < 3 or not all(np.isfinite(x).all() and (np.diff(x) > 0).all() for x in (r, z)):
        raise ValueError("reference R/Z must be finite increasing grids with at least three points")
    y = np.asarray(frame.sample.target_psi, dtype=float).reshape(shape)
    mask = np.asarray(frame.sample.target_mask, dtype=bool).reshape(shape)
    p = np.asarray(prediction, dtype=float) if prediction is not None else np.full(shape, np.nan)
    prediction_reason = None
    if p.shape != shape:
        prediction_reason = f"prediction_shape:{p.shape};expected:{shape}"
        p = np.full(shape, np.nan)
    metadata = frame.metric_metadata or {}
    config = {"amplitude_mode": "weighted_centered_reference_rms", "epsilon": 1e-12,
              "geometry": "t1_symmetric_native" if geometry else "none"}
    field, gradient, details = numeric._field(p, y, r, z, mask, metadata, config)
    absolute = _absolute_errors(p, y, r, z, mask, metadata)
    from .gs import score_gs
    gs = score_gs(frame, p)
    if prediction_reason and field["status"] == "FAIL":
        field["reason"] = prediction_reason
    axis, boundary = metadata.get("psi_axis"), metadata.get("psi_boundary")
    if numeric._number(axis) and numeric._number(boundary):
        secondary, _, _ = numeric._field(p, y, r, z, mask, metadata,
                                        dict(config, amplitude_mode="reference_axis_boundary"))
    else:
        secondary = _endpoint("EXCLUDED", reason="reference_axis_boundary_unavailable")
    wall = metadata.get("wall", metadata.get("wall_rz"))
    if geometry and (wall is None or field["status"] == "EXCLUDED"):
        reason = "reference_wall_unavailable" if wall is None else field["reason"]
        geometric = {"status": "EXCLUDED", "reason": reason,
                     "policy": "independent_same_extractor_explicit_native_support",
                     "metrics": {name: _endpoint("EXCLUDED", reason=reason)
                                 for name in numeric.GEOMETRY_METRICS}}
    else:
        geometric = numeric._geometry(p, y, r, z, numeric._weights(r, z), wall, geometry, mask=mask)
    return {
        "schema": VERSION, "sample_id": str(frame.record["sample_id"]),
        "group_id": str(frame.record["group_id"]), "status": field["status"],
        "field_relative_l2": field, "Rel-L2": dict(field), "gradient_relative_l2": gradient,
        **absolute, **gs,
        "E_psi_axis_boundary": secondary, "geometry": geometric,
        "reference_details": details, "mask_sha256": numeric._array_digest(mask),
        "wall_sha256": numeric._array_digest(np.asarray(wall, dtype=float)) if geometry and wall is not None else None,
    }


class _EndpointAccumulator:
    def __init__(self):
        self.counts = Counter()
        self.groups = defaultdict(lambda: [0.0, 0, False])
        self.outcomes = defaultdict(lambda: [0, 0])

    def add(self, group, endpoint):
        status, value = endpoint["status"], endpoint.get("value")
        # A null or nonfinite PASS must never become a silently skipped row.
        if status == "PASS" and (value is None or not math.isfinite(float(value))):
            status = "FAIL"
        self.counts[status] += 1
        if status == "PASS":
            self.outcomes[group][0] += 1
            self.groups[group][0] += float(value)
            self.groups[group][1] += 1
        elif status == "FAIL":
            self.outcomes[group][1] += 1
            self.groups[group][2] = True

    def result(self, *, conditional=False):
        fail = self.counts["FAIL"]
        passed = self.counts["PASS"]
        eligible = passed + fail
        per_group = [total / count for total, count, _ in self.groups.values() if count]
        failure_groups = sum(bad for _, _, bad in self.groups.values())
        mean = math.fsum(per_group) / len(per_group) if per_group else None
        status = "FAIL" if fail else "PASS" if passed else "EXCLUDED"
        result = {"status": status, "value": None if fail else mean,
                  "counts": {name: self.counts[name] for name in ("PASS", "FAIL", "EXCLUDED", "NOT_REQUESTED")},
                  "eligible_records": eligible, "successful_records": passed,
                  "eligible_groups": len(self.groups), "failed_groups": failure_groups,
                  "failure_rate": fail / eligible if eligible else None,
                  "failure_rate_group_macro": (math.fsum(f / (p + f) for p, f in self.outcomes.values()) / len(self.outcomes)
                                               if self.outcomes else None),
                  "mathematical_error": "positive_infinity" if fail and not conditional else None}
        if conditional:
            result.update(conditional_success_group_macro=mean,
                          groups_with_success=len(per_group),
                          success_coverage=passed / eligible if eligible else None)
        return result


def _aggregate(rows, *, context=None):
    accumulators = {name: _EndpointAccumulator() for name in SCALAR_METRICS}
    geometric = {name: _EndpointAccumulator() for name in numeric.GEOMETRY_METRICS}
    count, groups, ids = 0, set(), set()
    context = dict(context or {})
    for row in rows:
        if row.get("schema") != VERSION:
            raise ValueError("cannot relabel an older evaluation version; reevaluate with the current evaluator")
        row_context = row.get("context", {})
        if count == 0 and not context:
            context = dict(row_context)
        if any(row_context.get(key) != context.get(key) for key in SERIES_KEYS if key in row_context or key in context):
            raise ValueError("cannot aggregate different evaluation populations or contracts")
        sample_id, group = row["sample_id"], row["group_id"]
        if sample_id in ids:
            raise ValueError("duplicate evaluation sample_id: " + sample_id)
        ids.add(sample_id)
        groups.add(group)
        count += 1
        for name, accumulator in accumulators.items():
            accumulator.add(group, row[name])
        for name, accumulator in geometric.items():
            accumulator.add(group, row["geometry"]["metrics"][name])
    result = {"schema": VERSION, "metric_definition": METRIC_DEFINITION,
              "metric_version": VERSION, "context": context,
              "records": count, "groups": len(groups),
              "test_ids_sha256": _digest(sorted(ids)),
              "metrics": {name: a.result() for name, a in accumulators.items()},
              "geometry": {name: a.result(conditional=True) for name, a in geometric.items()}}
    result["status"] = result["metrics"]["field_relative_l2"]["status"] if count else "INCOMPLETE"
    topology = result["geometry"]["topology_error"]
    failure = topology["failure_rate_group_macro"]
    # A correct topology has error 0; mismatches/unresolved predictions are
    # FAIL. Their conditional mean is therefore not an overall accuracy.
    topology["accuracy_group_macro"] = None if failure is None else 1.0 - failure
    if not count:
        result["metrics"]["field_relative_l2"]["status"] = "INCOMPLETE"
    # One canonical computation/aggregation; the paper column is a named alias.
    result["metrics"]["Rel-L2"] = dict(result["metrics"]["field_relative_l2"])
    return result


def aggregate_rows(rows):
    """Stream rows with O(groups + IDs) memory; never finite-filter failures."""
    return _aggregate(rows)


def evaluate_predictions(pairs, output_dir, context, *, geometry=False, example_count=3):
    """Write records.jsonl, metrics.json and the first fixed-ID native examples.

``pairs`` yields (physical_frame, inverse_normalized_prediction). The caller
chooses the frozen evaluation ID order. Example selection never sees errors.
``context`` identifies task/model/phase/arm/seed/Q and data/normalizer contracts.
No frame tensors or whole prediction population are retained in memory.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    context = dict(context)
    from tokareconbench.metrics import EVALUATOR_VERSION
    context["evaluation_contract_id"] = _digest({"metric_version": VERSION,
                                                "definition": METRIC_DEFINITION, "geometry": bool(geometry),
                                                "geometry_backend_version": EVALUATOR_VERSION if geometry else None})
    if example_count:
        (output / "examples").mkdir(exist_ok=True)

    def rows():
        with (output / "records.jsonl").open("w", encoding="utf-8") as stream:
            for index, (frame, prediction) in enumerate(pairs):
                row = score_frame(frame, prediction, geometry=geometry)
                row["context"] = context
                stream.write(_json(row) + "\n")
                if index < example_count:
                    shape = (len(frame.z), len(frame.r))
                    p = np.asarray(prediction) if prediction is not None else np.full(shape, np.nan)
                    if p.shape != shape:
                        p = np.full(shape, np.nan)
                    np.savez_compressed(output / "examples" / f"{index:03d}.npz",
                        sample_id=str(frame.record["sample_id"]), r=np.asarray(frame.r), z=np.asarray(frame.z),
                        reference=np.asarray(frame.sample.target_psi).reshape(shape), prediction=p,
                        mask=np.asarray(frame.sample.target_mask, dtype=bool).reshape(shape),
                        additive_shift=row["reference_details"]["additive_shift"] or 0.0)
                yield row

    result = _aggregate(rows(), context=context)
    (output / "metrics.json").write_text(_json(result) + "\n", encoding="utf-8")
    return result
