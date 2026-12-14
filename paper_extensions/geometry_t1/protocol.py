#!/usr/bin/env python3
"""T1 geometry protocol v3 with diverted-candidate-complete extraction.

The prediction extractor receives only psi, the public R/Z grid, and the wall.
It never reads the raw topology/X-point sidecar.  Relative to the frozen
extractor, critical-point discovery and candidate validation are unchanged;
the fix is to validate all diverted candidates before accepting a limiter
candidate, instead of returning the first flux-ordered limiter contour.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import minimum_filter, minimum_filter1d
from scipy.optimize import root


_v2_path = (Path(__file__).resolve().parents[1]
            / "t1_xpoint_reference_v2_20260917" / "protocol.py")
_spec = importlib.util.spec_from_file_location("_t1_geometry_v2", _v2_path)
_v2 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_v2)

backend = _v2._base.backend
PROTOCOL_ID = "tokareconbench.t1-geometry-extractor.v3"
PATCH_ID = "tokareconbench.t1-geometry-evaluation-patch.v3"
EXTRACTOR_ID = "t1-native-critical-contour-diverted-complete-v3"
sha256 = _v2.sha256
topology_v2_summary = _v2.topology_v2_summary


def extract_geometry_v3(psi, r, z, wall):
    """Extract T1 geometry without letting an early limiter hide a saddle."""
    import contourpy

    p, r, z = (np.asarray(value, dtype=float) for value in (psi, r, z))

    def failed(reason, axis=None):
        return {
            "status": reason,
            "axis": axis,
            "xpoints": [],
            "lcfs": None,
            "topology": None,
            "estimator": EXTRACTOR_ID,
            "selection_policy": "validate_diverted_before_limiter",
        }

    if r.ndim != 1 or z.ndim != 1 or not np.isfinite(r).all() or not np.isfinite(z).all():
        return failed("invalid_grid")
    if p.shape != (len(z), len(r)) or min(p.shape) < 4 or not np.isfinite(p).all():
        return failed("invalid_field")
    if np.any(np.diff(r) <= 0) or np.any(np.diff(z) <= 0):
        raise ValueError("grid must increase in [Z,R] order")
    try:
        wall = backend._polygon(wall)
    except (ValueError, TypeError):
        return failed("invalid_wall")
    if np.any((wall[:, 0] < r[0]) | (wall[:, 0] > r[-1])
              | (wall[:, 1] < z[0]) | (wall[:, 1] > z[-1])):
        return failed("wall_outside_grid")

    p = p - p.flat[0]
    p -= p.mean()
    field_scale = float(np.sqrt(np.mean(p ** 2)))
    if not np.isfinite(field_scale) or field_scale <= 1e-12:
        return failed("degenerate_field")
    p /= field_scale
    spline = RectBivariateSpline(z, r, p)
    gz, gr = np.gradient(p, z, r, edge_order=2)
    norm = gz ** 2 + gr ** 2
    starts = sorted(np.argwhere(norm == minimum_filter(norm, size=3)),
                    key=lambda q: norm[tuple(q)])[:64]
    critical = []
    cell = max(float(np.diff(r).max()), float(np.diff(z).max()))

    def gradient(q):
        return np.array([
            spline.ev(q[1], q[0], dx=0, dy=1),
            spline.ev(q[1], q[0], dx=1, dy=0),
        ])

    for iz, ir in starts:
        if iz in (0, len(z) - 1) or ir in (0, len(r) - 1):
            continue
        solution = root(gradient, [r[ir], z[iz]])
        rr, zz = solution.x
        if not np.isfinite(solution.x).all():
            continue
        if not (r[0] < rr < r[-1] and z[0] < zz < z[-1]):
            continue
        threshold = 1e-8 / max(float(np.ptp(r)), float(np.ptp(z)), 1e-12)
        if np.linalg.norm(gradient(solution.x)) > threshold:
            continue
        if (not backend._contains([solution.x], wall)[0]
                or any(np.linalg.norm(solution.x - q[0]) < cell / 4 for q in critical)):
            continue
        rr2 = float(spline.ev(zz, rr, dx=0, dy=2))
        zz2 = float(spline.ev(zz, rr, dx=2, dy=0))
        cross = float(spline.ev(zz, rr, dx=1, dy=1))
        determinant = rr2 * zz2 - cross ** 2
        if abs(determinant) <= 1e-10 * max(rr2 ** 2 + zz2 ** 2 + cross ** 2, 1e-24):
            continue
        critical.append((solution.x, float(spline.ev(zz, rr)), determinant))

    axes = [point for point in critical if point[2] > 0]
    if not axes:
        return failed("no_axis")
    dense_wall = backend.resample_closed_curve(wall, max(512, 4 * len(wall)))
    wall_values = spline.ev(dense_wall[:, 1], dense_wall[:, 0])
    axis = max(axes, key=lambda q: abs(q[1] - np.median(wall_values)))
    axis_position = axis[0].tolist()
    sign = 1 if np.median(wall_values) > axis[1] else -1

    wall_distance = sign * (wall_values - axis[1])
    minima = wall_distance == minimum_filter1d(wall_distance, size=3, mode="wrap")
    distances = list(wall_distance[minima & (wall_distance > 1e-10)])
    corner_distances = sign * (spline.ev(wall[:, 1], wall[:, 0]) - axis[1])
    distances += list(corner_distances[corner_distances > 1e-10])
    if np.any(wall_distance > 1e-10):
        distances.append(float(wall_distance[wall_distance > 1e-10].min()))
    distances = np.unique(np.round(distances, 12))[:32]
    saddles = [point for point in critical
               if point[2] < 0 and sign * (point[1] - axis[1]) > 1e-10]
    if not len(distances) and not saddles:
        return failed("no_boundary_level", axis_position)

    generator = contourpy.contour_generator(x=r, y=z, z=p)

    def validated_candidate(distance, topology, saddle):
        inner_gap = distance * backend.INNER_LEVEL_FRACTION
        if saddle is not None:
            rr_curvature = abs(float(spline.ev(saddle[1], saddle[0], dx=0, dy=2)))
            zz_curvature = abs(float(spline.ev(saddle[1], saddle[0], dx=2, dy=0)))
            inner_gap = max(
                inner_gap,
                0.25 * (np.diff(r).max() ** 2 * rr_curvature
                        + np.diff(z).max() ** 2 * zz_curvature),
            )
        if inner_gap >= distance:
            return None
        level = axis[1] + sign * (distance - inner_gap)
        valid = []
        for contour in generator.lines(level):
            if len(contour) < 4 or np.linalg.norm(contour[0] - contour[-1]) > cell * 1e-5:
                continue
            try:
                contour = backend._polygon(contour)
            except ValueError:
                continue
            if (not backend._contains([axis[0]], contour)[0]
                    or not backend._contains(contour, wall).all()):
                continue
            if (topology == "diverted"
                    and backend._point_to_polyline_distance([saddle], contour)[0] > 2 * cell):
                continue
            if (topology == "limiter"
                    and backend._point_to_polyline_distance(contour, wall).min() > 2 * cell):
                continue
            valid.append(contour)
        if not valid:
            return None
        contour = max(valid, key=lambda q: abs(np.sum(
            q[:, 0] * np.roll(q[:, 1], 1) - q[:, 1] * np.roll(q[:, 0], 1))))
        xpoints = []
        if topology == "diverted":
            for point in saddles:
                point_distance = sign * (point[1] - axis[1])
                if abs(point_distance - distance) <= max(1e-8, distance * 1e-4):
                    if backend._point_to_polyline_distance([point[0]], contour)[0] <= 2 * cell:
                        xpoints.append(point[0].tolist())
        return {
            "status": "ok",
            "axis": axis_position,
            "xpoints": xpoints,
            "lcfs": contour,
            "topology": topology,
            "estimator": EXTRACTOR_ID,
            "selection_policy": "validate_diverted_before_limiter",
            "inner_level_offset_fraction": float(inner_gap / distance),
            "critical_points": len(critical),
            "eligible_saddles": len(saddles),
        }

    # This is the v3 fix.  A flux-ordered limiter candidate is no longer
    # allowed to hide a later saddle whose independently validated contour is
    # still fully inside the wall.  No reference label or coordinate is used.
    for point in sorted(saddles, key=lambda q: sign * (q[1] - axis[1])):
        distance = sign * (point[1] - axis[1])
        result = validated_candidate(distance, "diverted", point[0])
        if result is not None:
            return result
    for distance in sorted(float(value) for value in distances):
        result = validated_candidate(distance, "limiter", None)
        if result is not None:
            return result
    return failed("no_closed_lcfs", axis_position)


def score_frame(frame, prediction, *, geometry=False):
    if geometry and frame.metric_metadata.get(
            "wall", frame.metric_metadata.get("wall_rz")) is None:
        from dataclasses import replace
        metadata = dict(frame.metric_metadata)
        metadata["wall"] = _v2.configured_wall()
        frame = replace(frame, metric_metadata=metadata)
    row = _v2._base.score_frame_v2(frame, prediction, geometry=geometry)
    if geometry and isinstance(row.get("geometry"), dict):
        row["geometry"]["backend"] = EXTRACTOR_ID
        row["geometry"]["reference_protocol"] = PROTOCOL_ID
        row["geometry"]["prediction_policy"] = (
            "t1_v3_field_only_extractor_no_reference_access")
    return row


def install_patch():
    if os.environ.get("TOKARECONBENCH_GEOMETRY_PROTOCOL") != PROTOCOL_ID:
        return
    required = (
        "TOKARECONBENCH_GEOMETRY_V2_REFERENCE_STORE",
        "TOKARECONBENCH_GEOMETRY_V2_REFERENCE_SHA256",
        "TOKARECONBENCH_GEOMETRY_WALL_SOURCE",
        "TOKARECONBENCH_GEOMETRY_WALL_SHA256",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("incomplete T1 geometry v3 environment: " + ",".join(missing))
    _v2.PROTOCOL_ID = PROTOCOL_ID
    _v2.PATCH_ID = PATCH_ID
    _v2._base.PROTOCOL_ID = PROTOCOL_ID
    _v2._base.PATCH_ID = PATCH_ID
    _v2._base.backend.extract_geometry = extract_geometry_v3
    _v2._base.bench_evaluation.score_frame = score_frame

