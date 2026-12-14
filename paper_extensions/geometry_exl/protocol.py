#!/usr/bin/env python3
"""EXL geometry protocol v3 with deterministic wall-interior seeding.

The prediction extractor accepts only psi, R/Z, and a public static wall.
Reference coordinates and labels are never inputs to seed generation, root
solving, critical-point classification, or boundary selection.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import (binary_erosion, maximum_filter, minimum_filter,
                           minimum_filter1d)
from scipy.optimize import root

from tokareconbench import metrics as backend


PROTOCOL_ID = "tokareconbench.exl-geometry-extractor.v3"
EXTRACTOR_ID = "exl-wall-interior-critical-contour-v3"
WALL_TOLERANCE_M = 1e-6

DEFAULT_CONFIG = {
    "schema": "tokareconbench.exl-geometry-v3-config.v1",
    "interior_margin_cells": 2,
    "plateau_window_cells": 5,
    "plateau_local_range_min": 1e-6,
    "local_minimum_limit": 64,
    "coarse_axis_points": 9,
    "root_residual_scale": 1e-8,
    "hessian_relative_determinant_min": 1e-10,
    "root_dedup_cell_fraction": 0.25,
    "selection_policy": "frozen_v2_flux_order",
}


def load_config(path: str | Path | None = None) -> dict:
    config = deepcopy(DEFAULT_CONFIG)
    if path is not None:
        supplied = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(supplied) - set(config)
        if unknown:
            raise ValueError("unknown EXL v3 config keys: " + ",".join(sorted(unknown)))
        config.update(supplied)
    return _validate_frozen_config(config)


def _validate_frozen_config(config: dict) -> dict:
    changed = {
        key: {"expected": value, "actual": config.get(key)}
        for key, value in DEFAULT_CONFIG.items()
        if config.get(key) != value
    }
    if changed:
        raise ValueError(
            "EXL geometry v3 is frozen; configuration mismatch: "
            + json.dumps(changed, sort_keys=True)
        )
    return config


def _grid_inside_wall(r: np.ndarray, z: np.ndarray, wall: np.ndarray) -> np.ndarray:
    rr, zz = np.meshgrid(r, z)
    points = np.column_stack((rr.ravel(), zz.ravel()))
    return backend._contains(points, wall).reshape(len(z), len(r))


def adjusted_wall(wall, r, z):
    """Clip sub-micrometre serialization drift at the prepared grid edge."""
    adjusted = np.asarray(wall, dtype=float).copy()
    r_values, z_values = np.asarray(r, dtype=float), np.asarray(z, dtype=float)
    if adjusted.ndim != 2 or adjusted.shape[1] != 2 or not np.isfinite(adjusted).all():
        return adjusted
    outside = max(
        float(max(0.0, r_values.min() - adjusted[:, 0].min())),
        float(max(0.0, adjusted[:, 0].max() - r_values.max())),
        float(max(0.0, z_values.min() - adjusted[:, 1].min())),
        float(max(0.0, adjusted[:, 1].max() - z_values.max())),
    )
    if outside <= WALL_TOLERANCE_M:
        adjusted[:, 0] = np.clip(adjusted[:, 0], r_values.min(), r_values.max())
        adjusted[:, 1] = np.clip(adjusted[:, 1], z_values.min(), z_values.max())
    return adjusted


def generate_seeds(p: np.ndarray, r: np.ndarray, z: np.ndarray,
                   wall: np.ndarray, config: dict) -> tuple[list[dict], dict]:
    gz, gr = np.gradient(p, z, r, edge_order=2)
    norm = gz ** 2 + gr ** 2
    inside = _grid_inside_wall(r, z, wall)
    margin = int(config["interior_margin_cells"])
    interior = binary_erosion(inside, iterations=margin, border_value=0)
    window = int(config["plateau_window_cells"])
    local_range = maximum_filter(p, size=window) - minimum_filter(p, size=window)
    active = interior & (local_range > float(config["plateau_local_range_min"]))

    local_mask = active & (norm == minimum_filter(norm, size=3))
    local_indices = [tuple(int(value) for value in point)
                     for point in np.argwhere(local_mask)]
    local_indices.sort(key=lambda point: (float(norm[point]), point[0], point[1]))
    local_indices = local_indices[:int(config["local_minimum_limit"])]

    count = int(config["coarse_axis_points"])
    coarse_z = np.unique(np.rint(np.linspace(1, len(z) - 2, count)).astype(int))
    coarse_r = np.unique(np.rint(np.linspace(1, len(r) - 2, count)).astype(int))
    coarse_indices = [(int(iz), int(ir)) for iz in coarse_z for ir in coarse_r
                      if active[iz, ir]]

    seeds = []
    seen = set()
    for source, indices in (("interior_gradient_minimum", local_indices),
                            ("deterministic_coarse_interior", coarse_indices)):
        for iz, ir in indices:
            if (iz, ir) in seen:
                continue
            seen.add((iz, ir))
            seeds.append({
                "source": source,
                "index_zi_ri": [iz, ir],
                "location_rz": [float(r[ir]), float(z[iz])],
                "gradient_norm2": float(norm[iz, ir]),
                "local_range": float(local_range[iz, ir]),
            })

    diagnostics = {
        "grid_points": int(p.size),
        "inside_wall_points": int(inside.sum()),
        "interior_points": int(interior.sum()),
        "active_points": int(active.sum()),
        "wall_or_margin_excluded_points": int((~interior).sum()),
        "flat_interior_excluded_points": int((interior & ~active).sum()),
        "seed_count": len(seeds),
        "seed_source_counts": dict(Counter(seed["source"] for seed in seeds)),
        "boundary_or_flat_seed_count": int(sum(
            not active[seed["index_zi_ri"][0], seed["index_zi_ri"][1]] for seed in seeds)),
    }
    return seeds, diagnostics


def extract_geometry_v3(psi, r, z, wall, *, config: dict | None = None,
                        diagnostics: str = "summary"):
    """Extract geometry using only prediction-available field information."""
    import contourpy

    config = load_config() if config is None else load_config_dict(config)
    p, r, z = (np.asarray(value, dtype=float) for value in (psi, r, z))

    def failed(reason, axis=None, candidate_diagnostics=None):
        result = {
            "status": reason,
            "axis": axis,
            "xpoints": [],
            "lcfs": None,
            "topology": None,
            "estimator": EXTRACTOR_ID,
            "prediction_reference_leakage": False,
            "selection_policy": config["selection_policy"],
        }
        if candidate_diagnostics is not None:
            result["candidate_diagnostics"] = candidate_diagnostics
        return result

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
    seeds, seed_diagnostics = generate_seeds(p, r, z, wall, config)
    cell = max(float(np.diff(r).max()), float(np.diff(z).max()))
    critical = []
    rejections = Counter()
    root_residuals = []

    def gradient(q):
        return np.array([spline.ev(q[1], q[0], dx=0, dy=1),
                         spline.ev(q[1], q[0], dx=1, dy=0)])

    threshold = float(config["root_residual_scale"]) / max(
        float(np.ptp(r)), float(np.ptp(z)), 1e-12)
    dedup = cell * float(config["root_dedup_cell_fraction"])
    for seed in seeds:
        solution = root(gradient, seed["location_rz"])
        if not np.isfinite(solution.x).all():
            rejections["nonfinite_root"] += 1
            continue
        rr, zz = (float(value) for value in solution.x)
        if not (r[0] < rr < r[-1] and z[0] < zz < z[-1]):
            rejections["outside_grid"] += 1
            continue
        residual = float(np.linalg.norm(gradient(solution.x)))
        root_residuals.append(residual)
        if residual > threshold:
            rejections["residual_reject"] += 1
            continue
        if not backend._contains([solution.x], wall)[0]:
            rejections["outside_wall"] += 1
            continue
        duplicate = next((candidate for candidate in critical
                          if np.linalg.norm(solution.x - candidate["location_rz"]) < dedup), None)
        if duplicate is not None:
            duplicate["converged_sources"].append(seed["source"])
            rejections["duplicate_root"] += 1
            continue
        rr2 = float(spline.ev(zz, rr, dx=0, dy=2))
        zz2 = float(spline.ev(zz, rr, dx=2, dy=0))
        cross = float(spline.ev(zz, rr, dx=1, dy=1))
        hessian = np.array([[rr2, cross], [cross, zz2]], dtype=float)
        eigenvalues = np.linalg.eigvalsh(hessian)
        determinant = float(np.linalg.det(hessian))
        scale = max(rr2 ** 2 + zz2 ** 2 + cross ** 2, 1e-24)
        if abs(determinant) <= float(config["hessian_relative_determinant_min"]) * scale:
            rejections["degenerate_hessian"] += 1
            continue
        critical.append({
            "seed_location_rz": seed["location_rz"],
            "seed_source": seed["source"],
            "converged_sources": [seed["source"]],
            "location_rz": np.asarray(solution.x, dtype=float),
            "psi": float(spline.ev(zz, rr)),
            "root_residual": residual,
            "hessian_eigenvalues": eigenvalues.tolist(),
            "hessian_determinant": determinant,
            "inside_wall": True,
            "classification": "O_POINT" if determinant > 0 else "SADDLE",
        })

    compact_candidates = [{
        **{key: value for key, value in candidate.items() if key != "location_rz"},
        "location_rz": candidate["location_rz"].tolist(),
    } for candidate in critical]
    candidate_diagnostics = {
        **seed_diagnostics,
        "root_attempts": len(seeds),
        "residual_pass": int(len(root_residuals) - rejections["residual_reject"]),
        "root_residual_max": max(root_residuals) if root_residuals else None,
        "root_rejection_taxonomy": dict(sorted(rejections.items())),
        "deduplicated_critical_points": len(critical),
        "positive_hessian_o_points": int(sum(c["hessian_determinant"] > 0 for c in critical)),
        "negative_hessian_saddles": int(sum(c["hessian_determinant"] < 0 for c in critical)),
        "accepted_candidates": compact_candidates,
    }
    if diagnostics == "full":
        candidate_diagnostics["seeds"] = seeds

    axes = [candidate for candidate in critical if candidate["hessian_determinant"] > 0]
    if not axes:
        return failed("no_axis", candidate_diagnostics=candidate_diagnostics)
    dense_wall = backend.resample_closed_curve(wall, max(512, 4 * len(wall)))
    wall_values = spline.ev(dense_wall[:, 1], dense_wall[:, 0])
    axis = max(axes, key=lambda candidate: abs(
        candidate["psi"] - np.median(wall_values)))
    axis_position = axis["location_rz"].tolist()
    sign = 1 if np.median(wall_values) > axis["psi"] else -1
    wall_distance = sign * (wall_values - axis["psi"])
    minima = wall_distance == minimum_filter1d(wall_distance, size=3, mode="wrap")
    distances = list(wall_distance[minima & (wall_distance > 1e-10)])
    corner_distances = sign * (spline.ev(wall[:, 1], wall[:, 0]) - axis["psi"])
    distances += list(corner_distances[corner_distances > 1e-10])
    if np.any(wall_distance > 1e-10):
        distances.append(float(wall_distance[wall_distance > 1e-10].min()))
    distances = np.unique(np.round(distances, 12))[:32]
    candidates = [(float(value), "limiter", None) for value in distances]
    saddles = [candidate for candidate in critical
               if candidate["hessian_determinant"] < 0
               and sign * (candidate["psi"] - axis["psi"]) > 1e-10]
    candidates += [(sign * (candidate["psi"] - axis["psi"]), "diverted",
                    candidate["location_rz"]) for candidate in saddles]
    if not candidates:
        return failed("no_boundary_level", axis_position, candidate_diagnostics)

    generator = contourpy.contour_generator(x=r, y=z, z=p)
    selector_failures = Counter()
    for distance, topology, saddle in sorted(candidates, key=lambda value: value[0]):
        inner_gap = distance * backend.INNER_LEVEL_FRACTION
        if saddle is not None:
            rr_curvature = abs(float(spline.ev(saddle[1], saddle[0], dx=0, dy=2)))
            zz_curvature = abs(float(spline.ev(saddle[1], saddle[0], dx=2, dy=0)))
            inner_gap = max(inner_gap, 0.25 * (
                np.diff(r).max() ** 2 * rr_curvature
                + np.diff(z).max() ** 2 * zz_curvature))
        if inner_gap >= distance:
            selector_failures["inner_gap_reject"] += 1
            continue
        level = axis["psi"] + sign * (distance - inner_gap)
        valid = []
        for contour in generator.lines(level):
            if len(contour) < 4 or np.linalg.norm(contour[0] - contour[-1]) > cell * 1e-5:
                continue
            try:
                contour = backend._polygon(contour)
            except ValueError:
                continue
            if (not backend._contains([axis["location_rz"]], contour)[0]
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
            selector_failures[topology + "_no_valid_contour"] += 1
            continue
        contour = max(valid, key=lambda value: abs(np.sum(
            value[:, 0] * np.roll(value[:, 1], 1)
            - value[:, 1] * np.roll(value[:, 0], 1))))
        xpoints = []
        if topology == "diverted":
            for candidate in saddles:
                point_distance = sign * (candidate["psi"] - axis["psi"])
                if abs(point_distance - distance) <= max(1e-8, distance * 1e-4):
                    if backend._point_to_polyline_distance(
                            [candidate["location_rz"]], contour)[0] <= 2 * cell:
                        xpoints.append(candidate["location_rz"].tolist())
        candidate_diagnostics["selector_failure_taxonomy"] = dict(selector_failures)
        return {
            "status": "ok",
            "axis": axis_position,
            "xpoints": xpoints,
            "lcfs": contour,
            "topology": topology,
            "estimator": EXTRACTOR_ID,
            "prediction_reference_leakage": False,
            "selection_policy": config["selection_policy"],
            "inner_level_offset_fraction": float(inner_gap / distance),
            "candidate_diagnostics": candidate_diagnostics,
        }
    candidate_diagnostics["selector_failure_taxonomy"] = dict(selector_failures)
    return failed("no_closed_lcfs", axis_position, candidate_diagnostics)


def load_config_dict(supplied: dict) -> dict:
    config = deepcopy(DEFAULT_CONFIG)
    unknown = set(supplied) - set(config)
    if unknown:
        raise ValueError("unknown EXL v3 config keys: " + ",".join(sorted(unknown)))
    config.update(supplied)
    return _validate_frozen_config(config)
