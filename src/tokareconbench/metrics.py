"""Numerical T1 metrics; predicted geometry never receives target geometry.

The coarse-grid estimator is not a validated equilibrium solver. Conditional
errors have reference-defined eligibility, coverage and separate failure rates.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import minimum_filter, minimum_filter1d, binary_erosion, distance_transform_edt
from scipy.optimize import root
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

EVALUATOR_VERSION = "native-mask-local-polynomial-symmetric-geometry-v4"
CURVE_SAMPLES = 256
INNER_LEVEL_FRACTION = 1e-4
METRICS = ("e_psi", "e_gradient", "lcfs_hd95_m", "axis_error_m", "x_error_m",
           "provider_lcfs_hd95_m", "provider_identity_floor_hd95_m")
MAIN_GEOMETRY_METRICS = ("lcfs_hd95_m", "axis_error_m", "x_error_m")
TOPOLOGIES = ("limiter", "diverted")
POLYGON_QC_VERSION = "t1-provider-polygon-qc-v1"


def field_metrics(prediction, reference):
    """Gauge-quotient RMS and interior gradient relative RMS on [-1,1]^2.

    Gradients use the fixed normalized grid, not physical R/Z spacings. Constant
    or nonfinite references are ineligible, not charged as model failures.
    """
    p, y = np.asarray(prediction, dtype=float), np.asarray(reference, dtype=float)
    if p.shape != y.shape or p.ndim != 2 or min(p.shape) < 3:
        raise ValueError("field shapes must agree and be [Z,R] with each axis >=3")
    result = {"e_psi": None, "e_gradient": None, "field_failure": None,
              "reference_field_status": "ok", "e_psi_reference_eligible": False,
              "e_gradient_reference_eligible": False}
    if not np.isfinite(y).all():
        result["reference_field_status"] = "nonfinite_reference"
        return result
    yc = y - y.flat[0]
    yc -= yc.mean()
    scale = float(np.sqrt(np.mean(yc ** 2)))
    if not np.isfinite(scale) or scale <= 1e-12:
        result["reference_field_status"] = "degenerate_reference"
        return result
    result["e_psi_reference_eligible"] = True
    dz, dr = 2 / (y.shape[0] - 1), 2 / (y.shape[1] - 1)
    gy = np.gradient(yc, dz, dr, edge_order=2)
    gradient_scale = float(np.sqrt(np.mean(sum(v[1:-1, 1:-1] ** 2 for v in gy))))
    result["e_gradient_reference_eligible"] = bool(np.isfinite(gradient_scale) and gradient_scale > 1e-12)
    if not np.isfinite(p).all():
        result["field_failure"] = "nonfinite_prediction"
        return result
    pc = p - p.flat[0]
    pc -= pc.mean()
    with np.errstate(over="ignore", invalid="ignore"):
        error = float(np.sqrt(np.mean((pc - yc) ** 2)) / scale)
        gp = np.gradient(pc, dz, dr, edge_order=2)
        gradient_error = float(np.sqrt(np.mean(sum(
            (a - b)[1:-1, 1:-1] ** 2 for a, b in zip(gp, gy)))))
    if not np.isfinite(error) or not np.isfinite(gradient_error):
        result["field_failure"] = "nonfinite_metric"
        return result
    result["e_psi"] = error
    if result["e_gradient_reference_eligible"]:
        result["e_gradient"] = gradient_error / gradient_scale
    return result


def shared_loss(prediction, reference, gradient_weight=0.05):
    """Shared full-grid objective; only this function imports torch."""
    import torch
    if prediction.shape != reference.shape or prediction.ndim < 2 or min(prediction.shape[-2:]) < 3:
        raise ValueError("loss fields must agree and have spatial dimensions >=3")
    if not np.isfinite(gradient_weight) or gradient_weight < 0:
        raise ValueError("gradient_weight must be finite and nonnegative")
    p = prediction - prediction.mean(dim=(-2, -1), keepdim=True)
    y = reference - reference.mean(dim=(-2, -1), keepdim=True)
    field = (p - y).square().mean(dim=(-2, -1))
    dz, dr = 2 / (p.shape[-2] - 1), 2 / (p.shape[-1] - 1)
    gp = torch.gradient(p, spacing=(dz, dr), dim=(-2, -1))
    gy = torch.gradient(y, spacing=(dz, dr), dim=(-2, -1))
    grad = sum((a - b)[..., 1:-1, 1:-1].square().mean(dim=(-2, -1)) for a, b in zip(gp, gy))
    return (field + gradient_weight * grad).mean()


def _polygon(points):
    """Validate an ordered polygon, removing only repeated consecutive vertices."""
    polygon = np.asarray(points, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError("polygon must contain at least three finite [R,Z] vertices")
    polygon = polygon[np.r_[True, np.any(np.diff(polygon, axis=0) != 0, axis=1)]]
    if len(polygon) > 1 and np.array_equal(polygon[0], polygon[-1]):
        polygon = polygon[:-1]
    if len(polygon) < 3:
        raise ValueError("degenerate polygon")
    centered = polygon - polygon[0]
    signed_area = np.sum(centered[:, 0] * np.roll(centered[:, 1], -1)
                         - centered[:, 1] * np.roll(centered[:, 0], -1)) / 2
    if abs(signed_area) <= 1e-12 * max(float(np.ptp(polygon, axis=0).max()) ** 2, 1e-24):
        raise ValueError("polygon has zero or numerically degenerate area")
    if signed_area < 0:
        polygon = polygon[::-1]
    # A fixed orientation and starting vertex make arclength query phases stable.
    first = np.lexsort((polygon[:, 1], polygon[:, 0]))[0]
    return np.roll(polygon, -first, axis=0)


def _point_to_polyline_distance(points, polygon):
    """Euclidean distance to closed line segments, not sampled vertices."""
    polygon = np.asarray(polygon, float)
    points = np.asarray(points, float).reshape(-1, 2)
    vectors = np.roll(polygon, -1, axis=0) - polygon
    lengths2 = np.sum(vectors ** 2, axis=1)
    valid = lengths2 > 0
    polygon, vectors, lengths2 = polygon[valid], vectors[valid], lengths2[valid]
    if not len(polygon):
        return np.full(len(points), np.inf)
    offset = points[:, None, :] - polygon[None, :, :]
    position = np.clip(np.sum(offset * vectors[None, :, :], axis=2) / lengths2, 0, 1)
    squared = np.sum((offset - position[..., None] * vectors[None, :, :]) ** 2, axis=2)
    return np.sqrt(squared.min(axis=1))


def _contains(points, polygon):
    """Orientation-independent even/odd containment including the boundary."""
    polygon = _polygon(polygon)
    points = np.asarray(points, float).reshape(-1, 2)
    inside = np.zeros(len(points), dtype=bool)
    px, py = points[:, 0], points[:, 1]
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if a[1] == b[1]:
            continue
        crossing = ((a[1] > py) != (b[1] > py))
        hit_x = (b[0] - a[0]) * (py - a[1]) / (b[1] - a[1]) + a[0]
        inside ^= crossing & (px < hit_x)
    tolerance = 1e-10 * max(float(np.ptp(polygon, axis=0).max()), 1e-12)
    return inside | (_point_to_polyline_distance(points, polygon) <= tolerance)


def resample_closed_curve(points, samples=CURVE_SAMPLES):
    """Uniform arclength points, without a duplicated closing endpoint."""
    if not isinstance(samples, int) or samples < 4:
        raise ValueError("curve samples must be an integer >=4")
    polygon = _polygon(points)
    ends = np.roll(polygon, -1, axis=0)
    lengths = np.linalg.norm(ends - polygon, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    query = np.linspace(0, cumulative[-1], samples, endpoint=False)
    segments = np.minimum(np.searchsorted(cumulative, query, side="right") - 1, len(polygon) - 1)
    weight = (query - cumulative[segments]) / lengths[segments]
    return polygon[segments] + weight[:, None] * (ends[segments] - polygon[segments])


def closed_curve_hd95(first, second, samples=CURVE_SAMPLES):
    """Max directed HD95, with uniform arclength queries and segment distances.

    Adding redundant collinear vertices cannot change the measured curve.
    """
    first, second = _polygon(first), _polygon(second)
    if first.shape == second.shape and np.array_equal(first, second):
        return 0.0
    a = _point_to_polyline_distance(resample_closed_curve(first, samples), second)
    b = _point_to_polyline_distance(resample_closed_curve(second, samples), first)
    return float(max(np.percentile(a, 95), np.percentile(b, 95)))


def _segment_intersections(first, second):
    """Inclusive intersections of all closed-segment pairs, including touches."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    a, b = first[:, None, :], np.roll(first, -1, axis=0)[:, None, :]
    c, d = second[None, :, :], np.roll(second, -1, axis=0)[None, :, :]
    scale = max(float(np.ptp(first, axis=0).max()), float(np.ptp(second, axis=0).max()), 1e-12)
    coord_tol, area_tol = 1e-12 * scale, 1e-12 * scale ** 2

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    o1, o2 = cross(b - a, c - a), cross(b - a, d - a)
    o3, o4 = cross(d - c, a - c), cross(d - c, b - c)
    proper = (((o1 > area_tol) & (o2 < -area_tol)) | ((o1 < -area_tol) & (o2 > area_tol)))
    proper &= (((o3 > area_tol) & (o4 < -area_tol)) | ((o3 < -area_tol) & (o4 > area_tol)))

    def between(point, left, right):
        return np.all((point >= np.minimum(left, right) - coord_tol)
                      & (point <= np.maximum(left, right) + coord_tol), axis=-1)

    touch = ((np.abs(o1) <= area_tol) & between(c, a, b))
    touch |= ((np.abs(o2) <= area_tol) & between(d, a, b))
    touch |= ((np.abs(o3) <= area_tol) & between(a, c, d))
    touch |= ((np.abs(o4) <= area_tol) & between(b, c, d))
    return proper | touch


def _outside_polygon_edges(polygon, wall):
    """Check edge intervals split at wall intersections, not just endpoints.

    Concave walls can have a chord outside despite all endpoint/midpoint checks
    passing. Crossing parameters partition each chord into inside/outside pieces.
    """
    crossings = _segment_intersections(polygon, wall)
    edge_ends = np.roll(polygon, -1, axis=0)
    wall_ends = np.roll(wall, -1, axis=0)
    has_crossing = crossings.any(axis=1)
    midpoint_inside = _contains((polygon + edge_ends) / 2, wall)
    outside = int((~midpoint_inside & ~has_crossing).sum())
    for index in np.flatnonzero(has_crossing):
        a, b = polygon[index], edge_ends[index]
        direction = b - a
        candidate = [0.0, 1.0]
        for wall_index in np.flatnonzero(crossings[index]):
            c, d = wall[wall_index], wall_ends[wall_index]
            other = d - c
            denom = direction[0] * other[1] - direction[1] * other[0]
            if abs(denom) > 1e-14 * max(np.linalg.norm(direction) * np.linalg.norm(other), 1e-24):
                delta = c - a
                t = (delta[0] * other[1] - delta[1] * other[0]) / denom
                candidate.append(float(np.clip(t, 0, 1)))
            else:
                length2 = float(direction @ direction)
                candidate.extend([float(np.clip((c - a) @ direction / length2, 0, 1)),
                                  float(np.clip((d - a) @ direction / length2, 0, 1))])
        candidate = np.unique(np.round(candidate, 14))
        mid = (candidate[:-1] + candidate[1:]) / 2
        if len(mid) and not _contains(a + mid[:, None] * direction, wall).all():
            outside += 1
    return outside


def qc_provider_polygon(points, wall=None):
    """Read-only QC of an ordered provider ring, with fixed predeclared rules.

    Explicit or implicit last-to-first closure and either orientation are valid.
    Nonfinite/degenerate/self-intersecting rings and excursions outside a supplied
    valid wall are invalid. Isolated very long edges are warnings: nonuniform
    sampling alone is not proof of a bad physical contour. No points are repaired.
    The returned dictionary is JSON-safe and contains no model-facing features.
    """
    result = {"version": POLYGON_QC_VERSION, "valid": False, "status": "invalid",
              "issues": [], "warnings": [], "closure": "missing",
              "orientation": "unknown", "vertex_count": 0,
              "self_intersection_count": 0, "outside_wall_count": None,
              "outside_wall_edge_count": None, "anomalous_edge_count": 0,
              "duplicate_consecutive_count": 0, "closure_gap": None,
              "wall_check": "not_performed_no_wall", "perimeter": None}
    if points is None:
        result.update(status="missing", issues=["missing_polygon"])
        return result
    try:
        raw = np.asarray(points, dtype=float)
    except (ValueError, TypeError):
        result["issues"].append("invalid_shape_or_type")
        return result
    if raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 3:
        result["issues"].append("invalid_shape_or_too_few_vertices")
        return result
    result["vertex_count"] = len(raw)
    if not np.isfinite(raw).all():
        result["issues"].append("nonfinite_vertices")
        return result
    if np.max(np.abs(raw)) > 1e100:
        # Prevent overflow in squared-distance/area arithmetic. This is a
        # numerical representability limit, not an inferred physical range.
        result["issues"].append("numeric_range_unsupported")
        return result
    result["closure_gap"] = float(np.linalg.norm(raw[-1] - raw[0]))
    explicit = np.array_equal(raw[0], raw[-1])
    result["closure"] = "explicit" if explicit else "implicit"
    ring = raw[:-1] if explicit else raw
    keep = np.r_[True, np.any(np.diff(ring, axis=0) != 0, axis=1)]
    result["duplicate_consecutive_count"] = int((~keep).sum())
    if result["duplicate_consecutive_count"]:
        result["warnings"].append("duplicate_consecutive_vertices")
    ring = ring[keep]
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
        result["duplicate_consecutive_count"] += 1
        if "duplicate_consecutive_vertices" not in result["warnings"]:
            result["warnings"].append("duplicate_consecutive_vertices")
    if len(ring) < 3:
        result["issues"].append("too_few_distinct_vertices")
        return result
    centered = ring - ring[0]
    signed_area = float(np.sum(centered[:, 0] * np.roll(centered[:, 1], -1)
                               - centered[:, 1] * np.roll(centered[:, 0], -1)) / 2)
    scale = max(float(np.ptp(ring, axis=0).max()), 1e-12)
    if abs(signed_area) <= 1e-12 * scale ** 2:
        result["orientation"] = "degenerate"
        result["issues"].append("degenerate_area")
    else:
        result["orientation"] = "ccw" if signed_area > 0 else "cw"
    intersections = _segment_intersections(ring, ring)
    i, j = np.indices(intersections.shape)
    nonadjacent = (i < j) & (((i - j) % len(ring)) != 1) & (((j - i) % len(ring)) != 1)
    result["self_intersection_count"] = int((intersections & nonadjacent).sum())
    if result["self_intersection_count"]:
        result["issues"].append("self_intersection_or_nonadjacent_touch")
    lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    result["perimeter"] = float(lengths.sum())
    typical = float(np.median(lengths[lengths > 0])) if np.any(lengths > 0) else 0
    threshold = max(20 * typical, 0.25 * float(np.linalg.norm(np.ptp(ring, axis=0))))
    result["anomalous_edge_count"] = int((lengths > threshold).sum())
    if result["anomalous_edge_count"]:
        result["warnings"].append("anomalous_edge_length_review_required")
    if wall is not None:
        try:
            valid_wall = _polygon(wall)
            wall_crossings = _segment_intersections(valid_wall, valid_wall)
            wi, wj = np.indices(wall_crossings.shape)
            nonadj = (wi < wj) & (((wi - wj) % len(valid_wall)) != 1) & (((wj - wi) % len(valid_wall)) != 1)
            if (wall_crossings & nonadj).any():
                raise ValueError("self-intersecting wall")
        except (ValueError, TypeError):
            result["wall_check"] = "invalid_wall"
            result["issues"].append("invalid_wall_for_containment")
        else:
            result["wall_check"] = "performed"
            result["outside_wall_count"] = int((~_contains(ring, valid_wall)).sum())
            result["outside_wall_edge_count"] = _outside_polygon_edges(ring, valid_wall)
            if result["outside_wall_count"] or result["outside_wall_edge_count"]:
                result["issues"].append("outside_first_wall")
    result["valid"] = not result["issues"]
    result["status"] = "ok_with_warnings" if result["valid"] and result["warnings"] else "ok" if result["valid"] else "invalid"
    return result


class _UnsupportedGeometry(ValueError):
    pass


class _FixedLocalPolynomial:
    """One fixed stencil throughout a critical-point solve, avoiding k-NN jumps."""
    def __init__(self, coefficient, center, units, powers):
        self.coefficient, self.center, self.units, self.powers = coefficient, center, units, powers

    def ev(self, zz, rr, dx=0, dy=0):
        u, v = (np.array([rr, zz]) - self.center) / self.units
        result = 0.
        for c, (a, b) in zip(self.coefficient, self.powers):
            if a < dy or b < dx:
                continue
            factor = np.prod([a-i for i in range(dy)]) * np.prod([b-i for i in range(dx)])
            result += c * factor * u**(a-dy) * v**(b-dx)
        return float(result / (self.units[0]**dy * self.units[1]**dx))


def _supported_newton(local, polynomial, seed, tolerance):
    """Damped Newton in a fixed two-cell trust box; never cross a support hole."""
    def gradient(q):
        return np.array([polynomial.ev(q[1], q[0], dy=1), polynomial.ev(q[1], q[0], dx=1)])
    q = seed.copy()
    for _ in range(32):
        g = gradient(q)
        residual = float(np.linalg.norm(g))
        if residual <= tolerance:
            return q
        hessian = np.array([[polynomial.ev(q[1], q[0], dy=2), polynomial.ev(q[1], q[0], dx=1, dy=1)],
                            [polynomial.ev(q[1], q[0], dx=1, dy=1), polynomial.ev(q[1], q[0], dx=2)]])
        try:
            step = np.linalg.solve(hessian, -g)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        step /= max(1., float(np.max(np.abs(step / local.units))) / .75)
        for backtrack in range(12):
            candidate = q + step * .5**backtrack
            if np.max(np.abs((candidate-seed) / local.units)) > 2:
                continue
            if local.root_path_supported(seed, candidate) and np.linalg.norm(gradient(candidate)) < residual:
                q = candidate
                break
        else:
            return None
    return q if np.linalg.norm(gradient(q)) <= tolerance else None


class _MaskedGeometry:
    """Local polynomial interpolation from observed support, never from padding.

    Only the two-cell exterior wall band may be reconstructed. Interior holes
    remain holes; fits whose support box includes a hole are unavailable.
    """
    powers = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2),
              (3, 0), (2, 1), (1, 2), (0, 3))

    def __init__(self, p, r, z, mask, wall, info):
        self.p, self.r, self.z, self.mask, self.wall, self.info = p, r, z, mask, wall, info
        self.dr, self.dz = float(np.median(np.diff(r))), float(np.median(np.diff(z)))
        rr, zz = np.meshgrid(r, z)
        points = np.column_stack((rr.ravel(), zz.ravel()))
        self.inside = _contains(points, wall).reshape(p.shape)
        self.holes = self.inside & ~mask
        self.ij = np.argwhere(mask)
        self.xy = np.column_stack((r[self.ij[:, 1]], z[self.ij[:, 0]]))
        self.units = np.array([self.dr, self.dz])
        self.tree = cKDTree(self.xy / self.units)
        self.values = p[mask]
        self.cache = {}
        self.quadratic_queries = set()
        info.update(interior_missing_points=int(self.holes.sum()),
                    reconstruction="one_sided_local_cubic_or_quadratic_values_from_valid_points",
                    exterior_band_cells=2, local_radius_cells=4.5,
                    critical_solver="fixed_stencil_damped_newton_two_cell_box",
                    critical_polynomial_degree=3, quadratic_value_points=0,
                    value_degree_fallback="geometry_rank_only")

    def _fit(self, rr, zz, *, allow_quadratic=False):
        point = (float(rr), float(zz))
        key = (*point, allow_quadratic)
        if key in self.cache:
            return self.cache[key]
        q = np.asarray(point)
        if not np.isfinite(q).all() or not (self.r[0] <= rr <= self.r[-1] and self.z[0] <= zz <= self.z[-1]):
            raise _UnsupportedGeometry("query_outside_grid")
        distance, index = self.tree.query(q / self.units, k=32, distance_upper_bound=4.5)
        index = index[np.isfinite(distance)]
        if len(index) < (6 if allow_quadratic else 10):
            raise _UnsupportedGeometry("insufficient_local_support")
        ij = self.ij[index]
        iz = int(np.clip(np.searchsorted(self.z, zz), 1, len(self.z)-1))
        ir = int(np.clip(np.searchsorted(self.r, rr), 1, len(self.r)-1))
        lo = np.minimum(ij.min(axis=0), [iz-1, ir-1])
        hi = np.maximum(ij.max(axis=0), [iz, ir])
        if self.holes[lo[0]:hi[0]+1, lo[1]:hi[1]+1].any():
            raise _UnsupportedGeometry("local_support_crosses_interior_hole")
        xy = (self.xy[index] - q) / self.units
        design = np.column_stack([xy[:, 0]**a * xy[:, 1]**b for a, b in self.powers])
        coefficient, _, rank, singular = np.linalg.lstsq(design, self.values[index], rcond=1e-10)
        if rank != len(self.powers) or singular[-1] <= singular[0] * 1e-8:
            # A coarse-grid corner can support six quadratic coefficients but
            # not ten cubic ones. Only values may use this geometry-based
            # fallback; critical-point derivatives always retain cubic support.
            if not allow_quadratic:
                raise _UnsupportedGeometry("rank_deficient_local_support")
            quadratic, _, rank, singular = np.linalg.lstsq(design[:, :6], self.values[index], rcond=1e-10)
            if rank != 6 or singular[-1] <= singular[0] * 1e-8:
                raise _UnsupportedGeometry("rank_deficient_local_support")
            coefficient = np.r_[quadratic, np.zeros(4)]
            self.quadratic_queries.add(point)
            self.info["quadratic_value_points"] = len(self.quadratic_queries)
        if len(self.cache) >= 256:
            self.cache.clear()
        self.cache[key] = coefficient
        return coefficient

    def ev(self, zz, rr, dx=0, dy=0):
        # Match RectBivariateSpline.ev's z/r derivative ordering.
        order = self.powers.index((dy, dx))
        factor = (2 if dy == 2 else 1) * (2 if dx == 2 else 1) / (self.dr**dy * self.dz**dx)
        rr, zz = np.broadcast_arrays(rr, zz)
        if rr.ndim == 0:
            return self._fit(float(rr), float(zz), allow_quadratic=dx == dy == 0)[order] * factor
        result = np.full(rr.shape, np.nan)
        for index in np.ndindex(rr.shape):
            try:
                result[index] = self._fit(float(rr[index]), float(zz[index]), allow_quadratic=dx == dy == 0)[order] * factor
            except _UnsupportedGeometry:
                pass
        return result

    def critical_polynomial(self, seed):
        return _FixedLocalPolynomial(self._fit(*seed), seed, self.units, self.powers)

    def root_path_supported(self, start, q):
        if not np.isfinite(q).all() or not _contains([q], self.wall)[0]:
            return False
        steps = max(2, int(np.ceil(np.max(np.abs((q-start)/self.units))*3)) + 1)
        path = start + np.linspace(0, 1, steps)[:, None] * (q-start)
        if not _contains(path, self.wall).all():
            return False
        ir = np.clip(np.searchsorted(self.r, path[:, 0]), 1, len(self.r)-1)
        iz = np.clip(np.searchsorted(self.z, path[:, 1]), 1, len(self.z)-1)
        return not any(self.holes[iz-dz, ir-dr].any() for dz in (0, 1) for dr in (0, 1))

    def contour_field(self):
        # contourpy never sees unobserved input values. Missing interior cells
        # remain masked; only exterior points adjacent to the wall are fitted.
        out = np.full(self.p.shape, np.nan)
        out[self.mask] = self.p[self.mask]
        ring = (~self.mask & ~self.inside & (distance_transform_edt(~self.mask) <= 2)
                & (distance_transform_edt(~self.inside) <= 2))
        fitted = 0
        for iz, ir in np.argwhere(ring):
            try:
                out[iz, ir] = self.ev(self.z[iz], self.r[ir])
                fitted += 1
            except _UnsupportedGeometry:
                pass
        self.info.update(exterior_reconstructed_points=fitted,
                         exterior_requested_points=int(ring.sum()))
        return np.ma.masked_invalid(out)


def extract_geometry(psi, r, z, wall, mask=None):
    """Independently estimate critical points and an inner-limit closed boundary.

    With a mask, padding is ignored throughout critical-point and contour work;
    boundary values use declared one-sided local reconstruction. Without a mask,
    the historical full-grid spline path remains available. Axis selection
    uses wall-median depth. Candidate saddles/limiter levels must contact the
    selected axis contour. These are numerical heuristics, not verified truth.
    """
    import contourpy
    p, r, z = (np.asarray(a, float) for a in (psi, r, z))
    support_info = {"support_policy": "full_grid_legacy" if mask is None else "masked_local_polynomial_v1",
                    "exterior_reconstructed_points": 0, "wall_coverage": None}

    def failed(reason, axis=None):
        return {"status": reason, "axis": axis, "xpoints": [], "lcfs": None,
                "topology": None, "estimator": EVALUATOR_VERSION, **support_info,
                "support": dict(support_info)}

    if r.ndim != 1 or z.ndim != 1 or not np.isfinite(r).all() or not np.isfinite(z).all():
        return failed("invalid_grid")
    if p.shape != (len(z), len(r)) or min(p.shape) < 4:
        return failed("invalid_field")
    valid = np.ones(p.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != p.shape:
        return failed("invalid_support_mask")
    support_info.update(invalid_domain_fraction=float((~valid).mean()), valid_points=int(valid.sum()))
    if not valid.any():
        return failed("empty_support")
    if not np.isfinite(p[valid]).all():
        return failed("invalid_field")
    if np.any(np.diff(r) <= 0) or np.any(np.diff(z) <= 0):
        raise ValueError("grid must increase in [Z,R] order")
    try:
        wall = _polygon(wall)
    except (ValueError, TypeError):
        return failed("invalid_wall")
    # Float32 native grid endpoints may differ from a float64 wall by one ULP.
    tolerance = 2 * np.finfo(np.float32).eps * max(np.abs(r).max(), np.abs(z).max(), 1.)
    clipped = np.column_stack((np.clip(wall[:, 0], r[0], r[-1]), np.clip(wall[:, 1], z[0], z[-1])))
    if np.abs(clipped - wall).max() > tolerance:
        return failed("wall_outside_grid")
    support_info["wall_roundoff_adjustment_m"] = float(np.abs(clipped - wall).max())
    wall = clipped
    values = p[valid] - p[valid][0]
    values -= values.mean()
    field_scale = float(np.sqrt(np.mean(values ** 2)))
    if not np.isfinite(field_scale) or field_scale <= 1e-12:
        return failed("degenerate_field")
    p = np.full(p.shape, np.nan)
    p[valid] = values / field_scale
    local = _MaskedGeometry(p, r, z, valid, wall, support_info) if mask is not None else None
    spline = local if local is not None else RectBivariateSpline(z, r, p)
    gz, gr = np.gradient(p, z, r, edge_order=2)
    norm = gz ** 2 + gr ** 2
    if local is not None:
        eligible = binary_erosion(valid, iterations=1) & local.inside & np.isfinite(norm)
        norm = np.where(eligible, norm, np.inf)
    candidates = np.isfinite(norm) & (norm == minimum_filter(norm, size=3))
    candidates[[0, -1], :] = False
    candidates[:, [0, -1]] = False
    starts = sorted(np.argwhere(candidates), key=lambda q: norm[tuple(q)])[:64]
    support_info["critical_seed_count"] = len(starts)
    critical = []
    cell = max(float(np.diff(r).max()), float(np.diff(z).max()))
    root_tolerance = 1e-8 / max(float(np.ptp(r)), float(np.ptp(z)), 1e-12)

    def gradient(q):
        if local is not None and not local.root_path_supported(seed, q):
            raise _UnsupportedGeometry("critical_step_outside_support")
        return np.array([point_spline.ev(q[1], q[0], dx=0, dy=1),
                         point_spline.ev(q[1], q[0], dx=1, dy=0)])

    for iz, ir in starts:
        if iz in (0, len(z) - 1) or ir in (0, len(r) - 1):
            continue
        seed = np.array([r[ir], z[iz]])
        try:
            point_spline = local.critical_polynomial(seed) if local is not None else spline
            solution = _supported_newton(local, point_spline, seed, root_tolerance) if local is not None else root(gradient, seed).x
        except _UnsupportedGeometry:
            continue
        if solution is None or not np.isfinite(solution).all():
            continue
        rr, zz = solution
        if not (r[0] < rr < r[-1] and z[0] < zz < z[-1]):
            continue
        # HYBR may report stalled progress at a machine-precision root. Accept
        # roots by a verified gradient residual, not only its status flag.
        if np.linalg.norm(gradient(solution)) > root_tolerance:
            continue
        if not _contains([solution], wall)[0] or any(np.linalg.norm(solution - q[0]) < cell / 4 for q in critical):
            continue
        rr2 = float(point_spline.ev(zz, rr, dx=0, dy=2))
        zz2 = float(point_spline.ev(zz, rr, dx=2, dy=0))
        cross = float(point_spline.ev(zz, rr, dx=1, dy=1))
        determinant = rr2 * zz2 - cross ** 2
        if abs(determinant) <= 1e-10 * max(rr2 ** 2 + zz2 ** 2 + cross ** 2, 1e-24):
            continue
        critical.append((solution, float(point_spline.ev(zz, rr)), determinant))
    axes = [q for q in critical if q[2] > 0]
    support_info["resolved_axis_candidates"] = len(axes)
    if not axes:
        return failed("no_axis")
    dense_wall = resample_closed_curve(wall, max(512, 4 * len(wall)))
    wall_values = spline.ev(dense_wall[:, 1], dense_wall[:, 0])
    support_info["wall_coverage"] = float(np.isfinite(wall_values).mean())
    if not np.isfinite(wall_values).all():
        # A unique independently resolved axis does not need a wall-level
        # choice. Multiple extrema remain ambiguous when that choice is absent.
        return failed("unsupported_wall_neighborhood", axes[0][0].tolist() if len(axes) == 1 else None)
    axis = max(axes, key=lambda q: abs(q[1] - np.median(wall_values)))
    axis_position = axis[0].tolist()
    sign = 1 if np.median(wall_values) > axis[1] else -1
    wall_distance = sign * (wall_values - axis[1])
    minima = wall_distance == minimum_filter1d(wall_distance, size=3, mode="wrap")
    distances = list(wall_distance[minima & (wall_distance > 1e-10)])
    # Original corners are included so resampling cannot miss a sharp extremum.
    corner_distances = sign * (spline.ev(wall[:, 1], wall[:, 0]) - axis[1])
    if not np.isfinite(corner_distances).all():
        return failed("unsupported_wall_neighborhood", axis_position)
    distances += list(corner_distances[corner_distances > 1e-10])
    if np.any(wall_distance > 1e-10):
        distances.append(float(wall_distance[wall_distance > 1e-10].min()))
    distances = np.unique(np.round(distances, 12))[:32]
    candidates = [(float(v), "limiter", None) for v in distances]
    saddles = [q for q in critical if q[2] < 0 and sign * (q[1] - axis[1]) > 1e-10]
    candidates += [(sign * (q[1] - axis[1]), "diverted", q[0]) for q in saddles]
    if not candidates:
        return failed("no_boundary_level", axis_position)
    contour_field = local.contour_field() if local is not None else p
    generator = contourpy.contour_generator(x=r, y=z, z=contour_field, corner_mask=False)
    for distance, topology, saddle in sorted(candidates, key=lambda q: q[0]):
        inner_gap = distance * INNER_LEVEL_FRACTION
        if saddle is not None:
            # Native bilinear contours do not preserve a spline saddle's level.
            # Stay inside its local O(h^2) interpolation uncertainty instead of
            # claiming an exact separatrix at an unresolved critical point.
            rr_curvature = abs(float(spline.ev(saddle[1], saddle[0], dx=0, dy=2)))
            zz_curvature = abs(float(spline.ev(saddle[1], saddle[0], dx=2, dy=0)))
            inner_gap = max(inner_gap, 0.25 * (np.diff(r).max() ** 2 * rr_curvature
                                             + np.diff(z).max() ** 2 * zz_curvature))
        if inner_gap >= distance:
            continue
        level = axis[1] + sign * (distance - inner_gap)
        valid = []
        for contour in generator.lines(level):
            if len(contour) < 4 or np.linalg.norm(contour[0] - contour[-1]) > cell * 1e-5:
                continue
            try:
                contour = _polygon(contour)
            except ValueError:
                continue
            if not _contains([axis[0]], contour)[0] or not _contains(contour, wall).all():
                continue
            if topology == "diverted" and _point_to_polyline_distance([saddle], contour)[0] > 2 * cell:
                continue
            if topology == "limiter" and _point_to_polyline_distance(contour, wall).min() > 2 * cell:
                continue
            valid.append(contour)
        if not valid:
            continue
        contour = max(valid, key=lambda q: abs(np.sum(q[:, 0] * np.roll(q[:, 1], 1)
                                                      - q[:, 1] * np.roll(q[:, 0], 1))))
        xpoints = []
        if topology == "diverted":
            for q in saddles:
                if abs(sign * (q[1] - axis[1]) - distance) <= max(1e-8, distance * 1e-4):
                    if _point_to_polyline_distance([q[0]], contour)[0] <= 2 * cell:
                        xpoints.append(q[0].tolist())
        return {"status": "ok", "axis": axis_position, "xpoints": xpoints,
                "lcfs": contour, "topology": topology, "estimator": EVALUATOR_VERSION,
                **support_info, "support": dict(support_info),
                "inner_level_offset_fraction": float(inner_gap / distance)}
    return failed("no_closed_lcfs", axis_position)


def _topology_contract(geometry):
    topology = geometry.get("topology")
    points = np.asarray(geometry.get("xpoints", []), dtype=float)
    count = len(points) if points.ndim > 0 else None
    if geometry.get("status") != "ok":
        return topology, "extraction_failed", count
    if topology not in TOPOLOGIES:
        return topology, "unresolved_topology", count
    if points.size and (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()):
        return topology, "invalid_xpoint_array", count
    if (topology == "limiter" and count != 0) or (topology == "diverted" and not count):
        return topology, "topology_xpoint_inconsistent", count
    return topology, "ok", count


def _provider_diverted_label(value):
    if value is None:
        return None, "missing_label"
    raw = np.asarray(value)
    if raw.size != 1 or raw.dtype.kind not in "bifu":
        return None, "invalid_label"
    scalar = raw.item()
    if not np.isfinite(scalar) or scalar not in (0, 1):
        return None, "invalid_label"
    return bool(scalar), "valid_label"


def _available_curve(geometry):
    if geometry.get("status") != "ok":
        return None
    try:
        return _polygon(geometry.get("lcfs"))
    except (ValueError, TypeError):
        return None


def score_sample(prediction, reference, *, r=None, z=None, wall=None, reference_lcfs=None, diverted=None):
    """Symmetric extracted geometry is primary; provider polygon is secondary.

    A provider label disagreement is reference-quality information, never a reason
    to penalize a prediction that exactly reproduces the reference field.
    """
    score = field_metrics(prediction, reference)
    score.update({"geometry_failure": None, "geometry_reference_eligible": False,
                  "geometry_status": "not_evaluated_no_geometry",
                  "reference_geometry_status": "not_evaluated_no_geometry",
                  "reference_lcfs_status": "not_evaluated_no_geometry",
                  "reference_lcfs_source": "reference_field_estimator",
                  "lcfs_metric_policy": "symmetric_same_extractor_v3",
                  "prediction_topology": None, "reference_topology": None,
                  "prediction_topology_status": "not_evaluated_no_geometry",
                  "reference_topology_status": "not_evaluated_no_geometry",
                  "prediction_xpoint_count": None, "reference_xpoint_count": None,
                  "topology_reference_eligible": False, "topology_correct": None,
                  "topology_failure": None, "geometry_failure_reasons": [],
                  "reference_diverted_consistent": None})
    for metric in METRICS[2:]:
        score[metric] = None
        score[metric + "_reference_eligible"] = False
    qc = qc_provider_polygon(reference_lcfs, wall=wall)
    score["provider_polygon_qc"] = qc
    score["provider_lcfs_status"] = qc["status"]
    label, label_status = _provider_diverted_label(diverted)
    score["reference_diverted_label"] = label
    score["reference_diverted_status"] = "unavailable_reference" if label_status == "valid_label" else label_status
    if r is None or z is None or wall is None:
        return score
    # Only the predicted field, static grid and wall enter prediction extraction.
    pred = extract_geometry(prediction, r, z, wall)
    ref = extract_geometry(reference, r, z, wall)
    score["geometry_status"] = pred["status"]
    score["reference_geometry_status"] = ref["status"]
    score["prediction_inner_level_offset_fraction"] = pred.get("inner_level_offset_fraction")
    score["reference_inner_level_offset_fraction"] = ref.get("inner_level_offset_fraction")
    failures = []
    if ref["axis"] is not None:
        score["axis_error_m_reference_eligible"] = True
        if pred["axis"] is not None:
            score["axis_error_m"] = float(np.linalg.norm(np.asarray(pred["axis"]) - ref["axis"]))
        else:
            failures.append("missing_axis")
    pred_curve, ref_curve = _available_curve(pred), _available_curve(ref)
    score["reference_lcfs_status"] = "ok" if ref_curve is not None else "missing_or_invalid_reference_lcfs"
    if ref_curve is not None:
        score["lcfs_hd95_m_reference_eligible"] = True
        if pred_curve is not None:
            score["lcfs_hd95_m"] = closed_curve_hd95(pred_curve, ref_curve)
        else:
            failures.append("missing_lcfs")
    # Secondary provider discrepancies and estimator identity floor never replace
    # the symmetric main reference and never enter geometry_failure.
    if qc["valid"]:
        provider = _polygon(reference_lcfs)
        score["provider_lcfs_hd95_m_reference_eligible"] = True
        if pred_curve is not None:
            score["provider_lcfs_hd95_m"] = closed_curve_hd95(pred_curve, provider)
        if ref_curve is not None:
            score["provider_identity_floor_hd95_m_reference_eligible"] = True
            score["provider_identity_floor_hd95_m"] = closed_curve_hd95(ref_curve, provider)
    pred_topology, pred_topology_status, pred_count = _topology_contract(pred)
    ref_topology, ref_topology_status, ref_count = _topology_contract(ref)
    score.update(prediction_topology=pred_topology, reference_topology=ref_topology,
                 prediction_topology_status=pred_topology_status,
                 reference_topology_status=ref_topology_status,
                 prediction_xpoint_count=pred_count, reference_xpoint_count=ref_count)
    if ref_topology_status == "ok":
        score["topology_reference_eligible"] = True
        correct = pred_topology_status == "ok" and pred_topology == ref_topology
        score["topology_correct"], score["topology_failure"] = bool(correct), not correct
        if not correct:
            failures.append("topology_mismatch_or_unresolved")
        if pred_count != ref_count:
            failures.append("missing_or_extra_xpoint")
        if label_status == "valid_label":
            consistent = label == (ref_topology == "diverted")
            score["reference_diverted_consistent"] = bool(consistent)
            score["reference_diverted_status"] = "consistent" if consistent else "inconsistent"
        score["reference_x_status"] = "not_diverted" if ref_topology == "limiter" else "ok"
        if ref_topology == "diverted":
            score["x_error_m_reference_eligible"] = True
            if correct and pred_count == ref_count:
                distances = cdist(pred["xpoints"], ref["xpoints"])
                score["x_error_m"] = float(max(distances.min(0).max(), distances.min(1).max()))
    else:
        score["reference_x_status"] = "unavailable_reference_topology"
    score["geometry_reference_eligible"] = (score["topology_reference_eligible"]
        or any(score[m + "_reference_eligible"] for m in MAIN_GEOMETRY_METRICS))
    if score["geometry_reference_eligible"]:
        score["geometry_failure"] = bool(failures)
    score["geometry_failure_reasons"] = failures
    return score


def _finite_number(value):
    if value is None or isinstance(value, (str, bool)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (ValueError, TypeError, OverflowError):
        return False


def _eligible(row, metric):
    if metric + "_reference_eligible" in row:
        return bool(row[metric + "_reference_eligible"])
    if metric in METRICS[:2]:
        return True
    return row.get(metric) is not None or row.get("geometry_failure") is not None


def aggregate_rows(rows):
    """Equal group weighting; entirely failed groups remain in coverage denominators.

    Errors average successful samples per group, then successful groups. Coverage
    independently averages success fractions over all reference-eligible groups.
    """
    rows = list(rows)
    groups = {}
    for row in rows:
        groups.setdefault(str(row["group"]), []).append(row)
    output = {"rows": len(rows), "groups": len(groups)}
    for metric in METRICS:
        group_values, coverages = [], []
        eligible_rows = successful_rows = nonfinite_rows = 0
        for group in groups.values():
            eligible = [r for r in group if _eligible(r, metric)]
            if not eligible:
                continue
            valid = [float(r[metric]) for r in eligible if _finite_number(r.get(metric))]
            eligible_rows += len(eligible)
            successful_rows += len(valid)
            nonfinite_rows += sum(r.get(metric) is not None and not _finite_number(r.get(metric)) for r in eligible)
            coverages.append(len(valid) / len(eligible))
            if valid:
                group_values.append(float(np.mean(valid)))
        coverage = float(np.mean(coverages)) if coverages else None
        output[metric] = float(np.mean(group_values)) if group_values else None
        output[metric + "_eligible_groups"] = len(coverages)
        output[metric + "_successful_groups"] = len(group_values)
        output[metric + "_eligible_rows"] = eligible_rows
        output[metric + "_successful_rows"] = successful_rows
        output[metric + "_reference_ineligible_rows"] = len(rows) - eligible_rows
        output[metric + "_nonfinite_rows"] = nonfinite_rows
        output[metric + "_coverage"] = coverage
        output[metric + "_failure_rate"] = None if coverage is None else 1 - coverage
    field_rates, geometry_rates = [], []
    geometry_eligible_rows = 0
    for group in groups.values():
        field_rows = [r for r in group if _eligible(r, "e_psi")]
        if field_rows:
            field_rates.append(np.mean([r.get("field_failure") is not None or not _finite_number(r.get("e_psi")) for r in field_rows]))
        geometry_rows = [r for r in group if r.get("geometry_reference_eligible", r.get("geometry_failure") is not None)]
        if geometry_rows:
            geometry_eligible_rows += len(geometry_rows)
            geometry_rates.append(np.mean([r.get("geometry_failure") is None or bool(r.get("geometry_failure")) for r in geometry_rows]))
    output["field_failure_rate"] = float(np.mean(field_rates)) if field_rates else None
    output["field_failure_eligible_groups"] = len(field_rates)
    output["geometry_failure_rate"] = float(np.mean(geometry_rates)) if geometry_rates else None
    output["geometry_failure_eligible_groups"] = len(geometry_rates)
    output["geometry_failure_eligible_rows"] = geometry_eligible_rows
    output["geometry_reference_ineligible_rows"] = len(rows) - geometry_eligible_rows
    columns = (*TOPOLOGIES, "unresolved")
    confusion = {reference: {prediction: 0 for prediction in columns} for reference in TOPOLOGIES}
    confusion_weighted = {reference: {prediction: 0.0 for prediction in columns} for reference in TOPOLOGIES}
    topology_accuracies, topology_coverages, consistency_rates = [], [], []
    topology_rows = consistency_rows = inconsistent_rows = 0
    for group in groups.values():
        eligible = [r for r in group if r.get("topology_reference_eligible", False)]
        corrects, resolved = [], []
        for row in eligible:
            reference = row.get("reference_topology")
            if reference not in TOPOLOGIES:
                raise ValueError("eligible topology row has no valid reference class")
            prediction = row.get("prediction_topology")
            if row.get("prediction_topology_status") != "ok" or prediction not in TOPOLOGIES:
                prediction = "unresolved"
            correct = prediction == reference
            if row.get("topology_correct") is not None and bool(row["topology_correct"]) != correct:
                raise ValueError("topology_correct contradicts recorded topology classes")
            if row.get("topology_failure") is not None and bool(row["topology_failure"]) == correct:
                raise ValueError("topology_failure contradicts recorded topology classes")
            corrects.append(correct)
            resolved.append(prediction != "unresolved")
            confusion[reference][prediction] += 1
            confusion_weighted[reference][prediction] += 1 / len(eligible)
        if eligible:
            topology_rows += len(eligible)
            topology_accuracies.append(float(np.mean(corrects)))
            topology_coverages.append(float(np.mean(resolved)))
        consistency = [r["reference_diverted_consistent"] for r in group
                       if r.get("reference_diverted_consistent") is not None]
        if consistency:
            consistency_rows += len(consistency)
            inconsistent_rows += sum(not bool(v) for v in consistency)
            consistency_rates.append(float(np.mean([not bool(v) for v in consistency])))
    if topology_accuracies:
        for reference in TOPOLOGIES:
            for prediction in columns:
                confusion_weighted[reference][prediction] /= len(topology_accuracies)
    output["topology_accuracy"] = float(np.mean(topology_accuracies)) if topology_accuracies else None
    output["topology_failure_rate"] = None if output["topology_accuracy"] is None else 1 - output["topology_accuracy"]
    output["topology_coverage"] = float(np.mean(topology_coverages)) if topology_coverages else None
    output["topology_eligible_rows"] = topology_rows
    output["topology_eligible_groups"] = len(topology_accuracies)
    output["topology_reference_ineligible_rows"] = len(rows) - topology_rows
    output["topology_confusion_counts"] = confusion
    output["topology_confusion_group_weighted"] = confusion_weighted
    output["reference_diverted_consistency_eligible_rows"] = consistency_rows
    output["reference_diverted_consistency_eligible_groups"] = len(consistency_rates)
    output["reference_diverted_inconsistent_rows"] = inconsistent_rows
    output["reference_diverted_inconsistency_rate"] = float(np.mean(consistency_rates)) if consistency_rates else None
    status_counts, provider_counts, provider_issues = {}, {}, {}
    for row in rows:
        status = row.get("reference_diverted_status", "not_recorded")
        status_counts[status] = status_counts.get(status, 0) + 1
        qc = row.get("provider_polygon_qc", {})
        provider_status = qc.get("status", "not_recorded")
        provider_counts[provider_status] = provider_counts.get(provider_status, 0) + 1
        for issue in qc.get("issues", []):
            provider_issues[issue] = provider_issues.get(issue, 0) + 1
    output["reference_diverted_status_counts"] = status_counts
    output["provider_polygon_qc_status_counts"] = provider_counts
    output["provider_polygon_qc_issue_counts"] = provider_issues
    output["metric_policy"] = "successful_conditional_group_mean; reference_eligible_group_weighted_coverage_and_failure; no_silent_drop"
    output["lcfs_metric_policy"] = "symmetric_same_extractor_v3; provider_discrepancy_and_identity_floor_secondary_only"
    output["evaluator"] = EVALUATOR_VERSION
    return output
