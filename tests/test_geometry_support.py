"""Geometry consumes declared support rather than the value of masked padding."""
import numpy as np
import pytest

from tokareconbench import metrics


def ellipse():
    r, z = np.linspace(.5, 2.5, 129), np.linspace(-1.3, 1.3, 129)
    rr, zz = np.meshgrid(r, z)
    field = ((rr - 1.5)/.94)**2 + (zz/1.22)**2
    theta = np.linspace(0, 2*np.pi, 256, endpoint=False)
    wall = np.column_stack((1.5 + .94*np.cos(theta), 1.22*np.sin(theta)))
    mask = metrics._contains(np.column_stack((rr.ravel(), zz.ravel())), wall).reshape(field.shape)
    return field, r, z, wall, mask


def test_thirty_one_percent_zero_padding_recovers_axis_and_limiter_lcfs():
    field, r, z, wall, mask = ellipse()
    assert .31 < (~mask).mean() < .33
    filled = np.where(mask, field - field[mask].mean(), 0.)
    broken = metrics.extract_geometry(filled, r, z, wall)
    assert broken["status"] == "no_axis"  # Historical no-mask caller is explicit.
    result = metrics.extract_geometry(filled, r, z, wall, mask=mask)
    assert result["status"] == "ok" and result["topology"] == "limiter"
    np.testing.assert_allclose(result["axis"], [1.5, 0.], atol=1e-8)
    assert metrics.closed_curve_hd95(result["lcfs"], wall) < .001
    assert result["support_policy"] == "masked_local_polynomial_v1"
    assert result["wall_coverage"] == 1.
    assert result["exterior_reconstructed_points"] > 0
    assert result["invalid_domain_fraction"] == pytest.approx((~mask).mean())


@pytest.mark.parametrize("padding", [0., np.nan, np.inf, "random"])
def test_outside_values_are_never_consumed(padding):
    field, r, z, wall, mask = ellipse()
    baseline = metrics.extract_geometry(field, r, z, wall, mask=mask)
    changed = field.copy()
    changed[~mask] = np.random.default_rng(7).normal(0, 1e8, (~mask).sum()) if padding == "random" else padding
    result = metrics.extract_geometry(changed, r, z, wall, mask=mask)
    assert result["status"] == baseline["status"] == "ok"
    np.testing.assert_array_equal(result["axis"], baseline["axis"])
    np.testing.assert_array_equal(result["lcfs"], baseline["lcfs"])


@pytest.mark.parametrize("factor,offset", [(1., 17.), (-7., 123.), (.03, -2.)])
def test_masked_geometry_gauge_sign_scale_and_legal_zero_values(factor, offset):
    field, r, z, wall, mask = ellipse()
    # The analytic axis is a legitimate zero inside the valid domain.
    assert field[64, 64] == 0. and mask[64, 64]
    baseline = metrics.extract_geometry(field, r, z, wall, mask=mask)
    changed = np.where(mask, factor*field + offset, np.nan)
    result = metrics.extract_geometry(changed, r, z, wall, mask=mask)
    assert result["status"] == "ok"
    np.testing.assert_allclose(result["axis"], baseline["axis"], atol=1e-8)
    assert metrics.closed_curve_hd95(result["lcfs"], baseline["lcfs"]) < 1e-8


def test_interior_hole_covering_axis_is_not_interpolated_through():
    field, r, z, wall, mask = ellipse()
    mask[61:68, 61:68] = False
    field[~mask] = np.nan
    result = metrics.extract_geometry(field, r, z, wall, mask=mask)
    assert result["status"] == "no_axis"
    assert result["axis"] is None and result["lcfs"] is None
    assert result["interior_missing_points"] == 49


def test_interior_hole_away_from_axis_and_boundary_preserves_available_geometry():
    field, r, z, wall, mask = ellipse()
    mask[80:83, 80:83] = False
    result = metrics.extract_geometry(np.where(mask, field, np.nan), r, z, wall, mask=mask)
    assert result["status"] == "ok"
    assert result["interior_missing_points"] == 9
    assert metrics.closed_curve_hd95(result["lcfs"], wall) < .001


def test_missing_corridor_to_wall_cannot_be_closed_as_lcfs():
    field, r, z, wall, mask = ellipse()
    mask[:, 82:85] = False
    result = metrics.extract_geometry(np.where(mask, field, 0.), r, z, wall, mask=mask)
    assert result["status"] == "unsupported_wall_neighborhood"
    assert result["wall_coverage"] < 1. and result["lcfs"] is None
    assert result["resolved_axis_candidates"] == 1
    np.testing.assert_allclose(result["axis"], [1.5, 0.], atol=1e-8)


def test_flat_or_nonfinite_supported_field_is_unavailable():
    field, r, z, wall, mask = ellipse()
    flat = np.where(mask, 5., np.nan)
    assert metrics.extract_geometry(flat, r, z, wall, mask=mask)["status"] == "degenerate_field"
    field[64, 64] = np.nan
    assert metrics.extract_geometry(field, r, z, wall, mask=mask)["status"] == "invalid_field"


def test_masked_cubic_single_null_finds_active_xpoint():
    r, z = np.linspace(1.5, 4.5, 81), np.linspace(-1, 1.5, 81)
    rr, zz = np.meshgrid(r, z)
    y = (rr-3)**2/2 + zz**2/2 - zz**3/(3*.7)
    wall = np.array([[1.6, -.9], [4.4, -.9], [4.4, 1.4], [1.6, 1.4]])
    mask = metrics._contains(np.column_stack((rr.ravel(), zz.ravel())), wall).reshape(y.shape)
    result = metrics.extract_geometry(np.where(mask, y, np.nan), r, z, wall, mask=mask)
    assert result["status"] == "ok" and result["topology"] == "diverted"
    np.testing.assert_allclose(result["axis"], [3., 0.], atol=1e-8)
    np.testing.assert_allclose(result["xpoints"], [[3., .7]], atol=1e-8)


def test_wall_tolerance_is_roundoff_only():
    field, r, z, wall, mask = ellipse()
    rectangular = np.array([[r[0]-1e-8, z[0]], [r[-1]+1e-8, z[0]],
                            [r[-1]+1e-8, z[-1]], [r[0]-1e-8, z[-1]]])
    result = metrics.extract_geometry(field, r, z, rectangular)
    assert result["status"] != "wall_outside_grid"
    assert result["wall_roundoff_adjustment_m"] == pytest.approx(1e-8)
    rectangular[0, 0] -= .001
    assert metrics.extract_geometry(field, r, z, rectangular)["status"] == "wall_outside_grid"


def test_valid_support_outside_wall_does_not_extend_remote_missing_points():
    field, r, z, wall, _ = ellipse()
    # Full physical support can include true wall-exterior values. A missing
    # far-away corner is near valid data but outside the permitted wall band.
    mask = np.ones_like(field, dtype=bool)
    mask[:2, :2] = False
    result = metrics.extract_geometry(np.where(mask, field, np.nan), r, z, wall, mask=mask)
    assert result["status"] == "ok"
    assert result["exterior_requested_points"] == 0
    assert result["exterior_reconstructed_points"] == 0


def test_coarse_corner_uses_geometry_rank_quadratic_values_not_wider_support():
    r = z = np.linspace(0., 8., 64)
    rr, zz = np.meshgrid(r, z)
    field = (rr-2.)**2 + (zz-2.)**2
    wall = np.array([[.31, .31], [7., .31], [.31, 7.]])
    mask = metrics._contains(np.column_stack((rr.ravel(), zz.ravel())), wall).reshape(field.shape)
    result = metrics.extract_geometry(np.where(mask, field, np.nan), r, z, wall, mask=mask)
    assert result["status"] == "ok" and result["wall_coverage"] == 1.
    np.testing.assert_allclose(result["axis"], [2., 2.], atol=1e-8)
    assert result["quadratic_value_points"] > 0
    assert result["value_degree_fallback"] == "geometry_rank_only"
    assert result["critical_polynomial_degree"] == 3
    assert result["local_radius_cells"] == 4.5 and result["exterior_band_cells"] == 2


def test_fixed_stencil_solver_handles_nonpolynomial_coarse_axis():
    r, z = np.linspace(4., 9., 64), np.linspace(-4., 5., 64)
    rr, zz = np.meshgrid(r, z)
    u, v = rr-6.723, zz-.471
    # Quartic terms make the moving k-NN cubic approximation discontinuous at
    # equal-distance stencil changes; the critical solve must keep one stencil.
    field = u*u + 1.4*v*v + .25*u**4 + .35*v**4 + .3*u*u*v*v
    theta = np.linspace(0, 2*np.pi, 128, endpoint=False)
    wall = np.column_stack((6.5+2.3*np.cos(theta), .5+4*np.sin(theta)))
    mask = metrics._contains(np.column_stack((rr.ravel(), zz.ravel())), wall).reshape(field.shape)
    result = metrics.extract_geometry(np.where(mask, field, 0.), r, z, wall, mask=mask)
    assert result["status"] == "ok"
    assert result["critical_solver"] == "fixed_stencil_damped_newton_two_cell_box"
    # A cubic fit to a quartic field has finite approximation error, much less
    # than the native spacing (0.079/0.143 m); this is not exact latent truth.
    np.testing.assert_allclose(result["axis"], [6.723, .471], atol=.003)


def test_incomplete_wall_does_not_choose_arbitrarily_between_two_axes():
    _, r, z, wall, mask = ellipse()
    rr, zz = np.meshgrid(r, z)
    field = (rr-1.1)**2 * (rr-1.9)**2 + zz**2
    mask[112:, :] = False
    result = metrics.extract_geometry(np.where(mask, field, np.nan), r, z, wall, mask=mask)
    assert result["status"] == "unsupported_wall_neighborhood"
    assert result["resolved_axis_candidates"] == 2
    assert result["axis"] is None and result["lcfs"] is None
