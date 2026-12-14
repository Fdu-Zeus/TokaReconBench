from types import SimpleNamespace

import numpy as np
import pytest

from tokareconbench.common.gs import MU0, gs_loss, gs_operator, physical_source, score_gs


def frame(source=True):
    r = np.array([.4, .65, 1.0, 1.6, 2.2, 3.0])
    z = np.array([-1.3, -.8, -.2, .25, .9, 1.5])
    rr, zz = np.meshgrid(r, z)
    psi = rr ** 2 + 3 * zz ** 2 + 2 * rr + 7
    rhs = np.broadcast_to(6 - 2 / rr, psi.shape)
    mask = np.ones_like(psi, dtype=bool)
    metadata = {"gs": {"rhs": rhs.tolist(), "rhs_units": "T",
                        "plasma_mask": mask.tolist(), "provenance": "manufactured analytic solution"}} if source else {}
    return SimpleNamespace(r=r, z=z, sample=SimpleNamespace(target_psi=psi, target_mask=mask), metric_metadata=metadata)


def test_manufactured_equation_and_distinct_operator_metric():
    f = frame()
    exact = score_gs(f, f.sample.target_psi + 100)
    assert exact["E_GS"]["value"] == pytest.approx(0., abs=2e-12)
    assert exact["gs_operator_relative_l2"]["value"] == pytest.approx(0., abs=2e-12)
    imperfect = score_gs(f, 1.25 * f.sample.target_psi - 31)
    assert imperfect["E_GS"]["value"] == pytest.approx(.25, abs=2e-12)
    assert imperfect["gs_operator_relative_l2"]["value"] == pytest.approx(.25, abs=2e-12)
    # Even perfect reconstruction need not satisfy a separately supplied RHS.
    f.metric_metadata["gs"]["rhs"] = (2 * np.asarray(f.metric_metadata["gs"]["rhs"])).tolist()
    result = score_gs(f, f.sample.target_psi)
    assert result["gs_operator_relative_l2"]["value"] == 0.
    assert result["E_GS"]["value"] == pytest.approx(.5, abs=2e-12)


def test_source_unavailable_is_excluded_not_vacuum_or_prediction_failure():
    f = frame(False)
    result = score_gs(f, f.sample.target_psi)
    assert result["E_GS"]["status"] == "EXCLUDED"
    assert result["gs_operator_relative_l2"]["status"] == "PASS"
    with pytest.raises(ValueError, match="unavailable"):
        physical_source(f)
    result = score_gs(frame(), None)
    assert all(endpoint["status"] == "FAIL" for endpoint in result.values())
    assert all(endpoint["value"] is None for endpoint in result.values())
    assert score_gs(frame(), np.zeros((2, 2)))["E_GS"]["status"] == "FAIL"


@pytest.mark.parametrize("change,reason", [
    ({"rhs_units": "A"}, "units"), ({"provenance": ""}, "provenance"),
    ({"rhs": [[1.]]}, "collocated"), ({"plasma_mask": [[True]]}, "native_boolean"),
    ({"plasma_mask": np.ones((6, 6), dtype=int).tolist()}, "native_boolean"),
    ({"rhs": np.full((6, 6), np.nan).tolist()}, "nonfinite"),
])
def test_explicit_source_contract(change, reason):
    f = frame()
    f.metric_metadata["gs"].update(change)
    with pytest.raises(ValueError, match=reason):
        physical_source(f)
    assert score_gs(f, f.sample.target_psi)["E_GS"]["status"] == "EXCLUDED"


def test_current_binding_and_masked_invalid_source():
    f = frame()
    expected, mask = physical_source(f)
    current = -expected / (MU0 * f.r[None])
    mask[0, 0] = False
    current[0, 0] = np.nan
    f.metric_metadata["gs"] = {"j_phi": current.tolist(), "j_phi_units": "A/m^2",
                               "plasma_mask": mask.tolist(), "provenance": "manufactured current"}
    rhs, plasma = physical_source(f)
    np.testing.assert_allclose(rhs[plasma], expected[plasma])
    assert rhs[0, 0] == 0
    assert score_gs(f, f.sample.target_psi)["E_GS"]["value"] == pytest.approx(0., abs=2e-12)


def test_masked_nan_and_area_weights_on_plasma_centres():
    f = frame()
    f.sample.target_mask[2, 2] = False
    f.sample.target_psi[2, 2] = np.nan
    prediction = 1.2 * f.sample.target_psi + 8
    result = score_gs(f, prediction)
    assert result["gs_operator_relative_l2"]["value"] == pytest.approx(.2, abs=2e-12)
    assert result["E_GS"]["value"] == pytest.approx(.2, abs=2e-12)
    # Varying the RHS error makes the native-area weighting observable.
    f = frame()
    rr, zz = np.meshgrid(f.r, f.z)
    prediction = f.sample.target_psi + .2 * rr
    rhs, plasma = physical_source(f)
    widths = lambda a: np.r_[np.diff(a)[0]/2, (np.diff(a)[:-1]+np.diff(a)[1:])/2, np.diff(a)[-1]/2]
    weights = np.outer(widths(f.z), widths(f.r))[1:-1, 1:-1]
    weights /= weights.sum()
    numerator = np.sqrt(np.sum(weights * (-.2 / rr[1:-1, 1:-1]) ** 2))
    denominator = np.sqrt(np.sum(weights * rhs[1:-1, 1:-1] ** 2))
    assert score_gs(f, prediction)["E_GS"]["value"] == pytest.approx(numerator/(denominator+1e-12), abs=2e-12)


def test_vacuum_requires_explicit_rhs_and_mask():
    f = frame()
    rr, _ = np.meshgrid(f.r, f.z)
    f.sample.target_psi = rr ** 2
    f.metric_metadata["gs"]["rhs"] = np.zeros_like(rr).tolist()
    result = score_gs(f, f.sample.target_psi)
    assert result["gs_operator_relative_l2"]["status"] == "EXCLUDED"
    assert result["E_GS"]["status"] == "PASS"
    assert np.isfinite(result["E_GS"]["value"])


def test_operator_nonuniform_manufactured_solution_and_per_record_axes():
    torch = pytest.importorskip("torch")
    f = frame()
    fields = torch.tensor(np.stack([f.sample.target_psi, 2 * f.sample.target_psi]), dtype=torch.float64)
    masks = torch.ones_like(fields, dtype=torch.bool)
    values, support = gs_operator(fields, np.stack([f.r, f.r]), f.z, masks)
    expected = np.asarray(f.metric_metadata["gs"]["rhs"])[1:-1, 1:-1]
    np.testing.assert_allclose(values.numpy(), np.stack([expected, 2*expected]), rtol=1e-12, atol=1e-12)
    assert support.all()


@pytest.mark.parametrize("mode", ["operator", "equation"])
def test_differentiable_loss_normalization_and_masked_padding(mode):
    torch = pytest.importorskip("torch")
    f = frame()
    psi_scale = 4.
    target = torch.tensor(f.sample.target_psi[None] / psi_scale, dtype=torch.float64)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[0, 2, 2] = False
    target[0, 2, 2] = float("nan")
    prediction = (1.2 * target + 3).detach().requires_grad_(True)
    rhs, plasma = physical_source(f)
    kwargs = dict(r=f.r, z=f.z, psi_scale=psi_scale, scale=2., mode=mode)
    if mode == "equation":
        kwargs.update(rhs=rhs, plasma_mask=plasma)
    values = gs_loss(prediction, target, mask, **kwargs)
    assert values.shape == (1,) and torch.isfinite(values).all() and values.item() > 0
    values.sum().backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[0, 2, 2] == 0
    exact = gs_loss(target, target, mask, **kwargs)
    assert exact.item() == pytest.approx(0., abs=1e-12)


def test_loss_requires_actual_equation_input_and_positive_scale():
    torch = pytest.importorskip("torch")
    f = frame()
    field = torch.tensor(f.sample.target_psi[None])
    mask = torch.ones_like(field, dtype=torch.bool)
    kwargs = dict(r=f.r, z=f.z, psi_scale=1., scale=1., mode="equation")
    with pytest.raises(ValueError, match="requires"):
        gs_loss(field, field, mask, **kwargs)
    with pytest.raises(ValueError, match="positive"):
        gs_loss(field, field, mask, **dict(kwargs, scale=0.))
    loss = gs_loss(field, field, torch.zeros_like(mask), **dict(kwargs, mode="operator"))
    assert not torch.isfinite(loss).all()
