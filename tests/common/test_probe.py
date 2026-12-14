"""Manufactured physical fields and finite gradients for the probe loss."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from rdsbench.views.schema import EXLSlice, SmokeGeometry, SmokeSensor, SensorType, SmokeCoil, CoilType
from tokareconbench.common.probe import build_probe_plan, numpy_forward, probe_loss
from tokareconbench.common.types import PhysicalFrame, PreparedFrame


def make_frame():
    r = np.asarray([1., 1.2, 1.6, 2.1, 2.7, 3.5, 4.4])
    z = np.asarray([-2., -1.3, -.8, -.1, .6, 1.7, 2.8])
    rr, zz = np.meshgrid(r, z)
    # Deliberately neither [-1,1] nor isotropic geometry coordinates.
    rb, zb = (r - 5.) / 2., (z + 3.) / 4.
    mask = np.ones(rr.shape, dtype=bool)
    mask[0, 0] = False
    psi = rr ** 2 * (zz + 2.)
    sr, sz = 1.85, .25
    def sensor(cos, sin, **kwargs):
        return SmokeSensor(sensor_type=SensorType.MAGNETIC_PROBE,
            r_bar=(sr - 5.) / 2., z_bar=(sz + 3.) / 4., direction_cos=cos,
            direction_sin=sin, orientation_valid=True, installed=True,
            valid=True, value=-sr * cos + 2 * (sz + 2) * sin, **kwargs)
    sensors = (sensor(1., 0.), sensor(0., 1.), sensor(.6, .8))
    geometry = SmokeGeometry(r_bar=tuple(rb), z_bar=tuple(zb),
        vessel_mask=tuple(map(bool, mask.ravel())), wall_sdf_bar=(.1,) * mask.size)
    coil = SmokeCoil(coil_type=CoilType.PF, r_centroid_bar=0., z_centroid_bar=0.,
        r_rms_spread_bar=0., z_rms_spread_bar=0., ampere_turn=0., nturns=1.,
        multiplier=1., polarity=1, installed=True, valid=True)
    sample = EXLSlice(sensors=sensors, coils=(coil,), target_psi=tuple(psi.ravel()),
        target_mask=geometry.vessel_mask)
    return PhysicalFrame(record={"sample_id": "manufactured:0"}, geometry=geometry,
        sample=sample, r=r, z=z, metric_metadata={}, provenance={})


def test_nonuniform_physical_coordinates_orientation_gauge_and_cache():
    frame = make_frame()
    plan = build_probe_plan(frame)
    psi = np.array(frame.sample.target_psi).reshape(plan.grid_shape)
    expected = np.array([sensor.value for sensor in frame.sample.sensors])
    np.testing.assert_allclose(numpy_forward(psi, plan), expected, atol=2e-14)
    np.testing.assert_allclose(numpy_forward(psi + 1000., plan), expected, atol=2e-12)
    assert build_probe_plan(frame) is plan
    # Sensor values do not change the frozen geometry cache.
    changed = replace(frame, sample=replace(frame.sample,
        sensors=tuple(replace(s, value=s.value * 3) for s in frame.sample.sensors)))
    assert build_probe_plan(changed) is plan


def test_only_usable_magnetic_probes_and_no_mask_extrapolation():
    frame = make_frame()
    base = frame.sample.sensors[0]
    sensors = (*frame.sample.sensors,
        replace(base, sensor_type=SensorType.FLUX_LOOP, orientation_valid=False,
                direction_cos=0., direction_sin=0., value=999.),
        replace(base, valid=False), replace(base, valid=False, installed=False),
        replace(base, r_bar=100.),
        replace(base, orientation_valid=False, direction_cos=0., direction_sin=0.))
    altered = replace(frame, sample=replace(frame.sample, sensors=sensors))
    assert build_probe_plan(altered).sensor_indices == (0, 1, 2)
    # One missing neighbour invalidates a corner, even though the probe's
    # surrounding cell itself remains entirely valid.
    mask = np.array(frame.sample.target_mask).reshape(7, 7)
    mask[2, 2] = False
    altered = replace(frame, sample=replace(frame.sample, target_mask=tuple(map(bool, mask.ravel()))))
    with pytest.raises(ValueError, match="manufactured:0"):
        build_probe_plan(altered)


def test_positive_radius_support():
    frame = make_frame()
    frame = replace(frame, r=frame.r - 3.)
    with pytest.raises(ValueError, match="no valid physical probe support"):
        build_probe_plan(frame)


def test_physical_scale_batched_loss_and_masked_nan_backward():
    frame = make_frame()
    psi = np.array(frame.sample.target_psi).reshape(7, 7)
    psi[0, 0] = np.nan
    slopes = np.array([.1, 4.])
    prediction = torch.tensor(np.stack([psi / s for s in slopes]), dtype=torch.float64,
                              requires_grad=True)
    prepared = PreparedFrame(frame, None, None, None, None)
    loss = probe_loss(prediction, [frame, prepared], psi_scale=slopes, scale=.5)
    torch.testing.assert_close(loss, torch.zeros(2, dtype=torch.float64), atol=1e-14, rtol=0.)
    # A physical amplitude error has exactly the expected pseudo-Huber loss.
    changed = prediction * 1.3
    loss = probe_loss(changed, [frame, prepared], psi_scale=slopes, scale=.5,
                      plans=[build_probe_plan(frame)] * 2)
    measured = np.array([s.value for s in frame.sample.sensors])
    expected = np.mean(np.sqrt(1 + (.3 * measured / .5) ** 2) - 1)
    torch.testing.assert_close(loss, torch.full((2,), expected, dtype=torch.float64))
    loss.sum().backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[:, 0, 0].eq(0).all()
    assert prediction.grad.abs().sum() > 0


def test_measurement_augmentation_is_not_cached():
    frame = make_frame()
    doubled = replace(frame, sample=replace(frame.sample,
        sensors=tuple(replace(s, value=2 * s.value) for s in frame.sample.sensors)))
    prediction = torch.tensor(np.array(frame.sample.target_psi).reshape(1, 7, 7), dtype=torch.float64)
    first = probe_loss(prediction, [frame], psi_scale=1., scale=1.)
    second = probe_loss(prediction, [doubled], psi_scale=1., scale=1.)
    assert first.item() == pytest.approx(0., abs=1e-14)
    assert second.item() > .1


@pytest.mark.parametrize("scale", [0., -1., float("nan")])
def test_scale_must_be_frozen_positive(scale):
    frame = make_frame()
    with pytest.raises(ValueError, match="positive frozen physical scale"):
        probe_loss(torch.zeros(1, 7, 7), [frame], psi_scale=1., scale=scale)
