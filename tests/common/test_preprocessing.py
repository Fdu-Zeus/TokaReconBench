"""Behavioral checks for source-only fitting and the two shared scaling lanes."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokareconbench.common.preprocessing import Preprocessor
from rdsbench.transforms.physical import MU0_H_PER_M
from rdsbench.views.schema import (
    SmokeSensor, SmokeCoil, SmokeGeometry, EXLSlice, SensorType, CoilType,
)


SCALES = {"ITER": {"r0": 3., "z0": 0., "a0": .5, "b0": 2.},
          "EXL": {"r0": 6., "z0": 1., "a0": 2., "b0": 4.}}


def frame(index=0, *, group="A", role="train", loops=False, value=None):
    x = float(index if value is None else value)
    r, z = np.linspace(2., 4., 9), np.linspace(-1., 1., 9)
    rb, zb = (r - 3.) / 2., z / 2.
    rr, zz = np.meshgrid(rb, zb)
    mask = np.ones((9, 9), dtype=bool)
    mask[0, 0] = False
    geometry = SmokeGeometry(r_bar=tuple(rb), z_bar=tuple(zb),
        vessel_mask=tuple(map(bool, mask.ravel())), wall_sdf_bar=(.2,) * 81)
    sensors = [SmokeSensor(sensor_type=SensorType.MAGNETIC_PROBE,
        r_bar=-.1, z_bar=.1, direction_cos=1., direction_sin=0.,
        orientation_valid=True, value=.01 * x, installed=True, valid=True),
        SmokeSensor(sensor_type=SensorType.MAGNETIC_PROBE,
        r_bar=.1, z_bar=-.1, direction_cos=0., direction_sin=1.,
        orientation_valid=True, value=.02 * x + .01, installed=True, valid=True),
        SmokeSensor(sensor_type=SensorType.MAGNETIC_PROBE,
        r_bar=.2, z_bar=.2, direction_cos=0., direction_sin=1.,
        orientation_valid=True, value=1e9, installed=True, valid=False)]
    if loops:
        sensors.append(SmokeSensor(sensor_type=SensorType.FLUX_LOOP,
            r_bar=.1, z_bar=.1, direction_cos=0., direction_sin=0.,
            orientation_valid=False, value=.2 * x, installed=True, valid=True))
    coils = (SmokeCoil(coil_type=CoilType.CS, r_centroid_bar=-.1,
        z_centroid_bar=.1, r_rms_spread_bar=.01, z_rms_spread_bar=.02,
        ampere_turn=5000. * x, nturns=400., multiplier=2., polarity=1,
        installed=True, valid=True),)
    psi = .1 * (x + 1.) * (rr + zz * zz)
    psi[0, 0] = 9999.  # Excluded labels must not affect fitted statistics.
    sample = EXLSlice(sensors=tuple(sensors), coils=coils,
        target_psi=tuple(psi.ravel()), target_mask=geometry.vessel_mask)
    return SimpleNamespace(record={"sample_id": f"{group}:{index}", "group_id": group, "role": role},
        geometry=geometry, sample=sample, r=r, z=z, metric_metadata={}, provenance={})


def fit(frames, task="T2", **kwargs):
    return Preprocessor.fit(lambda: iter(frames), task, **kwargs)


def test_within_device_inverse_masks_and_load_identity(tmp_path):
    frames = [frame(i) for i in range(4)]
    prep = fit(frames, source_domain="EXL")
    result = prep.prepare(frames[2], "EXL")
    expected = np.array(frames[2].sample.target_psi).reshape(9, 9)
    recovered = prep.inverse_psi(result.views.field.target_psi.numpy()[0], "EXL")
    mask = result.views.field.target_mask.numpy()[0]
    np.testing.assert_allclose(recovered[mask], expected[mask], atol=2e-8)
    assert result.physical is frames[2]
    assert torch.equal(result.views.field.target_mask.flatten(1), result.views.token.target_mask)
    assert result.views.field.target_psi[0, 0, 0] == 0
    assert prep.manifest["physical_scales"] == {}
    prep.save(tmp_path / "preprocessing.json")
    loaded = Preprocessor.load(tmp_path / "preprocessing.json")
    assert loaded.identity == prep.identity
    assert torch.equal(loaded.prepare(frames[2], "EXL").views.field.features, result.views.field.features)


def test_cross_device_geometry_signals_and_source_target_inverse():
    frames = [frame(i) for i in range(4)]
    prep = fit(frames, "T5", scales=SCALES, source_domain="ITER")
    geometry, physical = prep._physical(frames[2], "ITER")
    np.testing.assert_allclose(geometry.r_bar, (frames[2].r - 3.) / .5)
    assert geometry.wall_sdf_bar[0] == pytest.approx(.8)
    assert physical.sensors[0].r_bar == pytest.approx(-.4)
    assert physical.sensors[0].value == pytest.approx(.02 / 2.)
    assert physical.coils[0].ampere_turn == pytest.approx(10000. * MU0_H_PER_M / (2. * .5))
    assert physical.coils[0].r_rms_spread_bar == pytest.approx(.04)
    for domain in ("ITER", "EXL"):
        prepared = prep.prepare(frames[2], domain)
        mask = prepared.views.field.target_mask.numpy()[0]
        recovered = prep.inverse_psi(prepared.views.field.target_psi.numpy()[0], domain)
        expected = np.asarray(frames[2].sample.target_psi).reshape(9, 9)
        np.testing.assert_allclose(recovered[mask], expected[mask], rtol=5e-6, atol=1e-7)
    assert prep.identity != fit(frames, source_domain="EXL").identity


def test_cross_scale_required_and_within_forbids_it():
    with pytest.raises(ValueError, match="require explicit physical scales"):
        fit([frame()], "T5")
    with pytest.raises(ValueError, match="do not use physical"):
        fit([frame()], "T3", scales=SCALES)
    prep = fit([frame()], "T4", scales=SCALES, source_domain="ITER")
    with pytest.raises(ValueError, match="missing physical scale"):
        prep.prepare(frame(), "UNREGISTERED")


@pytest.mark.parametrize("role", ["source_validation", "target_train", "target_test", "test"])
def test_fit_never_accepts_target_or_validation(role):
    with pytest.raises(ValueError, match="only source/train"):
        fit([frame(), frame(1, role=role)])


def test_source_missing_flux_uses_source_psi_and_constants_do_not_explode():
    prep = fit([frame(0)], "T5", scales=SCALES, source_domain="ITER")
    loop = prep.statistics["flux_loop"]
    assert loop["count"] == 0 and loop["center"] == 0
    assert loop["scale"] == prep.statistics["psi"]["scale"]
    assert prep.statistics["cs_current"]["scale"] == 1.
    assert prep.statistics["pf_current"]["scale"] == 1.
    old_identity = dict(prep.identity)
    result = prep.prepare(frame(1, loops=True), "EXL")
    assert torch.isfinite(result.views.field.features).all()
    assert torch.isfinite(result.views.token.sensor_features).all()
    assert prep.identity == old_identity
    assert prep.postview["field_scale"][4] == 1.  # Absent source loop channel.


def test_postview_balances_signal_and_static_turns_without_corrupting_queries():
    frames = [frame(i) for i in range(4)]
    prep = fit(frames, source_domain="EXL", postview_limit=None)
    results = [prep.prepare(row, "EXL") for row in frames]
    field = torch.cat([row.views.field.features for row in results])
    # Probe and current splat channels used to be ~1e-5 beside huge turns.
    for column in (8, 9, 15, 18):
        assert float(field[:, column].square().mean().sqrt()) == pytest.approx(1., rel=1e-5)
    turns = torch.cat([row.views.token.coil_features[..., 7] for row in results])
    assert float(turns.abs().max()) == 1.
    assert not torch.allclose(results[0].views.field.features[:, 8], results[-1].views.field.features[:, 8])
    for result in results:
        query = result.views.token.query_features[0]
        rr, zz = torch.meshgrid(result.r_bar, result.z_bar, indexing="xy")
        assert torch.equal(query[:, 0], rr.flatten())
        assert torch.equal(query[:, 1], zz.flatten())
        # Invalid sensor value remains exactly zero and masks remain binary.
        sensors = result.views.token.sensor_features
        assert torch.all(sensors[..., 7][sensors[..., 9] == 0] == 0)
        assert torch.all((sensors[..., 9] == 0) | (sensors[..., 9] == 1))


def test_group_macro_statistics_and_reproducible_group_balanced_calibration():
    frames = [frame(i, group="long", value=0.) for i in range(12)] + [frame(0, group="short", value=10.)]
    prep = fit(frames, source_domain="EXL", postview_limit=4, calibration_seed=73)
    # Each group's probe mean is 0.005 / 0.155, so the group-macro mean is 0.08.
    assert prep.statistics["magnetic_probe"]["center"] == pytest.approx(.08)
    assert any(value.startswith("short:") for value in prep.postview["record_ids"])
    assert prep.identity == fit(frames, source_domain="EXL", postview_limit=4, calibration_seed=73).identity
    assert prep.identity != fit(frames, source_domain="EXL", postview_limit=4, calibration_seed=74).identity


def test_preparing_target_never_refits_or_changes_source_transform():
    calls = []
    frames = [frame(i) for i in range(3)]
    def factory():
        calls.append(1)
        return iter(frames)
    prep = Preprocessor.fit(factory, "T5", SCALES, source_domain="ITER")
    assert len(calls) == 2
    identity = dict(prep.identity)
    prep.prepare(frame(999, role="target_test"), "EXL")
    assert len(calls) == 2 and prep.identity == identity


def test_static_kernel_cache_preserves_dynamic_values_validity_and_exact_views():
    from tokareconbench.common.preprocessing import _StaticViewKernels, basic_view_config
    from rdsbench.views.builders_v2 import build_basic_views_v2
    cached = _StaticViewKernels(max_bytes=1024**2)
    original = frame(2, loops=True)
    altered = frame(7, loops=True)
    altered.sample = replace(altered.sample,
        sensors=(replace(altered.sample.sensors[0], valid=False), *altered.sample.sensors[1:]),
        coils=(replace(altered.sample.coils[0], r_rms_spread_bar=.06),))
    for item in (original, frame(9, loops=True), altered, original):
        a = build_basic_views_v2(item.geometry, item.sample, config=basic_view_config())
        b = cached.build(item.geometry, item.sample, config=basic_view_config())
        for lane, names in (("field", ("features", "target_psi", "target_mask")),
                            ("token", ("sensor_features", "coil_features", "query_features", "target_psi", "target_mask"))):
            for name in names:
                assert torch.equal(getattr(getattr(a, lane), name), getattr(getattr(b, lane), name))
        assert a.manifest.content_digest == b.manifest.content_digest
    assert 0 < cached.bytes <= cached.max_bytes


def test_sparse_postview_replay_retains_identical_fit_without_rereading_all_frames():
    frames = [frame(i, group="long") for i in range(10)] + [frame(i, group="short") for i in range(3)]
    expected = fit(frames, source_domain="EXL", postview_limit=4, calibration_seed=17)
    calls, sparse = [], []
    def factory():
        calls.append(1)
        return iter(frames)
    def selected_factory(selected):
        positions = {}
        for f in frames:
            group = f.record["group_id"]
            position = positions.get(group, 0)
            positions[group] = position + 1
            if position in selected.get(group, ()):
                sparse.append(f.record["sample_id"])
                yield f
    factory.iter_selected = selected_factory
    actual = Preprocessor.fit(factory, "T2", source_domain="EXL", postview_limit=4, calibration_seed=17)
    assert calls == [1]
    assert len(sparse) == 4
    assert actual.manifest == expected.manifest
