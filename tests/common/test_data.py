"""Native cache, held-out roles and full V58.6 channel mapping contracts."""
from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from tokareconbench.common.types import PhysicalFrame
from rdsbench.views.schema import CoilType, EXLSlice, SensorType, SmokeCoil, SmokeGeometry, SmokeSensor
from tokareconbench.common.data import PreparedDataset, prepare_bundle, prepare_frames
from tokareconbench.common.readers import ASSETS, v586_frames


def _frame(sid, group, role, value=0.123456789012345):
    r = np.asarray([.3, .7, 1.2, 1.6], dtype=np.float64)
    z = np.asarray([-1., 0., 1.], dtype=np.float64)
    mask = (False,) + (True,) * 11
    geometry = SmokeGeometry(r_bar=(-.65, -.25, .25, .65), z_bar=(-1., 0., 1.),
                             vessel_mask=mask, wall_sdf_bar=(0.,) * 12)
    sensor = SmokeSensor(sensor_type=SensorType.MAGNETIC_PROBE, r_bar=.2, z_bar=.3,
        direction_cos=1., direction_sin=0., orientation_valid=True,
        value=value, installed=True, valid=True, sigma=.000000000123)
    coil = SmokeCoil(coil_type=CoilType.PF, r_centroid_bar=.3, z_centroid_bar=.4,
        r_rms_spread_bar=.02, z_rms_spread_bar=.03, ampere_turn=1234567.8912345,
        nturns=21., multiplier=1., polarity=-1, installed=True, valid=True)
    sample = EXLSlice(sensors=(sensor,), coils=(coil,), target_psi=tuple(value + np.arange(12)), target_mask=mask)
    return PhysicalFrame({"sample_id": sid, "group_id": group, "role": role}, geometry, sample, r, z,
        {"gauge_offset": 4.12345678912345, "psi_axis": -.2, "psi_boundary": .6, "wall": [[.3, -1.], [1.6, -1.], [1.6, 1.], [.3, 1.]]},
        {"native_axes": ["Z", "R"], "source": "test"})


def test_prepared_roundtrip_precision_mask_order_and_combined_roles(tmp_path, monkeypatch):
    frames = [_frame("s0", "g0", "train"), _frame("s1", "g0", "train", .23),
              _frame("s2", "g1", "validation", .31), _frame("s3", "g2", "test", .45)]
    frames = [replace(frame, geometry=frames[0].geometry) for frame in frames]
    from tokareconbench.common import data
    original_static, calls = data._static, []
    def counted(frame):
        calls.append(frame.record["sample_id"])
        return original_static(frame)
    monkeypatch.setattr(data, "_static", counted)
    index = prepare_frames(frames, tmp_path / "prepared", domain="SIM", release="fixture", chunk_frames=2)
    assert calls == ["s0"]  # Shared 129-by-129 geometry is serialized once, not per frame.
    with PreparedDataset(index, "SIM", ("train", "validation"), max_open_chunks=1) as ds:
        assert len(ds) == 3
        assert ds.ids == ("s0", "s1", "s2")
        assert ds.group_by_record == {"s0": "g0", "s1": "g0", "s2": "g1"}
        actual = ds.read_batch(["s2", "s0", "s2"])
        for restored, original in zip(actual, (frames[2], frames[0], frames[2])):
            assert restored.sample == original.sample
            assert restored.geometry == original.geometry
            assert restored.metric_metadata == original.metric_metadata
            np.testing.assert_array_equal(restored.r, original.r)
            assert np.asarray(restored.sample.target_psi).dtype == np.float64
        with pytest.raises(KeyError, match="outside"):
            ds.read_batch(["s3"])
        with ds.fork_reader() as reader:
            assert reader[0].sample == frames[0].sample


def test_sealed_iter_test_requires_t1_and_does_not_enter_train(tmp_path):
    index = prepare_frames([_frame("i0", "g0", "train"), _frame("i1", "g1", "test")],
                           tmp_path / "prepared", domain="ITER", release="frozen-iter")
    with pytest.raises(ValueError, match="T1"):
        PreparedDataset(index, "ITER", "test", task="T5")
    with PreparedDataset(index, "ITER", "test", task="T1") as ds:
        assert ds.ids == ("i1",)
    with PreparedDataset(index, "ITER", "train", task="T5") as ds:
        assert ds.ids == ("i0",)


def test_related_group_cannot_cross_prepared_split(tmp_path):
    with pytest.raises(ValueError, match="crosses split"):
        prepare_frames([_frame("a", "same", "train"), _frame("b", "same", "test")],
                       tmp_path / "prepared", domain="SIM", release="fixture")
    assert not (tmp_path / "prepared" / "PREPARED.json").exists()


def test_bundle_reuses_same_domain_without_reopening_raw(tmp_path, monkeypatch):
    config = {"raw_root": "/raw/iter", "split_reference": "/frozen/split.json"}
    output = tmp_path / "prepared"
    index = prepare_frames([_frame("i0", "g0", "train")], output,
                           domain="ITER", release="frozen-iter", source=config)
    from tokareconbench.common import readers
    def forbidden(*args, **kwargs):
        raise AssertionError("cache reuse must not reopen a native provider")
    monkeypatch.setattr(readers, "open_domain", forbidden)
    assert prepare_bundle({"data": {"ITER": config}}, output, domains=("ITER",)) == index
    with pytest.raises(ValueError, match="new cache directory"):
        prepare_bundle({"data": {"ITER": {**config, "raw_root": "/different"}}}, output)


def _synthetic_layout():
    """Rectangular fixtures with artificial positions and integer channel order."""
    coils = []
    for i in range(15):
        height = (i - 7) * 0.1
        coils.append({
            "dataset": "chns/PF" if i else "chns/CS", "index": max(0, i - 1),
            "nturns": 1, "multiplier": 1, "polarity": 1,
            "vertices_r": [0.1, 0.2, 0.2, 0.1],
            "vertices_z": [height, height, height + 0.04, height + 0.04],
        })
    mapping = {"wall_rz": [[0.1, -2.0], [1.6, -2.0], [1.6, 2.0], [0.1, 2.0]], "coils": coils}
    sensors = [
        {"dataset": "chns/" + group, "index": i, "r_m": 0.5 + i / 100,
         "z_m": z, "angle_deg": angle}
        for group, size, z, angle in (("flux", 47, 0, 0), ("mpt", 84, 1, 0), ("mpn", 80, -1, 90))
        for i in range(size)
    ]
    return {"mapping": mapping, "geometry": {
        "schema": "tokareconbench.exl-v586-geometry.v1", "sensors": sensors,
    }}


def _write_v586(root, width=84):
    root.mkdir()
    r = np.linspace(.27, 1.351, 4)
    z = np.linspace(-1.5, 1.5, 5)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    native = (rr * rr + .3 * zz)[None]
    with h5py.File(root / "19358.h5", "w") as h:
        h["shot"], h["time"], h["R"], h["Z"] = 19358, [0.2], r, z
        for key, values, unit in (
                ("chns/flux", np.arange(47, dtype=float)[None] + 100, "Wb/rad"),
                ("chns/mpt", np.arange(width, dtype=float)[None] + 200, "T"),
                ("chns/mpn", np.arange(80, dtype=float)[None] + 300, "T"),
                ("chns/CS", np.asarray([2.]), "A"),
                ("chns/PF", np.arange(14, dtype=float)[None] + 4, "A"),
                ("inv_result/psi", native, "Wb/rad"),
                ("inv_result/psi_a", np.asarray([-.2]), "Wb/rad"),
                ("inv_result/psi_b", np.asarray([.7]), "Wb/rad")):
            h[key] = values
            h[key].attrs["units"] = unit
    inventory = {"rows": [{"domain": "EXL", "shot": 19358, "split": "test", "indices": [0], "frames": 1}]}
    return inventory, native[0].T


def test_v586_native_axes_complete_channels_and_frozen_shot_roles(tmp_path):
    inventory, physical = _write_v586(tmp_path / "raw")
    frame, = list(v586_frames(tmp_path / "raw", inventory, release="V58.6", **_synthetic_layout()))
    assert frame.record["sample_id"] == "EXL:19358:0"
    assert frame.record["role"] == "test"
    assert len(frame.sample.sensors) == 211
    assert len(frame.sample.coils) == 15
    assert [s.value for s in frame.sample.sensors] == list(np.r_[np.arange(47) + 100, np.arange(84) + 200, np.arange(80) + 300])
    mask = np.asarray(frame.sample.target_mask).reshape(5, 4)
    target = np.asarray(frame.sample.target_psi).reshape(5, 4)
    np.testing.assert_allclose(target[mask] + frame.metric_metadata["gauge_offset"], physical[mask], rtol=0., atol=1e-15)
    index = prepare_bundle({"data": {}}, tmp_path / "cache", domains=("REAL",),
        real={"root": str(tmp_path / "raw"), "inventory": inventory, "release": "V58.6", **_synthetic_layout()})
    with PreparedDataset(index, "REAL", "test", task="T3") as t3, PreparedDataset(index, "REAL", "test", task="T4") as t4:
        assert t3.ids == t4.ids
        assert t3[0].sample == t4[0].sample


def test_v586_refuses_old_inventory_and_missing_shot(tmp_path):
    inventory, _ = _write_v586(tmp_path / "raw", width=52)
    with pytest.raises(ValueError, match=r"mpt\[84\]"):
        list(v586_frames(tmp_path / "raw", inventory, release="V58.6", **_synthetic_layout()))
    with pytest.raises(ValueError, match="explicitly V58.6"):
        list(v586_frames(tmp_path / "raw", inventory, release="legacy"))
    inventory["rows"][0]["shot"] = 999
    with pytest.raises(ValueError, match="shot set"):
        list(v586_frames(tmp_path / "raw", inventory, release="V58.6", **_synthetic_layout()))


@pytest.mark.skipif(
    not all((ASSETS / f).is_file() for f in ("exl_v586_geometry.json", "exl_common_mapping.json")),
    reason="Optional integration check requires separately authorized device metadata",
)
def test_user_provided_static_assets_exclude_contact_headers():
    geometry = json.loads((ASSETS / "exl_v586_geometry.json").read_text())
    assert geometry["schema"] == "tokareconbench.exl-v586-geometry.v1"
    assert len(geometry["sensors"]) == 211
    for filename in ("exl_v586_geometry.json", "exl_common_mapping.json"):
        text = (ASSETS / filename).read_text()
        assert "@" not in text
        assert "mailto:" not in text.lower()


def test_statistics_stream_retains_exact_normalizer_with_dynamic_validity(tmp_path):
    from tokareconbench.common.preprocessing import Preprocessor
    frames = []
    for i, group in enumerate(("long", "long", "long", "short")):
        original = _frame(f"s{i}", group, "train", .13 + i * .07)
        probe, coil = original.sample.sensors[0], original.sample.coils[0]
        sensors = (
            replace(probe, valid=i != 1),
            replace(probe, orientation_valid=False, direction_cos=0., value=1234.),
            replace(probe, installed=False, valid=False, value=4321.),
            replace(probe, sensor_type=SensorType.FLUX_LOOP, orientation_valid=False,
                    direction_cos=0., value=.2 + i, valid=i != 2),
        )
        coils = (replace(coil, ampere_turn=100. + i, valid=i != 2),
                 replace(coil, coil_type=CoilType.CS, ampere_turn=500. + i),
                 replace(coil, installed=False, valid=False, ampere_turn=9999.))
        mask = tuple(j not in (0, i + 2) for j in range(12))
        sample = replace(original.sample, sensors=sensors, coils=coils, target_mask=mask)
        frames.append(replace(original, sample=sample,
                              record={**original.record, "stat_weight": .5 + i}))
    frames.append(_frame("excluded", "held-out", "test", 999.))
    index = prepare_frames(frames, tmp_path / "prepared", domain="SIM", release="fixture", chunk_frames=2)
    with PreparedDataset(index, "SIM", "train", max_open_chunks=1) as ds:
        for actual, expected in zip(ds.iter_statistics_frames(1), frames):
            assert actual.record == expected.record
            assert [(s.sensor_type, s.value, s.measurement_usable) for s in actual.sample.sensors] == [
                (s.sensor_type, s.value, s.measurement_usable) for s in expected.sample.sensors]
            assert [(c.coil_type, c.ampere_turn, c.installed, c.valid) for c in actual.sample.coils] == [
                (c.coil_type, c.ampere_turn, c.installed, c.valid) for c in expected.sample.coils]
            np.testing.assert_array_equal(actual.sample.target_psi, expected.sample.target_psi)
            np.testing.assert_array_equal(actual.sample.target_mask, expected.sample.target_mask)
        def factory():
            yield from ds.iter_frames(2)
        expected = Preprocessor.fit(factory, "T2", source_domain="SIM", postview_limit=3)
        statistics_calls = []
        def statistics():
            statistics_calls.append(1)
            yield from ds.iter_statistics_frames(2)
        factory.iter_statistics = statistics
        actual = Preprocessor.fit(factory, "T2", source_domain="SIM", postview_limit=3)
        assert statistics_calls == [1]
        assert actual.manifest == expected.manifest
        assert actual.identity == expected.identity
        assert actual.manifest["fit"]["records"] == 4


def test_native_statistics_stream_uses_accepted_reader():
    dataset = PreparedDataset.__new__(PreparedDataset)
    dataset._native_provider = object()
    calls, frames = [], [object(), object()]
    def native(batch_size):
        calls.append(batch_size)
        yield from frames
    dataset.iter_frames = native
    assert list(dataset.iter_statistics_frames(7)) == frames
    assert calls == [7]
