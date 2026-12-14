"""MAST statistics preserve physical adaptation, missingness and fit identity."""
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from rdsbench.adapters.t4_native import adapt_core
from tokareconbench.common.data import PreparedDataset
from tokareconbench.common.preprocessing import Preprocessor


def _fixture(axes):
    def physical(field, unit, scale=1., offset=0.):
        return dict(field=field, native_unit=unit, canonical_unit=unit,
                    scale=scale, offset=offset, conversion_evidence="manufactured")
    r, z = np.linspace(1., 2., 7), np.linspace(-1., 1., 5)
    zz, rr = np.meshgrid(z, r, indexing="ij")
    psi = np.stack((rr * rr + zz, 1.3 * rr * rr + zz + .5, rr * rr + .2 * zz + 2.), axis=-1)
    psi[0, 0, 1] = np.nan
    psi[2, 3, 2] = np.nan
    psi[2, 4, 2] = -np.inf
    native_axes = ["Z", "R", "time"]
    arrays = dict(r=r, z=z, eq=np.array([0., .4, 1.]), magnetics=np.array([0., .3, .8, 1.2]),
        pf=np.array([0., .5, 1.]), probe=np.array([[0., 2., np.nan, 4.]]),
        loop=np.array([[3., np.inf, 5., 6.]]), current=np.array([5., 6., 7.]),
        psi=np.transpose(psi, [native_axes.index(axis) for axis in axes]))
    mapping = dict(schema="rdsbench.t4-native-domain-map.v1", binding_status="manufactured_fixture",
        evidence=["manufactured"], raw_source_sha256=["a" * 64],
        coordinates={"R": physical("r", "m"), "Z": physical("z", "m")},
        clocks={"eq": physical("eq", "s"),
                "magnetics": dict(physical("magnetics", "s"), max_abs_error_s=.3),
                "pf_active": dict(physical("pf", "s"), max_abs_error_s=.3)},
        wall_rz=[[1.1, -.75], [1.9, -.75], [1.9, .75], [1.1, .75]],
        psi=dict(physical("psi", "Wb/rad", scale=-.5, offset=.7), axes=axes, clock="eq"),
        sensors=[dict(physical("probe", "T", scale=.3, offset=.05), name="probe", type="magnetic_probe",
            axes=["channel", "time"], index=0, clock="magnetics", r_m=1.5, z_m=0., angle_deg=90.),
            dict(physical("loop", "Wb/rad", scale=-2., offset=.1), name="loop", type="flux_loop",
            axes=["channel", "time"], index=0, clock="magnetics", r_m=1.6, z_m=0., angle_deg=0.)],
        coils=[dict(physical("current", "A", scale=.01, offset=-.2), name="CS", type="cs", axes=["time"],
            clock="pf_active", index=None, nturns=3., multiplier=2., polarity=-1,
            r_centroid_m=1.1, z_centroid_m=0., r_rms_spread_m=.01, z_rms_spread_m=.1)])
    records = [{"sample_id": f"{shot}:{i}", "group_id": shot, "object_id": shot,
                "original_time_index": i, "role": "train", "stat_weight": .5 + i}
               for shot in ("shot1", "shot2") for i in range(3)]
    def read_batch(ids):
        result = []
        for sid in ids:
            row = next(r for r in records if r["sample_id"] == sid)
            frame = adapt_core(arrays, mapping, source_sha256="a" * 64, shot_id=row["group_id"],
                original_time_index=row["original_time_index"], sample_id=sid, mode="manufactured")
            result.append(SimpleNamespace(record=row, sample=frame.sample, geometry=frame.geometry,
                r=frame.r, z=frame.z, metric_metadata={}, provenance=frame.provenance))
        return result
    provider = SimpleNamespace(read_batch=read_batch, _open=lambda oid: {"arrays": arrays, "meta": {"mapping": mapping}})
    return records, provider


@pytest.mark.parametrize("axes", [["Z", "R", "time"], ["R", "time", "Z"], ["time", "Z", "R"]])
def test_native_mast_statistics_exact_frames_and_full_normalizer(axes):
    records, provider = _fixture(axes)
    dataset = PreparedDataset.__new__(PreparedDataset)
    dataset._native_provider, dataset.roles = provider, ("train",)
    dataset.connection = sqlite3.connect(":memory:")
    dataset.connection.execute("CREATE TABLE records(role TEXT,metadata TEXT)")
    dataset.connection.executemany("INSERT INTO records VALUES(?,?)", [(r["role"], json.dumps(r)) for r in records])
    dataset.connection.execute("INSERT INTO records VALUES(?,?)", ("test", json.dumps({"object_id": "excluded"})))
    expected = provider.read_batch([r["sample_id"] for r in records])
    actual = list(dataset.iter_statistics_frames(2))
    assert len(actual) == len(expected)
    for fast, original in zip(actual, expected):
        assert fast.record == original.record
        np.testing.assert_array_equal(fast.sample.target_psi, original.sample.target_psi)
        np.testing.assert_array_equal(fast.sample.target_mask, original.sample.target_mask)
        assert [(s.sensor_type, s.value, s.measurement_usable) for s in fast.sample.sensors] == [
            (s.sensor_type, s.value, s.measurement_usable) for s in original.sample.sensors]
        assert [(c.coil_type, c.ampere_turn, c.installed, c.valid) for c in fast.sample.coils] == [
            (c.coil_type, c.ampere_turn, c.installed, c.valid) for c in original.sample.coils]
    def factory():
        yield from provider.read_batch([r["sample_id"] for r in records])
    scales = {"MAST": dict(r0=1.5, z0=0., a0=.5, b0=2.)}
    reference = Preprocessor.fit(factory, "T4", scales, source_domain="MAST", postview_limit=4)
    factory.iter_statistics = dataset.iter_statistics_frames
    fast = Preprocessor.fit(factory, "T4", scales, source_domain="MAST", postview_limit=4)
    assert reference.manifest == fast.manifest
    dataset.connection.close()
