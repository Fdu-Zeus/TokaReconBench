import io
import itertools
import json
import tarfile
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from tokareconbench.common import gs_sources as native
from tokareconbench.common.types import PhysicalFrame


@pytest.fixture(autouse=True)
def clean_cache():
    native.clear_caches()
    yield
    native.clear_caches()


def frame():
    return SimpleNamespace(r=np.array([.5, .8, 1.2, 1.7, 2.1]),
                           z=np.array([-1.3, -.7, -.2, .4, 1.]))


def boundary(f):
    return np.array([[f.r[0] - .1, f.z[0] - .1], [f.r[-1] + .1, f.z[0] - .1],
                     [f.r[-1] + .1, f.z[-1] + .1], [f.r[0] - .1, f.z[-1] + .1]])


def test_polygon_winding_nan_padding_and_invalid():
    f = frame()
    p = boundary(f)
    for poly in (p, p[::-1], np.vstack([p, [np.nan, np.nan]])):
        assert native.polygon_mask(f.r, f.z, poly).all()
    with pytest.raises(ValueError, match="few"):
        native.polygon_mask(f.r, f.z, [[1., 1.], [1., 1.], [np.nan, np.nan]])


def test_bounded_source_cache_eviction_and_oversize():
    cache = native._ByteCache(limit=10)
    assert cache.get("a", lambda: (1, 6)) == 1
    assert cache.get("b", lambda: (2, 6)) == 2
    assert list(cache.items) == ["b"]
    assert cache.get("large", lambda: (3, 11)) == 3
    assert list(cache.items) == ["b"]
    assert cache.get("b", lambda: pytest.fail("cache miss")) == 2


def test_attach_preserves_roles_and_relocates_without_scanning(tmp_path):
    f = PhysicalFrame({"sample_id": "s", "role": "train", "original_time_index": 7},
                      None, None, [1., 2., 3.], [0., 1., 2.], {},
                      {"raw_path": "/old/project/raw/exl_sim_expanded/snapshot/data/shot/1.h5"})
    bound = native.attach_native_source(f, "SIM", {"root": str(tmp_path / "raw")})
    assert bound.record is f.record
    assert not f.metric_metadata
    assert bound.metric_metadata["gs"]["native_source"] == {
        "kind": "exl_hdf5", "path": str(tmp_path / "raw/exl_sim_expanded/snapshot/data/shot/1.h5"), "index": 7}
    assert native.attach_native_source(bound, "SIM", {"root": "/different"}) is bound
    f.metric_metadata["gs"] = {"rhs": [[1.]], "provenance": "explicit"}
    assert native.attach_native_source(f, "SIM", {"root": str(tmp_path)}) is f


def test_attach_iter_and_mast_original_indices(tmp_path):
    f = PhysicalFrame({"locator": {"relative_path": "data/a.parquet", "file_row": 31}},
                      None, None, [], [], {}, {})
    out = native.attach_native_source(f, "ITER", {"root": str(tmp_path)})
    assert out.metric_metadata["gs"]["native_source"]["index"] == 31
    assert out.metric_metadata["gs"]["native_source"]["path"] == str(tmp_path / "data/a.parquet")
    core = tmp_path / "CORE.json"
    core.write_text(json.dumps({"relative_path": "batch_001.tar", "shot_id": "12345"}))
    f = PhysicalFrame({"original_time_index": 12}, None, None, [], [], {},
                      {"native_core_reference": {"path": str(core)}})
    out = native.attach_native_source(f, "MAST", {"root": str(tmp_path)})
    assert out.metric_metadata["gs"]["native_source"] == {
        "kind": "mast_tar_zarr", "path": str(tmp_path / "batch_001.tar"), "index": 12, "member": "12345.zarr.zip"}


def test_exl_staggered_current_collocation_and_units(tmp_path):
    h5py = pytest.importorskip("h5py")
    f = frame()
    path = tmp_path / "shot.h5"
    zm = (f.z[:-1] + f.z[1:]) / 2
    # Linear in Z: interpolation must be exact even on a nonuniform grid.
    j = 3 * f.r[:, None] + 7 * zm[None, :]
    with h5py.File(path, "w") as h:
        h["R"], h["Z"], h["time"] = f.r, f.z, [10., 20.]
        h["inv_result/jphi"] = np.stack([j, 2 * j])
        h["inv_result/jphi"].attrs["units"] = "A/m^2"
        h["inv_result/surfs"] = np.stack([boundary(f).T] * 2)
        h["inv_result/surfs"].attrs["units"] = "m"
    desc = {"kind": "exl_hdf5", "path": str(path), "index": 1}
    result = native.load_native_source(f, desc)
    expected = 2 * (3 * f.r[None] + 7 * f.z[:, None])
    np.testing.assert_allclose(result["j_phi"][1:-1], expected[1:-1])
    assert result["plasma_mask"][1:-1, 1:-1].all()
    assert not result["plasma_mask"][[0, -1]].any()
    assert not result["plasma_mask"][:, [0, -1]].any()
    assert "reference_reconstruction" in result["provenance"]
    bad = SimpleNamespace(r=f.r + .1, z=f.z)
    with pytest.raises(ValueError, match="grid_differs"):
        native.load_native_source(bad, desc)
    native.clear_caches()
    with h5py.File(path, "a") as h:
        h["inv_result/jphi"].attrs["units"] = "kA/m^2"
    with pytest.raises(ValueError, match="units"):
        native.load_native_source(f, desc)


def test_iter_original_file_row_and_cached_row_group(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    f = frame()
    path = tmp_path / "source.parquet"
    values = [np.full((5, 5), float(i)).tolist() for i in range(5)]
    pq.write_table(pa.table({"rhs": values, "separatrix": [boundary(f).tolist()] * 5}), path, row_group_size=2)
    result = native.load_native_source(f, {"kind": "iter_parquet", "path": str(path), "index": 3})
    assert np.all(result["rhs"] == 3)
    assert result["plasma_mask"].all()
    assert "provider_simulation_rhs" in result["provenance"]
    monkeypatch.setattr(pq, "ParquetFile", lambda *a, **k: pytest.fail("same row group re-read"))
    result = native.load_native_source(f, {"kind": "iter_parquet", "path": str(path), "index": 2})
    assert np.all(result["rhs"] == 2)


@pytest.mark.parametrize("layout", ["list", "large_list", "fixed_size_list"])
def test_arrow_matrix_keeps_sliced_nested_offsets_and_null_values(layout):
    pa = pytest.importorskip("pyarrow")
    dtype = {"list": pa.list_(pa.float64()), "large_list": pa.large_list(pa.float64()),
             "fixed_size_list": pa.list_(pa.float64(), 3)}[layout]
    values = [[[10., 11., 12.]], [[1., None, 3.], [4., 5., 6.]], [[99., 98., 97.]]]
    array = pa.array(values, type=pa.list_(dtype))
    # The second matrix's child arrays have nonzero offsets after slicing.
    scalar = array.slice(1, 1)[0]
    expected = np.asarray(scalar.as_py(), float)
    np.testing.assert_array_equal(native._arrow_matrix(scalar), expected)
    assert native._arrow_matrix(scalar).shape == (2, 3)


def test_arrow_matrix_ragged_rows_are_not_silently_reshaped():
    pa = pytest.importorskip("pyarrow")
    scalar = pa.array([[[1., 2., 3.], [4.]]])[0]
    with pytest.raises(ValueError):
        native._arrow_matrix(scalar)


def test_iter_cache_is_separate_and_clear_releases_both():
    native._SOURCES.get("mast", lambda: ("mast-array", 7))
    native._ITER_SOURCES.get("iter", lambda: ("iter-array", 11))
    assert list(native._SOURCES.items) == ["mast"]
    assert list(native._ITER_SOURCES.items) == ["iter"]
    native.clear_caches()
    assert native._SOURCES.size == native._ITER_SOURCES.size == 0


def _write_array(archive, key, values, attrs):
    values = np.asarray(values, dtype="<f8")
    chunks = tuple(min(3, n) for n in values.shape)
    archive.writestr(key + "/.zarray", json.dumps({"zarr_format": 2, "shape": values.shape,
        "chunks": chunks, "compressor": None, "dtype": "<f8", "fill_value": "NaN", "filters": None, "order": "C"}))
    archive.writestr(key + "/.zattrs", json.dumps(attrs))
    counts = [(n + c - 1) // c for n, c in zip(values.shape, chunks)]
    for index in itertools.product(*(range(n) for n in counts)):
        slices = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, chunks, values.shape))
        chunk = np.full(chunks, np.nan, dtype="<f8")
        chunk[tuple(slice(0, s.stop - s.start) for s in slices)] = values[slices]
        archive.writestr(key + "/" + ".".join(map(str, index)), chunk.tobytes())


def test_mast_zip_zarr_dimensions_time_and_padding(tmp_path):
    pytest.importorskip("numcodecs")
    f = frame()
    current = np.arange(50, dtype=float).reshape(5, 5, 2)
    p = np.vstack([boundary(f), [np.nan, np.nan]])
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        base = "100.zarr/equilibrium/"
        _write_array(archive, base + "j_tor", current,
                     {"units": "A / m ** 2", "_ARRAY_DIMENSIONS": ["z", "major_radius", "time"]})
        _write_array(archive, base + "major_radius", f.r, {"units": "m"})
        _write_array(archive, base + "z", f.z, {"units": "m"})
        for key, x in (("lcfs_r", p[:, 0]), ("lcfs_z", p[:, 1])):
            _write_array(archive, base + key, np.stack([x, x], 1),
                         {"units": "m", "_ARRAY_DIMENSIONS": ["n_boundary_coords", "time"]})
    path = tmp_path / "batch.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo("100.zarr.zip")
        member.size = len(content.getvalue())
        content.seek(0)
        archive.addfile(member, content)
    result = native.load_native_source(f, {"kind": "mast_tar_zarr", "path": str(path), "member": "100.zarr.zip", "index": 1})
    np.testing.assert_array_equal(result["j_phi"], current[:, :, 1])
    assert result["plasma_mask"].all()
    assert "reference_reconstruction_current_density" in result["provenance"]


def _missing_mast_arrays(f, fill=np.nan, current_units="A / m ** 2"):
    boundary_attrs = {"units": "m", "_ARRAY_DIMENSIONS": ["n_boundary_coords", "time"]}
    return {"major_radius": (f.r, {}), "z": (f.z, {}),
            "j_tor": (np.ones((5, 5, 2)), {"units": current_units,
                "_ARRAY_DIMENSIONS": ["z", "major_radius", "time"]}),
            "lcfs_r": (np.full((7, 2), fill), boundary_attrs),
            "lcfs_z": (np.full((7, 2), fill), boundary_attrs)}


@pytest.mark.parametrize("fill,reason", [(np.nan, "gs_mast_lcfs_missing"), (0., "gs_mast_lcfs_degenerate")])
def test_mast_missing_auxiliary_has_narrow_typed_error(monkeypatch, fill, reason):
    f = frame()
    monkeypatch.setattr(native._SOURCES, "get", lambda *args: _missing_mast_arrays(f, fill))
    descriptor = {"kind": "mast_tar_zarr", "path": "fixture.tar", "member": "100.zarr.zip", "index": 1}
    with pytest.raises(native.GSReferenceUnavailable) as error:
        native.load_native_source(f, descriptor)
    assert error.value.reason == reason


def test_mast_wrong_units_remain_hard_error_even_when_lcfs_missing(monkeypatch):
    f = frame()
    monkeypatch.setattr(native._SOURCES, "get", lambda *args: _missing_mast_arrays(f, current_units="kA/m2"))
    descriptor = {"kind": "mast_tar_zarr", "path": "fixture.tar", "member": "100.zarr.zip", "index": 1}
    with pytest.raises(ValueError, match="units_or_dimensions") as error:
        native.load_native_source(f, descriptor)
    assert not isinstance(error.value, native.GSReferenceUnavailable)


def test_mast_all_nan_current_is_explicitly_missing_with_valid_boundary(monkeypatch):
    f = frame()
    arrays = _missing_mast_arrays(f)
    for key, values in (("lcfs_r", boundary(f)[:, 0]), ("lcfs_z", boundary(f)[:, 1])):
        arrays[key] = (np.stack([values, values], axis=1), arrays[key][1])
    arrays["j_tor"][0][:, :, 1] = np.nan
    monkeypatch.setattr(native._SOURCES, "get", lambda *args: arrays)
    descriptor = {"kind": "mast_tar_zarr", "path": "fixture.tar", "member": "100.zarr.zip", "index": 1}
    with pytest.raises(native.GSReferenceUnavailable, match="gs_mast_current_missing"):
        native.load_native_source(f, descriptor)


def _mast_archive_fixture(tmp_path, omit=None, invalid_zip=False, bad_current_units=False):
    f = frame()
    arrays = _missing_mast_arrays(f, current_units="kA/m2" if bad_current_units else "A / m ** 2")
    p = boundary(f)
    for key, values in (("lcfs_r", p[:, 0]), ("lcfs_z", p[:, 1])):
        arrays[key] = (np.stack([values, values], axis=1), arrays[key][1])
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        for key, (values, attrs) in arrays.items():
            _write_array(archive, "100.zarr/equilibrium/" + key, values, attrs)
    if omit:
        filtered = io.BytesIO()
        with zipfile.ZipFile(content) as original, zipfile.ZipFile(filtered, "w") as archive:
            for name in original.namelist():
                if name != "100.zarr/equilibrium/" + omit:
                    archive.writestr(name, original.read(name))
        content = filtered
    if invalid_zip:
        content = io.BytesIO(b"not a ZIP archive")
    path = tmp_path / "batch.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo("100.zarr.zip")
        member.size = len(content.getvalue())
        content.seek(0)
        archive.addfile(member, content)
    return f, {"kind": "mast_tar_zarr", "path": str(path), "member": "100.zarr.zip", "index": 1}


@pytest.mark.parametrize("key", ["j_tor", "lcfs_r", "lcfs_z"])
def test_mast_absent_auxiliary_array_is_explicitly_unavailable(tmp_path, key):
    pytest.importorskip("numcodecs")
    f, descriptor = _mast_archive_fixture(tmp_path, omit=key + "/.zarray")
    with pytest.raises(native.GSReferenceUnavailable) as error:
        native.load_native_source(f, descriptor)
    assert error.value.reason == "gs_mast_" + key + "_array_missing"


@pytest.mark.parametrize("missing", ["major_radius/.zarray", "z/.zarray", "j_tor/.zattrs"])
def test_mast_required_array_and_auxiliary_attributes_stay_hard_errors(tmp_path, missing):
    pytest.importorskip("numcodecs")
    f, descriptor = _mast_archive_fixture(tmp_path, omit=missing)
    with pytest.raises(KeyError):
        native.load_native_source(f, descriptor)


def test_mast_corrupt_zip_stays_hard_error(tmp_path):
    f, descriptor = _mast_archive_fixture(tmp_path, invalid_zip=True)
    with pytest.raises(zipfile.BadZipFile):
        native.load_native_source(f, descriptor)


def test_mast_archive_wrong_units_stay_hard_error(tmp_path):
    pytest.importorskip("numcodecs")
    f, descriptor = _mast_archive_fixture(tmp_path, bad_current_units=True)
    with pytest.raises(ValueError, match="units_or_dimensions") as error:
        native.load_native_source(f, descriptor)
    assert not isinstance(error.value, native.GSReferenceUnavailable)


def test_mast_io_error_stays_hard_error(tmp_path, monkeypatch):
    f, descriptor = _mast_archive_fixture(tmp_path)
    def fail_read(*args, **kwargs):
        raise OSError("fixture disk read failure")
    monkeypatch.setattr(zipfile.ZipFile, "read", fail_read)
    with pytest.raises(OSError, match="disk read failure"):
        native.load_native_source(f, descriptor)


def test_mast_coordinate_mismatch_stays_hard_error_when_auxiliary_missing(tmp_path):
    pytest.importorskip("numcodecs")
    f, descriptor = _mast_archive_fixture(tmp_path, omit="j_tor/.zarray")
    f.r = f.r + .1
    with pytest.raises(ValueError, match="grid_differs") as error:
        native.load_native_source(f, descriptor)
    assert not isinstance(error.value, native.GSReferenceUnavailable)
