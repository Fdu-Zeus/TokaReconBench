"""Lazy bindings of supplied GS sources, separate from model input features.

EXL currents are PTEFIT reference reconstructions on R/Z midpoints. MAST
currents are the supplied EFIT j_tor on the native psi grid. ITER supplies
the equation RHS directly. None of these bindings differentiates target psi
to manufacture a source. Readers only fetch the requested shot/record and
keep bounded in-process caches; they do not rebuild the prepared dataset.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import tarfile
import zipfile

import numpy as np


class GSReferenceUnavailable(ValueError):
    """A record exists, but its explicitly supplied GS auxiliary is absent.

    Only this narrow exception permits excluding the GS term while retaining
    the record's other losses. Invalid units, grids, indices and I/O errors
    remain hard errors rather than being treated as auxiliary missingness.
    """
    def __init__(self, reason):
        self.reason = str(reason)
        super().__init__(self.reason)


class _ByteCache:
    def __init__(self, limit=256 * 1024**2):
        self.limit, self.size, self.items = limit, 0, OrderedDict()

    def get(self, key, factory):
        if key not in self.items:
            value, size = factory()
            if size > self.limit:
                return value
            while self.items and self.size + size > self.limit:
                _, (_, old_size) = self.items.popitem(last=False)
                self.size -= old_size
            self.items[key] = (value, size)
            self.size += size
        self.items.move_to_end(key)
        return self.items[key][0]

    def clear(self):
        self.items.clear()
        self.size = 0


_SOURCES = _ByteCache()
# Random ITER batches otherwise reread/decompress an entire Parquet row group
# for almost every sample. This is a lazy, bounded cache, not an eager copy;
# the full campaign's RHS/boundary columns fit within 4 GiB per worker.
_ITER_SOURCES = _ByteCache(int(os.environ.get("TOKARECONBENCH_ITER_GS_CACHE_MIB", "4096")) * 1024**2)
_EXL_FILES = OrderedDict()


def clear_caches():
    """Release raw handles and cached source arrays (useful between jobs)."""
    for value in _EXL_FILES.values():
        value.close()
    _EXL_FILES.clear()
    _SOURCES.clear()
    _ITER_SOURCES.clear()
    _parquet_offsets.cache_clear()
    _tar_members.cache_clear()
    _json_metadata.cache_clear()


def polygon_mask(r, z, polygon):
    """Mask native nodes inside a supplied LCFS polygon, including its edge."""
    from matplotlib.path import Path as Polygon

    p = np.asarray(polygon, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("gs_boundary_must_be_RZ_points")
    # MAST pads boundary arrays with NaN; finite vertices retain their order.
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 3 or len(np.unique(p, axis=0)) < 3:
        raise ValueError("gs_boundary_has_too_few_finite_vertices")
    if not np.array_equal(p[0], p[-1]):
        p = np.concatenate([p, p[:1]])
    rr, zz = np.meshgrid(r, z)
    query = np.column_stack((rr.ravel(), zz.ravel()))
    # Tiny physical tolerance handles either polygon winding on its boundary.
    path = Polygon(p)
    eps = 1e-12 * max(float(np.ptp(r)), float(np.ptp(z)), 1.)
    inside = path.contains_points(query, radius=eps) | path.contains_points(query, radius=-eps)
    return inside.reshape(len(z), len(r))


def _axes_match(frame, r, z):
    if not np.array_equal(np.asarray(frame.r), r) or not np.array_equal(np.asarray(frame.z), z):
        raise ValueError("gs_native_source_grid_differs_from_prepared_frame")


def _unit(dataset, expected):
    unit = dataset.attrs.get("units")
    if isinstance(unit, bytes):
        unit = unit.decode()
    if unit != expected:
        raise ValueError("gs_source_units_differ: " + str(unit))


def _exl(frame, source):
    import h5py

    path, index = str(Path(source["path"])), int(source["index"])
    if path not in _EXL_FILES:
        _EXL_FILES[path] = h5py.File(path, "r", rdcc_nbytes=8 * 1024**2)
        while len(_EXL_FILES) > 4:
            _EXL_FILES.popitem(last=False)[1].close()
    _EXL_FILES.move_to_end(path)
    h = _EXL_FILES[path]
    r, z = np.asarray(h["R"], float), np.asarray(h["Z"], float)
    _axes_match(frame, r, z)
    _unit(h["inv_result/jphi"], "A/m^2")
    _unit(h["inv_result/surfs"], "m")
    if not 0 <= index < len(h["time"]):
        raise ValueError("gs_source_time_index_outside_shot")
    current = np.asarray(h["inv_result/jphi"][index], float)
    if current.shape != (len(r), len(z) - 1):
        raise ValueError("gs_exl_jphi_requires_native_R_Zmid_shape")
    zm = (z[:-1] + z[1:]) / 2
    # Only interpolate bracketed native Z nodes, never extrapolate the edges.
    current_native = np.zeros((len(z), len(r)), dtype=float)
    for ir, row in enumerate(current):
        current_native[1:-1, ir] = np.interp(z[1:-1], zm, row)
    mask = polygon_mask(r, z, np.asarray(h["inv_result/surfs"][index], float).T)
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    return {"j_phi": current_native, "j_phi_units": "A/m^2", "plasma_mask": mask,
            "provenance": "reference_reconstruction_current_density: PTEFIT inv_result/jphi[R,Zmid]; "
                          "Zmid=(Z[:-1]+Z[1:])/2; linear interpolation to bracketed Z nodes; "
                          "transpose to [Z,R]; plasma=provided inv_result/surfs; " + path + "#" + str(index)}


@lru_cache(maxsize=16)
def _parquet_offsets(path):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    return np.cumsum([0] + [f.metadata.row_group(i).num_rows for i in range(f.num_row_groups)])


def _arrow_matrix(scalar):
    """Read a rectangular nested Arrow value without Python float lists.

    ``flatten`` honors sliced list offsets. Ragged/null rows retain the old
    NumPy conversion/error behavior instead of being silently reshaped.
    """
    import pyarrow as pa

    if not scalar.is_valid:
        return np.asarray(scalar.as_py(), float)
    rows = scalar.values
    if not len(rows) or rows.null_count:
        return np.asarray(scalar.as_py(), float)
    if pa.types.is_fixed_size_list(rows.type):
        width = rows.type.list_size
    elif pa.types.is_list(rows.type) or pa.types.is_large_list(rows.type):
        widths = np.diff(rows.offsets.to_numpy(zero_copy_only=False))
        width = int(widths[0])
        if not np.all(widths == width):
            return np.asarray(scalar.as_py(), float)
    else:
        return np.asarray(scalar.as_py(), float)
    values = rows.flatten().to_numpy(zero_copy_only=False)
    return np.asarray(values, dtype=float).reshape(len(rows), width)


def _iter(frame, source):
    import pyarrow.parquet as pq

    path, index = str(Path(source["path"])), int(source["index"])
    offsets = _parquet_offsets(path)
    if not 0 <= index < offsets[-1]:
        raise ValueError("gs_source_row_outside_parquet")
    group = int(np.searchsorted(offsets, index, side="right") - 1)
    def read():
        table = pq.ParquetFile(path).read_row_group(group, columns=["rhs", "separatrix"])
        return table, table.nbytes
    table = _ITER_SOURCES.get(("iter", path, group), read)
    index_in_group = index - int(offsets[group])
    rhs = _arrow_matrix(table.column("rhs")[index_in_group])
    if rhs.shape != (len(frame.z), len(frame.r)):
        raise ValueError("gs_iter_rhs_must_match_native_ZR_grid")
    boundary = _arrow_matrix(table.column("separatrix")[index_in_group])
    # Official dataset stores separatrix as an ordered N x 2 R/Z array.
    mask = polygon_mask(frame.r, frame.z, boundary)
    return {"rhs": rhs, "rhs_units": "T", "plasma_mask": mask,
            "provenance": "provider_simulation_rhs: ITERlike Equilibrium.__post_init__ "
                          "jphi=-rhs/(mu0*R), native [Z,R]; plasma=provided separatrix; " + path + "#" + str(index)}


@lru_cache(maxsize=16)
def _tar_members(path):
    # TAR header traversal once per archive; never read/hash all payload bytes.
    with tarfile.open(path, "r:") as archive:
        return {m.name: m for m in archive if m.isfile()}


def _zarr_array(archive, key):
    """Decode a single Zarr-v2 array from a ZIP without extracting the shot."""
    import numcodecs

    info = json.loads(archive.read(key + "/.zarray"))
    if info.get("zarr_format") != 2 or info.get("filters"):
        raise ValueError("gs_mast_requires_unfiltered_zarr_v2_numeric_arrays")
    chunks, shape = info["chunks"], info["shape"]
    fill = info.get("fill_value")
    result = np.full(shape, 0 if fill is None else float(fill), dtype=info["dtype"])
    codec = numcodecs.get_codec(info["compressor"]) if info["compressor"] else None
    counts = ((n + c - 1) // c for n, c in zip(shape, chunks))
    for index in itertools.product(*(range(n) for n in counts)):
        name = key + "/" + ".".join(map(str, index))
        try:
            raw = archive.read(name)
        except KeyError:
            continue  # Preserve the provider's declared native fill value.
        if codec:
            raw = codec.decode(raw)
        values = np.frombuffer(raw, dtype=info["dtype"]).reshape(chunks, order=info["order"])
        slices = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, chunks, shape))
        result[slices] = values[tuple(slice(0, s.stop - s.start) for s in slices)]
    return result, json.loads(archive.read(key + "/.zattrs"))


def _mast(frame, source):
    path, member, index = str(Path(source["path"])), source["member"], int(source["index"])
    def read():
        meta = _tar_members(path)[member]
        with tarfile.open(path, "r:") as archive:
            with archive.extractfile(meta) as data, zipfile.ZipFile(data) as shot:
                prefix = member.rsplit("/", 1)[-1].removesuffix(".zip") + "/equilibrium/"
                arrays = {key: _zarr_array(shot, prefix + key) for key in ("major_radius", "z")}
                _axes_match(frame, arrays["major_radius"][0], arrays["z"][0])
                for key in ("j_tor", "lcfs_r", "lcfs_z"):
                    # An absent auxiliary array is allowed; malformed metadata,
                    # missing attributes, corrupt chunks and I/O errors are not.
                    try:
                        shot.getinfo(prefix + key + "/.zarray")
                    except KeyError as error:
                        raise GSReferenceUnavailable("gs_mast_" + key + "_array_missing") from error
                    arrays[key] = _zarr_array(shot, prefix + key)
        return arrays, sum(a.nbytes for a, _ in arrays.values())
    arrays = _SOURCES.get(("mast", path, member), read)
    r, z = arrays["major_radius"][0], arrays["z"][0]
    _axes_match(frame, r, z)
    current, attributes = arrays["j_tor"]
    if attributes.get("units") != "A / m ** 2" or attributes.get("_ARRAY_DIMENSIONS") != ["z", "major_radius", "time"]:
        raise ValueError("gs_mast_j_tor_units_or_dimensions_differ")
    if not 0 <= index < current.shape[2]:
        raise ValueError("gs_source_time_index_outside_shot")
    for key in ("lcfs_r", "lcfs_z"):
        if arrays[key][1].get("units") != "m" or arrays[key][1].get("_ARRAY_DIMENSIONS") != ["n_boundary_coords", "time"]:
            raise ValueError("gs_mast_lcfs_units_or_dimensions_differ")
    boundary = np.column_stack([arrays[key][0][:, index] for key in ("lcfs_r", "lcfs_z")])
    finite_boundary = boundary[np.isfinite(boundary).all(axis=1)]
    if len(finite_boundary) == 0:
        raise GSReferenceUnavailable("gs_mast_lcfs_missing")
    if len(finite_boundary) < 3 or len(np.unique(finite_boundary, axis=0)) < 3:
        raise GSReferenceUnavailable("gs_mast_lcfs_degenerate")
    if np.isnan(current[:, :, index]).all():
        raise GSReferenceUnavailable("gs_mast_current_missing")
    return {"j_phi": current[:, :, index], "j_phi_units": "A/m^2",
            "plasma_mask": polygon_mask(r, z, boundary),
            "provenance": "reference_reconstruction_current_density: MAST equilibrium/j_tor "
                          "EFM_PLASMA_CURR(R,Z), native [Z,R,time]; plasma=provided lcfs_r/lcfs_z; "
                          + path + "!" + member + "#" + str(index)}


def load_native_source(frame, descriptor):
    """Resolve ``gs.native_source`` to the explicit ``physical_source`` contract.

    Descriptors: ``{kind,path,index}``; kind is ``exl_hdf5``, ``iter_parquet``
    or ``mast_tar_zarr``. MAST also requires ``member`` (e.g. ``22236.zarr.zip``).
    Index is the original HDF/Zarr time index or the original Parquet file row.
    These are privileged loss/evaluation labels, never model inputs.
    """
    kind = descriptor.get("kind")
    loaders = {"exl_hdf5": _exl, "iter_parquet": _iter, "mast_tar_zarr": _mast}
    if kind not in loaders:
        raise ValueError("gs_unknown_native_source_kind")
    return loaders[kind](frame, descriptor)


@lru_cache(maxsize=2048)
def _json_metadata(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _relocate(path, settings, *, root_key="root", prefix_key="path_prefix"):
    original = Path(path)
    root = settings.get(root_key)
    if not root:
        return original
    root = Path(root)
    prefix = settings.get(prefix_key)
    if prefix:
        return root / original.relative_to(prefix)
    if original.is_relative_to(root):
        return original
    # Raw replicas preserve the subtree under 'raw' (or the configured data
    # directory). This is a fixed path rewrite, never a recursive file search.
    if root.name in original.parts:
        position = len(original.parts) - 1 - original.parts[::-1].index(root.name)
        return root.joinpath(*original.parts[position + 1:])
    return root / original.name


def attach_native_source(frame, domain, settings):
    """Attach a lazy descriptor while preserving the frozen sample and roles.

    Settings take ``kind`` and ``root`` (local raw directory). Optional
    ``path_prefix`` rewrites a copied EXL path prefix exactly. MAST can use
    ``core_root``/``core_path_prefix`` to relocate its small CORE.json metadata.
    Existing explicit GS labels/descriptors are left unchanged.
    """
    existing = (frame.metric_metadata or {}).get("gs", {})
    if any(key in existing for key in ("rhs", "j_phi", "native_source")):
        return frame
    if not settings:
        return frame
    kind = settings.get("kind") or {"SIM": "exl_hdf5", "REAL": "exl_hdf5",
                                    "ITER": "iter_parquet", "MAST": "mast_tar_zarr"}.get(domain)
    record, provenance = frame.record, frame.provenance
    if kind == "exl_hdf5":
        path = _relocate(provenance["raw_path"], settings)
        index = provenance.get("original_time_index", record.get("original_time_index"))
        descriptor = {"kind": kind, "path": str(path), "index": int(index)}
    elif kind == "iter_parquet":
        locator = record["locator"]
        descriptor = {"kind": kind, "path": str(Path(settings["root"]) / locator["relative_path"]),
                      "index": int(locator["file_row"])}
    elif kind == "mast_tar_zarr":
        reference = provenance["native_core_reference"]
        path = reference["path"] if isinstance(reference, dict) else reference
        path = _relocate(path, settings, root_key="core_root", prefix_key="core_path_prefix")
        core = _json_metadata(str(path))
        descriptor = {"kind": kind, "path": str(Path(settings["root"]) / core["relative_path"]),
                      "member": str(core["shot_id"]) + ".zarr.zip", "index": int(record["original_time_index"])}
    else:
        raise ValueError("gs_unknown_native_source_kind")
    return replace(frame, metric_metadata={**frame.metric_metadata, "gs": {
        "native_source": descriptor, "provenance": "supplied_native_equilibrium_source; " + kind}})
