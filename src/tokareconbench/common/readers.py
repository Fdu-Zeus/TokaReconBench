"""One-time native readers for the public prepared cache.

The EXL V58.6 release is explicitly selected by an inventory, full 84/80/47
channel widths and its static geometry. A directory name alone is insufficient.
MAST/ITER retain their already accepted unit, time-join and mapping adapters.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import json
import math
from pathlib import Path

import h5py
import numpy as np

from rdsbench.adapters.exl_smoke_bridge import _coil_geometry_moments, _inside_and_distance
from .types import PhysicalFrame
from rdsbench.views.schema import CoilType, EXLSlice, SensorType, SmokeCoil, SmokeGeometry, SmokeSensor

ASSETS = Path(__file__).resolve().parents[3] / "configs" / "common"


def _read(value):
    if isinstance(value, dict):
        return value
    path = Path(value)
    if not path.is_file() and path.parent == ASSETS:
        raise FileNotFoundError(
            f"Missing {path.name}. Provide authorized local metadata as described in REPRODUCIBILITY.md."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _reference(value):
    from rdsbench.unified.io import file_reference
    return value if isinstance(value, dict) else file_reference(value)


@lru_cache(maxsize=32)
def _geometry(r_values, z_values, wall):
    r, z = np.asarray(r_values, dtype=np.float64), np.asarray(z_values, dtype=np.float64)
    if min(len(r), len(z)) < 3 or not np.isfinite(r).all() or not np.isfinite(z).all() \
            or not (np.diff(r) > 0).all() or not (np.diff(z) > 0).all():
        raise ValueError("invalid native EXL grid")
    cr, cz = (r[0] + r[-1]) / 2, (z[0] + z[-1]) / 2
    length = max(np.ptp(r), np.ptp(z)) / 2
    points = [_inside_and_distance(float(rr), float(zz), wall) for zz in z for rr in r]
    mask = np.asarray([point[0] for point in points], dtype=bool).reshape(len(z), len(r))
    geo = SmokeGeometry(r_bar=tuple((r - cr) / length), z_bar=tuple((z - cz) / length),
                        vessel_mask=tuple(mask.ravel().tolist()),
                        wall_sdf_bar=tuple(point[1] / length for point in points))
    def quadrature(x):
        d = np.diff(x)
        return np.r_[d[0] / 2, (d[:-1] + d[1:]) / 2, d[-1] / 2]
    return geo, np.outer(quadrature(z), quadrature(r)) * mask, cr, cz, length


class _ExlShot:
    def __init__(self, path, mapping, inventory_geometry, *, domain):
        self.path, self.domain = Path(path), domain
        self.hdf = h5py.File(self.path, "r", rdcc_nbytes=16 * 1024**2)
        try:
            h = self.hdf
            self.n = len(h["time"])
            widths = {"mpt": 84, "mpn": 80, "flux": 47, "PF": 14}
            for key, width in widths.items():
                if h["chns/" + key].shape != (self.n, width):
                    raise ValueError(f"{self.path.name}: V58.6/full-SIM requires {key}[{width}]")
            self.r, self.z = np.asarray(h["R"], dtype=np.float64), np.asarray(h["Z"], dtype=np.float64)
            if h["inv_result/psi"].shape != (self.n, len(self.r), len(self.z)):
                raise ValueError("EXL psi must retain the declared native [time,R,Z] axes")
            for key in ("psi", "psi_a", "psi_b"):
                unit = h["inv_result/" + key].attrs.get("units")
                if isinstance(unit, bytes):
                    unit = unit.decode()
                if unit != "Wb/rad":
                    raise ValueError(f"EXL {key} must use the declared Wb/rad convention")
            self.wall = tuple(tuple(float(v) for v in p) for p in mapping["wall_rz"])
            self.geometry, self.weights, cr, cz, length = _geometry(tuple(self.r), tuple(self.z), self.wall)
            self.sensors, self.coils, columns = [], [], []
            if inventory_geometry.get("schema") != "tokareconbench.exl-v586-geometry.v1":
                raise ValueError("parsed V58.6 channel geometry required")
            for dataset, width in (("flux", 47), ("mpt", 84), ("mpn", 80)):
                values = np.asarray(h["chns/" + dataset], dtype=np.float64)
                unit = h["chns/" + dataset].attrs.get("units")
                if isinstance(unit, bytes):
                    unit = unit.decode()
                if unit != ("Wb/rad" if dataset == "flux" else "T"):
                    raise ValueError(f"unexpected EXL {dataset} physical unit")
                rows = sorted((s for s in inventory_geometry["sensors"] if s["dataset"] == "chns/" + dataset), key=lambda s: s["index"])
                if [s["index"] for s in rows] != list(range(width)):
                    raise ValueError(f"geometry does not bind the full {dataset} inventory")
                columns.append(values)
                for row in rows:
                    angle = math.radians(float(row["angle_deg"]))
                    self.sensors.append(dict(sensor_type=SensorType.FLUX_LOOP if dataset == "flux" else SensorType.MAGNETIC_PROBE,
                        r_bar=(float(row["r_m"]) - cr) / length, z_bar=(float(row["z_m"]) - cz) / length,
                        direction_cos=0. if dataset == "flux" else math.cos(angle),
                        direction_sin=0. if dataset == "flux" else math.sin(angle),
                        orientation_valid=dataset != "flux", installed=True, sigma=None))
            for row in mapping["coils"]:
                data = h[row["dataset"]]
                unit = data.attrs.get("units")
                if isinstance(unit, bytes):
                    unit = unit.decode()
                if unit != "A":
                    raise ValueError("EXL coil currents must be in amperes")
                values = np.asarray(data, dtype=np.float64)
                if row["dataset"] != "chns/CS":
                    values = values[:, row["index"]]
                if values.shape != (self.n,):
                    raise ValueError("EXL current time axis differs from psi")
                columns.append((values * row["nturns"] * row["multiplier"] * row["polarity"])[:, None])
                a, b, c, d = _coil_geometry_moments(row, center_r=cr, center_z=cz, length_scale=length)
                self.coils.append(dict(coil_type=CoilType.CS if row["dataset"] == "chns/CS" else CoilType.PF,
                    r_centroid_bar=a, z_centroid_bar=b, r_rms_spread_bar=c, z_rms_spread_bar=d,
                    nturns=row["nturns"], multiplier=row["multiplier"], polarity=row["polarity"], installed=True, valid=True))
            self.signals = np.concatenate(columns, axis=1)
            self.times = np.asarray(h["time"])
            self.axis = {key: np.asarray(h["inv_result/" + key], dtype=np.float64) for key in ("psi_a", "psi_b")}
            self.psi_chunk, self.psi_start = None, -1
        except BaseException:
            self.hdf.close()
            raise

    def frame(self, row, index):
        if not 0 <= index < self.n:
            raise ValueError("EXL selected index outside native time axis")
        start = index // 64 * 64
        if start != self.psi_start:
            self.psi_chunk = np.asarray(self.hdf["inv_result/psi"][start:start + 64], dtype=np.float64).transpose(0, 2, 1)
            self.psi_start = start
        psi = self.psi_chunk[index - start]
        support = (self.weights > 0) & np.isfinite(psi)
        if not support.any():
            raise ValueError(f"{self.path.name}:{index}: empty finite vessel reference")
        w = np.where(support, self.weights, 0.)
        gauge = float(np.sum(np.where(support, psi, 0.) * w) / w.sum())
        target = np.where(support, psi - gauge, 0.)
        values = self.signals[index]
        ns = len(self.sensors)
        valid = np.isfinite(values[:ns])
        if not valid.any() or not np.isfinite(values[ns:]).all():
            raise ValueError(f"{self.path.name}:{index}: invalid physical input")
        sensors = tuple(SmokeSensor(**s, value=float(v) if ok else 0., valid=bool(ok))
                        for s, v, ok in zip(self.sensors, values[:ns], valid))
        coils = tuple(SmokeCoil(**c, ampere_turn=float(v)) for c, v in zip(self.coils, values[ns:]))
        metadata = {"gauge_offset": gauge, "psi_axis": float(self.axis["psi_a"][index] - gauge),
                    "psi_boundary": float(self.axis["psi_b"][index] - gauge),
                    "reference_axes": ["Z", "R"], "reference_psi_unit": "Wb/rad", "wall": self.wall,
                    "time_raw": float(self.times[index]),
                    "reference_kind": "synthetic_reference_reconstruction" if self.domain == "SIM" else "reference_reconstruction"}
        return PhysicalFrame(row, self.geometry, EXLSlice.from_arrays(sensors=sensors, coils=coils,
            target_psi=target, target_mask=support),
            self.r, self.z, metadata, {"raw_path": str(self.path), "original_time_index": index,
            "native_axes": ["R", "Z"], "native_inventory": {"mpt": 84, "mpn": 80, "flux": 47},
            "geometry": "V58.6 full ordered inventory", "physical_units": "Wb/rad,T,A-turn"})

    def close(self):
        self.hdf.close()


def v586_frames(root, inventory=None, *, release, mapping=None, geometry=None):
    """Read precisely the V58.6 shot roles recorded by READABLE_DATA.json.

    An explicit inventory with ``rows[{domain,shot,split,indices}]`` is required.
    Every listed shot is checked; unmatched 52/48-channel releases raise rather
    than disappearing. The same stored test IDs are later used by T3 and T4.
    """
    if release != "V58.6":
        raise ValueError("REAL release must be explicitly V58.6")
    root = Path(root).resolve(strict=True)
    rows = [row for row in _read(inventory or ASSETS / "v586_inventory.json")["rows"] if row["domain"] in ("EXL", "REAL")]
    if not rows or len({str(row["shot"]) for row in rows}) != len(rows):
        raise ValueError("V58.6 inventory requires unique nonempty shots")
    expected = {str(row["shot"]) for row in rows}
    actual = {p.stem for p in root.glob("*.h5")}
    if actual != expected:
        raise ValueError("V58.6 raw shot set differs from its explicit inventory")
    mapping = _read(mapping or ASSETS / "exl_common_mapping.json")
    geometry = _read(geometry or ASSETS / "exl_v586_geometry.json")
    for item in sorted(rows, key=lambda row: int(row["shot"])):
        if item["split"] not in ("train", "validation", "test"):
            raise ValueError("unknown V58.6 shot role")
        shot = str(item["shot"])
        reader = _ExlShot(root / (shot + ".h5"), mapping, geometry, domain="REAL")
        try:
            if str(int(np.asarray(reader.hdf["shot"]))) != shot:
                raise ValueError("V58.6 HDF shot differs from inventory identity")
            indices = item["indices"] if "indices" in item else list(range(item["frames"]))
            if len(indices) != len(set(indices)) or not indices:
                raise ValueError("V58.6 indices must be unique and nonempty")
            for index in indices:
                yield reader.frame({"sample_id": f"EXL:{shot}:{index}", "group_id": f"EXL:{shot}",
                    "role": item["split"], "original_time_index": index, "object_id": shot}, index)
        finally:
            reader.close()


class _FullSimProvider:
    def __init__(self, catalog, mapping, geometry):
        self.catalog, self.mapping, self.geometry = catalog, mapping, geometry
        self.opened = OrderedDict()

    def read_batch(self, ids):
        output = []
        for row in self.catalog.get_records(ids):
            oid = row["object_id"]
            if oid not in self.opened:
                self.opened[oid] = _ExlShot(self.catalog.objects[oid]["local_source_path"], self.mapping, self.geometry, domain="SIM")
                if len(self.opened) > 4:
                    self.opened.popitem(last=False)[1].close()
            self.opened.move_to_end(oid)
            output.append(self.opened[oid].frame(dict(row), row["original_time_index"]))
        return output

    def close(self):
        while self.opened:
            self.opened.popitem()[1].close()


@contextmanager
def open_domain(domain, config):
    """Open accepted native bindings only during cache preparation."""
    with ExitStack() as stack:
        if domain == "SIM":
            from rdsbench.unified.intake import SimIndex
            catalog = stack.enter_context(SimIndex(_reference(config["manifest_reference"]), database_path=config.get("database_path")))
            if config.get("object_paths_reference"):
                ref = config["object_paths_reference"]
                paths = _read(ref["path"] if isinstance(ref, dict) else ref)
                if set(paths) != set(catalog.objects):
                    raise ValueError("SIM locator does not cover the frozen objects")
                for oid, path in paths.items():
                    catalog.objects[oid] = {**catalog.objects[oid], "local_source_path": path}
            provider = _FullSimProvider(catalog,
                _read(config.get("mapping", ASSETS / "exl_common_mapping.json")),
                _read(config.get("geometry", ASSETS / "exl_v586_geometry.json")))
            stack.callback(provider.close)
        elif domain == "MAST":
            from rdsbench.unified.populations import ShotIndex
            from rdsbench.unified.mast_provider import UnifiedMastProvider
            catalog = stack.enter_context(ShotIndex(_reference(config["manifest_reference"]), database_path=config.get("database_path")))
            provider = stack.enter_context(UnifiedMastProvider(catalog, _reference(config["cache_reference"]),
                raw_root=config.get("raw_root"), cache_root=config.get("cache_root"),
                raw_binding_reference=_reference(config["raw_binding_reference"]) if config.get("raw_binding_reference") else None))
        elif domain == "ITER":
            from rdsbench.unified.iter_provider import load_frozen_iter_split, UnifiedIterProvider
            from rdsbench.adapters.t5_iter_source import FIELDS
            catalog = load_frozen_iter_split(_reference(config["split_reference"]), _reference(config["mapping_reference"]))
            class T1PreparationProvider(UnifiedIterProvider):
                # Preparation includes T1's own sealed test partition. It remains
                # stored as test and PreparedDataset rejects access from T5.
                def read_batch(self, ids):
                    output = []
                    for row in self.catalog.get_records(ids):
                        loc = row["locator"]
                        item = self._source(loc["relative_path"])
                        number = int(np.searchsorted(item["offsets"], loc["file_row"], side="right") - 1)
                        table = self._group(item, number)
                        local = loc["file_row"] - int(item["offsets"][number])
                        arrays = {name: np.asarray(table.column(name)[local].as_py(), dtype=np.float64) for name in FIELDS}
                        frame = self.mapper.adapt(row, arrays)
                        frame.metric_metadata["gauge_offset"] = frame.provenance["gauge_offset"]
                        frame.metric_metadata["wall"] = self.mapper.mapping["wall_rz"]
                        frame.provenance["sealed_test_partition"] = row["role"] == "test"
                        output.append(frame)
                    return output
            provider = stack.enter_context(T1PreparationProvider(catalog, _reference(config["mapping_reference"]), config["raw_root"]))
        else:
            raise ValueError("REAL uses the explicit V58.6 reader")
        yield catalog, provider
