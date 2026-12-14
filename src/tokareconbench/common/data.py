"""Prepare native physical frames once; train from local mmap arrays afterwards.

PREPARED.json is a small entry point. SQLite stores the record/split index and
NPY blocks store FP64 physical values. Opening a dataset never opens or hashes
the raw release, nor runs its expensive validation graph again.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import asdict
import hashlib
from itertools import chain
import json
from pathlib import Path
import sqlite3
import sys
from typing import Iterable
from types import SimpleNamespace

import numpy as np

from .types import PhysicalFrame
from rdsbench.unified.sampling import RecordRef
from rdsbench.views.schema import (
    CoilType, EXLSlice, SensorType, SmokeCoil, SmokeGeometry, SmokeSensor,
)

SCHEMA = "tokareconbench.prepared-native.v1"
DOMAINS = ("ITER", "SIM", "MAST", "REAL")
ROLES = ("train", "validation", "test")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _read(value):
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _publish(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(_json(value), encoding="utf-8")
    temporary.replace(path)


def _static(frame):
    sensors = [{k: v for k, v in asdict(s).items()
                if k not in ("value", "valid", "sigma", "solver_weight")} for s in frame.sample.sensors]
    coils = [{k: v for k, v in asdict(c).items()
              if k not in ("ampere_turn", "valid")} for c in frame.sample.coils]
    return {"geometry": asdict(frame.geometry), "sensors": sensors, "coils": coils,
            "R": np.asarray(frame.r, dtype=np.float64).tolist(),
            "Z": np.asarray(frame.z, dtype=np.float64).tolist()}


def _static_signature(frame):
    """Cheap immutable-template key; never serialize a wall/grid per frame."""
    sensors = tuple((s.sensor_type, s.r_bar, s.z_bar, s.direction_cos, s.direction_sin,
                     s.orientation_valid, s.installed) for s in frame.sample.sensors)
    coils = tuple((c.coil_type, c.r_centroid_bar, c.z_centroid_bar, c.r_rms_spread_bar,
                   c.z_rms_spread_bar, c.nturns, c.multiplier, c.polarity, c.installed)
                  for c in frame.sample.coils)
    return (id(frame.geometry), np.asarray(frame.r, dtype=np.float64).tobytes(),
            np.asarray(frame.z, dtype=np.float64).tobytes(), sensors, coils)


class _NativeWriter:
    def __init__(self, directory, chunk_frames):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True)
        (self.directory / "static").mkdir()
        self.static_keys = set()
        self.static_cache = OrderedDict()
        self.connection = sqlite3.connect(self.directory / "records.sqlite")
        self.connection.execute("CREATE TABLE records (sample_id TEXT PRIMARY KEY, group_id TEXT NOT NULL, role TEXT NOT NULL, chunk TEXT NOT NULL, position INTEGER NOT NULL, metadata TEXT NOT NULL)")
        self.connection.execute("CREATE INDEX roles ON records(role)")
        self.pending, self.key = [], None
        self.chunk_frames, self.chunks = chunk_frames, 0
        self.counts, self.group_roles = Counter(), {}
        self.population = hashlib.sha256()
        self.content = hashlib.sha256()

    def append(self, frame):
        row = frame.record
        role = row["role"]
        if role not in ROLES:
            raise ValueError(f"unknown prepared role: {role}")
        group = str(row["group_id"])
        if self.group_roles.setdefault(group, role) != role:
            raise ValueError(f"related group crosses split: {group}")
        signature = _static_signature(frame)
        if signature not in self.static_cache:
            static = _static(frame)
            key = hashlib.sha256(_json(static).encode()).hexdigest()
            # Keep a strong geometry reference: recycled object IDs cannot hit
            # a stale cache entry. The cache stays bounded across many shots.
            self.static_cache[signature] = (frame.geometry, static, key)
            if len(self.static_cache) > 32:
                self.static_cache.popitem(last=False)
        self.static_cache.move_to_end(signature)
        _, static, key = self.static_cache[signature]
        # Keep nearby source records together while allowing heterogeneous grids.
        if self.pending and (key != self.key or len(self.pending) == self.chunk_frames):
            self.flush()
        self.key = key
        self.pending.append((frame, static))
        self.counts[role] += 1
        self.population.update(_json([row["sample_id"], group, role]).encode() + b"\n")

    def flush(self):
        if not self.pending:
            return
        name = f"chunk-{self.chunks:06d}"
        destination = self.directory / name
        destination.mkdir()
        first, static = self.pending[0]
        frames = [item[0] for item in self.pending]
        arrays = {
            "psi": np.asarray([f.sample.target_psi for f in frames], dtype=np.float64),
            "mask": np.asarray([f.sample.target_mask for f in frames], dtype=np.bool_),
            "sensor_values": np.asarray([[s.value for s in f.sample.sensors] for f in frames], dtype=np.float64),
            "sensor_valid": np.asarray([[s.valid for s in f.sample.sensors] for f in frames], dtype=np.bool_),
            "sensor_sigma": np.asarray([[np.nan if s.sigma is None else s.sigma for s in f.sample.sensors] for f in frames], dtype=np.float64),
            "coil_values": np.asarray([[c.ampere_turn for c in f.sample.coils] for f in frames], dtype=np.float64),
            "coil_valid": np.asarray([[c.valid for c in f.sample.coils] for f in frames], dtype=np.bool_),
        }
        for field, array in arrays.items():
            np.save(destination / (field + ".npy"), array, allow_pickle=False)
            self.content.update(field.encode() + np.ascontiguousarray(array).tobytes())
        if self.key not in self.static_keys:
            _publish(self.directory / "static" / (self.key + ".json"), static)
            self.static_keys.add(self.key)
        self.content.update(self.key.encode())
        shared = {}
        for key in ("metric_metadata", "provenance"):
            dictionaries = [getattr(frame, key) for frame in frames]
            shared[key] = {k: v for k, v in dictionaries[0].items()
                           if all(k in d and _json(d[k]) == _json(v) for d in dictionaries[1:])}
        _publish(destination / "STATIC.json", {"static_key": self.key, **shared})
        for position, frame in enumerate(frames):
            metadata = {"record": frame.record,
                        **{key: {k: v for k, v in getattr(frame, key).items() if k not in shared[key]}
                           for key in ("metric_metadata", "provenance")}}
            self.content.update(_json({"record": frame.record, "metric_metadata": frame.metric_metadata,
                                       "provenance": frame.provenance}).encode())
            self.connection.execute("INSERT INTO records VALUES (?,?,?,?,?,?)", (
                frame.record["sample_id"], str(frame.record["group_id"]), frame.record["role"],
                name, position, _json(metadata)))
        self.connection.commit()
        self.chunks += 1
        self.pending.clear()

    def finish(self):
        self.flush()
        self.connection.close()
        if not sum(self.counts.values()):
            raise ValueError("cannot publish an empty prepared domain")
        return {"database": self.directory.name + "/records.sqlite", "counts": dict(self.counts),
                "groups": dict(Counter(self.group_roles.values())), "chunks": self.chunks,
                "population_sha256": self.population.hexdigest(), "content_sha256": self.content.hexdigest()}


def prepare_frames(frames: Iterable[PhysicalFrame], output, *, domain, release,
                   chunk_frames=64, source=None):
    """Persist a provider's physical frames, preserving native masks and splits.

    Domains may be added in separate invocations; an existing domain is never
    overwritten. The small index is published only after its arrays and index
    have closed successfully. This is also the adapter hook for other releases.
    """
    if domain not in DOMAINS or not 1 <= chunk_frames <= 1024:
        raise ValueError("explicit domain and chunk size 1..1024 required")
    if domain == "REAL" and release != "V58.6":
        raise ValueError("the public REAL experiment accepts V58.6 only")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = output / "PREPARED.json"
    manifest = _read(index) if index.exists() else {"schema": SCHEMA, "domains": {}}
    if manifest.get("schema") != SCHEMA or domain in manifest["domains"]:
        raise ValueError("prepared domain already exists or index schema differs")
    writer = _NativeWriter(output / domain, chunk_frames)
    try:
        for frame in frames:
            writer.append(frame)
        description = writer.finish()
    except BaseException:
        writer.connection.close()
        raise
    description.update(release=release, source=source or {}, dtype="float64",
                       axes="Z,R", units="physical_Wb_per_rad_T_A_turn",
                       preprocessing="native mapping and gauge only; no fitted statistics")
    manifest["domains"][domain] = description
    _publish(index, manifest)
    return index


def prepare_native_mast(binding, output):
    """Register an accepted local MAST core cache without copying its arrays.

    The original shot catalog supplies roles and the native-cache identity
    supplies content provenance. Readers keep using the accepted physical
    adapter, including its time joins, masks, units and gauge conversion.
    """
    from .readers import open_domain
    binding = _read(binding)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = output / "PREPARED.json"
    manifest = _read(index) if index.exists() else {"schema": SCHEMA, "domains": {}}
    if manifest.get("schema") != SCHEMA:
        raise ValueError("prepared index schema differs")
    existing = manifest["domains"].get("MAST")
    if existing is not None:
        if existing.get("native_binding") != binding:
            raise ValueError("MAST domain already exists with a different binding")
        return index
    with open_domain("MAST", binding) as (catalog, provider):
        roles = catalog.manifest["roles"]
        manifest["domains"]["MAST"] = {
            "storage": "native_mast_cache", "native_binding": binding,
            "release": catalog.release_id, "population_sha256": catalog.release_id,
            "content_sha256": provider.cache["native_cache_id"],
            "counts": {role: row["record_count"] for role, row in roles.items()},
            "groups": {role: row["group_count"] for role, row in roles.items()},
            "source": binding, "dtype": "float64", "axes": "Z,R",
            "units": "physical_Wb_per_rad_T_A_turn",
            "preprocessing": "native mapping and gauge only; no fitted statistics",
        }
    _publish(index, manifest)
    return index


class PreparedDataset:
    """A role-filtered native dataset; no raw-reader checks in the hot path.

    ``records`` is a cached tuple of RecordRef, ``read_batch`` preserves requested
    order and repetitions. Each instance owns its SQLite/array handles, so use
    ``fork_reader`` in an independent prefetch worker. A MAST ``native_binding``
    descriptor reuses an accepted local core cache through its physical adapter
    instead of requiring a second materialized copy of the same fields.
    """
    def __init__(self, index_path, domain, role=None, *, max_open_chunks=8, task=None):
        self.index_path = Path(index_path).resolve()
        if self.index_path.is_dir():
            self.index_path /= "PREPARED.json"
        manifest = _read(self.index_path)
        if manifest.get("schema") != SCHEMA:
            raise ValueError("not a prepared-native index")
        self.domain, self.description = domain, manifest["domains"][domain]
        if domain == "REAL" and self.description["release"] != "V58.6":
            raise ValueError("REAL must be the V58.6 release")
        self.roles = ROLES if role is None else ((role,) if isinstance(role, str) else tuple(role))
        if not self.roles or not set(self.roles) <= set(ROLES):
            raise ValueError("role must be train, validation or test")
        if domain == "ITER" and "test" in self.roles and task != "T1":
            raise ValueError("sealed ITER test is available only with task='T1'")
        self.task, self.max_open_chunks = task, max_open_chunks
        if max_open_chunks < 1:
            raise ValueError("positive chunk cache size required")
        self.root = self.index_path.parent
        self.opened, self.static_cache, self._records = OrderedDict(), OrderedDict(), None
        self._native_context = None
        self._native_provider = None
        if "native_binding" in self.description:
            if domain != "MAST":
                raise ValueError("native_binding is supported only for MAST")
            from .readers import open_domain
            context = open_domain("MAST", self.description["native_binding"])
            catalog, provider = context.__enter__()
            try:
                if (self.description["release"] != catalog.release_id
                        or self.description["population_sha256"] != catalog.release_id
                        or self.description["content_sha256"] != provider.cache["native_cache_id"]):
                    raise ValueError("native MAST descriptor identity differs from its catalog/cache")
                counts = {r: value["record_count"] for r, value in catalog.manifest["roles"].items()}
                if self.description["counts"] != counts:
                    raise ValueError("native MAST descriptor counts differ from its catalog")
                provider.max_open_shots = min(max_open_chunks, 32)
                self.connection = catalog.db
                self.database = Path(self.description["native_binding"].get("database_path")
                    or catalog.manifest["records_database_reference"]["path"])
                self._native_context, self._native_provider = context, provider
            except BaseException:
                context.__exit__(*sys.exc_info())
                raise
            return
        database = (self.root / self.description["database"]).resolve()
        if not database.is_relative_to(self.root):
            raise ValueError("prepared index database escaped its root")
        self.database = database
        self.connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)

    def __len__(self):
        return sum(self.description["counts"].get(role, 0) for role in self.roles)

    @property
    def records(self):
        if self._records is None:
            placeholders = ",".join("?" for _ in self.roles)
            self._records = tuple(RecordRef(sid, group, role) for sid, group, role in
                self.connection.execute(f"SELECT sample_id,group_id,role FROM records WHERE role IN ({placeholders}) ORDER BY rowid", self.roles))
        return self._records

    @property
    def ids(self):
        return tuple(record.record_id for record in self.records)

    @property
    def group_by_record(self):
        return {record.record_id: record.group_id for record in self.records}

    @property
    def identity(self):
        return {"domain": self.domain, "release": self.description["release"],
                "population_sha256": self.description["population_sha256"],
                "content_sha256": self.description["content_sha256"], "roles": self.roles}

    def _open(self, chunk):
        if chunk not in self.opened:
            folder = self.database.parent / chunk
            shared = _read(folder / "STATIC.json")
            key = shared["static_key"]
            if key not in self.static_cache:
                static = _read(self.database.parent / "static" / (key + ".json"))
                self.static_cache[key] = (
                    SmokeGeometry(**static["geometry"]),
                    [dict(s, sensor_type=SensorType(s["sensor_type"])) for s in static["sensors"]],
                    [dict(c, coil_type=CoilType(c["coil_type"])) for c in static["coils"]],
                    np.asarray(static["R"]), np.asarray(static["Z"]))
                if len(self.static_cache) > 32:
                    self.static_cache.popitem(last=False)
            self.static_cache.move_to_end(key)
            geometry, sensors, coils, r, z = self.static_cache[key]
            arrays = {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in folder.glob("*.npy")}
            self.opened[chunk] = (geometry, sensors, coils, arrays, r, z, shared)
            while len(self.opened) > self.max_open_chunks:
                self._close_chunk(self.opened.popitem(last=False)[1])
        self.opened.move_to_end(chunk)
        return self.opened[chunk]

    def read_batch(self, ids):
        ids = list(ids)
        if not ids:
            return []
        if self._native_provider is not None:
            selected_roles = {}
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                placeholders = ",".join("?" for _ in part)
                selected_roles.update(self.connection.execute(
                    f"SELECT sample_id,role FROM records WHERE sample_id IN ({placeholders})", part))
            for sid in ids:
                if selected_roles.get(sid) not in self.roles:
                    raise KeyError(f"record outside requested domain/split: {sid}")
            output = []
            # The accepted MAST catalog bounds one lookup to 32 records.
            for start in range(0, len(ids), 32):
                output.extend(self._native_provider.read_batch(ids[start:start + 32]))
            return output
        selected = {}
        for start in range(0, len(ids), 500):
            part = ids[start:start + 500]
            placeholders = ",".join("?" for _ in part)
            for row in self.connection.execute(f"SELECT sample_id,role,chunk,position,metadata FROM records WHERE sample_id IN ({placeholders})", part):
                selected[row[0]] = row
        output = []
        for sid in ids:
            if sid not in selected or selected[sid][1] not in self.roles:
                raise KeyError(f"record outside requested domain/split: {sid}")
            _, _, chunk, position, metadata = selected[sid]
            geometry, sensors, coils, arrays, r, z, shared = self._open(chunk)
            sigma = arrays["sensor_sigma"][position]
            ss = tuple(SmokeSensor(**s, value=float(v), valid=bool(valid),
                                  sigma=None if np.isnan(noise) else float(noise))
                       for s, v, valid, noise in zip(sensors, arrays["sensor_values"][position], arrays["sensor_valid"][position], sigma))
            cc = tuple(SmokeCoil(**c, ampere_turn=float(v), valid=bool(valid))
                       for c, v, valid in zip(coils, arrays["coil_values"][position], arrays["coil_valid"][position]))
            sample = EXLSlice.from_arrays(sensors=ss, coils=cc,
                                         target_psi=arrays["psi"][position],
                                         target_mask=arrays["mask"][position])
            meta = json.loads(metadata)
            output.append(PhysicalFrame(meta["record"], geometry, sample, r, z,
                {**shared["metric_metadata"], **meta["metric_metadata"]},
                {**shared["provenance"], **meta["provenance"]}))
        return output

    def __getitem__(self, index):
        return self.read_batch([self.records[index].record_id])[0]

    def iter_frames(self, batch_size=32):
        if batch_size < 1:
            raise ValueError("positive iteration batch size required")
        ids = self.ids
        for start in range(0, len(ids), batch_size):
            yield from self.read_batch(ids[start:start + batch_size])

    def iter_statistics_frames(self, batch_size=32):
        """Stream the same ordered records without rebuilding validated DTOs.

        Only the source-statistics first pass consumes these lightweight
        frames. Native MAST keeps its accepted physical mapping. Prepared array views
        are consumed immediately while this reader owns the underlying mmap;
        model views/post-view calibration continue through ``read_batch``.
        """
        if batch_size < 1:
            raise ValueError("positive iteration batch size required")
        if self._native_provider is not None:
            if hasattr(self._native_provider, "_open"):
                from .mast_statistics import iter_mast_statistics
                yield from iter_mast_statistics(self, batch_size)
            else:
                yield from self.iter_frames(batch_size)
            return
        placeholders = ",".join("?" for _ in self.roles)
        cursor = self.connection.execute(
            f"SELECT chunk,position,metadata FROM records WHERE role IN ({placeholders}) ORDER BY rowid", self.roles)
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            for chunk, position, metadata in rows:
                _, sensors, coils, arrays, _, _, _ = self._open(chunk)
                sensor_values = np.asarray(arrays["sensor_values"][position])
                sensor_valid = np.asarray(arrays["sensor_valid"][position])
                coil_values = np.asarray(arrays["coil_values"][position])
                coil_valid = np.asarray(arrays["coil_valid"][position])
                ss = tuple(SimpleNamespace(sensor_type=s["sensor_type"], value=float(value),
                    measurement_usable=bool(valid) and (s["sensor_type"] is SensorType.FLUX_LOOP or s["orientation_valid"]))
                    for s, value, valid in zip(sensors, sensor_values, sensor_valid))
                cc = tuple(SimpleNamespace(coil_type=c["coil_type"], ampere_turn=float(value),
                    installed=c["installed"], valid=bool(valid)) for c, value, valid in zip(coils, coil_values, coil_valid))
                sample = SimpleNamespace(sensors=ss, coils=cc,
                    target_psi=np.asarray(arrays["psi"][position]).reshape(-1),
                    target_mask=np.asarray(arrays["mask"][position]).reshape(-1))
                yield SimpleNamespace(record=json.loads(metadata)["record"], sample=sample)

    def fork_reader(self):
        return type(self)(self.index_path, self.domain, self.roles,
                          max_open_chunks=self.max_open_chunks, task=self.task)

    @staticmethod
    def _close_chunk(item):
        for array in item[3].values():
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()

    def close(self):
        if self._native_context is not None:
            self._native_context.__exit__(None, None, None)
            self._native_context, self._native_provider = None, None
            return
        while self.opened:
            self._close_chunk(self.opened.popitem()[1])
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def prepare_bundle(bundle, output, *, domains=None, real=None, chunk_frames=64):
    """One-time preparation from existing native release bindings.

    ``real`` explicitly names V58.6 via ``root``, ``release``, ``inventory``
    (READABLE_DATA.json), ``mapping`` (coil/wall mapping), and ``geometry``
    (exl_v586_geometry.json). The old mixed REAL bundle is never substituted.
    """
    from .readers import open_domain, v586_frames
    bundle = _read(bundle)
    domains = tuple(domains or bundle.get("data", {}).keys())
    if real is not None and "REAL" not in domains:
        domains += ("REAL",)
    index = Path(output).resolve() / "PREPARED.json"
    for domain in domains:
        if domain not in DOMAINS:
            raise ValueError(f"unknown domain: {domain}")
        if domain == "REAL" and (real is None or real.get("release") != "V58.6"):
            raise ValueError("explicit V58.6 real configuration required; old REAL cannot be reused")
        source = real if domain == "REAL" else bundle["data"][domain]
        # T1 then T5 may share ITER, and T3 then T4 may share REAL. Check only
        # the prepared descriptor; reuse must never reopen or hash raw inputs.
        if index.exists():
            prepared = _read(index)
            if prepared.get("schema") != SCHEMA:
                raise ValueError("prepared index schema differs")
            existing = prepared["domains"].get(domain)
            if existing is not None:
                if _json(existing["source"]) != _json(source):
                    raise ValueError(f"{domain} source configuration differs; use a new cache directory")
                if domain == "REAL" and existing["release"] != "V58.6":
                    raise ValueError("REAL cache is not V58.6; use a new cache directory")
                continue
        if domain == "REAL":
            frames = v586_frames(**real)
            prepare_frames(frames, output, domain=domain, release="V58.6",
                           chunk_frames=chunk_frames, source=real)
        else:
            with open_domain(domain, bundle["data"][domain]) as (catalog, provider):
                def frames():
                    # ITER's frozen catalog is already in file/row order: a
                    # single traversal avoids decoding every Parquet group
                    # once per split. Stored roles still remain unchanged.
                    records = iter(catalog.records) if domain == "ITER" else chain.from_iterable(
                        catalog.iter_records(role) for role in ROLES)
                    pending = []
                    for row in records:
                        pending.append(row["sample_id"])
                        if len(pending) == 32:
                            yield from provider.read_batch(pending)
                            pending.clear()
                    if pending:
                        yield from provider.read_batch(pending)
                prepare_frames(frames(), output, domain=domain,
                               release=catalog.release_id, chunk_frames=chunk_frames,
                               source=bundle["data"][domain])
    return Path(output).resolve() / "PREPARED.json"
