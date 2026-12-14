"""Stream the delivered SIM snapshots into one immutable all-frame release.

Only one native frame and object-level union/find state reside in RAM. SQLite
holds fingerprints, provenance aliases and QC for every original time index.
No model values, normalizers or test scores participate in intake or splitting.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import time

import numpy as np

from rdsbench.data.ref_manifest import _dataset, _gauge, _numeric_hash, _units

RELEASE = "exl_sim_unified_allframes_v1"
SCHEMA = "rdsbench.unified-sim-intake-input.v1"
FIELDS = ("CS", "PF", "flux", "mpn", "mpt")
WIDTHS = {"CS": None, "PF": 14, "flux": 47, "mpn": 80, "mpt": 84}
UNITS = {"CS": "A", "PF": "A", "flux": "Wb/rad", "mpn": "T", "mpt": "T"}
ROLES = ("train", "validation", "test")
ROLE_PRIORITY = {None: -1, "train": 0, "validation": 1, "test": 2}
KINDS = ("inputs_exact", "inputs_quantized", "psi_exact", "psi_gauge_quantized")
MIB = 1024 ** 2


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _path(value):
    p = Path(value)
    need(p.is_absolute() and ".." not in p.parts, "absolute unambiguous path required")
    need(not any(q.is_symlink() for q in (p, *p.parents)), "symlink path component")
    return p


def _identity(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode, s.st_nlink)


@contextmanager
def verified_file(ref, check=lambda: None, max_bytes=256 * MIB):
    """One full hash at entry; retain the descriptor and verify stat at exit."""
    p = _path(ref["path"])
    need(type(ref["bytes"]) is int and 0 < ref["bytes"] <= max_bytes, "invalid input byte bound")
    need(isinstance(ref["sha256"], str) and len(ref["sha256"]) == 64, "missing input SHA256")
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and
             before.st_size == ref["bytes"], "input regular-file/size/link mismatch")
        h = hashlib.sha256()
        while block := f.read(8 * MIB):
            check(); h.update(block)
        need(h.hexdigest() == ref["sha256"], "input SHA mismatch: " + p.name)
        need(_identity(before) == _identity(os.fstat(fd)) == _identity(p.lstat()), "input changed during SHA")
        f.seek(0)
        try:
            yield f, _identity(before)
        finally:
            need(_identity(before) == _identity(os.fstat(fd)) == _identity(p.lstat()), "input changed during consumption")


def reference(path):
    p = _path(path); h = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(8 * MIB):
            h.update(block)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": h.hexdigest()}


def read_json(ref):
    with verified_file(ref, max_bytes=64 * MIB) as (f, _):
        return json.load(f)


def build_input_manifest(expanded_population_ref, legacy_population_ref, semantics_ref,
                         *, expanded_root=None, legacy_root=None, legacy_qc_path=None):
    """Join existing frozen identities/roles; roots only relocate checked replicas.

    ``semantics_ref`` is the actual accepted SIM physical mapping/consumption
    contract, shared only when both snapshots really consume that contract.
    Its content hash is a conservative part of duplicate identity; intake does
    not itself upgrade mapping qualification.
    """
    expanded = read_json(expanded_population_ref)
    old = read_json(legacy_population_ref)
    read_json(semantics_ref)
    need(expanded.get("schema") == "rdsbench.expanded-sim-numeric-population.v1" and
         expanded.get("status") == "pass", "qualified expanded numeric population required")
    need(old.get("schema") == "rdsbench.ref-exl-population.v1" and old.get("status") == "PASS",
         "original frozen REF population required")
    need(len(expanded["objects"]) == expanded["counts"]["objects"] and
         sum(o["time_count"] for o in expanded["objects"]) == expanded["counts"]["raw_frames"],
         "expanded parent object/time denominator differs")
    exclusions = defaultdict(dict)
    old_by_name = {o["name"]: o for o in old["objects"]}
    need(len(old_by_name) == len(old["objects"]), "duplicate original object name")
    old_seen = set()
    legacy_qc_ref = dict(old["frame_qc"])
    if legacy_qc_path is not None:
        legacy_qc_ref["path"] = str(_path(legacy_qc_path))
    legacy_qc_rows = 0
    with verified_file(legacy_qc_ref, max_bytes=32 * MIB) as (f, _):
        for raw in f:
            need(len(raw) <= 64 * 1024, "oversized legacy QC line")
            row = json.loads(raw)
            obj = old_by_name.get(row["source_name"])
            need(obj is not None and obj["role"] != "engineering_only" and
                 row["source_sha256"] == obj["sha256"] and
                 type(row["original_time_index"]) is int and 0 <= row["original_time_index"] < obj["time_count"],
                 "legacy QC source/index join differs")
            key = (row["source_name"], row["original_time_index"])
            need(key not in old_seen, "duplicate legacy QC locator")
            old_seen.add(key)
            legacy_qc_rows += 1
            if row["disposition"] != "eligible":
                exclusions[row["source_name"]][str(row["original_time_index"])] = (
                    "historical_audit_only" if row["disposition"] == "audit_only" else "historical_QC_excluded")
    need(legacy_qc_rows == old["qc"]["long_trajectory_frames"], "legacy QC row denominator differs")
    sources = []
    for obj in expanded["objects"]:
        need(obj["role"] in ROLES or obj["eligible_frame_count"] == 0, "expanded role missing")
        eligible = set(obj["eligible_time_indices"])
        need(len(eligible) == obj["eligible_frame_count"] and
             all(type(i) is int and 0 <= i < obj["time_count"] for i in eligible), "expanded eligible IDs inconsistent")
        raw_path = (Path(expanded_root) / "data" / obj["relative_path"] if expanded_root
                    else Path(obj["local_source_path"]))
        sources.append({"object_id": "expanded:" + obj["object_id"], "parent_release": expanded["version"],
            "parent_object_id": obj["object_id"], "path": str(raw_path), "sha256": obj["source_sha256"],
            "bytes": obj["source_bytes"], "time_count": obj["time_count"], "stored_shot": obj["stored_shot"],
            "previous_role": obj["role"] if obj["role"] in ROLES else None,
            "previous_group_id": "expanded:" + obj["duplicate_component_id"],
            "permanent_exclusions": {str(i): "historical_QC_excluded" for i in range(obj["time_count"]) if i not in eligible},
            "fixture": False, "semantics_reference": semantics_ref})
    for obj in old["objects"]:
        fixture = obj["role"] == "engineering_only"
        raw_path = Path(legacy_root) / obj["name"] if legacy_root else Path(obj["path"])
        sources.append({"object_id": "legacy:" + digest({"name": obj["name"], "sha256": obj["sha256"]}),
            "parent_release": old["version"], "parent_object_id": obj["name"], "path": str(raw_path),
            "sha256": obj["sha256"], "bytes": obj["bytes"], "time_count": obj["time_count"],
            "stored_shot": obj["shot_id"], "previous_role": None, "previous_group_id": None,
            "permanent_exclusions": exclusions[obj["name"]], "fixture": fixture,
            "semantics_reference": semantics_ref})
    need(len(sources) == len(expanded["objects"]) + len(old["objects"]), "parent object join differs")
    return {"schema": SCHEMA, "release": RELEASE, "seed": 20260908,
        "parents": [expanded_population_ref, legacy_population_ref], "sources": sources,
        "legacy_frame_qc_reference": legacy_qc_ref,
        "known_related_edges": [], "development_exposure": "retrospective"}


class _Union:
    def __init__(self, count):
        self.parent = list(range(count)); self.witnesses = []

    def find(self, x):
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]; x = self.parent[x]
        return x

    def join(self, a, b, witness):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)
            self.witnesses.append(witness)


def assign_roles(sources, union, usable_counts, seed=20260908):
    """Inherit complete components first; allocate only disconnected new ones."""
    need(seed == 20260908, "unified split seed is fixed")
    grouped = defaultdict(list)
    for index in range(len(sources)):
        grouped[union.find(index)].append(index)
    groups = []
    for indices in grouped.values():
        ids = sorted(sources[i]["object_id"] for i in indices)
        previous = sorted({sources[i].get("previous_role") for i in indices
                           if sources[i].get("previous_role") in ROLES}, key=ROLE_PRIORITY.get)
        usable = sum(usable_counts.get(i, 0) for i in indices)
        groups.append({"group_id": "sim-component:" + digest(ids), "object_ids": ids,
            "object_indices": indices, "previous_roles": previous, "eligible_occurrences": usable,
            "role": max(previous, key=ROLE_PRIORITY.get) if usable and previous else None})
    fresh = sorted((g for g in groups if g["eligible_occurrences"] and g["role"] is None),
                   key=lambda g: (digest({"seed": seed, "component": g["group_id"]}), g["group_id"]))
    # Exact floor 80/10/remainder over newly disconnected components. With just
    # one/two additions use stable SHA buckets; do not force all into test.
    n = len(fresh)
    if n >= 3:
        nt = min(n - 2, max(1, math.floor(.8 * n)))
        nv = min(n - nt - 1, max(1, math.floor(.1 * n)))
        for i, g in enumerate(fresh):
            g["role"] = "train" if i < nt else "validation" if i < nt + nv else "test"
    else:
        for g in fresh:
            bucket = int(digest({"seed": seed, "component": g["group_id"]})[:16], 16) / 2 ** 64
            g["role"] = "train" if bucket < .8 else "validation" if bucket < .9 else "test"
    adjustments = []
    for g in groups:
        g["role"] = g["role"] or "excluded"
        for i in g["object_indices"]:
            prior = sources[i].get("previous_role")
            if prior != g["role"]:
                need(g["role"] == "excluded" or ROLE_PRIORITY[g["role"]] >= ROLE_PRIORITY[prior],
                     "inherited role downgrade forbidden")
                reason = ("no_eligible_records" if g["role"] == "excluded" else
                          "component_role_promotion" if prior is not None else
                          "connected_to_inherited_component" if g["previous_roles"] else "new_component_assignment")
                adjustments.append({"object_id": sources[i]["object_id"], "previous_role": prior,
                    "role": g["role"], "group_id": g["group_id"],
                    "reason": reason,
                    "development_exposure": "retrospective", "historical_training_weights_reusable": False})
    return sorted(groups, key=lambda g: g["group_id"]), adjustments


def _initialize_db(path, max_bytes):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-32768")
    db.execute("PRAGMA max_page_count=" + str(max_bytes // 4096))
    db.executescript("""
      CREATE TABLE objects(object_index INTEGER PRIMARY KEY, object_id TEXT UNIQUE, group_id TEXT, role TEXT, metadata TEXT);
      CREATE TABLE frames(frame_number INTEGER PRIMARY KEY, object_index INTEGER, original_time_index INTEGER,
        occurrence_id TEXT UNIQUE, canonical_id TEXT, disposition TEXT, qc_status TEXT,
        reasons TEXT, time_raw REAL, psi_axis REAL, psi_boundary REAL, fingerprints TEXT,
        UNIQUE(object_index,original_time_index));
      CREATE TABLE canonical_records(sample_id TEXT PRIMARY KEY, frame_number INTEGER UNIQUE) WITHOUT ROWID;
      CREATE TABLE fingerprints(kind TEXT, sha BLOB, object_index INTEGER, time_index INTEGER,
        PRIMARY KEY(kind,sha)) WITHOUT ROWID;
      CREATE TABLE numeric_semantics(numeric_sha BLOB PRIMARY KEY, semantics_sha TEXT, object_index INTEGER, time_index INTEGER) WITHOUT ROWID;
      CREATE TABLE semantic_conflicts(first_object_index INTEGER, first_time_index INTEGER,
        second_object_index INTEGER, second_time_index INTEGER, numeric_sha TEXT, first_semantics TEXT, second_semantics TEXT);
    """)
    return db


def _frame_fingerprints(x, psi, axis, boundary, semantic_sha, input_context, target_context):
    with np.errstate(over="ignore", invalid="ignore"):
        numerical = {"inputs_exact": _numeric_hash(x), "inputs_quantized": _numeric_hash(x, True),
            "psi_exact": _numeric_hash(psi), "psi_gauge_quantized": _numeric_hash(_gauge(psi), True)}
    fp = {kind: digest({"numeric_sha256": value,
            "context_sha256": input_context if kind.startswith("inputs") else target_context}) if value else None
          for kind, value in numerical.items()}
    # Endpoints affect labels/metrics. Gauge-equivalent fields are related but
    # are never collapsed into an exact alias when raw field/endpoints differ.
    numeric_pair = digest({"input": numerical["inputs_exact"], "psi": numerical["psi_exact"],
                           "axis_boundary": _numeric_hash([axis, boundary])})
    exact = digest({"numeric_pair": numeric_pair, "semantics": semantic_sha})
    return fp, exact, numeric_pair


def _scan_source(source, number, db, union, check, counts):
    import h5py
    n = source["time_count"]
    need(type(n) is int and 0 < n <= 16384, "bounded original time count required")
    semantic_ref = source["semantics_reference"]
    consumption_contract = read_json(semantic_ref)
    native_axes = consumption_contract.get("psi_native_axes")
    need(native_axes in (["R", "Z"], ["Z", "R"]), "mapping must declare actual native psi axes")
    coordinate_unit = consumption_contract.get("coordinate_unit")
    need(coordinate_unit == "m", "mapping must declare physical coordinate units in m")
    errors = []
    object_info = {"object_id": source["object_id"], "local_source_path": source["path"],
        "sha256": source["sha256"], "bytes": source["bytes"],
        "source_sha256": source["sha256"], "source_bytes": source["bytes"], "time_count": n,
        "parent_release": source["parent_release"], "parent_object_id": source.get("parent_object_id"),
        "stored_shot": source["stored_shot"], "semantics_reference": semantic_ref,
        "previous_role": source.get("previous_role"), "fixture": source.get("fixture", False),
        "development_exposure": "retrospective", "source_kind": "EXL_SIM",
        "target_kind": "synthetic_reference_reconstruction"}
    with verified_file(source, check) as (stream, identity):
        object_info["source_stat_identity"] = list(identity)
        with h5py.File(stream, "r", rdcc_nbytes=8 * MIB) as hdf:
            try:
                ds = {name: _dataset(hdf, name) for name in
                      ("shot", "time", "R", "Z", "inv_result/psi", "inv_result/psi_a", "inv_result/psi_b")}
                ds.update({"chns/" + k: _dataset(hdf, "chns/" + k) for k in FIELDS})
                need(ds["shot"].shape in ((), (1,)) and
                     int(np.asarray(ds["shot"][()]).reshape(-1)[0]) == source["stored_shot"], "stored shot differs")
                need(ds["time"].shape == (n,) and ds["R"].shape == ds["Z"].shape == (129,), "time/native grid shape differs")
                need(ds["inv_result/psi"].shape == (n, 129, 129) and
                     ds["inv_result/psi_a"].shape == ds["inv_result/psi_b"].shape == (n,), "reference shape differs")
                for k in FIELDS:
                    need(ds["chns/" + k].shape == ((n,) if WIDTHS[k] is None else (n, WIDTHS[k])) and
                         _units(ds["chns/" + k]) == UNITS[k], "native five-field shape/units differ: " + k)
                need(all(_units(ds["inv_result/" + k]) == "Wb/rad" for k in ("psi", "psi_a", "psi_b")),
                     "reference unit differs")
                r, z = (np.asarray(ds[k][()], dtype=np.float64) for k in ("R", "Z"))
                grid_ok = bool(np.isfinite(r).all() and np.isfinite(z).all() and
                               (np.diff(r) > 0).all() and (np.diff(z) > 0).all())
                grid = {"R": _numeric_hash(r), "Z": _numeric_hash(z), "shape": [129, 129], "axes": native_axes,
                        "R_units_raw": _units(ds["R"]), "Z_units_raw": _units(ds["Z"]),
                        "physical_coordinate_unit": coordinate_unit}
                input_semantics = {"mapping_contract_sha256": semantic_ref["sha256"],
                    "fields": {k: {"width": WIDTHS[k], "units": UNITS[k]} for k in FIELDS},
                    "mask": "five_native_fields_all_finite"}
                target_semantics = {"grid": grid, "units": "Wb/rad", "mask": "native_full_grid_all_finite",
                    "gauge": "raw_psi_axis_boundary_preserved; related_quantized_perimeter_mean_corners_once",
                    "target_kind": "synthetic_reference_reconstruction"}
                semantics = {"input": input_semantics, "target": target_semantics}
                semantic_sha = digest(semantics)
                object_info.update(semantics=semantics, semantics_sha256=semantic_sha,
                                   grid_sha256=digest(grid), grid_valid=grid_ok)
                input_context, target_context = digest(input_semantics), digest(target_semantics)
            except (ValueError, KeyError, TypeError) as error:
                errors = ["object_native_contract_error"]
                object_info["object_contract_error"] = type(error).__name__ + ": " + str(error)[:1000]
            for index in range(n):
                check(); reasons = list(errors); t = axis = boundary = None; fp = {}; exact = numeric_pair = None
                if not errors:
                    y = np.asarray(ds["inv_result/psi"][index], dtype=np.float64)
                    axis, boundary = (float(ds["inv_result/" + k][index]) for k in ("psi_a", "psi_b"))
                    x = np.concatenate([np.asarray(ds["chns/" + k][index], dtype=np.float64).reshape(-1) for k in FIELDS])
                    t = float(ds["time"][index]); t = t if math.isfinite(t) else None
                    if not grid_ok: reasons.append("invalid_native_RZ")
                    if not np.isfinite(y).all(): reasons.append("nonfinite_reference_psi")
                    if not np.isfinite(x).all(): reasons.append("nonfinite_native_five_inputs")
                    if not (math.isfinite(axis) and math.isfinite(boundary) and
                            math.isfinite(boundary - axis) and abs(boundary - axis) > 1e-12):
                        reasons.append("invalid_reference_axis_boundary_amplitude")
                    if not reasons:
                        fp, exact, numeric_pair = _frame_fingerprints(x, y, axis, boundary,
                            semantic_sha, input_context, target_context)
                    axis = axis if math.isfinite(axis) else None
                    boundary = boundary if math.isfinite(boundary) else None
                disposition = "excluded" if reasons else "eligible"
                prior_exclusion = source.get("permanent_exclusions", {}).get(str(index))
                if source.get("fixture", False):
                    disposition = "fixture"; reasons.append("engineering_fixture")
                elif prior_exclusion:
                    disposition = "audit_only"; reasons.append(prior_exclusion)
                canonical_id = "sim:" + exact if disposition == "eligible" else None
                cursor = db.execute("INSERT INTO frames(object_index,original_time_index,occurrence_id,canonical_id,"
                    "disposition,qc_status,reasons,time_raw,psi_axis,psi_boundary,fingerprints) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (number, index, source["object_id"] + ":" + str(index), canonical_id, disposition,
                     "PASS" if not errors and not any(r in reasons for r in (
                        "invalid_native_RZ", "nonfinite_reference_psi", "nonfinite_native_five_inputs",
                        "invalid_reference_axis_boundary_amplitude")) else "EXCLUDED",
                     canonical(reasons).decode(), t, axis, boundary, canonical(fp).decode()))
                if disposition == "eligible":
                    counts["usable_by_object"][number] += 1
                    for kind, value in fp.items():
                        if value is None: continue
                        key = bytes.fromhex(value)
                        inserted = db.execute("INSERT OR IGNORE INTO fingerprints VALUES(?,?,?,?)", (kind, key, number, index))
                        if inserted.rowcount == 0:
                            other, old_index = db.execute("SELECT object_index,time_index FROM fingerprints WHERE kind=? AND sha=?", (kind, key)).fetchone()
                            counts["fingerprint_matches"][kind] += 1
                            union.join(number, other, {"first_object_index": other, "first_time_index": old_index,
                                "second_object_index": number, "second_time_index": index, "basis": kind, "sha256": value})
                    inserted = db.execute("INSERT OR IGNORE INTO canonical_records VALUES(?,?)", (canonical_id, cursor.lastrowid))
                    if inserted.rowcount == 0:
                        disposition = "alias"
                        db.execute("UPDATE frames SET disposition='alias' WHERE frame_number=?", (cursor.lastrowid,))
                    inserted = db.execute("INSERT OR IGNORE INTO numeric_semantics VALUES(?,?,?,?)",
                        (bytes.fromhex(numeric_pair), semantic_sha, number, index))
                    if inserted.rowcount == 0:
                        first_sem, other, old_index = db.execute("SELECT semantics_sha,object_index,time_index FROM numeric_semantics WHERE numeric_sha=?",
                            (bytes.fromhex(numeric_pair),)).fetchone()
                        if first_sem != semantic_sha:
                            db.execute("INSERT INTO semantic_conflicts VALUES(?,?,?,?,?,?,?)",
                                (other, old_index, number, index, numeric_pair, first_sem, semantic_sha))
                            counts["semantic_conflicts"] += 1
                counts["dispositions"][disposition] += 1
                counts["reasons"].update(reasons)
    object_info["full_source_sha256_at_entry_verified"] = True
    object_info["source_stat_before_after_verified"] = True
    object_info["numeric_frames_decoded"] = n if not errors else 0
    db.execute("INSERT INTO objects(object_index,object_id,metadata) VALUES(?,?,?)",
               (number, source["object_id"], canonical(object_info).decode()))
    db.commit()
    return object_info


def _write_json(path, value):
    with path.open("xb") as f:
        f.write(canonical(value) + b"\n"); f.flush(); os.fsync(f.fileno())
    path.chmod(0o444)
    return reference(path)


def _write_jsonl(path, rows, check):
    h = hashlib.sha256(); size = count = 0
    with path.open("xb") as f:
        for row in rows:
            check(); raw = canonical(row) + b"\n"; f.write(raw)
            h.update(raw); size += len(raw); count += 1
        f.flush(); os.fsync(f.fileno())
    path.chmod(0o444)
    return {"path": str(path), "sha256": h.hexdigest(), "bytes": size, "record_count": count}


def iter_records(manifest, role):
    """Yield canonical rows with verified shard hashes, without a giant list."""
    need(role in ROLES, "unknown role")
    for ref in manifest["roles"][role]["shards"]:
        with verified_file(ref, max_bytes=32 * MIB) as (f, _):
            count = 0
            for raw in f:
                need(len(raw) <= 64 * 1024, "oversized record line")
                row = json.loads(raw); need(row["role"] == role, "shard role differs")
                count += 1; yield row
            need(count == ref["record_count"], "shard row count differs")


class SimIndex:
    """Verified readonly metadata access; no raw numeric HDFs are opened here.

    ``get_records`` preserves caller ordering and accepts at most 32 IDs. A
    replica can pass ``database_path`` after copying the database; its content
    must still match the published SHA. Raw-root relocation belongs to the
    actual reader, preserving the original object hashes.
    """
    def __init__(self, manifest_ref, *, database_path=None):
        self.manifest = read_json(manifest_ref)
        need(self.manifest.get("schema") == "rdsbench.unified-sim-manifest.v1" and
             self.manifest.get("status") == "pass", "completed unified SIM manifest required")
        self.release_id = self.manifest["population_id"]
        ref = dict(self.manifest["frames_database_reference"])
        if database_path is not None:
            ref["path"] = str(_path(database_path))
        with verified_file(ref, max_bytes=64 * 1024 ** 3):
            pass
        self.db = sqlite3.connect(_path(ref["path"]).as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.execute("PRAGMA query_only=ON")
        self.objects = {obj["object_id"]: obj for obj in self.manifest["objects"]}

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _row(self, value):
        sid, oid, group, role, index, t, axis, boundary = value
        obj = self.objects[oid]
        return {"sample_id": sid, "object_id": oid, "group_id": group, "role": role,
            "original_time_index": index, "time_raw": t, "psi_axis": axis, "psi_boundary": boundary,
            "source_sha256": obj["sha256"], "semantics_sha256": obj["semantics_sha256"]}

    def iter_records(self, role):
        need(role in ROLES, "unknown role")
        rows = self.db.execute("SELECT f.canonical_id,o.object_id,o.group_id,o.role,f.original_time_index,"
            "f.time_raw,f.psi_axis,f.psi_boundary FROM frames f JOIN objects o ON f.object_index=o.object_index "
            "WHERE f.disposition='eligible' AND o.role=? ORDER BY f.object_index,f.original_time_index", (role,))
        for row in rows:
            yield self._row(row)

    def iter_record_refs(self, role):
        need(role in ROLES, "unknown role")
        rows = self.db.execute("SELECT f.canonical_id,o.group_id FROM frames f JOIN objects o ON f.object_index=o.object_index "
            "WHERE f.disposition='eligible' AND o.role=? ORDER BY f.object_index,f.original_time_index", (role,))
        for sid, group in rows:
            yield {"sample_id": sid, "group_id": group}

    def get_records(self, sample_ids):
        need(isinstance(sample_ids, (list, tuple)) and len(sample_ids) <= 32,
             "random metadata lookup is bounded to one batch of 32")
        result = []
        for sid in sample_ids:
            row = self.db.execute("SELECT f.canonical_id,o.object_id,o.group_id,o.role,f.original_time_index,"
                "f.time_raw,f.psi_axis,f.psi_boundary FROM canonical_records c JOIN frames f "
                "ON c.frame_number=f.frame_number JOIN objects o ON f.object_index=o.object_index WHERE c.sample_id=?", (sid,)).fetchone()
            need(row is not None, "sample is absent or excluded from canonical population: " + str(sid))
            result.append(self._row(row))
        return result


def freeze_sim(input_manifest, output_dir, check=None, *, shard_records=10000,
               max_output_bytes=8 * 1024 ** 3, progress=None):
    """Freeze actual raw identities, canonical records, components and roles.

    Output must be a new directory. Failed partial output remains unpublishable;
    MANIFEST.json is the final publication marker, emitted only after all checks.
    ``check`` may implement a deadline/STOP flag. No remote operation occurs.
    """
    need(input_manifest.get("schema") == SCHEMA and input_manifest.get("release") == RELEASE,
         "unified intake input schema/release differs")
    need(input_manifest.get("seed") == 20260908 and input_manifest.get("development_exposure") == "retrospective",
         "fixed seed and retrospective disclosure required")
    need(type(shard_records) is int and 1 <= shard_records <= 10000, "bounded shard record count required")
    out = _path(output_dir)
    need(not out.exists() and out.parent.is_dir(), "new output directory with existing parent required")
    sources = sorted(input_manifest["sources"], key=lambda s: s["object_id"])
    need(0 < len(sources) <= 10000 and len({s["object_id"] for s in sources}) == len(sources), "unique bounded objects required")
    for source in sources:
        raw_path = _path(source["path"])
        need(not raw_path.is_relative_to(out) and not out.is_relative_to(raw_path), "output overlaps raw object")
        need(source.get("previous_role") in (*ROLES, None), "invalid previous role")
        need(type(source.get("fixture", False)) is bool, "fixture flag must be explicit boolean")
        need(all(k.isdigit() and 0 <= int(k) < source["time_count"] and isinstance(v, str) and v
                 for k, v in source.get("permanent_exclusions", {}).items()), "invalid permanent exclusion IDs")
    for ref in input_manifest["parents"]:
        read_json(ref)
    out.mkdir(); (out / "records").mkdir()
    callback = check or (lambda: None)
    started = time.monotonic(); last_space_check = 0.0
    def checked():
        nonlocal last_space_check
        callback()
        need(not (out / "STOP").exists(), "intake STOP requested")
        if time.monotonic() - last_space_check > 10:
            size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            need(size < max_output_bytes, "intake output budget exceeded")
            last_space_check = time.monotonic()
    db = _initialize_db(out / "FRAMES.sqlite", max_output_bytes)
    union = _Union(len(sources)); objects = []
    counts = {"usable_by_object": Counter(), "fingerprint_matches": Counter(),
              "dispositions": Counter(), "reasons": Counter(), "semantic_conflicts": 0}
    try:
        input_ref = _write_json(out / "INPUT_MANIFEST.json", input_manifest)
        prior_groups = {}; by_id = {s["object_id"]: i for i, s in enumerate(sources)}
        for i, source in enumerate(sources):
            group = source.get("previous_group_id")
            if group:
                if group in prior_groups:
                    union.join(i, prior_groups[group], {"first_object_index": prior_groups[group],
                        "second_object_index": i, "basis": "inherited_duplicate_component", "group_id": group})
                prior_groups[group] = i
        for edge in input_manifest.get("known_related_edges", []):
            need(edge.get("reason") and edge.get("evidence_reference"), "known relation requires frozen evidence")
            read_json(edge["evidence_reference"])
            a, b = by_id[edge["first_object_id"]], by_id[edge["second_object_id"]]
            union.join(a, b, dict(edge, basis="known_related_evidence"))
        for i, source in enumerate(sources):
            objects.append(_scan_source(source, i, db, union, checked, counts))
            if progress:
                progress({"event": "unified_sim_numeric_intake", "objects": i + 1, "total_objects": len(sources),
                    "original_frames": sum(counts["dispositions"].values()),
                    "canonical_records": counts["dispositions"]["eligible"],
                    "elapsed_seconds": time.monotonic() - started})
        groups, adjustments = assign_roles(sources, union, counts["usable_by_object"], input_manifest["seed"])
        for group in groups:
            for i in group["object_indices"]:
                objects[i].update(group_id=group["group_id"], role=group["role"])
                db.execute("UPDATE objects SET group_id=?,role=?,metadata=? WHERE object_index=?",
                    (group["group_id"], group["role"], canonical(objects[i]).decode(), i))
        db.execute("CREATE INDEX canonical_by_object ON frames(object_index,original_time_index) WHERE disposition='eligible'")
        db.commit()
        roles = {}
        for role in ROLES:
            ids_hash = hashlib.sha256(); record_count = 0; shards = []; buffer = []
            # Source grouping keeps HDF reads sequential; canonical alias representative
            # choice is deterministic because source objects are processed by object ID.
            query = db.execute("SELECT f.canonical_id,f.object_index,f.original_time_index,f.time_raw,f.psi_axis,f.psi_boundary "
                "FROM frames f JOIN objects o ON f.object_index=o.object_index WHERE f.disposition='eligible' "
                "AND o.role=? ORDER BY f.object_index,f.original_time_index", (role,))
            for sid, oi, index, t, axis, boundary in query:
                obj = objects[oi]
                row = {"sample_id": sid, "object_id": obj["object_id"], "group_id": obj["group_id"], "role": role,
                    "original_time_index": index, "time_raw": t, "psi_axis": axis, "psi_boundary": boundary,
                    "source_sha256": obj["sha256"], "semantics_sha256": obj["semantics_sha256"]}
                buffer.append(row); ids_hash.update(sid.encode() + b"\n"); record_count += 1
                if len(buffer) == shard_records:
                    shards.append(_write_jsonl(out / "records" / f"{role}-{len(shards):05d}.jsonl", buffer, checked)); buffer = []
            if buffer:
                shards.append(_write_jsonl(out / "records" / f"{role}-{len(shards):05d}.jsonl", buffer, checked))
            roles[role] = {"record_count": record_count, "ordered_sample_ids_sha256": ids_hash.hexdigest(),
                "id_digest_encoding": "UTF8(sample_id) plus LF per ordered row", "shards": shards,
                "group_count": db.execute("SELECT COUNT(DISTINCT o.group_id) FROM frames f JOIN objects o "
                    "ON f.object_index=o.object_index WHERE f.disposition='eligible' AND o.role=?", (role,)).fetchone()[0]}
        def provenance_rows(where):
            query = db.execute("SELECT f.occurrence_id,f.canonical_id,f.object_index,f.original_time_index,"
                "f.disposition,f.qc_status,f.reasons FROM frames f WHERE " + where + " ORDER BY f.frame_number")
            for occurrence, sid, oi, index, disposition, qc, reasons in query:
                obj = objects[oi]
                yield {"occurrence_id": occurrence, "sample_id": sid, "object_id": obj["object_id"],
                    "original_time_index": index, "disposition": disposition, "qc_status": qc,
                    "reasons": json.loads(reasons), "source_sha256": obj["sha256"],
                    "group_id": obj["group_id"], "role": obj["role"]}
        alias_ref = _write_jsonl(out / "ALIASES.jsonl", provenance_rows("disposition='alias'"), checked)
        excluded_ref = _write_jsonl(out / "EXCLUSIONS.jsonl", provenance_rows("disposition NOT IN ('eligible','alias')"), checked)
        adjustment_ref = _write_jsonl(out / "ROLE_ADJUSTMENTS.jsonl", adjustments, checked)
        conflict_ref = _write_jsonl(out / "SEMANTIC_CONFLICTS.jsonl",
            (dict(zip(("first_object_index", "first_time_index", "second_object_index", "second_time_index",
                       "numeric_sha256", "first_semantics", "second_semantics"), row))
             for row in db.execute("SELECT * FROM semantic_conflicts")), checked)
        group_ref = _write_json(out / "COMPONENTS.json", {"groups": groups, "spanning_witnesses": union.witnesses,
            "whole_HDF_is_minimum_isolation_unit": True, "quantum_native_numeric": 1e-7,
            "near_neighbor_search": "not_performed", "all_near_duplicates_detected": False,
            "statistical_independence_verified": False, "fingerprint_matches": dict(counts["fingerprint_matches"]),
            "role_priority": ["test", "validation", "train"], "new_components_seed": 20260908})
        need(sum(v["record_count"] for v in roles.values()) == counts["dispositions"]["eligible"], "canonical role accounting differs")
        need(sum(counts["dispositions"].values()) == sum(o["time_count"] for o in objects), "original time accounting differs")
        for obj in objects:
            need(tuple(obj["source_stat_identity"]) == _identity(_path(obj["local_source_path"]).lstat()),
                 "raw input changed before publication")
        for ref in input_manifest["parents"]:
            read_json(ref)
        checked(); db.close(); db = None
        (out / "FRAMES.sqlite").chmod(0o444)
        sqlite_ref = reference(out / "FRAMES.sqlite")
        totals = {"objects": len(objects), "raw_frames": sum(o["time_count"] for o in objects),
            "canonical_records": counts["dispositions"]["eligible"], "duplicate_aliases": counts["dispositions"]["alias"],
            "fixture_frames": counts["dispositions"]["fixture"], "audit_only_frames": counts["dispositions"]["audit_only"],
            "qc_excluded_frames": counts["dispositions"]["excluded"], "semantic_conflicts": counts["semantic_conflicts"],
            "reason_counts": dict(counts["reasons"]), "by_role": {k: {f: v[f] for f in ("record_count", "group_count")} for k, v in roles.items()}}
        manifest = {"schema": "rdsbench.unified-sim-manifest.v1", "release": RELEASE, "status": "pass",
            "input_manifest_reference": input_ref, "parents": input_manifest["parents"], "objects": objects,
            "roles": roles, "counts": totals, "frames_database_reference": sqlite_ref,
            "components_reference": group_ref, "aliases_reference": alias_ref, "exclusions_reference": excluded_ref,
            "role_adjustments_reference": adjustment_ref, "semantic_conflicts_reference": conflict_ref,
            "all_valid_frames_selected": True, "frame_cap": None, "aliases_have_zero_denominator_weight": True,
            "group_key": "whole_HDF_union_duplicate_or_known_related_component", "development_exposure": "retrospective",
            "qc_policy": "five_native_inputs_and_full_native_reference_finite; abs(psi_boundary-psi_axis)>1e-12; increasing_RZ",
            "numeric_QC_and_roles_complete": True, "physical_mapping_qualified_here": False,
            "normalizer_fitted": False, "training_started": False, "raw_modified": False,
            "elapsed_seconds": time.monotonic() - started}
        manifest["population_id"] = digest({"release": RELEASE, "input": input_ref["sha256"],
            "role_ids": {k: v["ordered_sample_ids_sha256"] for k, v in roles.items()},
            "components": group_ref["sha256"]})
        checked(); result_ref = _write_json(out / "MANIFEST.json", manifest)
        return {"status": "pass", "manifest_reference": result_ref, "population_id": manifest["population_id"], "counts": totals}
    except BaseException as error:
        if db is not None:
            db.commit(); db.close()
        _write_json(out / "FAILURE.json", {"status": "fail", "reason": type(error).__name__ + ": " + str(error)[:2000],
            "closed_objects": len(objects), "raw_modified": False, "partial_output_not_publishable": True})
        raise
