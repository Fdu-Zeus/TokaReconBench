"""Whole-shot REAL and MAST roles expanded to every admitted native frame.

MAST reuses its already exhaustive, authenticated per-frame QC. REAL's earlier
32-frame QC is only a subset witness, so REAL performs a new streaming numeric
pass. Neither source is split again, and no model scores enter these catalogs.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import h5py
import numpy as np

from rdsbench.unified.intake import (_identity, _path, _write_json, _write_jsonl,
    canonical, digest, need, read_json, reference, verified_file)


def _relocated(ref, paths):
    result = dict(ref)
    if paths and ref["path"] in paths:
        result["path"] = str(_path(paths[ref["path"]]))
    return result


class _Catalog:
    def __init__(self, output_dir, family, check, shard_records):
        self.out = _path(output_dir)
        need(not self.out.exists() and self.out.parent.is_dir(), "new catalog output required")
        need(type(shard_records) is int and 1 <= shard_records <= 10000, "bounded output shards required")
        self.out.mkdir(); (self.out / "records").mkdir()
        self.family, self.check, self.shard_records = family, check, shard_records
        self.db = sqlite3.connect(self.out / "RECORDS.sqlite")
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA cache_size=-32768")
        self.db.execute("CREATE TABLE records(ordinal INTEGER PRIMARY KEY, sample_id TEXT UNIQUE, group_id TEXT, role TEXT, object_id TEXT, metadata TEXT)")
        self.db.execute("CREATE TABLE qc(object_id TEXT, original_time_index INTEGER, status TEXT, reasons TEXT, PRIMARY KEY(object_id,original_time_index)) WITHOUT ROWID")
        self.db.execute("CREATE INDEX role_records ON records(role,ordinal)")
        self.objects = {}; self.buffers = {}; self.roles = {}; self.ids = {}; self.groups = {}
        self.exclusions = []; self.closed = False

    def add_object(self, obj):
        need(obj["object_id"] not in self.objects, "duplicate object identity")
        self.objects[obj["object_id"]] = obj

    def qc(self, oid, index, reasons):
        self.db.execute("INSERT INTO qc VALUES(?,?,?,?)", (oid, index, "PASS" if not reasons else "EXCLUDED", canonical(reasons).decode()))

    def add(self, row):
        self.check()
        need(row["object_id"] in self.objects, "record lacks source object")
        obj = self.objects[row["object_id"]]
        need(row["role"] == obj["role"] and row["group_id"] == obj["shot_id"], "record changes frozen shot role")
        role = row["role"]
        if role not in self.roles:
            self.roles[role] = {"record_count": 0, "shards": []}
            self.ids[role] = hashlib.sha256(); self.buffers[role] = []; self.groups[role] = set()
        self.db.execute("INSERT INTO records(sample_id,group_id,role,object_id,metadata) VALUES(?,?,?,?,?)",
            (row["sample_id"], row["group_id"], role, row["object_id"], canonical(row).decode()))
        self.roles[role]["record_count"] += 1; self.groups[role].add(row["group_id"])
        self.ids[role].update(row["sample_id"].encode() + b"\n")
        self.buffers[role].append(row)
        if len(self.buffers[role]) == self.shard_records:
            self._flush(role)

    def _flush(self, role):
        if not self.buffers[role]: return
        shards = self.roles[role]["shards"]
        shards.append(_write_jsonl(self.out / "records" / f"{role}-{len(shards):05d}.jsonl", self.buffers[role], self.check))
        self.buffers[role] = []

    def finish(self, parents, counts, **extra):
        for role, row in self.roles.items():
            self._flush(role)
            row.update(group_count=len(self.groups[role]), ordered_sample_ids_sha256=self.ids[role].hexdigest(),
                       id_digest_encoding="UTF8(sample_id) plus LF per ordered row")
        self.db.commit(); self.db.close(); self.closed = True
        (self.out / "RECORDS.sqlite").chmod(0o444)
        excluded_ref = _write_jsonl(self.out / "EXCLUDED_SHOTS.jsonl", self.exclusions, self.check)
        manifest = {"schema": "rdsbench.unified-shot-frame-catalog.v1", "status": "pass", "family": self.family,
            "parents": parents, "objects": list(self.objects.values()), "roles": self.roles, "counts": counts,
            "records_database_reference": reference(self.out / "RECORDS.sqlite"), "excluded_shots_reference": excluded_ref,
            "per_shot_cap": None, "all_QC_eligible_frames_selected": True, "role_changes": 0,
            "independent_unit": "shot", "normalizer_fitted": False, "training_started": False,
            "raw_modified": False, "historical_results_relabelled": False, **extra}
        manifest["population_id"] = digest({"family": self.family, "parents": parents,
            "roles": {k: v["ordered_sample_ids_sha256"] for k, v in self.roles.items()}, "counts": counts})
        ref = _write_json(self.out / "MANIFEST.json", manifest)
        return {"status": "pass", "manifest_reference": ref, "population_id": manifest["population_id"], "counts": counts}

    def fail(self, error):
        if not self.closed:
            self.db.commit(); self.db.close(); self.closed = True
        _write_json(self.out / "FAILURE.json", {"status": "fail", "reason": type(error).__name__ + ": " + str(error)[:2000],
            "partial_output_not_publishable": True, "raw_modified": False})


class ShotIndex:
    """Same bounded metadata interface as SimIndex for REAL/MAST providers."""
    def __init__(self, manifest_ref, *, database_path=None):
        self.manifest = read_json(manifest_ref)
        need(self.manifest.get("schema") == "rdsbench.unified-shot-frame-catalog.v1" and self.manifest.get("status") == "pass",
             "completed all-frame shot catalog required")
        ref = dict(self.manifest["records_database_reference"])
        if database_path is not None: ref["path"] = str(_path(database_path))
        with verified_file(ref, max_bytes=64 * 1024 ** 3): pass
        self.db = sqlite3.connect(_path(ref["path"]).as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.execute("PRAGMA query_only=ON")
        self.objects = {r["object_id"]: r for r in self.manifest["objects"]}
        self.release_id = self.manifest["population_id"]

    def iter_records(self, role):
        need(role in ("train", "validation", "test"), "invalid role")
        for value, in self.db.execute("SELECT metadata FROM records WHERE role=? ORDER BY ordinal", (role,)):
            yield json.loads(value)

    def iter_record_refs(self, role):
        need(role in ("train", "validation", "test"), "invalid role")
        for sid, group in self.db.execute("SELECT sample_id,group_id FROM records WHERE role=? ORDER BY ordinal", (role,)):
            yield {"sample_id": sid, "group_id": group}

    def get_records(self, sample_ids):
        need(isinstance(sample_ids, (list, tuple)) and len(sample_ids) <= 32, "at most 32 requested IDs")
        result = []
        for sid in sample_ids:
            row = self.db.execute("SELECT metadata FROM records WHERE sample_id=?", (sid,)).fetchone()
            need(row is not None, "record absent or excluded: " + str(sid))
            result.append(json.loads(row[0]))
        return result

    def close(self): self.db.close()
    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def freeze_mast_allframes(frame_population_ref, output_dir, *, raw_root=None,
                          relocated_references=None, check=None, shard_records=10000):
    """Materialize exhaustive existing QC; preserve MAST source shot roles.

    This is metadata-only and does not replace the later local-raw admission.
    Every QC part and its closed TAR receipt is authenticated. No incomplete
    population can be turned into a completed catalog by dropping failed TARs.
    """
    check = check or (lambda: None)
    parent = read_json(frame_population_ref)
    need(parent.get("schema") == "rdsbench.t4-mast-frame-population.v1" and parent.get("status") == "pass" and
         not parent.get("failed_tars"), "complete closed MAST frame QC required")
    need(parent["frame_population_id"] == digest({k: v for k, v in parent.items() if k != "frame_population_id"}),
         "MAST population content digest differs")
    output = _Catalog(output_dir, "MAST", check, shard_records)
    observed_shots = Counter(); observed_frames = Counter(); seen_shots = set(); seen_tars = set(); exclusions = Counter()
    try:
        for part in parent["parts"]:
            check(); ref = _relocated(part["reference"], relocated_references); data = read_json(ref)
            relative = data["relative_path"]
            need(data["schema"] == "rdsbench.t4-mast-tar-qc.v1" and data["status"] == part["status"] == "pass" and
                 relative == part["relative_path"] and relative not in seen_tars, "MAST part identity/status differs")
            seen_tars.add(relative); receipt = data["source_receipt"]
            need(receipt["status"] == "pass" and receipt["full_source_sha256_verified"] is True and
                 receipt["source_identity_before_after_verified"] is True and receipt["all_started_requests_completed"] is True,
                 "MAST native TAR source session did not close")
            for row in data["shots"]:
                check(); role = row["role"].removeprefix("source_"); shot = str(row["shot_id"])
                need(role in ("train", "validation") and shot not in seen_shots and row["source_sha256"] == data["source_sha256"],
                     "MAST shot repeated or source role/identity changed")
                seen_shots.add(shot); observed_shots[row["role"]] += 1
                indices = row.get("eligible_indices", [])
                need(indices == sorted(set(indices)) and all(type(i) is int and 0 <= i < row["native_time_count"] for i in indices),
                     "MAST eligible original indices differ")
                obj = {"object_id": row["object_id"], "shot_id": shot, "role": role, "historical_role": row["role"],
                    "parent_sample_id": row["sample_id"], "source_sha256": row["source_sha256"],
                    "member_sha256": row["member_sha256"], "tar_member": row["tar_member"], "relative_path": relative,
                    "native_time_count": row["native_time_count"], "qc_reference": ref,
                    "descriptor_reference": _relocated(data["descriptor_reference"], relocated_references),
                    "local_source_path": str(_path(raw_root) / relative) if raw_root is not None else None,
                    "mapping_sha256": row.get("mapping_sha256"), "inventory_sha256": row.get("inventory_sha256"),
                    "eligible_frame_count": len(indices), "target_kind": "reference_reconstruction"}
                output.add_object(obj)
                if not indices:
                    need(row.get("status") == "excluded" and row.get("reason"), "empty MAST shot needs explicit exclusion")
                    output.exclusions.append({"object_id": obj["object_id"], "shot_id": shot, "role": role, "reason": row["reason"]})
                    exclusions[role] += 1; continue
                need(row["status"] == "usable" and row["time_count"] == row["native_time_count"] and
                     len(row["frame_qc"]) == row["time_count"], "MAST QC does not cover every native frame")
                columns = row["frame_qc_columns"]
                expected = ["original_eq_index", "vessel_reference_finite_count", "finite_coils", "valid_sensors",
                            "magnetics_original_index", "pf_original_index", "refusal_reasons"]
                need(columns == expected, "MAST native QC column contract changed")
                actual = []
                for index, evidence in enumerate(row["frame_qc"]):
                    need(len(evidence) == len(columns) and evidence[0] == index, "MAST QC skipped/reordered native frame")
                    reasons = evidence[-1]; output.qc(obj["object_id"], index, reasons)
                    if not reasons:
                        need(evidence[1] == row["vessel_count"] and evidence[2] == 11 and evidence[3] > 0 and
                             type(evidence[4]) is int and type(evidence[5]) is int, "MAST passing QC has invalid support/alignment")
                        actual.append(index)
                        output.add({"sample_id": f"tokamark-v1:shot:{shot}:time-index:{index}", "group_id": shot,
                            "role": role, "object_id": obj["object_id"], "shot_record_id": row["sample_id"],
                            "original_time_index": index, "magnetics_original_index": evidence[4],
                            "pf_original_index": evidence[5], "source_sha256": row["source_sha256"],
                            "member_sha256": row["member_sha256"]})
                need(actual == indices and set(row["selected_indices"]) <= set(actual), "MAST full QC/eligible/old-subset join differs")
                observed_frames[row["role"]] += len(indices)
            output.db.commit()
        for role in ("source_train", "source_validation"):
            need(observed_shots[role] == parent["counts"][role]["original_shots"] and
                 observed_frames[role] == parent["counts"][role]["eligible_frames"], "MAST population denominator changed")
        return output.finish([frame_population_ref], {"original_shots": dict(observed_shots),
            "eligible_frames": dict(observed_frames), "excluded_shots": dict(exclusions), "TARs": len(seen_tars)},
            source_numeric_QC_reused=True, native_QC_policy=parent["policy"], source_raw_verified_here=False,
            local_raw_admission_still_required=True, full_source_roles_inherited=True)
    except BaseException as error:
        output.fail(error); raise


def _real_sources(train, test, population, prior_qc):
    need(population.get("schema") == "self-contained-t25.real-split-population.v1" and population.get("status") == "pass",
         "frozen REAL object population required")
    need(prior_qc.get("schema") == "rdsbench.t4-native-frame-qc.v1" and prior_qc.get("status") == "pass",
         "previous REAL native QC required")
    objects = {str(o["shot_id"]): o for o in population["objects"]}
    old = {r["parent_sample_id"]: r for r in prior_qc["rows"]}
    need(len(objects) == len(population["objects"]) and len(old) == len(prior_qc["rows"]), "duplicate REAL object/QC identity")
    shots = []; seen = set(); sha_roles = {}; old_test = set()
    for role, split in (("train", train), ("test", test)):
        need(split.get("schema_version") == "rdsbench.grouped-split-manifest.v1" and split.get("formal") is True,
             "frozen qualified REAL shot split required")
        for record in split["records"]:
            shot = str(record["independent_id"]); sid = record["sample_id"]
            need(shot not in seen and record["independent_unit"] == "shot" and record["time_index"] is None and
                 record["split"] == role, "REAL shot crosses roles or changed isolation")
            seen.add(shot); obj = objects[shot]; old_row = old[sid]
            need(record["raw_source_sha256"] == obj["source_sha256"] == old_row["raw_source_sha256"] and
                 old_row["split"] == role and old_row["shot_scalar_matches"] is True and
                 obj["relative_path"] == "data/" + shot + ".h5", "REAL source/split/QC identity join differs")
            sha = obj["source_sha256"]
            need(sha not in sha_roles or sha_roles[sha] == role, "known REAL raw duplicate crosses roles")
            sha_roles[sha] = role
            indices = old_row["native_qc_pass_indices"]
            need(indices == sorted(set(indices)) and all(type(i) is int and 0 <= i < obj["native_time_count"] for i in indices),
                 "previous REAL native indices invalid")
            if role == "test":
                old_test.update(f"exl50u-real-v58:shot:{shot}:time_index:{i}" for i in indices)
            shots.append({**obj, "shot_id": shot, "parent_sample_id": sid, "role": role, "legacy_indices": indices})
    need(set(old) == {s["parent_sample_id"] for s in shots}, "REAL split does not cover prior QC shots")
    unassigned = [o for s, o in objects.items() if s not in seen]
    need(all(o["native_time_count"] == 0 and not o["required_core_fields_present"] for o in unassigned),
         "unassigned usable REAL shot cannot be silently dropped")
    return shots, old_test, unassigned


def _real_qc_rows(hdf, obj, mapping, check):
    """Read original ZR labels and actual Common values, one frame at a time."""
    from rdsbench.data.ref_manifest import _dataset, _units
    from rdsbench.adapters.t4_native import _inside_and_distance
    n = obj["native_time_count"]
    need(type(n) is int and 0 < n <= 10000, "bounded nonempty REAL time axis required")
    names = ("shot", "time", "R", "Z", "chns/CS", "chns/PF", "chns/flux", "chns/mpt", "chns/mpn",
             "inv_result/psi", "inv_result/psi_a", "inv_result/psi_b")
    ds = {key: _dataset(hdf, key) for key in names}
    need(ds["shot"].shape == () and str(int(ds["shot"][()])) == obj["shot_id"], "REAL native shot differs")
    fixed = {"time": (n,), "R": (129,), "Z": (129,), "chns/CS": (n,), "chns/PF": (n, 14),
             "chns/flux": (n, 47), "inv_result/psi": (n, 129, 129), "inv_result/psi_a": (n,), "inv_result/psi_b": (n,)}
    need(all(ds[k].shape == shape for k, shape in fixed.items()), "REAL native fixed shapes differ")
    widths = (ds["chns/mpt"].shape, ds["chns/mpn"].shape)
    need(widths in (((n, 52), (n, 48)), ((n, 84), (n, 80))), "REAL inventory is not an accepted pre/post-upgrade pair")
    expected_units = {"chns/CS": "A", "chns/PF": "A", "chns/flux": "Wb/rad", "chns/mpt": "T", "chns/mpn": "T",
                      "inv_result/psi": "Wb/rad", "inv_result/psi_a": "Wb/rad", "inv_result/psi_b": "Wb/rad"}
    for key, unit in expected_units.items():
        need(_units(ds[key]) in ("", unit), "REAL raw units contradict accepted owner binding")
    r, z = (np.asarray(ds[k][()], dtype=np.float64) for k in ("R", "Z"))
    need(np.isfinite(r).all() and np.isfinite(z).all() and (np.diff(r) > 0).all() and (np.diff(z) > 0).all(),
         "REAL physical grid invalid")
    wall = tuple(tuple(p) for p in mapping["wall_rz"])
    vessel = np.asarray([_inside_and_distance(float(rv), float(zv), wall)[0] for zv in z for rv in r], dtype=bool).reshape(129, 129)
    need(vessel.any(), "REAL vessel support empty")
    consumed = []
    for entry in (*mapping["sensors"], *mapping["coils"]):
        key, index = entry["dataset"], entry["index"]
        need(key in ("chns/CS", "chns/PF", "chns/flux", "chns/mpt", "chns/mpn"), "unapproved REAL input field")
        need((key == "chns/CS" and index in (0, None)) or
             (type(index) is int and 0 <= index < ds[key].shape[1]), "Common mapping exceeds REAL installed inventory")
        consumed.append((key, index))
    # Small diagnostics are loaded once, whereas the large field remains streamed.
    arrays = {k: np.asarray(ds[k][()], dtype=np.float64) for k in {x[0] for x in consumed}}
    times = np.asarray(ds["time"][()], dtype=np.float64)
    pa = np.asarray(ds["inv_result/psi_a"][()], dtype=np.float64)
    pb = np.asarray(ds["inv_result/psi_b"][()], dtype=np.float64)
    for index in range(n):
        check(); reasons = []
        y = np.asarray(ds["inv_result/psi"][index], dtype=np.float64)
        mask = vessel & np.isfinite(y)
        if not mask.any(): reasons.append("empty_finite_reference_mask")
        if not (math.isfinite(pa[index]) and math.isfinite(pb[index]) and
                math.isfinite(pb[index] - pa[index]) and abs(pb[index] - pa[index]) > 1e-12):
            reasons.append("invalid_reference_axis_boundary_amplitude")
        if not math.isfinite(times[index]): reasons.append("nonfinite_native_time")
        if any(not math.isfinite(float(arrays[key][index] if key == "chns/CS" else arrays[key][index, col])) for key, col in consumed):
            reasons.append("nonfinite_consumed_Common_input")
        yield index, reasons, {"time_raw": float(times[index]) if math.isfinite(times[index]) else None,
            "psi_axis": float(pa[index]) if math.isfinite(pa[index]) else None,
            "psi_boundary": float(pb[index]) if math.isfinite(pb[index]) else None,
            "finite_reference_points": int(mask.sum()), "native_vessel_points": int(vessel.sum()),
            "native_mpt_count": widths[0][1], "native_mpn_count": widths[1][1]}


def freeze_real_allframes(train_split_ref, test_split_ref, population_ref, prior_qc_ref,
                         mapping_ref, raw_root, output_dir, *, check=None, shard_records=10000,
                         expected_test_shots=278, expected_legacy_test_frames=8896):
    """QC every native frame, retaining the exact existing REAL test shot IDs."""
    from rdsbench.adapters.ref_exl import load_mapping
    check = check or (lambda: None)
    parents = [train_split_ref, test_split_ref, population_ref, prior_qc_ref, mapping_ref]
    train, test, population, qc = (read_json(r) for r in parents[:4])
    mapping = load_mapping(mapping_ref)
    need(mapping["axis_scope_by_source"]["exl_real"]["native"] == ["time", "Z", "R"] and
         mapping["real_inventory_compatibility"]["status"] == "compatible_with_owner_confirmed_old_prefix",
         "accepted REAL native ZR/Common mapping required")
    shots, legacy_test, unassigned = _real_sources(train, test, population, qc)
    need(sum(s["role"] == "test" for s in shots) == expected_test_shots and len(legacy_test) == expected_legacy_test_frames,
         "original REAL test denominator changed")
    root = _path(raw_root); output = _Catalog(output_dir, "EXL_REAL", check, shard_records)
    raw_count = 0; passed = Counter(); rejected = Counter(); reasons = Counter(); source_identities = []
    try:
        for obj in shots:
            check(); path = root / obj["relative_path"]
            need(path.is_relative_to(root), "REAL raw path escaped root")
            obj = dict(obj, local_source_path=str(path), mapping_reference=mapping_ref,
                       target_kind="reference_reconstruction", eligible_frame_count=0)
            output.add_object(obj)
            ref = {"path": str(path), "bytes": obj["source_bytes"], "sha256": obj["source_sha256"]}
            with verified_file(ref, check, max_bytes=1024 ** 3) as (stream, identity):
                with h5py.File(stream, "r", rdcc_nbytes=8 * 1024 ** 2) as hdf:
                    for index, why, detail in _real_qc_rows(hdf, obj, mapping, check):
                        raw_count += 1; output.qc(obj["object_id"], index, why)
                        sid = f"exl50u-real-v58:shot:{obj['shot_id']}:time_index:{index}"
                        if why:
                            reasons.update(why); rejected[obj["role"]] += 1
                            need(sid not in legacy_test, "old REAL test ID failed current common QC; retain failure and resolve before publication: " + sid)
                            continue
                        legacy_test.discard(sid)
                        obj["eligible_frame_count"] += 1; passed[obj["role"]] += 1
                        output.add({"sample_id": sid, "object_id": obj["object_id"], "group_id": obj["shot_id"],
                            "role": obj["role"], "shot_record_id": obj["parent_sample_id"], "original_time_index": index,
                            "source_sha256": obj["source_sha256"], **detail})
            source_identities.append((path, identity))
            if not obj["eligible_frame_count"]:
                output.exclusions.append({"object_id": obj["object_id"], "shot_id": obj["shot_id"],
                    "role": obj["role"], "reason": "no_QC_eligible_native_frames"})
            output.db.commit()
        need(not legacy_test, "old REAL test IDs are missing from the full-frame population")
        need(raw_count == sum(s["native_time_count"] for s in shots), "REAL full native denominator changed")
        for path, identity in source_identities:
            need(_identity(path.lstat()) == identity, "REAL raw changed before publication")
        output.exclusions.extend({"object_id": o["object_id"], "shot_id": str(o["shot_id"]), "role": None,
            "reason": "original_empty_object_no_native_frames", "source_sha256": o["source_sha256"]} for o in unassigned)
        return output.finish(parents, {"original_shots": dict(Counter(s["role"] for s in shots)),
            "structurally_excluded_objects": len(unassigned), "raw_frames": raw_count, "eligible_frames": dict(passed),
            "QC_excluded_frames": dict(rejected), "QC_reason_counts": dict(reasons)},
            native_reference_axes=["Z", "R"], reference_mask="static_vessel_intersect_finite_reference",
            legacy_test_frames=expected_legacy_test_frames, legacy_test_ids_are_subset=True,
            legacy_test_shots=expected_test_shots, source_raw_verified_here=True,
            input_scope="accepted Common sensors/coils; native pre/post-upgrade inventory retained")
    except BaseException as error:
        output.fail(error); raise
