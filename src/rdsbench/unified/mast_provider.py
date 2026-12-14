"""Authenticated native MAST core cache and bounded random frame provider.

The first cache build uses the existing closed TAR/member/chunk reader. Later
epochs consume unchanged local native cores, not 565 GB of repeated TAR hashes
or a capped/pre-rendered GeoField population. Original raw backups remain a
required local dependency and their verified stat bindings are checked.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
import types

import numpy as np

from rdsbench.adapters import t4_mast_source as bridge
from rdsbench.adapters.t4_mast_population import _check_descriptor
from rdsbench.adapters.t4_native import adapt_core
from tokareconbench.common.types import PhysicalFrame as T5PhysicalFrame
from rdsbench.unified.intake import _path, _write_json, canonical, digest, need, read_json, reference
from rdsbench.unified.io import file_reference, stat_identity

PSI = "equilibrium/psi"


class _ClosedReceiptMemo:
    """Remember accepted immutable receipt identities, not their large JSON trees."""
    def __init__(self, maxsize=128):
        self.maxsize, self.accepted = maxsize, OrderedDict()

    def check(self, ref):
        path = _path(ref["path"])
        info = path.stat()
        identity = (*stat_identity(info), info.st_mode, info.st_nlink)
        key = (str(path), ref["bytes"], ref["sha256"])
        if self.accepted.get(key) == identity:
            self.accepted.move_to_end(key)
            return
        receipt = read_json(ref)
        need(receipt["status"] == "pass" and receipt["full_source_sha256_verified"] and
             receipt["all_started_requests_completed"], "native core has no closed original-source receipt")
        after = path.stat()
        need(identity == (*stat_identity(after), after.st_mode, after.st_nlink),
             "closed original-source receipt changed during validation")
        if info.st_mode & 0o222:
            return  # Mutable inputs keep the original full validation on every read.
        self.accepted[key] = identity
        self.accepted.move_to_end(key)
        while len(self.accepted) > self.maxsize:
            self.accepted.popitem(last=False)

    def clear(self):
        self.accepted.clear()


class _WallPointMemo:
    """Exact wall-point memo without rehashing every vertex at every pixel.

    adapt_core builds one wall tuple per frame and reuses that object across
    its grid. Recognize the tuple once, then use a small integer in the point
    cache. The original scalar geometry function still computes every miss.
    """
    def __init__(self, function, maxsize=262144, max_walls=32):
        self.function, self.max_walls = function, max_walls
        self.walls, self.tokens = OrderedDict(), {}
        self.last_wall, self.last_token, self.next_token = None, None, 0
        self.points = lru_cache(maxsize=maxsize)(self._point)

    def _point(self, r, z, token):
        return self.function(r, z, self.tokens[token])

    def __call__(self, r, z, wall):
        if wall is not self.last_wall:
            token = self.walls.get(wall)
            if token is None:
                token = self.next_token
                self.next_token += 1
                self.walls[wall] = token
                self.tokens[token] = wall
                if len(self.walls) > self.max_walls:
                    _, expired = self.walls.popitem(last=False)
                    self.tokens.pop(expired)
            else:
                self.walls.move_to_end(wall)
            self.last_wall, self.last_token = wall, token
        return self.points(r, z, self.last_token)

    def cache_info(self):
        return self.points.cache_info()

    def cache_clear(self):
        self.points.cache_clear()
        self.walls.clear()
        self.tokens.clear()
        self.last_wall = self.last_token = None


def _groups(catalog):
    groups = defaultdict(list)
    for obj in catalog.objects.values():
        groups[obj["relative_path"]].append(obj)
    return {name: sorted(rows, key=lambda r: int(r["shot_id"])) for name, rows in sorted(groups.items())}


def _native_dtype_array(value):
    """F64 avoids a full-shot F32->F64 copy inside each adapt_core call."""
    array = np.asarray(value)
    need(array.dtype.kind in "fiuSU" and not array.dtype.hasobject, "unsupported native cache array")
    converted = np.ascontiguousarray(array, dtype=np.float64) if array.dtype.kind in "fiu" else np.ascontiguousarray(array)
    restored = np.asarray(converted, dtype=array.dtype)
    need(restored.tobytes(order="C") == array.tobytes(order="C"), "native numeric promotion is not lossless")
    return converted


def _save_core(directory, shot):
    directory.mkdir()
    metadata = {}; small = {}; total = 0
    for name in bridge.CORE:
        native = np.asarray(shot.arrays[name])
        expected = shot.inventory["fields"][name]["native_bytes_sha256"]
        need(hashlib.sha256(native.tobytes()).hexdigest() == expected, "decoded core differs from native inventory hash")
        value = _native_dtype_array(native)
        metadata[name] = {"native_dtype": native.dtype.str, "stored_dtype": value.dtype.str,
            "shape": list(value.shape), "native_numeric_sha256": expected,
            "stored_numeric_sha256": hashlib.sha256(value.tobytes()).hexdigest(), "stored_bytes": value.nbytes}
        total += value.nbytes
        if name == PSI:
            with (directory / "psi.npy").open("xb") as f:
                np.save(f, value, allow_pickle=False); f.flush(); os.fsync(f.fileno())
            (directory / "psi.npy").chmod(0o444)
        else:
            small[name] = value
    need(total <= 256 * 1024 ** 2, "native core cache exceeds bounded per-shot scope")
    with (directory / "core.npz").open("xb") as f:
        np.savez(f, **small); f.flush(); os.fsync(f.fileno())
    (directory / "core.npz").chmod(0o444)
    return {"arrays": metadata, "psi_reference": reference(directory / "psi.npy"),
        "small_core_reference": reference(directory / "core.npz"), "stored_array_bytes": total}


def freeze_mast_core_cache(catalog, reader, mapping_factory, output_dir, *, raw_root,
                           check=None, progress=None, verify_core=None, max_cache_bytes=512 * 1024 ** 3):
    """One authenticated pass per used TAR; seal a new reusable native cache.

    ``reader`` and ``mapping_factory`` come from the existing pinned
    t4_prepare_population bootstrap. This function does not replace that
    bootstrap or fabricate original ZIP/chunk descriptors.
    """
    check = check or reader.check
    need(catalog.manifest["family"] == "MAST", "MAST all-frame shot catalog required")
    out, root = _path(output_dir), _path(raw_root)
    need(not out.exists() and out.parent.is_dir() and type(max_cache_bytes) is int and max_cache_bytes > 0,
         "new bounded native cache output required")
    out.mkdir(); (out / "shots").mkdir(); (out / "receipts").mkdir()
    entries = {}; tars = {}; used = 0; started = time.monotonic()
    try:
        for relative, objects in _groups(catalog).items():
            check(); raw_path = root / relative
            need(raw_path.is_relative_to(root), "MAST raw path escape")
            before = stat_identity(raw_path.stat())
            descriptor_refs = {o["descriptor_reference"]["sha256"]: o["descriptor_reference"] for o in objects}
            need(len(descriptor_refs) == 1, "one TAR has incompatible descriptor references")
            descriptors = read_json(next(iter(descriptor_refs.values())))
            pending = []
            with reader.open_tar(relative, objects[0]["source_sha256"]) as tar:
                for obj in objects:
                    check(); oid = obj["object_id"]
                    if not obj["eligible_frame_count"]:
                        continue
                    row = {**obj, "sample_id": obj["parent_sample_id"], "role": obj["historical_role"]}
                    descriptor = _check_descriptor(row, descriptors["members"][row["sample_id"]])
                    # A fresh facade bounds per-facade bookkeeping while the
                    # authenticated native source/FD/receipt remains one session.
                    facade = bridge.MastTar(tar.source, check)
                    with facade.open_shot(descriptor, obj["shot_id"], obj["historical_role"], mapping_factory) as shot:
                        need(bridge.digest(shot.inventory) == obj["inventory_sha256"] and
                             bridge.digest(shot.mapping) == obj["mapping_sha256"], "MAST actual inventory/mapping changed since exhaustive QC")
                        folder = out / "shots" / digest(oid)
                        payload = _save_core(folder, shot)
                        used += payload["psi_reference"]["bytes"] + payload["small_core_reference"]["bytes"]
                        need(used < max_cache_bytes, "native core cache disk budget exceeded")
                        meta = {"schema": "rdsbench.unified-mast-native-core.v1", "object_id": oid,
                            "shot_id": obj["shot_id"], "role": obj["role"], "inventory": shot.inventory,
                            "mapping": shot.mapping, "inventory_sha256": bridge.digest(shot.inventory),
                            "mapping_sha256": bridge.digest(shot.mapping), "member_sha256": obj["member_sha256"],
                            "tar_source_sha256": obj["source_sha256"], "relative_path": relative,
                            "original_core_dtype_recoverable": True, "normalizer_applied": False,
                            "geometry_view_materialized": False, **payload}
                        ref = _write_json(folder / "CORE.json", meta); used += ref["bytes"]
                        if verify_core:
                            verify_core(obj, shot, meta)
                        pending.append((oid, ref))
            receipt = tar.receipt
            need(receipt["status"] == "pass" and receipt["full_source_sha256_verified"] and
                 receipt["source_identity_before_after_verified"] and receipt["all_started_requests_completed"],
                 "MAST native core session did not close")
            need(stat_identity(raw_path.stat()) == before, "MAST raw changed while native cache was built")
            receipt_ref = _write_json(out / "receipts" / (Path(relative).stem + ".json"), receipt)
            used += receipt_ref["bytes"]
            tars[relative] = {"relative_path": relative, "local_source_path": str(raw_path),
                "source_sha256": objects[0]["source_sha256"], "source_bytes": raw_path.stat().st_size,
                "stat_identity": list(before), "closed_native_receipt": receipt_ref}
            for oid, ref in pending:
                entries[oid] = {"reference": ref, "relative_path": relative, "closed_native_receipt": receipt_ref}
            if progress:
                progress({"event": "unified_mast_native_tar_cached", "relative_path": relative,
                    "closed_shots": len(entries), "cache_bytes": used, "elapsed_seconds": time.monotonic() - started})
        need(set(entries) == {o["object_id"] for o in catalog.objects.values() if o["eligible_frame_count"]},
             "MAST native cache omitted a usable whole shot")
        for info in tars.values():
            need(stat_identity(Path(info["local_source_path"]).stat()) == tuple(info["stat_identity"]),
                 "MAST raw changed before native cache publication")
        manifest = {"schema": "rdsbench.unified-mast-native-cache.v1", "status": "pass",
            "catalog_population_id": catalog.release_id, "objects": entries, "tars": tars,
            "cache_root": str(out),
            "cache_bytes": used, "max_cache_bytes": max_cache_bytes, "raw_modified": False,
            "source_dtype_losslessly_promoted_for_repeated_reads": True, "frame_cap": None,
            "source_complete_before_publication": True, "normalizer_fitted": False, "training_started": False}
        manifest["native_cache_id"] = digest(manifest)
        ref = _write_json(out / "MANIFEST.json", manifest)
        return {"status": "pass", "manifest_reference": ref, "native_cache_id": manifest["native_cache_id"],
                "cached_shots": len(entries), "cache_bytes": used}
    except BaseException as error:
        _write_json(out / "FAILURE.json", {"status": "fail", "reason": type(error).__name__ + ": " + str(error)[:2000],
            "raw_modified": False, "partial_cache_not_publishable": True})
        raise


def bind_mast_raw_replica(cache_reference, raw_root, output_path, *, check=None):
    """Verify a new host's required raw once; future runs use closed SHA/stat.

    Run after full raw replication, not each epoch. This is useful when a cache
    created on 5090 is copied to another host with different inode/stat values.
    """
    check = check or (lambda: None); cache = read_json(cache_reference); root = _path(raw_root)
    need(cache.get("schema") == "rdsbench.unified-mast-native-cache.v1" and cache.get("status") == "pass", "closed MAST native cache required")
    tars = {}
    for relative, original in cache["tars"].items():
        check(); path = root / relative; need(path.is_relative_to(root), "raw replica path escape")
        actual = file_reference(path)
        need(actual["sha256"] == original["source_sha256"] and actual["bytes"] == original["source_bytes"], "MAST local raw replica differs")
        tars[relative] = dict(original, local_source_path=str(path), stat_identity=list(stat_identity(path.stat())))
    return _write_json(_path(output_path), {"schema": "rdsbench.unified-mast-local-raw-binding.v1", "status": "pass",
        "native_cache_id": cache["native_cache_id"], "full_local_raw_SHA_verified": True, "tars": tars})


class UnifiedMastProvider:
    """Bounded original native cores with exact original adaptation arithmetic."""
    def __init__(self, catalog, cache_reference, *, max_open_shots=8, max_core_bytes=1024 ** 3,
                 check=None, cache_root=None, raw_binding_reference=None, raw_root=None):
        self.catalog, self.check = catalog, check or (lambda: None)
        need(catalog.manifest["family"] == "MAST" and 1 <= max_open_shots <= 32 and max_core_bytes > 0,
             "bounded MAST provider required")
        self.cache = read_json(cache_reference)
        need(self.cache.get("schema") == "rdsbench.unified-mast-native-cache.v1" and self.cache.get("status") == "pass" and
             self.cache["catalog_population_id"] == catalog.release_id, "native cache/catalog identity differs")
        need(self.cache["native_cache_id"] == digest({k: v for k, v in self.cache.items() if k != "native_cache_id"}), "native cache digest differs")
        self.cache_reference = cache_reference; self.root = _path(cache_root) if cache_root is not None else None
        self.tars = self.cache["tars"]
        if raw_binding_reference is not None:
            raw = read_json(raw_binding_reference)
            need(raw["schema"] == "rdsbench.unified-mast-local-raw-binding.v1" and raw["status"] == "pass" and
                 raw["native_cache_id"] == self.cache["native_cache_id"] and raw["full_local_raw_SHA_verified"] is True and
                 set(raw["tars"]) == set(self.tars), "local raw receipt does not bind this cache")
            need(all(raw["tars"][k]["source_sha256"] == v["source_sha256"] and raw["tars"][k]["source_bytes"] == v["source_bytes"]
                     for k, v in self.tars.items()), "local raw binding source identities differ")
            self.tars = raw["tars"]
        if raw_root is not None:
            raw_root = _path(raw_root)
            need(all(_path(v["local_source_path"]) == raw_root / relative for relative, v in self.tars.items()),
                 "MAST relocated raw requires bind_mast_raw_replica and raw_binding_reference")
        self.max_open_shots, self.max_core_bytes = max_open_shots, max_core_bytes
        self.opened, self.verified = OrderedDict(), {}; self.core_bytes = 0; self.frames_read = 0
        self.closed_receipts = _ClosedReceiptMemo()
        # Clone bytecode with one exact, bounded scalar memo. No original module
        # globals or mathematical operations are changed; keys include the wall.
        self.geometry_points = _WallPointMemo(adapt_core.__globals__["_inside_and_distance"])
        self.adapt = types.FunctionType(adapt_core.__code__, dict(adapt_core.__globals__, _inside_and_distance=self.geometry_points),
                                        adapt_core.__name__, adapt_core.__defaults__, adapt_core.__closure__)
        self.adapt.__kwdefaults__ = adapt_core.__kwdefaults__
        for info in self.tars.values(): self._check_tar(info)

    def _check_tar(self, info):
        path = _path(info["local_source_path"])
        need(path.is_file() and path.stat().st_size == info["source_bytes"] and
             stat_identity(path.stat()) == tuple(info["stat_identity"]), "MAST required local raw changed or absent")

    def _ref(self, ref):
        if self.root is None: return ref
        original = Path(self.cache["cache_root"])
        path = Path(ref["path"])
        need(path.is_relative_to(original), "native cache reference escapes original cache root")
        return dict(ref, path=str(self.root / path.relative_to(original)))

    def _verify(self, ref):
        path = _path(ref["path"]); identity = stat_identity(path.stat())
        if self.verified.get(str(path)) != identity:
            actual = file_reference(path)
            need(actual["bytes"] == ref["bytes"] and actual["sha256"] == ref["sha256"], "MAST native cache file changed")
            self.verified[str(path)] = identity
        return path, identity

    def _open(self, oid):
        obj = self.catalog.objects[oid]; self._check_tar(self.tars[obj["relative_path"]])
        if oid in self.opened:
            item = self.opened[oid]
            for path, identity in item["identities"]:
                need(stat_identity(path.stat()) == identity, "open native core cache changed")
            self.opened.move_to_end(oid); return item
        entry = self.cache["objects"][oid]; meta = read_json(self._ref(entry["reference"]))
        need(meta["schema"] == "rdsbench.unified-mast-native-core.v1" and meta["object_id"] == oid and
             meta["shot_id"] == obj["shot_id"] and meta["role"] == obj["role"] and
             meta["member_sha256"] == obj["member_sha256"] and meta["tar_source_sha256"] == obj["source_sha256"] and
             meta["mapping_sha256"] == obj["mapping_sha256"] == bridge.digest(meta["mapping"]) and
             meta["inventory_sha256"] == obj["inventory_sha256"] == bridge.digest(meta["inventory"]), "native core identity/mapping differs")
        self.closed_receipts.check(self._ref(entry["closed_native_receipt"]))
        pp, pi = self._verify(self._ref(meta["psi_reference"]))
        sp, si = self._verify(self._ref(meta["small_core_reference"]))
        arrays = {PSI: np.load(pp, mmap_mode="r", allow_pickle=False)}
        with np.load(sp, allow_pickle=False) as package:
            need(set(package.files) == set(bridge.CORE) - {PSI}, "cached physical core inventory differs")
            arrays.update({k: np.asarray(package[k]) for k in package.files})
        try:
            for key, value in arrays.items():
                info = meta["arrays"][key]
                need(value.dtype.str == info["stored_dtype"] and list(value.shape) == info["shape"] and
                     value.nbytes == info["stored_bytes"], "native cache array schema differs")
                value.flags.writeable = False
            size = sum(v.nbytes for v in arrays.values())
            need(size <= self.max_core_bytes, "one native core exceeds provider memory budget")
            while self.opened and (len(self.opened) >= self.max_open_shots or self.core_bytes + size > self.max_core_bytes):
                self._close_item(self.opened.popitem(last=False)[1])
            item = {"arrays": arrays, "meta": meta, "identities": [(pp, pi), (sp, si)], "bytes": size}
            self.opened[oid] = item; self.core_bytes += size
            return item
        except BaseException:
            if getattr(arrays[PSI], "_mmap", None) is not None: arrays[PSI]._mmap.close()
            raise

    def _close_item(self, item):
        for path, identity in item["identities"]:
            need(stat_identity(path.stat()) == identity, "native core cache changed during session")
        psi = item["arrays"][PSI]
        if getattr(psi, "_mmap", None) is not None: psi._mmap.close()
        self.core_bytes -= item["bytes"]

    def read_batch(self, record_ids):
        rows = self.catalog.get_records(record_ids)
        need([r["sample_id"] for r in rows] == list(record_ids), "catalog changed MAST requested order")
        frames = []
        for row in rows:
            self.check(); obj = self.catalog.objects[row["object_id"]]; item = self._open(row["object_id"])
            need(row["role"] == obj["role"] and row["group_id"] == obj["shot_id"], "MAST record changes source shot role")
            original = self.adapt(item["arrays"], item["meta"]["mapping"], source_sha256=obj["member_sha256"],
                shot_id=obj["shot_id"], original_time_index=row["original_time_index"], sample_id=row["sample_id"], mode="research")
            clocks = original.provenance["clock_indices_and_errors_s"]
            need(clocks["magnetics"][0] == row["magnetics_original_index"] and clocks["pf_active"][0] == row["pf_original_index"],
                 "MAST native clock alignment differs from exhaustive QC")
            need(all(c.valid for c in original.sample.coils) and any(s.valid for s in original.sample.sensors) and
                 sum(original.sample.target_mask) == sum(original.geometry.vessel_mask), "MAST frozen input/reference QC support changed")
            frames.append(T5PhysicalFrame(dict(row), original.geometry, original.sample, original.r, original.z,
                {"gauge_offset": original.gauge_offset, "reference_kind": "reference_reconstruction", "reference_axes": ["Z", "R"],
                 "reference_psi_unit": "Wb/rad", "wall": item["meta"]["mapping"]["wall_rz"]},
                {**original.provenance, "unified_release_id": self.catalog.release_id,
                 "native_cache_id": self.cache["native_cache_id"], "native_core_reference": self.cache["objects"][row["object_id"]]["reference"],
                 "original_TAR_sha256": obj["source_sha256"], "native_source_session_previously_closed": True,
                 "conversion_core": "rdsbench.adapters.t4_native.adapt_core", "conversion_bytecode_unchanged": True}))
            self.frames_read += 1
        return frames

    def iter_frames(self, roles=("train",)):
        for role in roles:
            for row in self.catalog.iter_records(role):
                yield self.read_batch([row["sample_id"]])[0]

    def close(self):
        while self.opened: self._close_item(self.opened.popitem(last=False)[1])
        self.geometry_points.cache_clear()
        self.closed_receipts.clear()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
