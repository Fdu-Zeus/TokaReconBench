"""Frozen ITER source roles and bounded random-access physical Parquet reads.

The existing approved IterPhysicalMapper supplies all geometry, units, current
and gauge conversion. Shared Parquet pages may decode held-out rows; only
explicit source train/validation rows are ever extracted as scalars or arrays.
"""
from __future__ import annotations

from collections import OrderedDict, Counter
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat

import numpy as np

from rdsbench.adapters.t5_iter_source import IterPhysicalMapper, FIELDS, MAPPING_SHA256, MAPPING_BYTES
from rdsbench.unified.io import digest, stat_identity

SPLIT_SHA256 = "cc07c754bacd86e15eb7ba53f68291ced58d8eadb04d178bb36e45ed154eb10a"
ROLE_COUNTS = {"train": 65589, "validation": 8199, "test": 8198}
MIB = 1024 ** 2


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read_reference(reference, limit=128 * MIB):
    path = Path(reference["path"])
    _need(path.is_absolute() and not path.is_symlink() and path.is_file(), "local canonical reference required")
    _need(type(reference["bytes"]) is int and 0 < reference["bytes"] <= limit, "bounded reference bytes required")
    with path.open("rb") as stream:
        before = stat_identity(os.fstat(stream.fileno()))
        raw = stream.read(reference["bytes"] + 1)
        _need(stat_identity(os.fstat(stream.fileno())) == before == stat_identity(path.stat()), "reference changed while read")
    _need(len(raw) == reference["bytes"] and hashlib.sha256(raw).hexdigest() == reference["sha256"], "reference SHA/length changed")
    return raw


class FrozenIterCatalog:
    def __init__(self, records, objects, split_reference, mapping_reference):
        self.records = tuple(records)
        self.by_id = {row["sample_id"]: row for row in records}
        self.objects = objects
        self.split_reference = dict(split_reference)
        self.mapping_reference = dict(mapping_reference)
        self.split_sha256 = split_reference["sha256"]
        self.records_sha256 = digest(self.records)
        self.release_id = "iterlike-frozen-t1-role-preserving-unified-v1"
        _need(len(self.by_id) == 81986 and dict(Counter(r["role"] for r in self.records)) == ROLE_COUNTS,
              "complete historical ITER role counts required")

    def get_records(self, record_ids):
        return [dict(self.by_id[record_id]) for record_id in record_ids]

    def iter_records(self, role):
        _need(role in ROLE_COUNTS, "unknown frozen ITER role")
        return (dict(row) for row in self.records if row["role"] == role)


def load_frozen_iter_split(split_reference, mapping_reference, *, check=None):
    """Authenticate original row/group/split files without reading any labels."""
    check = check or (lambda: None)
    _need(split_reference["sha256"] == SPLIT_SHA256, "T5 must reuse original frozen T1 split")
    _need(mapping_reference["sha256"] == MAPPING_SHA256 and mapping_reference["bytes"] == MAPPING_BYTES,
          "original approved ITER physical mapping required")
    split = json.loads(_read_reference(split_reference))
    mapping = json.loads(_read_reference(mapping_reference))
    _need(split["schema"] == "rdsbench.ref-iter-source-split.v1" and split["status"] == "pass", "closed ITER source split required")
    _need(mapping["mapping_id"] == digest({k: v for k, v in mapping.items() if k != "mapping_id"}), "mapping content identity changed")
    base = Path(split_reference["path"]).parent
    arrays = {}
    for name in ("source_rows.npy", "groups.npy", "split_train.npy", "split_validation.npy", "split_test.npy"):
        check()
        arrays[name] = np.load(io.BytesIO(_read_reference({**split["files"][name], "path": str(base / name)})), allow_pickle=False)
        _need(arrays[name].dtype == np.dtype("<i8"), "frozen ITER integer metadata dtype changed")
    parent = json.loads(_read_reference({**split["files"]["T1_PREPARED_MANIFEST.json"], "path": str(base / "T1_PREPARED_MANIFEST.json")}))
    source_rows, groups = arrays["source_rows.npy"], arrays["groups.npy"]
    _need(source_rows.shape == (81986, 2) and groups.shape == (81986,), "frozen ITER source row/group shape changed")
    sources = {row["relative_path"]: row for row in mapping["raw_sources"]}
    _need(len(sources) == len(parent["sources"]) == 12, "complete twelve-file ITER snapshot required")
    objects = {}
    for index, source in enumerate(parent["sources"]):
        relative = "data/" + source["file"]
        mapped = sources[relative]
        _need((source["sha256"], source["bytes"]) == (mapped["source_sha256"], mapped["source_bytes"]), "historical source differs from approved mapping")
        objects[relative] = {"relative_path": relative, "source_sha256": source["sha256"],
            "source_bytes": source["bytes"], "rows": source["rows"], "file_index": index}
    roles = np.full(81986, -1, dtype=np.int8)
    role_groups = []
    for number, (role, n) in enumerate(ROLE_COUNTS.items()):
        rows = arrays["split_" + role + ".npy"]
        _need(rows.shape == (n,) and len(set(rows.tolist())) == n and bool(((rows >= 0) & (rows < 81986)).all()), "frozen role population changed")
        _need(bool((roles[rows] == -1).all()), "original train/validation/test rows overlap")
        roles[rows] = number
        role_groups.append(set(map(int, groups[rows])))
    _need(bool((roles >= 0).all()), "original role split omitted rows")
    _need(not (role_groups[0] & role_groups[1] or role_groups[0] & role_groups[2] or role_groups[1] & role_groups[2]), "frozen duplicate group crosses roles")
    role_names = list(ROLE_COUNTS)
    records, coordinates = [], set()
    for index, (file_index, file_row) in enumerate(source_rows):
        file_index, file_row = int(file_index), int(file_row)
        _need(0 <= file_index < 12, "source file index outside original snapshot")
        source = parent["sources"][file_index]
        _need(0 <= file_row < source["rows"] and (file_index, file_row) not in coordinates, "native ITER row duplicated or outside footer")
        coordinates.add((file_index, file_row))
        relative = "data/" + source["file"]
        records.append({"sample_id": "ITER:" + str(index), "group_id": str(int(groups[index])), "role": role_names[int(roles[index])],
            "locator": {"t1_index": index, "file_index": file_index, "file_row": file_row,
                "relative_path": relative, "source_sha256": source["sha256"]}})
    records.sort(key=lambda row: (row["locator"]["file_index"], row["locator"]["file_row"]))
    return FrozenIterCatalog(records, objects, split_reference, mapping_reference)


class UnifiedIterProvider:
    def __init__(self, catalog, mapping_reference, raw_root, *, max_open_files=2,
                 max_row_groups=4, max_cache_bytes=512 * MIB, max_batch_size=32, check=None):
        _need(catalog.split_sha256 == SPLIT_SHA256, "source provider requires unchanged T1 role split")
        _need(digest(catalog.records) == catalog.records_sha256, "ITER catalog changed before provider binding")
        _need(1 <= max_open_files <= 12 and 1 <= max_row_groups <= 32 and max_cache_bytes >= MIB and 1 <= max_batch_size <= 32,
              "bounded ITER open-file/rowgroup/batch limits required")
        self.catalog, self.root = catalog, Path(raw_root).resolve(strict=True)
        _need(self.root.is_dir(), "local ITER raw root required")
        self.mapper = IterPhysicalMapper(mapping_reference)
        self.mapping_reference = dict(mapping_reference)
        self.geometry, self.transform_sha256 = self.mapper.geometry, self.mapper.transform_sha256
        self.max_open_files, self.max_row_groups = max_open_files, max_row_groups
        self.max_cache_bytes, self.max_batch_size = max_cache_bytes, max_batch_size
        self.check = check or (lambda: None)
        self.opened, self.cache = OrderedDict(), OrderedDict()
        self.verified, self.cache_bytes = {}, 0
        self.frames_read = self.rows_decoded = self.rowgroup_reads = self.peak_cache_bytes = 0
        self.sealed_scalar_reads = 0

    def _source(self, relative):
        parts = PurePosixPath(relative)
        _need(not parts.is_absolute() and ".." not in parts.parts and "\\" not in relative, "unsafe original source path")
        path = self.root.joinpath(*parts.parts)
        _need(path.resolve(strict=True).is_relative_to(self.root) and not path.is_symlink(), "ITER source outside local replica")
        original = self.catalog.objects[relative]
        identity = stat_identity(path.stat())
        if relative in self.opened:
            item = self.opened[relative]
            _need(identity == item["identity"], "ITER raw changed during open session")
            self.opened.move_to_end(relative)
            return item
        if self.verified.get(relative) != identity:
            self.check()
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * MIB), b""):
                    self.check()
                    sha.update(block)
            _need(stat_identity(path.stat()) == identity and path.stat().st_size == original["source_bytes"] and sha.hexdigest() == original["source_sha256"], "local raw ITER SHA/bytes changed")
            self.verified[relative] = identity
        import pyarrow.parquet as pq
        reader = pq.ParquetFile(path, memory_map=False, pre_buffer=False)
        try:
            _need(reader.metadata.num_rows == original["rows"] and set(FIELDS) <= set(reader.schema_arrow.names), "ITER footer or physical fields changed")
            offsets = [0]
            for group in range(reader.num_row_groups):
                offsets.append(offsets[-1] + reader.metadata.row_group(group).num_rows)
            item = {"path": path, "identity": identity, "reader": reader, "offsets": np.asarray(offsets), "relative": relative}
            self.opened[relative] = item
            while len(self.opened) > self.max_open_files:
                _, old = self.opened.popitem(last=False)
                self._close_source(old)
            return item
        except BaseException:
            reader.close()
            raise

    def _evict_group(self):
        _, (table, size) = self.cache.popitem(last=False)
        self.cache_bytes -= size
        del table

    def _group(self, item, number):
        key = item["relative"], number
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][0]
        metadata = item["reader"].metadata.row_group(number)
        estimate = sum(metadata.column(i).total_uncompressed_size for i in range(metadata.num_columns)
                       if metadata.column(i).path_in_schema.split(".")[0] in FIELDS)
        # Arrow output adds list offsets/validity; bound before and after decode.
        estimate = max(estimate * 2, metadata.num_rows * (187 + 14 + 4096) * 8)
        _need(estimate <= self.max_cache_bytes, "one ITER rowgroup exceeds declared decode/cache bound")
        while self.cache and (len(self.cache) >= self.max_row_groups or self.cache_bytes + estimate > self.max_cache_bytes):
            self._evict_group()
        self.check()
        table = item["reader"].read_row_group(number, columns=list(FIELDS), use_threads=False, use_pandas_metadata=False)
        size = max(table.nbytes, table.get_total_buffer_size())
        _need(table.num_rows == metadata.num_rows and set(table.schema.names) == set(FIELDS) and size <= self.max_cache_bytes,
              "projected ITER rowgroup exceeds expected shape/buffer bound")
        while self.cache and self.cache_bytes + size > self.max_cache_bytes:
            self._evict_group()
        _need(stat_identity(item["path"].stat()) == item["identity"], "ITER source changed during rowgroup decode")
        self.cache[key] = table, size
        self.cache_bytes += size
        self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes)
        self.rows_decoded += table.num_rows
        self.rowgroup_reads += 1
        return table

    def read_batch(self, record_ids):
        ids = list(record_ids)
        _need(0 < len(ids) <= self.max_batch_size, "ITER batch must contain 1..32 requested IDs")
        records = self.catalog.get_records(ids)
        _need([row["sample_id"] for row in records] == ids, "catalog changed requested source order")
        _need(all(row["role"] in ("train", "validation") for row in records), "T1 sealed test cannot enter T5 physical reader")
        frames = []
        for row in records:
            self.check()
            loc = row["locator"]
            original = self.catalog.objects[loc["relative_path"]]
            _need(loc["source_sha256"] == original["source_sha256"], "record/source SHA differs")
            item = self._source(loc["relative_path"])
            file_row = loc["file_row"]
            _need(type(file_row) is int and 0 <= file_row < original["rows"], "record row outside original footer")
            number = int(np.searchsorted(item["offsets"], file_row, side="right") - 1)
            table = self._group(item, number)
            local = file_row - int(item["offsets"][number])
            arrays = {}
            for name in FIELDS:
                scalar = table.column(name)[local]
                _need(scalar.is_valid, "null selected ITER field: " + name)
                arrays[name] = np.asarray(scalar.as_py(), dtype=np.float64)
            frame = self.mapper.adapt(row, arrays)
            frame.provenance.update({"unified_release_id": self.catalog.release_id,
                "source_split_sha256": self.catalog.split_sha256, "local_source_path": str(item["path"]),
                "selected_file_row": file_row, "row_group": number,
                "shared_pages_may_decode_unselected_rows": True, "unselected_scalar_values_consumed": False,
                "sealed_test_values_used": False})
            frames.append(frame)
            self.frames_read += 1
        return frames

    def iter_frames(self, roles=("train",)):
        _need(all(role in ("train", "validation") for role in roles), "only source roles can be traversed")
        for role in roles:
            batch = []
            for row in self.catalog.iter_records(role):
                batch.append(row["sample_id"])
                if len(batch) == self.max_batch_size:
                    yield from self.read_batch(batch)
                    batch = []
            if batch:
                yield from self.read_batch(batch)

    def _close_source(self, item):
        item["reader"].close()
        _need(stat_identity(item["path"].stat()) == item["identity"], "ITER raw changed before session close")
        for key in [key for key in self.cache if key[0] == item["relative"]]:
            _, size = self.cache.pop(key)
            self.cache_bytes -= size

    def close(self):
        while self.opened:
            _, item = self.opened.popitem(last=False)
            self._close_source(item)
        self.cache.clear()
        self.cache_bytes = 0
        self.mapper.verify_mapping()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
