"""Native MAST dispatch preserves roles, order, batching and reader ownership."""
from contextlib import contextmanager
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tokareconbench.common.data import PreparedDataset, prepare_native_mast


@pytest.fixture
def native_binding(tmp_path, monkeypatch):
    from tokareconbench.common import readers
    path = tmp_path / "original.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE records(ordinal INTEGER PRIMARY KEY, sample_id TEXT, group_id TEXT, role TEXT)")
        db.executemany("INSERT INTO records VALUES(?,?,?,?)", [
            (1, "a", "shot1", "train"), (2, "b", "shot1", "train"),
            (3, "v", "shot2", "validation"), (4, "t", "shot3", "test")])
    binding = {"database_path": str(path), "manifest_reference": "accepted-catalog.json",
               "cache_reference": "accepted-native-cache.json", "raw_root": "/local/raw"}
    calls, closed = [], []

    @contextmanager
    def open_domain(domain, actual):
        assert domain == "MAST" and actual == binding
        db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        catalog = SimpleNamespace(db=db, release_id="population-id", manifest={
            "roles": {"train": {"record_count": 2, "group_count": 1},
                      "validation": {"record_count": 1, "group_count": 1},
                      "test": {"record_count": 1, "group_count": 1}}})

        def read_batch(ids):
            assert len(ids) <= 32
            calls.append((id(db), list(ids)))
            return [SimpleNamespace(record={"sample_id": sid}) for sid in ids]

        provider = SimpleNamespace(cache={"native_cache_id": "content-id"},
                                   read_batch=read_batch, max_open_shots=8)
        try:
            yield catalog, provider
        finally:
            closed.append(id(db))
            db.close()

    monkeypatch.setattr(readers, "open_domain", open_domain)
    return binding, calls, closed


def test_native_mast_registration_and_train_interface(tmp_path, native_binding):
    binding, calls, closed = native_binding
    index = prepare_native_mast(binding, tmp_path / "prepared")
    assert calls == []  # Registration does not read or duplicate any field arrays.
    assert [p.name for p in index.parent.iterdir()] == ["PREPARED.json"]
    assert prepare_native_mast(binding, index.parent) == index
    with PreparedDataset(index, "MAST", "train", task="T4") as dataset:
        assert len(dataset) == 2
        assert dataset.ids == ("a", "b")
        assert dataset.group_by_record == {"a": "shot1", "b": "shot1"}
        assert dataset.identity == {"domain": "MAST", "release": "population-id",
            "population_sha256": "population-id", "content_sha256": "content-id", "roles": ("train",)}
        assert dataset[1].record["sample_id"] == "b"
        requested = ["b", "a", "b"] * 25
        actual = dataset.read_batch(requested)
        assert [f.record["sample_id"] for f in actual] == requested
        assert [len(row[1]) for row in calls[-3:]] == [32, 32, 11]
        assert [f.record["sample_id"] for f in dataset.iter_frames(1)] == ["a", "b"]
        with dataset.fork_reader() as fork:
            assert fork.connection is not dataset.connection
            assert fork.ids == dataset.ids
            assert fork.read_batch(["a"])[0].record["sample_id"] == "a"
        # Closing the fork cannot invalidate the training reader.
        assert dataset.read_batch(["b"])[0].record["sample_id"] == "b"
    assert len(closed) == 3  # registration, fork, training reader


def test_native_mast_roles_are_checked_before_provider_read(tmp_path, native_binding):
    binding, calls, _ = native_binding
    index = prepare_native_mast(binding, tmp_path / "prepared")
    with PreparedDataset(index, "MAST", ("train", "validation")) as dataset:
        assert len(dataset) == 3
        assert dataset.ids == ("a", "b", "v")
        for sid in ("t", "absent"):
            with pytest.raises(KeyError, match="outside requested"):
                dataset.read_batch(["a", sid])
        assert calls == []


def test_native_mast_identity_mismatch_closes_provider(tmp_path, native_binding):
    binding, _, closed = native_binding
    index = prepare_native_mast(binding, tmp_path / "prepared")
    content = json.loads(index.read_text())
    content["domains"]["MAST"]["content_sha256"] = "wrong-cache"
    index.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="identity differs"):
        PreparedDataset(index, "MAST", "train")
    assert len(closed) == 2


def test_native_binding_does_not_bypass_other_domain_contract(tmp_path, native_binding):
    binding, _, _ = native_binding
    index = prepare_native_mast(binding, tmp_path / "prepared")
    content = json.loads(index.read_text())
    content["domains"]["SIM"] = content["domains"].pop("MAST")
    index.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="only for MAST"):
        PreparedDataset(index, "SIM", "train")
