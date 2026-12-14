"""Static geometry memo preserves scalar results and avoids vertex hashing."""
import json
import os

import pytest

from rdsbench.adapters.t4_native import _inside_and_distance
from rdsbench.unified import mast_provider
from rdsbench.unified.intake import reference
from rdsbench.unified.mast_provider import _ClosedReceiptMemo, _WallPointMemo


def _receipt(path, **changes):
    value = dict(status="pass", full_source_sha256_verified=True,
                 all_started_requests_completed=True, details=["not retained"] * 100)
    value.update(changes)
    if path.exists():
        path.chmod(0o644)
    path.write_text(json.dumps(value), encoding="utf-8")
    path.chmod(0o444)
    return reference(path)


def test_closed_receipt_memo_reuses_validation_and_retains_only_identity(tmp_path, monkeypatch):
    ref = _receipt(tmp_path / "receipt.json")
    original, calls = mast_provider.read_json, []
    def counted(ref):
        calls.append(ref["path"])
        return original(ref)
    monkeypatch.setattr(mast_provider, "read_json", counted)
    memo = _ClosedReceiptMemo()
    for _ in range(32):
        memo.check(dict(ref))
    assert len(calls) == 1
    assert all(isinstance(item, tuple) and len(item) == 7 for item in memo.accepted.values())
    memo.clear()
    memo.check(ref)
    assert len(calls) == 2


@pytest.mark.parametrize("changes", [dict(status="fail"), dict(full_source_sha256_verified=False),
                                    dict(all_started_requests_completed=False)])
def test_closed_receipt_memo_revalidates_changed_file_and_rejects_invalid_receipt(tmp_path, changes):
    path = tmp_path / "receipt.json"
    ref = _receipt(path)
    memo = _ClosedReceiptMemo()
    memo.check(ref)
    before = path.stat()
    changed = _receipt(path, **changes)
    # Some mounted test filesystems coalesce rapid same-size writes' times.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError):
        memo.check(ref)
    with pytest.raises(ValueError, match="closed original-source receipt"):
        memo.check(changed)


def test_closed_receipt_memo_binds_reference_and_is_bounded(tmp_path, monkeypatch):
    refs = [_receipt(tmp_path / f"receipt-{i}.json") for i in range(3)]
    original, calls = mast_provider.read_json, []
    def counted(ref):
        calls.append(ref["path"])
        return original(ref)
    monkeypatch.setattr(mast_provider, "read_json", counted)
    memo = _ClosedReceiptMemo(maxsize=2)
    for ref in refs:
        memo.check(ref)
    assert len(memo.accepted) == 2
    memo.check(refs[0])
    assert len(calls) == 4
    with pytest.raises(ValueError):
        memo.check(dict(refs[0], sha256="0" * 64))


def test_closed_receipt_memo_does_not_cache_mutable_files(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    ref = _receipt(path)
    path.chmod(0o644)
    original, calls = mast_provider.read_json, []
    def counted(ref):
        calls.append(ref["path"])
        return original(ref)
    monkeypatch.setattr(mast_provider, "read_json", counted)
    memo = _ClosedReceiptMemo()
    memo.check(ref)
    memo.check(ref)
    assert len(calls) == 2 and not memo.accepted


def test_point_memo_exact_for_equal_and_changed_walls_and_eviction():
    memo = _WallPointMemo(_inside_and_distance, maxsize=16, max_walls=2)
    walls = [((0., 0.), (2., 0.), (2., 2.), (0., 2.)),
             ((0., 0.), (3., 0.), (3., 2.), (0., 2.)),
             ((0., 0.), (4., 0.), (4., 2.), (0., 2.))]
    points = ((1., 1.), (0., 1.), (-.1, 1.), (2.5, 1.))
    for wall in (*walls, walls[0]):
        for r, z in points:
            assert memo(r, z, wall) == _inside_and_distance(r, z, wall)
        copied = tuple(tuple(float(v) for v in point) for point in wall)
        before = memo.cache_info()
        for r, z in points:
            assert memo(r, z, copied) == _inside_and_distance(r, z, copied)
        assert memo.cache_info().hits == before.hits + len(points)
    assert len(memo.walls) == 2 and memo.cache_info().currsize <= 16
    memo.cache_clear()
    assert memo.cache_info().currsize == 0 and not memo.walls


def test_wall_vertices_are_not_hashed_on_every_pixel():
    class Counted(float):
        hashes = 0
        def __hash__(self):
            type(self).hashes += 1
            return super().__hash__()
    wall = tuple((Counted(r), Counted(z)) for r, z in ((0, 0), (2, 0), (2, 2), (0, 2)))
    memo = _WallPointMemo(_inside_and_distance)
    memo(1., 1., wall)
    hashes = Counted.hashes
    for index in range(64):
        memo(index / 100., 1., wall)
    assert Counted.hashes == hashes
