"""Coverage-first deterministic sampling with fixed group weights and replay."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Mapping
import hashlib
import heapq
import math

from .protocol import digest


@dataclass(frozen=True)
class RecordRef:
    record_id: str
    group_id: str
    role: str = "train"
    metadata: Mapping = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        if not self.record_id or not self.group_id or self.role not in ("train", "validation", "test"):
            raise ValueError("record requires identity, isolation group and role")


def _unique(records):
    records = tuple(records)
    if not records or len({row.record_id for row in records}) != len(records):
        raise ValueError("nonempty unique canonical records required; aliases cannot be weighted twice")
    return records


def group_weights(records):
    records = _unique(records)
    counts = Counter(row.group_id for row in records)
    n, groups = len(records), len(counts)
    return {row.record_id: n / (groups * counts[row.group_id]) for row in records}


def _key(seed, value):
    return hashlib.sha256(f"{seed}\0{value}".encode()).digest(), value


@dataclass(frozen=True)
class BatchPlan:
    update: int
    record_ids: tuple[str, ...]
    weights: tuple[float, ...]
    padding_count: int
    reduction_denominator: int = 32

    def to_dict(self):
        return {"update": self.update, "record_ids": list(self.record_ids),
                "weights": list(self.weights), "padding_count": self.padding_count,
                "padding_weight": 0., "reduction_denominator": self.reduction_denominator}


class CoverageSampler:
    """One fixed permutation, full traversal before repetition, zero-weight tail.

    The immutable manifest, seed and algorithm bind every update's IDs; a cursor
    suffices for exact replay without materializing a 20,000-by-32 draw matrix.
    Padding does not request extra observations from the provider.
    """
    def __init__(self, records, *, seed, total_updates, batch_size=32):
        self.records = _unique(records)
        if any(row.role != "train" for row in self.records):
            raise ValueError("sampler may consume training records only")
        if type(total_updates) is not int or total_updates < 1:
            raise ValueError("positive finite update budget required")
        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise ValueError("batch size must be 1..32")
        self.ids = tuple(sorted((r.record_id for r in self.records), key=lambda v: _key(seed, v)))
        self.weights = group_weights(self.records)
        self.total_updates = total_updates
        self.batch_size = batch_size
        self.steps_per_epoch = math.ceil(len(self.ids) / batch_size)
        self.identity = {"algorithm": "coverage-first-sha256-fixed-permutation-v1",
            "seed": seed, "total_updates": total_updates, "batch_size": batch_size,
            "record_groups_sha256": digest(sorted((r.record_id, r.group_id) for r in self.records)),
            "ordered_ids_sha256": digest(self.ids), "weights_sha256": digest(self.weights)}
        self.cursor = 0

    def plan(self, zero_based_update):
        if not 0 <= zero_based_update < self.total_updates:
            raise ValueError("sample update outside budget")
        start = (zero_based_update % self.steps_per_epoch) * self.batch_size
        ids = self.ids[start:start + self.batch_size]
        return BatchPlan(zero_based_update + 1, ids, tuple(self.weights[i] for i in ids),
                         self.batch_size - len(ids), self.batch_size)

    def __next__(self):
        if self.cursor == self.total_updates:
            raise StopIteration
        value = self.plan(self.cursor)
        self.cursor += 1
        return value

    def __iter__(self):
        return self

    def state_dict(self):
        return {"identity": self.identity, "cursor": self.cursor}

    def load_state_dict(self, state):
        if state.get("identity") != self.identity or type(state.get("cursor")) is not int \
                or not 0 <= state["cursor"] <= self.total_updates:
            raise ValueError("sampler identity/cursor changed at recovery")
        self.cursor = state["cursor"]

    def coverage(self):
        seen = min(len(self.ids), min(self.cursor, self.steps_per_epoch) * self.batch_size)
        full_epochs, partial = divmod(self.cursor, self.steps_per_epoch)
        presentations = full_epochs * len(self.ids) + min(len(self.ids), partial * self.batch_size)
        return {"allowed_records": len(self.ids), "distinct_records": seen,
                "presentations": presentations, "complete": seen == len(self.ids)}


def _temporal_order(rows):
    # Round-robin groups cannot compare unrelated files' local clocks. Within a
    # group each file is ordered separately, then interleaved deterministically.
    by_file = defaultdict(list)
    for row in rows:
        by_file[str(row.metadata.get("object_id", row.group_id))].append(row)
    orders = []
    for object_id in sorted(by_file):
        values = sorted(by_file[object_id], key=lambda r: (
            r.metadata.get("original_time_index", 0), r.record_id))
        # Farthest-rank selection via intervals is O(n log n), not quadratic
        # distance scans over a full long trajectory.
        chosen = [0]
        intervals = []
        def push(left, right):
            if right - left > 1:
                middle = (left + right) // 2
                heapq.heappush(intervals, (-min(middle-left, right-middle), middle, left, right))
        if len(values) > 1:
            chosen.append(len(values) - 1)
            push(0, len(values) - 1)
        while intervals:
            _, index, left, right = heapq.heappop(intervals)
            chosen.append(index)
            push(left, index)
            push(index, right)
        orders.append([values[i] for i in chosen])
    return list(_interleave(orders))


def _interleave(orders):
    active = deque(iter(order) for order in orders)
    while active:
        iterator = active.popleft()
        try:
            yield next(iterator)
        except StopIteration:
            continue
        active.append(iterator)


def nested_frame_order(records, draw_seed):
    by_group = defaultdict(list)
    for row in _unique(records):
        if row.role != "train":
            raise ValueError("target budget cannot read held-out records")
        by_group[row.group_id].append(row)
    groups = sorted(by_group, key=lambda value: _key(draw_seed, value))
    orders = [_temporal_order(by_group[group]) for group in groups]
    return tuple(row.record_id for row in _interleave(orders))


def select_budget(records, *, task, budget, draw_seed):
    records = _unique(records)
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if any(row.role != "train" for row in records):
        raise ValueError("budget population must be training-only")
    if budget == 0 and task in ("T4", "T5"):
        return ()
    if task == "T5":
        full = len(records)
        order = sorted(r.record_id for r in records) if budget == full else nested_frame_order(records, draw_seed)
        selected = set(order[:budget])
    elif task == "T4":
        groups = {r.group_id for r in records}
        full = len(groups)
        chosen = set(sorted(groups, key=lambda v: _key(draw_seed, v))[:budget])
        selected = {r.record_id for r in records if r.group_id in chosen}
    else:
        raise ValueError("only T4/T5 have target budgets")
    if type(budget) is not int or not 0 <= budget <= full:
        raise ValueError("unreachable target budget")
    return tuple(sorted((r for r in records if r.record_id in selected), key=lambda r: r.record_id))
