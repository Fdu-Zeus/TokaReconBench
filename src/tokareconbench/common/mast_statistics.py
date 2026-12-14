"""Exact source statistics from accepted immutable MAST native cores.

The full adapter still establishes each shot's physical geometry and mapping.
This stream only avoids recreating geometry and validated DTOs for subsequent
statistics records. Model inputs, calibration views and evaluation continue
through the original physical reader.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np

from rdsbench.adapters.t4_native import _conversion, _nearest, _value
from rdsbench.views.schema import CoilType, SensorType


class _ShotStatistics:
    def __init__(self, provider, row):
        # This also validates the source identity, unit/order binding and the
        # frozen catalog's clock join with the accepted physical adapter.
        original = provider.read_batch([row["sample_id"]])[0]
        item = provider._open(row["object_id"])
        self.arrays, mapping = item["arrays"], item["meta"]["mapping"]
        self.mask = np.asarray(original.geometry.vessel_mask, dtype=bool).reshape(len(original.z), len(original.r))
        self.times = {}
        for name, binding in mapping["clocks"].items():
            scale, offset = _conversion(binding, "s")
            self.times[name] = np.asarray(self.arrays[binding["field"]], dtype=np.float64) * scale + offset
        self.eq_clock = mapping["psi"]["clock"]
        self.tolerances = {name: float(binding["max_abs_error_s"])
            for name, binding in mapping["clocks"].items() if name != self.eq_clock}
        self.sensors = [(binding, SensorType(binding["type"]),
                         _conversion(binding, "Wb/rad" if binding["type"] == "flux_loop" else "T"))
                        for binding in mapping["sensors"]]
        self.coils = [(binding, CoilType(binding["type"]), _conversion(binding, "A"))
                      for binding in mapping["coils"]]
        self.psi_binding = mapping["psi"]
        self.psi_conversion = _conversion(self.psi_binding, "Wb/rad")
        def quadrature(axis):
            weights = np.empty_like(axis)
            weights[0] = (axis[1] - axis[0]) / 2
            weights[-1] = (axis[-1] - axis[-2]) / 2
            weights[1:-1] = (axis[2:] - axis[:-2]) / 2
            return weights
        self.area = np.outer(quadrature(original.z), quadrature(original.r))

    def frame(self, row):
        index = row["original_time_index"]
        anchor = float(self.times[self.eq_clock][index])
        clocks = {self.eq_clock: (index, 0.)}
        for name, tolerance in self.tolerances.items():
            clocks[name] = _nearest(self.times[name], anchor, tolerance)
        for name, field in (("magnetics", "magnetics_original_index"), ("pf_active", "pf_original_index")):
            if name in clocks and field in row and clocks[name][0] != row[field]:
                raise ValueError("MAST native clock alignment differs from exhaustive QC")
        sensors, coils = [], []
        for binding, kind, (scale, offset) in self.sensors:
            raw = _value(self.arrays, binding, clocks, allow_nonfinite=True)
            valid = math.isfinite(raw)
            value = raw * scale + offset if valid else 0.
            if not math.isfinite(value):
                raise ValueError("finite sensor conversion overflowed: " + binding["name"])
            sensors.append(SimpleNamespace(sensor_type=kind, value=value, measurement_usable=valid))
        for binding, kind, (scale, offset) in self.coils:
            current = _value(self.arrays, binding, clocks) * scale + offset
            value = current * float(binding["nturns"]) * float(binding["multiplier"]) * binding["polarity"]
            if not math.isfinite(value):
                raise ValueError("nonfinite physical ampere-turn current")
            coils.append(SimpleNamespace(coil_type=kind, ampere_turn=value, installed=True, valid=True))
        axes = self.psi_binding["axes"]
        # Integer indexing selects the same native plane as np.take, without
        # copying unrelated time planes of a non-contiguous input.
        selection = [slice(None)] * 3
        selection[axes.index("time")] = index
        psi = np.asarray(self.arrays[self.psi_binding["field"]], dtype=np.float64)[tuple(selection)]
        if [axis for axis in axes if axis != "time"] == ["R", "Z"]:
            psi = psi.T
        finite = np.isfinite(psi)
        scale, offset = self.psi_conversion
        with np.errstate(invalid="ignore", over="ignore"):
            psi = psi * scale + offset
        if not np.isfinite(psi[finite]).all():
            raise ValueError("finite reference conversion overflowed")
        valid_mask = self.mask & finite
        if not valid_mask.any():
            raise ValueError("no finite reference inside static vessel; entire frame unavailable")
        weights = self.area * valid_mask
        gauge = float(np.sum(psi[valid_mask] * weights[valid_mask]) / weights.sum())
        if not math.isfinite(gauge):
            raise ValueError("nonfinite reference gauge")
        with np.errstate(invalid="ignore", over="ignore"):
            reference = psi - gauge
        if not np.isfinite(reference[finite]).all():
            raise ValueError("finite reference gauge subtraction overflowed")
        target = np.zeros_like(reference)
        target[valid_mask] = reference[valid_mask]
        return SimpleNamespace(record=row, sample=SimpleNamespace(sensors=tuple(sensors),
            coils=tuple(coils), target_psi=target.ravel(), target_mask=valid_mask.ravel()))


def iter_mast_statistics(dataset, batch_size=32):
    """Read every selected record, in the same SQLite order as iter_frames."""
    placeholders = ",".join("?" for _ in dataset.roles)
    cursor = dataset.connection.execute(
        f"SELECT metadata FROM records WHERE role IN ({placeholders}) ORDER BY rowid", dataset.roles)
    previous, shot = None, None
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        for metadata, in rows:
            row = json.loads(metadata)
            if row["object_id"] != previous:
                shot = _ShotStatistics(dataset._native_provider, row)
                previous = row["object_id"]
            yield shot.frame(row)


__all__ = ["iter_mast_statistics"]
