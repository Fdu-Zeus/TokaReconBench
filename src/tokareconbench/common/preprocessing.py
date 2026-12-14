"""Shared T1-T5 preprocessing: source statistics, physical scales and view RMS.

The caller supplies an iterator factory over its allowed training records.  Fit
uses one streaming pass for semantic mean/std and a bounded second pass for
post-view RMS.  Neither preparing a frame nor loading a saved transform opens
raw data, fits statistics, or hashes a dataset.  Provider units/gauge are kept;
only T4/T5 use explicit device physical nondimensionalization.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import types

import numpy as np
import torch

from rdsbench.evaluation.ref_metrics import _weights
from rdsbench.transforms.physical import (
    MU0_H_PER_M, PhysicalScaleManifest, ScaleEvidenceStatus,
)
from tokareconbench.common.types import PreparedFrame
from rdsbench.views.builders_v2 import BasicViewConfigV2, build_basic_views_v2
from rdsbench.views.schema import EXLSlice, SensorType, CoilType
from rdsbench.views.splat import GaussianSplatConfig

VERSION = "tokareconbench.preprocessing.v1"
SEMANTICS = ("flux_loop", "magnetic_probe", "cs_current", "pf_current", "psi")
CROSS_DEVICE_TASKS = frozenset(("T4", "T5"))
# Coordinates, directions, type/validity flags and query coordinates keep their
# physical meaning.  In particular query coordinates must still agree with
# native axes used by POD/decode interpolation.
FIELD_RMS_COLUMNS = tuple(range(4, 24))
SENSOR_RMS_COLUMNS = (7, 10, 11)
COIL_RMS_COLUMNS = (6, 7, 8)


class _StaticViewKernels:
    """Reuse static CPU Gaussian kernels without caching sample values.

    The original builders and reduction order remain intact. Scoped function
    copies supply the cache without changing module globals (readers may run
    in separate prefetch threads). Keys include physical layout, grid, dtype,
    spread and full splat policy; validity, gains and observations stay dynamic.
    """
    def __init__(self, max_bytes=128 * 1024**2):
        from rdsbench.views import builders, builders_v2, splat
        self.max_bytes, self.bytes, self.kernels = max_bytes, 0, OrderedDict()
        self.original = splat.gaussian_kernels

        def scoped(function, **overrides):
            copied = types.FunctionType(function.__code__, {**function.__globals__, **overrides},
                                        function.__name__, function.__defaults__, function.__closure__)
            copied.__kwdefaults__ = function.__kwdefaults__
            return copied

        raster = scoped(splat.gaussian_splat, gaussian_kernels=self.get)
        value = scoped(splat.gaussian_value_and_density, gaussian_splat=raster)
        field = scoped(builders._build_geofield, gaussian_splat=raster, gaussian_value_and_density=value)
        base = scoped(builders.build_basic_views, _build_geofield=field)
        carriers = scoped(builders_v2._coil_carriers, gaussian_value_and_density=value)
        self.build = scoped(builders_v2.build_basic_views_v2,
                            build_basic_views=base, _coil_carriers=carriers)

    def get(self, r, z, positions, *, config, rms_spreads_rz_bar=None):
        # Preparing directly on a GPU remains supported without host copies or
        # an unbounded per-device cache. Production prefetch prepares on CPU.
        tensors = (r, z, positions, rms_spreads_rz_bar)
        if r.device.type != "cpu" or any(t is not None and t.requires_grad for t in tensors):
            return self.original(r, z, positions, config=config, rms_spreads_rz_bar=rms_spreads_rz_bar)
        key = (r.dtype, config, *((None if t is None else (tuple(t.shape), t.numpy().tobytes())) for t in tensors))
        if key not in self.kernels:
            result = self.original(r, z, positions, config=config, rms_spreads_rz_bar=rms_spreads_rz_bar)
            size = result.numel() * result.element_size()
            if size > self.max_bytes:
                return result
            while self.kernels and self.bytes + size > self.max_bytes:
                _, (old, old_size) = self.kernels.popitem(last=False)
                self.bytes -= old_size
            self.kernels[key] = (result, size)
            self.bytes += size
        self.kernels.move_to_end(key)
        return self.kernels[key][0]


def basic_view_config():
    return BasicViewConfigV2(splat=GaussianSplatConfig(
        bandwidth_r_bar=.20, bandwidth_z_bar=.20, truncate_sigma=4.,
        boundary_mode="preserve_truncated_probability_mass",
        kernel_normalization="continuous_probability_mass",
        value_normalization="divide_by_valid_density", epsilon=1e-12,
        version="rdsbench.gaussian-splat.v2"))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class _Moments:
    """Merge block moments in FP64 without retaining observations."""
    def __init__(self):
        self.count, self.weight, self.mean, self.m2 = 0, 0., 0., 0.

    def add(self, values, weight=1.):
        values = np.asarray(values, dtype=np.float64).ravel()
        if not values.size:
            return
        if not np.isfinite(values).all():
            raise ValueError("nonfinite training values in preprocessing fit")
        count = values.size
        mean = float(values.mean())
        delta = mean - self.mean
        mass = count * weight
        total = self.weight + mass
        self.m2 += float(np.square(values - mean).sum()) * weight + delta * delta * self.weight * mass / total
        self.mean += delta * mass / total
        self.count += count
        self.weight = total

    def add_group(self, other):
        if not other.weight:
            return
        delta = other.mean - self.mean
        total = self.weight + 1.
        self.m2 += other.m2 / other.weight + delta * delta * self.weight / total
        self.mean += delta / total
        self.weight = total
        self.count += other.count

    def finish(self):
        if not self.count:
            return {"count": 0, "center": 0., "scale": 1., "fallback": "absent_unit_scale"}
        std = float(np.sqrt(max(self.m2 / self.weight, 0.)))
        constant = std <= 1e-12 * max(abs(self.mean), 1.)
        return {"count": int(self.count), "center": self.mean,
                "scale": 1. if constant else std,
                "fallback": "constant_unit_scale" if constant else "none"}


def _scale_dict(scales):
    result = {}
    for domain, scale in (scales or {}).items():
        if isinstance(scale, dict):
            scale = dict(scale)
            if "r0" in scale:
                # Compact public configuration; B0 is always explicit. These
                # reference choices are not claims of measured toroidal field.
                required = {key: float(scale[key]) for key in ("r0", "z0", "a0", "b0")}
                scale = {"scale_id": scale.get("scale_id", str(domain) + "-engineering-reference"),
                    "source_release_id": scale.get("source_release_id", "explicit-config"),
                    "source_sha256": hashlib.sha256(_json(scale).encode()).hexdigest(),
                    "evidence_status": scale.get("evidence_status", "candidate"),
                    "r0_m": required["r0"], "z0_m": required["z0"],
                    "a0_m": required["a0"], "b0_t": required["b0"],
                    "coordinate_convention": scale.get("coordinate_convention", "R-major-radius-m; Z-vertical-m")}
            scale["evidence_status"] = ScaleEvidenceStatus(scale["evidence_status"])
            scale = PhysicalScaleManifest(**scale)
        if not isinstance(scale, PhysicalScaleManifest):
            raise TypeError("physical scales must be PhysicalScaleManifest values")
        result[str(domain)] = scale
    return result


class Preprocessor:
    """A frozen transform shared by training, evaluation, plotting and resume.

    ``domain`` is a configuration key, never a model feature. Cross-device
    runs use the source transform statistics with each domain's own explicit
    physical scale. Target-train/validation/test records never enter ``fit``.
    """
    def __init__(self, manifest):
        if manifest.get("version") != VERSION:
            raise ValueError("unsupported preprocessing version")
        self.manifest = json.loads(_json(manifest))
        self.task = manifest["task"]
        self.scales = _scale_dict(manifest["physical_scales"])
        self.statistics = self.manifest["statistics"]
        self.postview = self.manifest["postview"]
        self.view_config = basic_view_config()
        self.identity = {"version": VERSION, "task": self.task, "mode": manifest["mode"],
                         "sha256": hashlib.sha256(_json(self.manifest).encode()).hexdigest()}
        self._geometry_cache = {}
        self._tensor_scales = {}
        self._static_views = _StaticViewKernels()

    @classmethod
    def fit(cls, factory, task, scales=None, *, source_domain=None,
            postview_limit=256, calibration_seed=1101, device="cpu"):
        """Fit only the supplied source/train factory, with two bounded-memory passes.

        Factory items are ``frame`` (when ``source_domain`` is given), or
        ``(frame, domain)``. A fixed random, group-balanced source subset defines
        view RMS; its IDs, count and seed are saved explicitly. Set the limit
        to ``None`` to use the complete allowed source training pool.
        """
        if task not in ("T1", "T2", "T3", "T4", "T5"):
            raise ValueError("task must be T1 through T5")
        scales = _scale_dict(scales)
        if task in CROSS_DEVICE_TASKS and not scales:
            raise ValueError("T4/T5 require explicit physical scales for source and target domains")
        if task not in CROSS_DEVICE_TASKS and scales:
            raise ValueError("T1/T2/T3 do not use physical nondimensionalization")
        if postview_limit is not None and postview_limit < 1:
            raise ValueError("postview_limit must be positive or None")

        statistics = {name: _Moments() for name in SEMANTICS}
        grouped, group_counts = {}, {}
        manifest = {"version": VERSION, "task": task,
            "mode": "cross_device" if task in CROSS_DEVICE_TASKS else "within_device",
            "physical_scales": {key: asdict(value) for key, value in scales.items()},
            "statistics": {}, "postview": {},
            "estimator": "streaming_group_macro_mean_std_then_group_balanced_view_rms",
            "gauge": "provider_gauge_preserved; native_area_gauge_alignment_at_evaluation",
            "view_config_sha256": basic_view_config().content_digest}
        provisional = cls(manifest)
        source_ids, source_count, domains = hashlib.sha256(), 0, set()

        def item_parts(item):
            if isinstance(item, tuple) and len(item) == 2 and hasattr(item[0], "sample"):
                frame, domain = item
            else:
                frame, domain = item, source_domain
            if not hasattr(frame, "sample") or not hasattr(frame, "record"):
                raise TypeError("fit factory must yield PhysicalFrames")
            domain = str(domain or frame.record.get("domain", "source"))
            role = frame.record.get("role", "train")
            if role not in ("train", "source_train"):
                raise ValueError(f"preprocessing fit received {role}; only source/train records are allowed")
            if source_domain is not None and domain != source_domain:
                raise ValueError("preprocessing fit received a different source domain")
            return frame, domain

        statistics_factory = getattr(factory, "iter_statistics", None)
        for item in (statistics_factory() if callable(statistics_factory) else factory()):
            frame, domain = item_parts(item)
            domains.add(domain)
            # Statistics consume arrays directly. Rebuilding every per-record
            # sensor/geometry DTO would repeat Python validation over billions
            # of target pixels before the first optimizer step.
            sample = frame.sample
            psi_divisor, b_divisor, current_factor = provisional._factors(domain)
            group = str(frame.record.get("group_id", frame.record.get("sample_id")))
            group_counts[group] = group_counts.get(group, 0) + 1
            if group not in grouped:
                grouped[group] = {name: _Moments() for name in SEMANTICS}
            values = {name: [] for name in SEMANTICS}
            for sensor in sample.sensors:
                if sensor.measurement_usable:
                    key = "flux_loop" if sensor.sensor_type is SensorType.FLUX_LOOP else "magnetic_probe"
                    values[key].append(sensor.value / (psi_divisor if key == "flux_loop" else b_divisor))
            for coil in sample.coils:
                if coil.installed and coil.valid:
                    key = "cs_current" if coil.coil_type is CoilType.CS else "pf_current"
                    values[key].append(coil.ampere_turn * current_factor)
            values["psi"] = np.asarray(sample.target_psi)[np.asarray(sample.target_mask)] / psi_divisor
            frame_weight = float(frame.record.get("stat_weight", 1.))
            if not np.isfinite(frame_weight) or frame_weight <= 0:
                raise ValueError("stat_weight must be finite and positive")
            for name, array in values.items():
                if len(array):
                    grouped[group][name].add(array, frame_weight / len(array))
            source_count += 1
            source_ids.update(_json([domain, frame.record.get("sample_id")]).encode() + b"\n")
        for moments in grouped.values():
            for name, moment in moments.items():
                statistics[name].add_group(moment)
        if not source_count or not statistics["psi"].count:
            raise ValueError("preprocessing requires nonempty source training labels")
        if len(domains) != 1:
            raise ValueError("fit must use one source domain; target statistics cannot be mixed in")
        manifest["statistics"] = {key: value.finish() for key, value in statistics.items()}
        if not statistics["flux_loop"].count:
            manifest["statistics"]["flux_loop"].update(center=0.,
                scale=manifest["statistics"]["psi"]["scale"],
                fallback="source_psi_scale_no_observed_source_loops")
        manifest["fit"] = {"source_domains": sorted(domains), "records": source_count,
            "groups": len(group_counts), "weighting": "groups_equal; frames_equal_within_group; values_equal_within_frame",
            "record_ids_sha256": source_ids.hexdigest(), "roles": ["train", "source_train"],
            "target_statistics_used": False}
        provisional = cls(manifest)
        sums = {"field": np.zeros(24), "sensor": np.zeros(12), "coil": np.zeros(12)}
        counts = {key: 0 for key in sums}
        view_count, view_ids = 0, hashlib.sha256()
        rng = np.random.default_rng(calibration_seed)
        quota = {group: 0 for group in group_counts}
        remaining = min(source_count, postview_limit or source_count)
        while remaining:
            available = [group for group, count in group_counts.items() if quota[group] < count]
            for index in rng.permutation(len(available)):
                group = available[index]
                quota[group] += 1
                remaining -= 1
                if not remaining:
                    break
        selected = {group: set(map(int, rng.choice(group_counts[group], count, replace=False)))
                    for group, count in quota.items() if count}
        positions, calibration_ids = {}, []
        selected_factory = getattr(factory, "iter_selected", None)
        calibration_items = selected_factory(selected) if callable(selected_factory) else factory()
        with torch.no_grad():
            for item in calibration_items:
                frame, domain = item_parts(item)
                group = str(frame.record.get("group_id", frame.record.get("sample_id")))
                if not callable(selected_factory):
                    position = positions.get(group, 0)
                    positions[group] = position + 1
                    if position not in selected.get(group, ()):
                        continue
                views, _, _ = provisional._raw_views(frame, domain, device)
                field = views.field.features.detach().double().cpu().numpy().reshape(24, -1)
                sensor = views.token.sensor_features[~views.token.sensor_padding_mask].detach().double().cpu().numpy().T
                coil = views.token.coil_features[~views.token.coil_padding_mask].detach().double().cpu().numpy().T
                for key, values in (("field", field), ("sensor", sensor), ("coil", coil)):
                    sums[key] += np.square(values).mean(axis=1) / quota[group]
                    counts[key] += 1. / quota[group]
                view_count += 1
                calibration_ids.append(frame.record.get("sample_id"))
                view_ids.update(_json([domain, frame.record.get("sample_id")]).encode() + b"\n")
        if view_count != sum(quota.values()):
            raise ValueError("fit factory must replay the same records for post-view RMS")
        postview = {"estimator": "group_balanced_uniform_source_subset_rms_without_centering",
                    "records": view_count, "record_limit": postview_limit,
                    "seed": calibration_seed, "record_ids": calibration_ids,
                    "record_ids_sha256": view_ids.hexdigest()}
        for key, columns in (("field", FIELD_RMS_COLUMNS), ("sensor", SENSOR_RMS_COLUMNS),
                             ("coil", COIL_RMS_COLUMNS)):
            rms = np.sqrt(sums[key] / max(counts[key], 1))
            scale = np.ones_like(rms)
            for column in columns:
                # All-zero/absent carriers stay at zero; no tiny epsilon can
                # amplify an unseen target type by 10^8 or more.
                if rms[column] > 0:
                    scale[column] = rms[column]
            postview[key + "_scale"] = scale.tolist()
        manifest["postview"] = postview
        return cls(manifest)

    def _factors(self, domain):
        if self.task not in CROSS_DEVICE_TASKS:
            return 1., 1., 1.
        if domain not in self.scales:
            raise ValueError(f"missing physical scale for domain {domain}")
        scale = self.scales[domain]
        return scale.b0_t * scale.a0_m**2, scale.b0_t, MU0_H_PER_M / (scale.b0_t * scale.a0_m)

    def _physical(self, frame, domain):
        """Restore mapped sensor positions to metres, then use domain scales."""
        if self.task not in CROSS_DEVICE_TASKS:
            return frame.geometry, frame.sample
        if domain not in self.scales:
            raise ValueError(f"missing physical scale for domain {domain}")
        scale = self.scales[domain]
        old = frame.geometry
        lr = (float(frame.r[-1]) - float(frame.r[0])) / (old.r_bar[-1] - old.r_bar[0])
        lz = (float(frame.z[-1]) - float(frame.z[0])) / (old.z_bar[-1] - old.z_bar[0])
        if not np.isclose(lr, lz, rtol=1e-8, atol=1e-12):
            raise ValueError("wall SDF conversion requires the provider's isotropic geometry length")
        cr = float(frame.r[0]) - old.r_bar[0] * lr
        cz = float(frame.z[0]) - old.z_bar[0] * lz
        rfun = lambda value: (cr + value * lr - scale.r0_m) / scale.a0_m
        zfun = lambda value: (cz + value * lz - scale.z0_m) / scale.a0_m
        cache_key = (id(old), domain)
        cached = self._geometry_cache.get(cache_key)
        if cached is not None and cached[0] is old:
            geometry = cached[1]
        else:
            geometry = replace(old,
                r_bar=tuple((np.asarray(frame.r) - scale.r0_m) / scale.a0_m),
                z_bar=tuple((np.asarray(frame.z) - scale.z0_m) / scale.a0_m),
                wall_sdf_bar=tuple(np.asarray(old.wall_sdf_bar) * lr / scale.a0_m))
            # A small identity cache avoids rebuilding a 129x129 static wall
            # on every frame; no dataset hashing or eager array cache.
            if len(self._geometry_cache) >= 32:
                self._geometry_cache.pop(next(iter(self._geometry_cache)))
            self._geometry_cache[cache_key] = (old, geometry)
        sensors = []
        for sensor in frame.sample.sensors:
            divisor = scale.b0_t * scale.a0_m**2 if sensor.sensor_type is SensorType.FLUX_LOOP else scale.b0_t
            sensors.append(replace(sensor, r_bar=rfun(sensor.r_bar), z_bar=zfun(sensor.z_bar),
                value=sensor.value / divisor,
                sigma=None if sensor.sigma is None else sensor.sigma / divisor))
        current_factor = MU0_H_PER_M / (scale.b0_t * scale.a0_m)
        coils = tuple(replace(coil,
            r_centroid_bar=rfun(coil.r_centroid_bar), z_centroid_bar=zfun(coil.z_centroid_bar),
            r_rms_spread_bar=coil.r_rms_spread_bar * lr / scale.a0_m,
            z_rms_spread_bar=coil.z_rms_spread_bar * lz / scale.a0_m,
            ampere_turn=coil.ampere_turn * current_factor) for coil in frame.sample.coils)
        sample = EXLSlice.from_arrays(sensors=tuple(sensors), coils=coils,
            target_psi=np.asarray(frame.sample.target_psi) / (scale.b0_t * scale.a0_m**2),
            target_mask=np.asarray(frame.sample.target_mask))
        return geometry, sample

    def _statistical(self, sample):
        sensors = []
        for sensor in sample.sensors:
            key = "flux_loop" if sensor.sensor_type is SensorType.FLUX_LOOP else "magnetic_probe"
            stat = self.statistics[key]
            sensors.append(replace(sensor,
                value=(sensor.value - stat["center"]) / stat["scale"] if sensor.measurement_usable else 0.,
                sigma=sensor.sigma / stat["scale"] if sensor.measurement_usable and sensor.sigma is not None else None))
        coils = []
        for coil in sample.coils:
            stat = self.statistics["cs_current" if coil.coil_type is CoilType.CS else "pf_current"]
            coils.append(replace(coil, ampere_turn=(coil.ampere_turn - stat["center"]) / stat["scale"]
                                 if coil.installed and coil.valid else 0.))
        psi = np.zeros(len(sample.target_psi), dtype=np.float64)
        mask = np.asarray(sample.target_mask)
        stat = self.statistics["psi"]
        psi[mask] = (np.asarray(sample.target_psi)[mask] - stat["center"]) / stat["scale"]
        return EXLSlice.from_arrays(sensors=tuple(sensors), coils=tuple(coils), target_psi=psi, target_mask=mask)

    def _raw_views(self, frame, domain, device):
        geometry, physical = self._physical(frame, domain)
        sample = self._statistical(physical)
        views = self._static_views.build(geometry, sample, config=self.view_config, device=device)
        return views, geometry, sample

    def prepare(self, frame, domain, *, device="cpu"):
        """Produce model views and loss axes while retaining original scoring data."""
        with torch.no_grad():
            views, geometry, _ = self._raw_views(frame, domain, device)
            key = str(views.field.features.device)
            if key not in self._tensor_scales:
                self._tensor_scales[key] = {name: torch.tensor(self.postview[name + "_scale"],
                    dtype=torch.float32, device=device) for name in ("field", "sensor", "coil")}
            scales = self._tensor_scales[key]
            field = replace(views.field, features=views.field.features / scales["field"][None, :, None, None])
            token = replace(views.token, sensor_features=views.token.sensor_features / scales["sensor"],
                            coil_features=views.token.coil_features / scales["coil"])
            views = replace(views, field=field, token=token)
        return PreparedFrame(frame, views,
            torch.tensor(geometry.r_bar, dtype=torch.float32, device=device),
            torch.tensor(geometry.z_bar, dtype=torch.float32, device=device),
            torch.tensor(_weights(np.asarray(frame.r), np.asarray(frame.z)), dtype=torch.float32, device=device))

    def inverse_psi(self, values, domain):
        """Return Wb/rad in the provider gauge; never use a target label offset."""
        stat = self.statistics["psi"]
        if not isinstance(values, (np.ndarray, torch.Tensor)):
            values = np.asarray(values)
        result = values * stat["scale"] + stat["center"]
        if self.task in CROSS_DEVICE_TASKS:
            if domain not in self.scales:
                raise ValueError(f"missing physical scale for domain {domain}")
            scale = self.scales[domain]
            result = result * (scale.b0_t * scale.a0_m**2)
        return result

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["Preprocessor", "VERSION", "CROSS_DEVICE_TASKS"]
