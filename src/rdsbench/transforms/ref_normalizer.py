"""Frame-balanced, semantic-type robust normalization for REF experiments.

Inputs have correct physical units and upstream coordinate/gauge transforms,
but their signals and psi have NOT had statistical normalization applied. The
EXLSlice DTO is a transport container here, not a certificate of physical data.
No channel ordinal, device identity, solver weight or held-out sample contributes.

Exact weighted medians use bounded on-disk NumPy structured arrays and in-place
sorting. This is not a streaming quantile approximation. All fit values are
stored (16 bytes/value); one type is memory mapped at a time. The caller must
reserve the stated scratch/mapped-address limits and enforce runtime/RSS through
check(). T3 gives each trajectory half the mass, then each usable frame and each
usable value in that frame equal shares. Other fits give usable frames equal
mass. A type absent from one required trajectory remains unfitted, not borrowed
from a different type or target domain. MAD floor is explicitly max(1.4826*MAD,
epsilon), consistent with the prior robust normalizer; constant/MAD-zero status
is recorded. Geometry, turns, multiplier, polarity and masks are never fitted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from rdsbench.views.schema import CoilType, EXLSlice, SensorType

SCHEMA = 'rdsbench.ref-semantic-normalizer.v1'
SEMANTICS = ('flux_loop', 'magnetic_probe', 'cs_ampere_turn', 'pf_ampere_turn', 'psi')
UNITS = {'flux_loop': 'Wb/rad', 'magnetic_probe': 'T',
         'cs_ampere_turn': 'A-turn', 'pf_ampere_turn': 'A-turn', 'psi': 'Wb/rad'}
POLICIES = {'T2-REF-2TRAJ-v1': 'fold_train_only',
            'T3-REF-S2R-v1': 'equal_trajectory_train_only',
            'T5-REF-QFRAME-v1': 'iter_source_train_only',
            'T4-MAST-EXL-v1': 'mast_source_train_only'}
PAIR = np.dtype([('value', '<f8'), ('weight', '<f8')])
BLOCK_VALUES = 131072  # 2 MiB pair block, <=8 MiB simultaneous numerical work arrays.
GIB = 1024**3


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _sha(value, label):
    _need(type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value), label + ' must be SHA256')


@dataclass(frozen=True)
class RefSample:
    sample_id: str
    group_id: str
    sample: EXLSlice


def _values(sample):
    _need(isinstance(sample, EXLSlice), 'EXLSlice transport required')
    values = {key: [] for key in SEMANTICS}
    for sensor in sample.sensors:
        if sensor.measurement_usable:
            key = 'flux_loop' if sensor.sensor_type is SensorType.FLUX_LOOP else 'magnetic_probe'
            values[key].append(sensor.value)
    for coil in sample.coils:
        if coil.installed and coil.valid:
            values['cs_ampere_turn' if coil.coil_type is CoilType.CS else 'pf_ampere_turn'].append(coil.ampere_turn)
    _need(len(sample.target_psi) == len(sample.target_mask) and len(sample.target_psi) <= BLOCK_VALUES,
          'single frame exceeds bounded psi block or has inconsistent mask')
    values['psi'] = [v for v, valid in zip(sample.target_psi, sample.target_mask) if valid]
    _need(bool(values['psi']), 'fit frame has no valid psi; freeze QC before fitting')
    arrays = {key: np.asarray(value, dtype='<f8') for key, value in values.items()}
    _need(all(a.ndim == 1 and a.size <= BLOCK_VALUES and bool(np.isfinite(a).all()) for a in arrays.values()),
          'nonfinite usable value or oversized semantic frame')
    return arrays


def _path(value, exists):
    path = Path(value).absolute()
    _need(path.resolve(strict=exists) == path, 'noncanonical/symlink workspace path')
    return path


def _file_identity(info):
    return info.st_dev, info.st_ino


def _quantile_half(array, total_weight, check):
    """Midpoint at exact half-mass ties, otherwise first crossing; float64 math.

    A sorted array is scanned with vectorized block cumsums; no Python operation
    per pixel and no O(N) auxiliary cumsum array. Equal-weight even populations
    use the usual midpoint median. A 16-ulp accumulation tie tolerance is explicit
    and symmetric; it does not introduce an approximate quantile/sample sketch.
    """
    threshold = total_weight / 2
    tolerance = 16 * np.finfo(np.float64).eps * total_weight
    before = np.longdouble(0.)
    for start in range(0, len(array), BLOCK_VALUES):
        check()
        stop = min(len(array), start + BLOCK_VALUES)
        cumulative = np.cumsum(array['weight'][start:stop], dtype=np.longdouble) + before
        if cumulative[-1] < threshold - tolerance:
            before = cumulative[-1]
            continue
        index = min(int(np.searchsorted(cumulative, threshold - tolerance, side='left')), len(cumulative) - 1)
        position = start + index
        value = float(array['value'][position])
        if abs(float(cumulative[index]) - threshold) <= tolerance and position + 1 < len(array):
            other = float(array['value'][position + 1])
            value = value / 2 + other / 2  # avoids overflow in (value+other)/2.
        return value
    raise ValueError('weighted median failed to cross positive mass')


def _fit_type(path, opened_identity, size, segments, group_count, check, max_mapped_bytes):
    _need(size > 0 and size % PAIR.itemsize == 0 and size <= max_mapped_bytes, 'type mapping limit exceeded')
    fd = os.open(path, os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'r+b') as stream:
        info = os.fstat(stream.fileno())
        _need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == size and
              _file_identity(info) == opened_identity, 'own scratch file changed')
        array = np.memmap(stream, dtype=PAIR, mode='r+', shape=(size // PAIR.itemsize,))
        try:
            for start, count, group in segments:
                check()
                array['weight'][start:start + count] *= 1. / (len(group_count) * group_count[group])
            # NumPy structured quicksort is in-place: no whole-data argsort/index
            # allocation. Mapped pages can be resident; caller RSS remains real.
            check()
            array.sort(order=['value', 'weight'], kind='quicksort')
            check()
            mass_parts = []
            for start in range(0, len(array), BLOCK_VALUES):
                check()
                mass_parts.append(float(np.sum(array['weight'][start:start + BLOCK_VALUES], dtype=np.longdouble)))
            total = math.fsum(mass_parts)
            _need(math.isfinite(total) and total > 0, 'invalid semantic fit mass')
            minimum, maximum = float(array['value'][0]), float(array['value'][-1])
            center = _quantile_half(array, total, check)
            for start in range(0, len(array), BLOCK_VALUES):
                check()
                stop = min(len(array), start + BLOCK_VALUES)
                deviation = np.abs(array['value'][start:stop] - center)
                _need(bool(np.isfinite(deviation).all()), 'MAD deviation overflow')
                array['value'][start:stop] = deviation
            array.sort(order=['value', 'weight'], kind='quicksort')
            check()
            mad = _quantile_half(array, total, check)
            array.flush()
            _need(_file_identity(os.fstat(stream.fileno())) == opened_identity and
                  os.fstat(stream.fileno()).st_size == size, 'scratch identity changed while sorting')
            return center, mad, minimum, maximum, total
        finally:
            array._mmap.close()


def fit_normalizer(samples_factory, *, protocol_id, policy, split_sha256, input_sha256,
                   transform_sha256, train_ids, group_by_id, workspace, units=None, epsilon=1e-12,
                   max_scratch_bytes=16 * GIB, max_mapped_bytes=16 * GIB,
                   max_metadata_bytes=128 * 1024**2, check=None):
    """Fit only the exact caller-frozen training population and emit a manifest.

    samples_factory() yields every RefSample exactly once, in a caller-explicit
    order; IDs outside train_ids, duplicate or absent IDs are errors. For T2 the
    population has one trajectory; T3 exactly two; T5 is ITER source train only
    (its validation and T1 sealed-test IDs must already be excluded by caller's
    frozen split). No target samples are accepted to repair absent source types.
    workspace must not exist. Budget is for these derived fit files, not the
    entire project. Failure retains its partial scratch for diagnosis/accounting.
    Successful cleanup removes exactly this invocation's files, retains the
    directory and writes NORMALIZER.json (0444). Returned manifest includes its
    canonical content_sha256; the wrapper returns the actual file reference too.
    """
    check = check or (lambda: None)
    _need(protocol_id in POLICIES and policy == POLICIES[protocol_id], 'protocol normalization policy mismatch')
    _need(callable(samples_factory), 'a one-pass sample factory is required')
    for key, value in (('split', split_sha256), ('input', input_sha256), ('physical transform', transform_sha256)):
        _sha(value, key)
    units = dict(UNITS if units is None else units)
    _need(units == UNITS, 'semantic units must be Wb/rad, T and A-turn after upstream conversion')
    _need(type(epsilon) in (float, int) and math.isfinite(epsilon) and epsilon > 0, 'positive finite epsilon required')
    for value in (max_scratch_bytes, max_mapped_bytes, max_metadata_bytes):
        _need(type(value) is int and value > 0, 'positive explicit fit limits required')
    ids = tuple(train_ids)
    _need(ids and len(set(ids)) == len(ids) and all(type(s) is str and 0 < len(s) <= 1024 for s in ids), 'unique explicit train IDs required')
    _need(type(group_by_id) is dict and set(group_by_id) == set(ids) and
          all(type(g) is str and bool(g) for g in group_by_id.values()), 'exact train ID to original group mapping required')
    original_groups = set(group_by_id.values())
    _need(policy != 'fold_train_only' or len(original_groups) == 1, 'T2 fit must contain one train trajectory')
    _need(policy != 'equal_trajectory_train_only' or len(original_groups) == 2, 'T3 fit must contain two trajectories')
    metadata_used = len(canonical({'ids': ids, 'groups': group_by_id}))
    _need(metadata_used <= max_metadata_bytes, 'fit population metadata limit exceeded')
    path = _path(workspace, exists=False)
    _need(not path.exists() and path.parent.is_dir(), 'fit workspace must be new with existing parent')
    check()
    path.mkdir(mode=0o700)
    owned, streams, sizes = {}, {}, {key: 0 for key in SEMANTICS}
    segments = {key: [] for key in SEMANTICS}
    frames = {key: Counter() for key in SEMANTICS}
    seen, stream_hash, fit_order = set(), hashlib.sha256(), []
    expected_ids = set(ids)
    declared_groups = original_groups if policy == 'equal_trajectory_train_only' else {'all-frames'}
    scratch_used = 0
    try:
        for key in SEMANTICS:
            file_path = path / (key + '.fit-values.partial')
            fd = os.open(file_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
            streams[key] = os.fdopen(fd, 'w+b', buffering=0)
            owned[key] = (file_path, _file_identity(os.fstat(fd)))
        for record in samples_factory():
            check()
            _need(isinstance(record, RefSample) and record.sample_id in expected_ids and record.sample_id not in seen and
                  group_by_id[record.sample_id] == record.group_id, 'fit accessed undeclared/duplicate/nontrain ID or changed group')
            arrays = _values(record.sample)
            group = group_by_id[record.sample_id] if policy == 'equal_trajectory_train_only' else 'all-frames'
            header = {'sample_id': record.sample_id, 'group_id': record.group_id, 'types': {}}
            for key in SEMANTICS:
                values = arrays[key]
                count = int(values.size)
                header['types'][key] = {'count': count, 'values_f64le_sha256': hashlib.sha256(values.tobytes()).hexdigest()}
                if not count:
                    continue
                size = count * PAIR.itemsize
                _need(scratch_used + size + max_metadata_bytes <= max_scratch_bytes,
                      'fit scratch budget exhausted (metadata reserve included)')
                data = np.empty(count, dtype=PAIR)
                data['value'], data['weight'] = values, 1. / count
                _need(streams[key].write(data.tobytes()) == size, 'short fit scratch write')
                segments[key].append((sizes[key] // PAIR.itemsize, count, group))
                metadata_used += 128  # conservative bounded tuple/int bookkeeping per segment.
                frames[key][group] += 1
                sizes[key] += size
                scratch_used += size
            stream_hash.update(canonical(header) + b'\n')
            seen.add(record.sample_id)
            fit_order.append(record.sample_id)
            metadata_used += len(canonical(record.sample_id)) + 1
            # Compact segments are bounded by metadata, independent of pixels.
            _need(metadata_used <= max_metadata_bytes,
                  'fit segment/population metadata budget exceeded')
            del arrays, record
        _need(seen == expected_ids, 'fit omitted declared training samples')
        for key, stream in streams.items():
            stream.flush()
            os.fsync(stream.fileno())
            _need(os.fstat(stream.fileno()).st_size == sizes[key], 'scratch accounting mismatch')
        for stream in streams.values():
            stream.close()
        streams.clear()
        statistics = {}
        for key in SEMANTICS:
            check()
            base = {'unit': units[key], 'usable_values': sizes[key] // PAIR.itemsize,
                    'usable_frames_by_weight_group': dict(sorted(frames[key].items())),
                    'required_weight_groups': sorted(declared_groups),
                    'missing_weight_groups': sorted(declared_groups - set(frames[key])),
                    'total_fit_frames': len(ids)}
            if set(frames[key]) != declared_groups:
                _need(key != 'psi', 'psi missing from a required training group')
                statistics[key] = {**base, 'status': 'unfitted_missing_type_or_group',
                                   'center': None, 'scale': None, 'mad': None, 'fallback': None}
            else:
                center, mad, minimum, maximum, mass = _fit_type(owned[key][0], owned[key][1], sizes[key],
                                            segments[key], frames[key], check, max_mapped_bytes)
                unbounded = 1.4826 * mad
                _need(math.isfinite(unbounded), 'scaled MAD overflow')
                scale = max(unbounded, float(epsilon))
                statistics[key] = {**base, 'status': 'fitted', 'center': center, 'scale': scale, 'mad': mad,
                    'minimum': minimum, 'maximum': maximum, 'fit_weight_mass': mass,
                    'constant': minimum == maximum,
                    'fallback': 'epsilon_floor' if unbounded < epsilon else 'none'}
        manifest = {'schema': SCHEMA, 'protocol_id': protocol_id, 'policy': policy,
                    'split_sha256': split_sha256, 'input_sha256': input_sha256, 'physical_transform_sha256': transform_sha256,
                    'units': units, 'fit_sample_ids': fit_order, 'fit_group_by_id': dict(sorted(group_by_id.items())),
                    'fit_stream_sha256': stream_hash.hexdigest(), 'statistics': statistics,
                    'estimator': 'semantic_weighted_median_and_1.4826_weighted_MAD', 'epsilon': float(epsilon),
                    'weighting': 'equal_trajectory_then_usable_frame_then_usable_value' if policy == 'equal_trajectory_train_only'
                                 else 'equal_usable_frame_then_usable_value',
                    'median_tie_policy': 'midpoint_at_half_mass_float64_tolerance_16eps',
                    'weight_accumulation': 'longdouble_block_cumsum_then_fsum_block_totals',
                    'longdouble_mantissa_bits': int(np.finfo(np.longdouble).nmant),
                    'missing_frame_policy': 'renormalize_over_usable_frames_within_each_required_group_and_report_counts',
                    'coordinate_geometry_fitted': False, 'channel_indices_matched_across_devices': False,
                    'target_domain_statistics_used': False, 'truth_or_physics_qualification_granted': False,
                    'limits': {'scratch_bytes': max_scratch_bytes, 'mapped_type_bytes': max_mapped_bytes,
                               'metadata_bytes': max_metadata_bytes, 'numeric_block_values': BLOCK_VALUES},
                    'scratch_value_bytes_peak': scratch_used, 'largest_mapped_type_bytes': max(sizes.values()),
                    'physical_memory_hard_limit_enforced_by_caller': True,
                    'sorted_value_storage_dtype': PAIR.descr,
                    'creator_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        # Success-only, exact own-file cleanup. Errors keep counted diagnostics.
        for file_path, file_id in owned.values():
            info = file_path.lstat()
            _need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and _file_identity(info) == file_id,
                  'refuse cleanup of replaced fit file')
        for file_path, _ in owned.values():
            check()
            file_path.unlink()
        manifest['scratch_cleanup'] = 'own_value_files_removed_after_success'
        manifest['content_sha256'] = digest(manifest)
        raw = canonical(manifest)
        _need(len(raw) <= max_metadata_bytes, 'normalizer manifest metadata limit exceeded')
        final = path / 'NORMALIZER.json'
        fd = os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        with os.fdopen(fd, 'wb') as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
            os.fchmod(output.fileno(), 0o444)
        return {'manifest': manifest, 'reference': {'path': str(final), 'bytes': len(raw),
                'sha256': hashlib.sha256(raw).hexdigest()}, 'normalizer_sha256': manifest['content_sha256']}
    finally:
        for stream in streams.values():
            stream.close()


def validate_manifest(manifest):
    _need(type(manifest) is dict and manifest.get('schema') == SCHEMA, 'semantic normalizer manifest required')
    value = dict(manifest)
    expected = value.pop('content_sha256', None)
    _sha(expected, 'normalizer content')
    _need(digest(value) == expected and manifest['units'] == UNITS and
          POLICIES.get(manifest['protocol_id']) == manifest['policy'], 'normalizer identity/units/policy mismatch')
    _need(set(manifest['statistics']) == set(SEMANTICS), 'semantic type set changed')
    for key, item in manifest['statistics'].items():
        _need(item['unit'] == UNITS[key] and item['status'] in ('fitted', 'unfitted_missing_type_or_group'), 'invalid semantic status')
        if item['status'] == 'fitted':
            _need(all(type(item[k]) in (float, int) and math.isfinite(item[k]) for k in ('center', 'scale', 'mad')) and
                  item['scale'] > 0 and item['mad'] >= 0 and item['scale'] == max(1.4826 * item['mad'], manifest['epsilon']),
                  'invalid semantic robust statistics')
    return manifest


def _statistic(manifest, key):
    result = manifest['statistics'][key]
    _need(result['status'] == 'fitted', 'cannot apply source-unfitted semantic type: ' + key)
    return result


def transform_psi(values, manifest, *, inverse=False):
    validate_manifest(manifest)
    stats = _statistic(manifest, 'psi')
    array = np.asarray(values, dtype=np.float64)
    _need(array.size <= BLOCK_VALUES and bool(np.isfinite(array).all()), 'bounded finite psi required')
    result = array * stats['scale'] + stats['center'] if inverse else (array - stats['center']) / stats['scale']
    _need(bool(np.isfinite(result).all()), 'psi normalization overflow')
    return result


def inverse_psi(values, manifest):
    return transform_psi(values, manifest, inverse=True)


def apply_normalizer(sample, manifest):
    """Return a new normalized DTO; no fitting, indexing bridge or geometry edit.

    Calibrated sensor sigma scales by the same positive signal scale, never by
    a solver weight. Invalid/missing values become zero model sentinels; masks,
    installed states, directions and coil parameters remain exactly unchanged.
    Target coordinates are not normalized here. Psi inverse must precede the
    physical/reference evaluator; this module never guesses an amplitude/gauge.
    """
    validate_manifest(manifest)
    _need(isinstance(sample, EXLSlice), 'EXLSlice transport required')
    sensors, coils = [], []
    for sensor in sample.sensors:
        if sensor.measurement_usable:
            key = 'flux_loop' if sensor.sensor_type is SensorType.FLUX_LOOP else 'magnetic_probe'
            stats = _statistic(manifest, key)
            sensors.append(replace(sensor, value=(sensor.value - stats['center']) / stats['scale'],
                         sigma=sensor.sigma / stats['scale'] if sensor.sigma is not None else None))
        else:
            sensors.append(replace(sensor, value=0., sigma=None))
    for coil in sample.coils:
        if coil.installed and coil.valid:
            stats = _statistic(manifest, 'cs_ampere_turn' if coil.coil_type is CoilType.CS else 'pf_ampere_turn')
            coils.append(replace(coil, ampere_turn=(coil.ampere_turn - stats['center']) / stats['scale']))
        else:
            coils.append(replace(coil, ampere_turn=0.))
    target = transform_psi(sample.target_psi, manifest)
    return replace(sample, sensors=tuple(sensors), coils=tuple(coils),
                   target_psi=tuple(float(v) if valid else 0. for v, valid in zip(target, sample.target_mask)))


def self_test(tmp_path, *, check=None):
    """Small remote NumPy/DTO tests only; no raw reader or research certificate."""
    from rdsbench.views.fixtures import analytic_exl_smoke_fixture
    check = check or (lambda: None)
    root = _path(tmp_path, exists=False)
    _need(not root.exists() and root.parent.is_dir(), 'new self-test directory required')
    root.mkdir(mode=0o700)
    _, base = analytic_exl_smoke_fixture()
    def sample(value):
        return replace(base, sensors=tuple(replace(s, value=value, sigma=2. if s.measurement_usable else None) for s in base.sensors),
                       coils=tuple(replace(c, ampere_turn=value) for c in base.coils),
                       target_psi=(value,) * len(base.target_psi))
    fake = hashlib.sha256(b'explicit-manufactured-normalizer-fixture').hexdigest()
    def fit(name, records, policy, protocol):
        return fit_normalizer(lambda: iter(records), protocol_id=protocol, policy=policy,
            split_sha256=fake, input_sha256=fake, transform_sha256=fake,
            train_ids=[r.sample_id for r in records], group_by_id={r.sample_id: r.group_id for r in records},
            workspace=root/name, max_scratch_bytes=8 * 1024**2, max_mapped_bytes=8 * 1024**2,
            max_metadata_bytes=1024**2, check=check)['manifest']
    t2 = fit('fold', [RefSample('a', 'A', sample(0.)), RefSample('b', 'A', sample(2.))],
             'fold_train_only', 'T2-REF-2TRAJ-v1')
    _need(all(math.isclose(r['center'], 1., abs_tol=1e-12) and math.isclose(r['mad'], 1., abs_tol=1e-12)
              for r in t2['statistics'].values() if r['status'] == 'fitted'), 'median/MAD analytic result mismatch')
    # Repeating A frames cannot outweigh B: 3 zero-valued A frames vs one B=10.
    t3 = fit('two-trajectories', [RefSample('a'+str(i), 'A', sample(0.)) for i in range(3)] +
             [RefSample('b', 'B', sample(10.))], 'equal_trajectory_train_only', 'T3-REF-S2R-v1')
    _need(math.isclose(t3['statistics']['psi']['center'], 5., abs_tol=1e-10) and
          math.isclose(t3['statistics']['psi']['mad'], 5., abs_tol=1e-10), 'T3 equal trajectory weighting failed')
    transformed = apply_normalizer(sample(2.), t2)
    back = inverse_psi([v for v, m in zip(transformed.target_psi, transformed.target_mask) if m], t2)
    _need(bool(np.allclose(back, 2., rtol=0, atol=1e-12)), 'psi inverse failed')
    _need(transformed.target_mask == base.target_mask and transformed.coils[0].nturns == base.coils[0].nturns and
          transformed.sensors[0].r_bar == base.sensors[0].r_bar, 'geometry/masks/turns changed')
    _need(math.isclose(transformed.sensors[0].sigma, 2. / t2['statistics']['flux_loop']['scale']), 'sigma did not share scale')
    constant = fit('constant', [RefSample('c', 'A', sample(3.))], 'fold_train_only', 'T2-REF-2TRAJ-v1')
    _need(constant['statistics']['psi']['constant'] and constant['statistics']['psi']['fallback'] == 'epsilon_floor' and
          constant['statistics']['psi']['scale'] == 1e-12, 'constant/MAD floor not explicit')
    missing_sample = replace(sample(1.), sensors=tuple(s for s in sample(1.).sensors if s.sensor_type is SensorType.MAGNETIC_PROBE))
    missing = fit('missing', [RefSample('m', 'A', missing_sample)], 'fold_train_only', 'T2-REF-2TRAJ-v1')
    try:
        apply_normalizer(sample(1.), missing)
    except ValueError as error:
        _need('source-unfitted semantic type' in str(error), 'wrong missing-type refusal')
    else:
        raise AssertionError('absent source semantic was silently filled')
    _need(not list(root.rglob('*.partial')), 'successful fit leaked own scratch')
    return {'schema': 'rdsbench.ref-semantic-normalizer-self-test.v1', 'status': 'pass',
            'case_count': 8, 'source_data_read': False, 'research_result': False,
            'checks': ['median_MAD', 'T3_equal_trajectory', 'psi_inverse', 'geometry_masks_turns',
                       'sigma_scaling', 'constant_floor', 'missing_type_refusal', 'own_scratch_cleanup']}
