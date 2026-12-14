"""Freeze the seven original EXL objects for the approved REF population.

Only source identity, model-independent numeric QC, duplicate components and
explicit time/index draws are produced here. No Common prefix/mapping, model,
normalizer, physics truth, or generator-family independence is inferred.
freeze_exl(source_manifest_ref, output_dir, check=None) writes new readonly
REF_FRAME_QC.jsonl and REF_DATA_MANIFEST.json. Existing output is never reused.
The caller owns global disk/process admission; output content is capped at
16 MiB. Numeric reads are bounded to one native frame at a time.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import stat

import numpy as np

VERSION = 'exl-ref-two-trajectory-population-v1'
QUANTUM = 1e-7  # Numeric bins in ORIGINAL field units, not a physical tolerance.
DRAW_SEEDS = (4101, 4102, 4103)
MODEL_SEEDS = (1101, 1102, 1103)
MODELS = ('geodeeponet', 'geotransformer', 'fno', 'unet')
TRAJECTORIES = {'920566.h5': ('A', 920566, 473), '920598.h5': ('B', 920598, 498)}
FILES = {
    '1.h5': (110631, '8b4316238665f7f383acb14ab97922c927c1b655f628d6699cad53cf2fa25869'),
    '29.h5': (113089, '9f2071482c91e2fd084bbc94d260b5317121415faafdaa5cdb671ba2a9246b4b'),
    '49.h5': (113947, 'bc92520842a98a9c2fd6f96688dc943770c7c31289794a384cbd2f503d7e4c11'),
    '53.h5': (114143, 'cc750fc26e4a2150160138b58155fd6df0e1d75c0731fdb9e4498cd5dcb16f0f'),
    '55.h5': (107401, '2de603dcbb9231a13c6dfb13ad3bac0f1443ab9c4d35a22e154fbace0a02ae18'),
    '920566.h5': (35978682, '6e0690401a6e2ccc641280a41552aa3142396874cbcaff4723c348be32db8790'),
    '920598.h5': (38249284, 'd477494d1acd33413fae3167b7a29be48342de02b84f1460e61acefe0468904a'),
}
REQUIRED_CHANNELS = {'flux': 47, 'mpt': 84, 'mpn': 80, 'CS': None, 'PF': 14}
MAX_OUTPUT = 16 * 1024**2


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _sha(text):
    _need(isinstance(text, str) and len(text) == 64 and all(c in '0123456789abcdef' for c in text), 'invalid lowercase SHA-256')
    return text


def _path(path):
    p = Path(path)
    _need(p.is_absolute() and '..' not in p.parts and p == p.resolve(strict=False), 'absolute symlink-free path required')
    for component in [p, *p.parents]:
        _need(not component.is_symlink(), 'symlink path component')
    return p


def _stat(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode, s.st_nlink]


@contextmanager
def _verified(ref, *, readonly, check):
    p = _path(ref['path'])
    _sha(ref['sha256'])
    _need(type(ref['bytes']) is int and 0 < ref['bytes'] <= 128 * 1024**2, 'source byte bound')
    fd = os.open(p, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(fd)
        _need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size == ref['bytes'], 'source regular/size/link mismatch')
        if readonly:
            _need(stat.S_IMODE(before.st_mode) == 0o444, 'raw object must be readonly 0444')
        def verify():
            check()
            stream.seek(0)
            h = hashlib.sha256()
            while block := stream.read(8 * 1024**2):
                h.update(block)
            _need(h.hexdigest() == ref['sha256'], 'source SHA changed: ' + p.name)
            _need(_stat(before) == _stat(os.fstat(fd)) == _stat(p.stat(follow_symlinks=False)), 'source stat changed: ' + p.name)
            _path(p)
            stream.seek(0)
        verify()
        yield stream, _stat(before)
        verify()


def _dataset(f, path):
    import h5py
    node = f
    for part in path.split('/'):
        _need(isinstance(node, h5py.Group) and isinstance(node.get(part, getlink=True), h5py.HardLink), 'external/soft/missing HDF link: ' + path)
        node = node[part]
    _need(isinstance(node, h5py.Dataset) and node.dtype.kind in 'fiu' and node.shape is not None
          and not node.is_virtual and not node.external, 'unsupported native numeric dataset: ' + path)
    _need(node.ndim <= 3 and math.prod(node.shape) * node.dtype.itemsize <= 128 * 1024**2, 'dataset size exceeds source bound')
    if node.chunks:
        _need(math.prod(node.chunks) * node.dtype.itemsize <= 128 * 1024**2, 'HDF chunk exceeds bound')
    return node


def _units(d):
    value = d.attrs.get('units', '')
    if isinstance(value, bytes):
        value = value.decode('utf-8', errors='strict')
    _need(isinstance(value, str) and len(value) <= 256, 'unsupported units metadata')
    return value


def _numeric_hash(values, quantized=False):
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all():
        return None
    if quantized:
        with np.errstate(over='ignore', invalid='ignore'):
            a = a / QUANTUM
        if not np.isfinite(a).all() or np.max(np.abs(a)) >= np.iinfo(np.int64).max:
            return None
        payload = np.rint(a).astype('<i8').tobytes()
    else:
        a = a.copy(); a[a == 0] = 0
        payload = a.astype('<f8').tobytes()
    return hashlib.sha256(payload).hexdigest()


def _gauge(psi):
    # Same numeric duplicate projection as the existing T1 data helper, not a
    # new physical conversion and not a reference-axis/LCFS fit.
    perimeter = (psi[0].sum() + psi[-1].sum() + psi[1:-1, 0].sum() + psi[1:-1, -1].sum())
    return psi - perimeter / (2 * psi.shape[0] + 2 * psi.shape[1] - 4)


def _read_object(ref, name, check):
    import h5py
    trajectory, expected_shot, expected_count = TRAJECTORIES.get(name, (None, int(name[:-3]), 1))
    rows = []
    with _verified(ref, readonly=True, check=check) as (stream, before):
        with h5py.File(stream, 'r', rdcc_nbytes=8 * 1024**2) as f:
            shot, times, r, z = (_dataset(f, key) for key in ('shot', 'time', 'R', 'Z'))
            _need(shot.shape == () and int(shot[()]) == expected_shot and times.shape == (expected_count,), 'shot/time source contract mismatch')
            _need(r.shape == z.shape == (129,), 'native grid must be original 129 by 129')
            rv, zv = np.asarray(r[()], float), np.asarray(z[()], float)
            grid_valid = bool(np.isfinite(rv).all() and np.isfinite(zv).all() and (np.diff(rv) > 0).all() and (np.diff(zv) > 0).all())
            grid_sha = digest({'R': _numeric_hash(rv), 'Z': _numeric_hash(zv), 'shape': [129, 129]})
            chns = f.get('chns', getlink=True)
            _need(isinstance(chns, h5py.HardLink) and isinstance(f['chns'], h5py.Group), 'native chns group missing')
            channels = {key: _dataset(f, 'chns/' + key) for key in sorted(f['chns'].keys())}
            _need(set(REQUIRED_CHANNELS) <= set(channels) and len(channels) <= 32, 'required observed numeric channel fields absent')
            for key, d in channels.items():
                _need(d.ndim in (1, 2) and d.shape[0] == expected_count and math.prod(d.shape[1:]) <= 4096, 'channel time/shape mismatch: ' + key)
                if key in REQUIRED_CHANNELS:
                    expected = (expected_count,) if REQUIRED_CHANNELS[key] is None else (expected_count, REQUIRED_CHANNELS[key])
                    _need(d.shape == expected, 'owner native shape mismatch: ' + key)
            psi, pa, pb = (_dataset(f, 'inv_result/' + key) for key in ('psi', 'psi_a', 'psi_b'))
            _need(psi.shape == (expected_count, 129, 129) and pa.shape == pb.shape == (expected_count,), 'reference target shape mismatch')
            _need(all(_units(d) == 'Wb/rad' for d in (psi, pa, pb)), 'psi/axis/boundary units must be actual Wb/rad')
            fields = {('chns/' + key): {'shape': list(d.shape), 'dtype': d.dtype.str, 'units': _units(d)} for key, d in channels.items()}
            for key, d in [('shot', shot), ('time', times), ('R', r), ('Z', z), ('inv_result/psi', psi), ('inv_result/psi_a', pa), ('inv_result/psi_b', pb)]:
                fields[key] = {'shape': list(d.shape), 'dtype': d.dtype.str, 'units': _units(d)}
            channel_contract = digest({key: {'row_shape': list(d.shape[1:]), 'units': _units(d)} for key, d in channels.items()})
            # Single-frame fixtures keep their identity/schema but never enter
            # numeric population QC, fingerprints, fits or draw construction.
            if trajectory is not None:
                for index in range(expected_count):
                    check()
                    reasons, unavailable = [], []
                    t = float(times[index]); y = np.asarray(psi[index], dtype=np.float64)
                    axis, boundary = float(pa[index]), float(pb[index])
                    values = {key: np.asarray(d[index], dtype=np.float64).reshape(-1) for key, d in channels.items()}
                    x = np.concatenate(list(values.values()))
                    if not grid_valid: reasons.append('invalid_native_RZ')
                    if not np.isfinite(y).all(): reasons.append('nonfinite_reference_psi')
                    if not (math.isfinite(axis) and math.isfinite(boundary) and math.isfinite(boundary-axis) and abs(boundary-axis) > 1e-12):
                        reasons.append('invalid_reference_axis_boundary_amplitude')
                    bad_channels = [key for key, value in values.items() if not np.isfinite(value).all()]
                    if bad_channels: reasons.append('nonfinite_native_channels')
                    with np.errstate(over='ignore', invalid='ignore'):
                        signatures = {'inputs_exact': _numeric_hash(x), 'inputs_quantized': _numeric_hash(x, True),
                                      'psi_exact': _numeric_hash(y), 'psi_gauge_quantized': _numeric_hash(_gauge(y), True)}
                    for key, value in list(signatures.items()):
                        if value is None:
                            unavailable.append(key)
                        else:
                            context = channel_contract if key.startswith('inputs') else grid_sha
                            signatures[key] = digest({'numeric_sha256': value, 'context_sha256': context})
                    rows.append({'frame_id': trajectory + ':' + str(index), 'trajectory_id': trajectory, 'shot_id': expected_shot,
                                 'original_time_index': index, 'time_raw': t if math.isfinite(t) else None,
                                 'time_status': 'finite_raw_value' if math.isfinite(t) else 'nonfinite_use_explicit_index_coordinate',
                                 'source_name': name, 'source_sha256': ref['sha256'], 'source_bytes': ref['bytes'],
                                 'psi_axis': axis if math.isfinite(axis) else None, 'psi_boundary': boundary if math.isfinite(boundary) else None,
                                 'grid_sha256': grid_sha, 'native_channel_contract_sha256': channel_contract,
                                 'qc_status': 'PASS' if not reasons else 'EXCLUDED', 'qc_reasons': reasons,
                                 'nonfinite_channel_fields': bad_channels, 'fingerprints': signatures,
                                 'fingerprints_unavailable': unavailable, 'known_state_id': None})
    return {'name': name, 'path': ref['path'], 'bytes': ref['bytes'], 'sha256': ref['sha256'],
            'stat_identity': before, 'shot_id': expected_shot, 'time_count': expected_count,
            'trajectory_id': trajectory, 'role': 'trajectory_population' if trajectory else 'engineering_only',
            'fields': fields, 'grid_valid': grid_valid, 'full_source_sha256_before_after_verified': True}, rows


def _duplicates(rows):
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a, b)] = min(a, b)
    seen, links = {}, []
    for i, row in enumerate(rows):
        for kind, value in row['fingerprints'].items():
            if value is None: continue
            key = (kind, value)
            if key in seen:
                old = seen[key]; union(i, old)
                links.append({'first': rows[old]['frame_id'], 'second': row['frame_id'], 'basis': kind, 'sha256': value})
            else: seen[key] = i
    components = defaultdict(list)
    for i in range(len(rows)): components[find(i)].append(i)
    groups = []
    for indices in components.values():
        members = [rows[i]['frame_id'] for i in indices]
        cross = len({rows[i]['trajectory_id'] for i in indices}) > 1
        group_id = digest(sorted(members))
        for i in indices:
            rows[i]['numeric_duplicate_component'] = group_id
            rows[i]['cross_trajectory_audit_only'] = cross
            rows[i]['disposition'] = 'audit_only' if cross else 'eligible' if rows[i]['qc_status'] == 'PASS' else 'qc_excluded'
        if len(indices) > 1:
            groups.append({'component_id': group_id, 'frame_ids': members, 'cross_trajectory': cross,
                           'disposition': 'audit_only' if cross else 'same_trajectory_retained_under_QC'})
    return {'method': 'transitive_union_native_inputs_or_psi_exact_or_quantized', 'quantum_native_numeric': QUANTUM,
            'gauge_projection': 'rectangular_perimeter_mean_corners_once', 'groups': groups, 'links': links,
            'input_scope': 'all_original_numeric_chns_fields_in_lexical_field_order_no_Common_mapping',
            'near_neighbor_search': 'not_performed', 'all_near_duplicates_detected': False,
            'generator_state_lineage': 'unknown', 'statistical_independence_verified': False}


def _draw_order(rows, seed):
    if not rows: return [], 'no_eligible_records'
    times = [r['time_raw'] for r in rows]
    valid = all(t is not None and math.isfinite(t) for t in times) and all(b > a for a, b in zip(times, times[1:]))
    coords = np.asarray(times if valid else [r['original_time_index'] for r in rows], dtype=np.float64)
    priority = sorted(range(len(rows)), key=lambda i: digest({'draw_seed': seed, 'frame_id': rows[i]['frame_id']}))
    rank = {i: k for k, i in enumerate(priority)}
    chosen = [priority[0]]; used = {chosen[0]}
    distance = np.abs(coords - coords[chosen[0]])
    while len(chosen) < len(rows):
        i = max((j for j in range(len(rows)) if j not in used), key=lambda j: (float(distance[j]), -rank[j]))
        chosen.append(i); used.add(i)
        distance = np.minimum(distance, np.abs(coords - coords[i]))
    return [rows[i]['frame_id'] for i in chosen], 'physical_time_raw_units' if valid else 'original_time_index_fallback'


def _plans(rows):
    pools = {t: [r for r in rows if r['trajectory_id'] == t and r['disposition'] == 'eligible'] for t in ('A', 'B')}
    counts = {t: len(pool) for t, pool in pools.items()}; m = min(counts.values())
    qs = sorted({q for q in (0, 1, 10, 100) if q <= m} | {m})
    directions, conditions, aliases = {}, {}, []
    for trajectory, pool in pools.items():
        other = 'B' if trajectory == 'A' else 'A'; direction = trajectory + '->' + other
        canonical_ids = [r['frame_id'] for r in pool]
        draws = {str(seed): dict(zip(('ordered_frame_ids', 'coordinate_basis'), _draw_order(pool, seed))) for seed in DRAW_SEEDS}
        test_ids = [r['frame_id'] for r in pools[other]]
        directions[direction] = {'train_trajectory': trajectory, 'test_trajectory': other,
            'all_train_ids': canonical_ids, 'all_test_ids': test_ids, 'train_ids_sha256': digest(canonical_ids),
            'test_ids_sha256': digest(test_ids), 'full_budget': counts[trajectory], 'draws': draws}
        requests = [(str(q), q) for q in qs] + [('Full_' + trajectory, counts[trajectory])]
        for label, q in requests:
            for seed in DRAW_SEEDS:
                full = q > 0 and q == counts[trajectory]
                ids = canonical_ids if full else draws[str(seed)]['ordered_frame_ids'][:q]
                # Full/zero presentations and RNG are canonical across draws.
                # Positive partial draws keep their real draw RNG distinction,
                # even if they happen to select equal sets.
                token = 'zero_source_inference' if q == 0 else 'full_canonical' if full else 'draw_' + str(seed)
                contract = {'direction': direction, 'Q_frame': q, 'selected_frame_ids': ids,
                    'presentation_base_ids': sorted(ids, key=lambda s: int(s.split(':')[1])),
                    'selection_sha256': digest(ids), 'test_ids_sha256': digest(test_ids),
                    'runtime_randomness_token': token,
                    'runtime_seed_derivation': 'sha256(canonical({model_id,model_seed,direction,Q_frame,runtime_randomness_token})) first8hex uint32',
                    'source_parent_rule': 'one_original_ITER_parent_per_model_seed',
                    'updates_per_arm': 0 if q == 0 else 2000, 'arms': ['source_inference'] if q == 0 else ['transfer', 'scratch']}
                condition_id = digest(contract)
                conditions.setdefault(condition_id, dict(contract, condition_id=condition_id))
                aliases.append({'direction': direction, 'budget_label': label, 'Q_requested': q,
                                'draw_seed': seed, 'condition_id': condition_id})
    positive = [c for c in conditions.values() if c['Q_frame'] > 0]
    zero = [c for c in conditions.values() if c['Q_frame'] == 0]
    return {'N_A': counts['A'], 'N_B': counts['B'], 'M': m, 'common_Q': qs,
            'directions': directions, 'conditions': list(conditions.values()), 'request_aliases': aliases,
            'run_count_basis': {'models': list(MODELS), 'model_seeds': list(MODEL_SEEDS), 'draw_seeds': list(DRAW_SEEDS)},
            'planned_runs': {'T2_training': 24, 'T3_training': 12, 'T5_source_training': 12,
                'T5_target_positive_unique_conditions': len(positive), 'T5_target_training': len(positive) * 2 * 12,
                'T5_zero_shot_evaluations': len(zero) * 12,
                'all_training': 48 + len(positive) * 24,
                'pre_dedup_budget_draw_requests': len(aliases), 'unique_budget_draw_conditions': len(conditions)},
            'nonempty_two_direction_population': all(counts.values()),
            'run_counts_are_plans_not_executed_results': True,
            'dedup_requires_same_model_seed_parent_recipe_selection_and_runtime_randomness': True}


def _write(path, data):
    _need(len(data) <= MAX_OUTPUT, 'derived output exceeds bound')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data); stream.flush(); os.fchmod(stream.fileno(), 0o444); os.fsync(stream.fileno())
    _need(path.read_bytes() == data, 'derived output readback differs')
    return {'path': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def freeze_exl(source_manifest_ref, output_dir, check=None):
    """Authenticate raw inputs, freeze QC/draw facts, and return a compact receipt."""
    check = check or (lambda: None)
    out = _path(output_dir)
    _need(not out.exists() and out.parent.is_dir(), 'new output directory with existing parent required')
    manifest_path = _path(source_manifest_ref['path'])
    _need(manifest_path.name == 'REF_SOURCE_MANIFEST.json', 'wrong original source manifest name')
    _need(source_manifest_ref['bytes'] <= 1024**2, 'source manifest too large')
    with _verified(source_manifest_ref, readonly=False, check=check) as (stream, manifest_stat):
        raw = stream.read()
        manifest = json.loads(raw)
        _need(manifest.get('schema') == 'rdsbench.ref-legacy-transfer.v1' and set(manifest.get('files', {})) == set(FILES), 'not the approved original seven-object manifest')
        objects, rows = [], []
        for name, (size, sha) in FILES.items():
            _need(manifest['files'][name] == {'bytes': size, 'sha256': sha}, 'original object identity differs: ' + name)
            ref = dict(manifest['files'][name], path=str(manifest_path.parent/name))
            obj, frames = _read_object(ref, name, check); objects.append(obj); rows.extend(frames)
        _need(len(rows) == 971 and sum(o['time_count'] for o in objects) == 976, 'original frame accounting differs')
        duplicates = _duplicates(rows)
        plans = _plans(rows)
        for obj in objects:
            p = _path(obj['path'])
            _need(_stat(p.stat(follow_symlinks=False)) == obj['stat_identity'], 'earlier raw identity changed before publication: ' + obj['name'])
        # The source manifest stays open and is rehashed by _verified after all
        # numeric reads. No publication happens before that final authentication.
    qc = {'original_frames_including_fixtures': 976, 'long_trajectory_frames': len(rows), 'fixture_frames': 5,
          'disposition_counts': dict(Counter(r['disposition'] for r in rows)),
          'numeric_qc_counts': dict(Counter(r['qc_status'] for r in rows)),
          'numeric_qc_reasons': dict(Counter(reason for r in rows for reason in r['qc_reasons'])),
          'policy': 'full_native_grid_reference_and_all_original_chns_finite_axis_boundary_gt_1e-12',
          'model_scores_read': False, 'reference_qc_is_model_independent': True}
    data = b''.join(canonical(row) + b'\n' for row in rows)
    result = {'schema': 'rdsbench.ref-exl-population.v1', 'version': VERSION, 'status': 'PASS',
              'scope': 'raw_identity_numeric_QC_duplicates_and_draw_plan_only',
              'source_manifest': dict(source_manifest_ref, stat_identity=manifest_stat), 'objects': objects,
              'qc': qc, 'duplicates': duplicates, 'plans': plans,
              'protocol_ids': ['T2-REF-2TRAJ-v1', 'T3-REF-S2R-v1', 'T5-REF-QFRAME-v1'],
              'target_kind': 'synthetic_reference_reconstruction',
              'evaluation_design': 'frozen-protocol retrospective evaluation', 'development_exposure': 'disclosed',
              'source_pairing': 'same_trajectory_same_original_time_chns_to_inv_result_psi',
              'common_mapping_qualified_here': False, 'view_constructed': False, 'normalizer_fitted': False,
              'state_truth_verified': False, 'independence_verified': False,
              'all_near_duplicates_detected': False, 'training_started': False, 'raw_modified': False}
    # Reserve content for the manifest before writing either immutable output.
    preliminary = canonical(result)
    _need(len(data) + len(preliminary) + 4096 <= MAX_OUTPUT, 'combined derived content exceeds 16 MiB')
    check(); out.mkdir(mode=0o700)
    frame_ref = _write(out/'REF_FRAME_QC.jsonl', data)
    result['frame_qc'] = frame_ref
    result['population_id'] = digest(result)
    final = _write(out/'REF_DATA_MANIFEST.json', canonical(result) + b'\n')
    out.chmod(0o555)
    directory_fd = os.open(out, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return {'status': 'PASS', 'manifest': final, 'frame_qc': frame_ref, 'population_id': result['population_id'],
            'N_A': plans['N_A'], 'N_B': plans['N_B'], 'common_Q': plans['common_Q'],
            'nonempty_two_direction_population': plans['nonempty_two_direction_population'],
            'planned_runs': plans['planned_runs'], 'qc': qc, 'raw_modified': False,
            'common_mapping_qualified_here': False, 'training_started': False}
