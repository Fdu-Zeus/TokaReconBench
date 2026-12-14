"""Native-grid metrics for the three explicitly frozen REF protocols.

This module performs no fitting, file I/O, training, resampling or CI estimation.
``evaluate_fields(pred, reference, R, Z, mask, metadata)`` accepts [B,Z,R]
(or one [Z,R] field), physical increasing R/Z vectors and a bool mask. Arrays
may be NumPy arrays or detached real torch tensors. ``metadata`` contains:

* protocol_id, model_id, arm, seed; optional phase='test', draw=None, Q=None;
* metric_config: amplitude_mode='reference_axis_boundary', epsilon=1e-12,
  geometry='none' or 't1_symmetric_native';
* frames: one dict per field with sample_id, trajectory_id and direction
  ('A->B'/'B->A') for T2/T5 test, or shot_id for T3. Each EXL frame also has
  psi_axis and psi_boundary (the actual psi_a/psi_b in Wb/rad).
* wall: static physical [N,2] polygon if geometry is requested. A frame may
  supply its own wall. Optional reference_qc={'status':'EXCLUDED','reason':...}
  records a caller-frozen model-independent exclusion, without dropping its row.

ITER source validation uses phase='source_validation', frames[].group_id and
explicit amplitude_mode='weighted_centered_reference_rms'. That endpoint is
named E_source_field_rms, never E_psi_ref. No fallback between modes exists.
Caller must first invert the model's frozen target normalization: prediction,
reference and psi_axis/psi_boundary must all be in native Wb/rad for EXL.
This evaluator never learns or guesses that inverse. Field E is area-weighted
RMS after the optimal additive offset divided by
abs(psi_boundary-psi_axis)+1e-12. Area weights are tensor-product trapezoid
weights on physical R/Z, restricted to the frozen mask. Reference amplitude
<=epsilon is excluded, not repaired. The RMS source endpoint instead uses
the centered reference RMS + epsilon, with the same exclusion threshold.
Gradient E is relative gradient RMS in R/Z coordinates normalized to [-1,1],
using centered three-point derivatives and valid center/four-neighbor erosion.

aggregate(rows) never merges models, arms, seeds, draws, budgets or metric
contracts. Its partitions contain group/fold summaries; T2/T5 overall requires
both directions and is their equal macro. A single partition also appears as
result['overall']. T3 averages frames within shots, then shots equally.
Coverage describes supplied rows, not an independently verified population.
paired_differences(transfer_rows, scratch_rows) returns exact per-frame pairs,
with explicit transfer_only_failure/scratch_only_failure/both_failure.

self_check() is a remote-only small analytic/failure-injection check. It does
not load models, raw files, checkpoints, or change the existing T1 evaluator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np

VERSION = 'ref-native-area-gauge-axis-boundary-failure-v2'
PROTOCOLS = ('T2-REF-2TRAJ-v1', 'T3-REF-S2R-v1', 'T5-REF-QFRAME-v1')
MAX_ELEMENTS = 16 * 1024 * 1024
GEOMETRY_METRICS = ('lcfs_hd95_m', 'lcfs_iou', 'axis_error_m', 'x_error_m', 'topology_error')
SERIES_KEYS = ('protocol_id', 'phase', 'model_id', 'arm', 'seed', 'draw', 'Q', 'metric_id', 'metric_config_sha256')


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _array(value, name, *, boolean=False):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
        # NumPy has no bfloat16 storage; conversion here exactly promotes values.
        if str(value.dtype) == 'torch.bfloat16':
            value = value.float()
        value = value.numpy()
    a = np.asarray(value)
    _need(a.size <= MAX_ELEMENTS, name + ' exceeds bounded input element count')
    _need(a.dtype.kind == 'b' if boolean else a.dtype.kind in 'fiu', name + ' has unsupported dtype')
    return a if boolean else a.astype(np.float64, copy=False)


def _array_digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(_json({'shape': list(a.shape), 'dtype': a.dtype.str}).encode())
    h.update(a.tobytes(order='C'))
    return h.hexdigest()


def _number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


def _endpoint(status, value=None, reason=None, *, eligible=True, infinity=False):
    _need(status in ('PASS', 'FAIL', 'EXCLUDED', 'NOT_REQUESTED', 'INCOMPLETE'), 'invalid endpoint status')
    _need((status == 'PASS' and _number(value)) or (status != 'PASS' and value is None), 'endpoint value/status mismatch')
    return {'status': status, 'value': None if value is None else float(value),
            'reason': reason, 'reference_eligible': bool(eligible),
            'mathematical_error': 'positive_infinity' if infinity else None}


def _excluded(reason):
    return _endpoint('EXCLUDED', reason=reason, eligible=False)


def _failure(reason, *, infinity=True):
    return _endpoint('FAIL', reason=reason, infinity=infinity)


def _rms(values, weights):
    """Scale before squaring to avoid avoidable finite-value overflow."""
    magnitude = float(np.max(np.abs(values)))
    if magnitude == 0:
        return 0.0
    if not math.isfinite(magnitude):
        return math.inf
    return magnitude * math.sqrt(float(np.dot(weights, (values / magnitude) ** 2)))


def _weights(r, z):
    def widths(x):
        edges = np.diff(x)
        return np.r_[edges[0] / 2, (edges[:-1] + edges[1:]) / 2, edges[-1] / 2]
    w = np.outer(widths(z), widths(r))
    _need(np.isfinite(w).all() and (w > 0).all(), 'nonrepresentable area weights')
    return w / float(w.max())


def _coordinates(a, batch, index, size, name):
    x = a if a.ndim == 1 else a[index] if a.ndim == 2 and a.shape[0] == batch else None
    _need(x is not None and x.shape == (size,) and np.isfinite(x).all(), name + ' must be finite 1D or per-frame coordinate vectors')
    delta = np.diff(x)
    _need(np.isfinite(delta).all() and (delta > 0).all() and math.isfinite(float(x[-1] - x[0])), name + ' must strictly increase')
    return x


def _gradients(field, r, z):
    # For nonuniform coordinates, this is the unique local quadratic centered
    # three-point derivative. Boundary derivatives are never scored.
    def coefficients(x):
        left, right = np.diff(x)[:-1], np.diff(x)[1:]
        return -right / (left * (left + right)), (right - left) / (left * right), left / (right * (left + right))
    ar, br, cr = coefficients(r)
    az, bz, cz = coefficients(z)
    dr = ar[None, :] * field[1:-1, :-2] + br[None, :] * field[1:-1, 1:-1] + cr[None, :] * field[1:-1, 2:]
    dz = az[:, None] * field[:-2, 1:-1] + bz[:, None] * field[1:-1, 1:-1] + cz[:, None] * field[2:, 1:-1]
    return dz, dr


def _field(p, y, r, z, mask, frame, config):
    count = int(mask.sum())
    details = {'valid_points': count, 'total_grid_points': int(mask.size),
               'gradient_points': 0, 'reference_amplitude': None, 'additive_shift': None,
               'reference_field_status': 'PASS'}
    qc = frame.get('reference_qc', {'status': 'PASS'})
    _need(isinstance(qc, dict) and qc.get('status') in ('PASS', 'EXCLUDED'), 'reference_qc must be PASS or EXCLUDED')
    reason = None
    if qc['status'] == 'EXCLUDED':
        _need(isinstance(qc.get('reason'), str) and bool(qc['reason']), 'reference exclusion requires reason')
        reason = 'caller_reference_qc:' + qc['reason']
    elif count == 0:
        reason = 'empty_reference_mask'
    elif not np.isfinite(y[mask]).all():
        reason = 'nonfinite_reference_in_mask'
    if reason:
        details['reference_field_status'] = reason
        return _excluded(reason), _excluded(reason), details
    w = _weights(r, z)
    ws = w[mask] / float(w[mask].sum())
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        ya = float(y[mask][0])
        centered_y = y[mask] - ya
        ym = float(np.dot(ws, centered_y))
        centered_y = centered_y - ym
        if config['amplitude_mode'] == 'reference_axis_boundary':
            pa, pb = frame.get('psi_axis'), frame.get('psi_boundary')
            amplitude = abs(float(pb) - float(pa)) if _number(pa) and _number(pb) else math.nan
        else:
            amplitude = _rms(centered_y, ws)
    if not math.isfinite(amplitude) or amplitude <= config['epsilon'] or not np.isfinite(centered_y).all():
        reason = 'invalid_or_degenerate_reference_amplitude'
        details['reference_field_status'] = reason
        return _excluded(reason), _excluded(reason), details
    details['reference_amplitude'] = amplitude
    support = (mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1]
               & mask[1:-1, :-2] & mask[1:-1, 2:])
    details['gradient_points'] = int(support.sum())
    rn, zn = 2 * (r - r[0]) / (r[-1] - r[0]) - 1, 2 * (z - z[0]) / (z[-1] - z[0]) - 1
    gradient = _excluded('no_eroded_gradient_support')
    gradient_reference = None
    if support.any():
        wg = w[1:-1, 1:-1][support]
        wg = wg / float(wg.sum())
        # Masked NaNs never enter a scored stencil; fill only unused positions.
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            gy = _gradients(np.where(mask, y - ya, 0.0), rn, zn)
            gy_flat = np.concatenate([g[support] for g in gy])
            gradient_reference = _rms(gy_flat, np.tile(wg, 2))
        if not math.isfinite(gradient_reference) or gradient_reference <= config['epsilon']:
            gradient_reference = None
            gradient = _excluded('degenerate_or_nonfinite_reference_gradient')
    if not np.isfinite(p[mask]).all():
        return _failure('nonfinite_prediction_in_mask'), (_failure('nonfinite_prediction_in_mask') if gradient_reference is not None else gradient), details
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        p_anchor = float(p[mask][0])
        centered_p = p[mask] - p_anchor
        pm = float(np.dot(ws, centered_p))
        residual = centered_p - pm - centered_y
        error = _rms(residual, ws) / (amplitude + config['epsilon'])
        offset = (ya - p_anchor) + (ym - pm)
    details['additive_shift'] = float(offset) if math.isfinite(offset) else None
    field = _endpoint('PASS', error) if math.isfinite(error) else _failure('nonfinite_field_metric')
    if gradient_reference is not None:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            gp = _gradients(np.where(mask, p - p_anchor, 0.0), rn, zn)
            delta = np.concatenate([(a - b)[support] for a, b in zip(gp, gy)])
            eg = _rms(delta, np.tile(wg, 2)) / (gradient_reference + config['epsilon'])
        gradient = _endpoint('PASS', eg) if math.isfinite(eg) else _failure('nonfinite_gradient_metric')
    return field, gradient, details


def _geometry(p, y, r, z, w, wall, requested, mask=None):
    empty = {name: _endpoint('NOT_REQUESTED', eligible=False) for name in GEOMETRY_METRICS}
    result = {'status': 'NOT_REQUESTED', 'metrics': empty, 'reason': None,
              'reference_status': None, 'prediction_status': None,
              'backend': None, 'policy': 'independent_same_extractor_explicit_native_support',
              'provider_contour_used': False}
    if not requested:
        return result
    _need(mask is not None, 'geometry requires the explicit reference mask; pass mask=... or use common.score_frame')
    from tokareconbench import metrics as backend
    result['backend'] = backend.EVALUATOR_VERSION
    wall = _array(wall, 'wall')
    _need(wall.ndim == 2 and wall.shape[1] == 2 and 3 <= len(wall) <= 4096
          and np.isfinite(wall).all(), 'geometry requires finite static physical wall [N,2]')
    for name in GEOMETRY_METRICS:
        result['metrics'][name] = _excluded('reference_geometry_unavailable')
    # Both fields use the reference's explicit support. Padding values do not
    # define geometry, and prediction failures must not shrink this support.
    try:
        reference = backend.extract_geometry(y, r, z, wall, mask=mask)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        result.update(status='EXCLUDED', reason='reference_extractor:' + type(exc).__name__, reference_status='exception')
        return result
    result['reference_status'] = reference['status']
    result['reference_support'] = reference.get('support')
    for name in GEOMETRY_METRICS:
        result['metrics'][name] = _excluded('reference_geometry:' + reference['status'])
    try:
        prediction = backend.extract_geometry(p, r, z, wall, mask=mask)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        prediction = {'status': 'prediction_extractor:' + type(exc).__name__, 'axis': None,
                      'xpoints': [], 'lcfs': None, 'topology': None}
    result['prediction_status'] = prediction['status']
    result['prediction_support'] = prediction.get('support')
    ref_curve, pred_curve = backend._available_curve(reference), backend._available_curve(prediction)
    rt, rs, rc = backend._topology_contract(reference)
    pt, ps, pc = backend._topology_contract(prediction)
    result.update(reference_topology=rt, prediction_topology=pt,
                  reference_xpoint_count=rc, prediction_xpoint_count=pc)
    def score(name, eligible, value, reason):
        if eligible:
            result['metrics'][name] = _endpoint('PASS', value) if _number(value) else _failure(reason, infinity=False)
    ra, pa = reference.get('axis'), prediction.get('axis')
    score('axis_error_m', ra is not None, float(np.linalg.norm(np.asarray(pa) - ra)) if ra is not None and pa is not None else None, 'missing_prediction_axis')
    hd = backend.closed_curve_hd95(pred_curve, ref_curve) if ref_curve is not None and pred_curve is not None else None
    score('lcfs_hd95_m', ref_curve is not None, hd, 'missing_prediction_lcfs')
    iou = None
    if ref_curve is not None and pred_curve is not None:
        rr, zz = np.meshgrid(r, z)
        points = np.column_stack((rr.ravel(), zz.ravel()))
        # The upstream boundary predicate allocates point-by-segment arrays.
        # Small query blocks keep native-grid IoU bounded without changing curves.
        def inside(curve):
            out = np.empty(len(points), dtype=bool)
            for start in range(0, len(points), 256):
                out[start:start+256] = backend._contains(points[start:start+256], curve)
            return out.reshape(y.shape)
        a, b = inside(ref_curve), inside(pred_curve)
        if mask is not None:
            a, b = a & mask, b & mask
        union = float(w[a | b].sum())
        iou = float(w[a & b].sum()) / union if union > 0 else None
    score('lcfs_iou', ref_curve is not None, iou, 'missing_or_empty_prediction_lcfs')
    if rs == 'ok':
        correct = ps == 'ok' and rt == pt and rc == pc
        result['metrics']['topology_error'] = _endpoint('PASS', 0.0) if correct else _failure('topology_mismatch_or_unresolved', infinity=False)
        if rt == 'diverted':
            distance = None
            if correct:
                a, b = np.asarray(prediction['xpoints']), np.asarray(reference['xpoints'])
                distances = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))
                distance = float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))
            score('x_error_m', True, distance, 'missing_or_extra_prediction_xpoint')
        else:
            result['metrics']['x_error_m'] = _excluded('reference_not_diverted')
    endpoints = list(result['metrics'].values())
    result['status'] = 'FAIL' if any(e['status'] == 'FAIL' for e in endpoints) else 'PASS' if any(e['status'] == 'PASS' for e in endpoints) else 'EXCLUDED'
    return result


def evaluate_fields(pred, reference, R, Z, mask, metadata):
    """Return one strict-JSON row per supplied frame, including QC exclusions."""
    p, y = _array(pred, 'prediction'), _array(reference, 'reference')
    _need(p.shape == y.shape and p.ndim in (2, 3) and min(p.shape[-2:]) >= 3, 'prediction/reference must agree in [B,Z,R]')
    if p.ndim == 2:
        p, y = p[None], y[None]
    b, nz, nr = p.shape
    _need(b > 0, 'empty field batch')
    m = _array(mask, 'mask', boolean=True)
    _need(m.shape in ((nz, nr), p.shape), 'mask must be bool [Z,R] or [B,Z,R]')
    r_all, z_all = _array(R, 'R'), _array(Z, 'Z')
    _need(isinstance(metadata, dict) and metadata.get('protocol_id') in PROTOCOLS, 'explicit REF protocol_id required')
    config = metadata.get('metric_config')
    _need(isinstance(config, dict) and set(config) == {'amplitude_mode', 'epsilon', 'geometry'}, 'metric_config requires exactly amplitude_mode/epsilon/geometry')
    _need(config['amplitude_mode'] in ('reference_axis_boundary', 'weighted_centered_reference_rms')
          and config['epsilon'] == 1e-12 and not isinstance(config['epsilon'], bool)
          and config['geometry'] in ('none', 't1_symmetric_native'), 'unregistered metric configuration')
    phase = metadata.get('phase', 'test')
    _need(phase in ('test', 'source_validation'), 'unsupported evaluation phase')
    source = config['amplitude_mode'] == 'weighted_centered_reference_rms'
    _need(not source or (phase == 'source_validation' and metadata['protocol_id'] == 'T5-REF-QFRAME-v1'), 'RMS mode is explicitly ITER source validation only')
    _need(isinstance(metadata.get('model_id'), str) and bool(metadata['model_id']), 'model_id required')
    _need(metadata.get('arm') in ('source', 'transfer', 'scratch', 'zero_shot'), 'explicit arm required')
    _need(type(metadata.get('seed')) is int, 'integer seed required')
    for key in ('draw', 'Q'):
        _need(metadata.get(key) is None or (type(metadata[key]) is int and metadata[key] >= 0), key + ' must be null or nonnegative integer')
    frames = metadata.get('frames')
    _need(isinstance(frames, list) and len(frames) == b, 'one frame identity per field required')
    result, seen = [], set()
    for index, frame in enumerate(frames):
        _need(isinstance(frame, dict) and isinstance(frame.get('sample_id'), str) and bool(frame['sample_id']), 'sample_id required')
        _need(frame['sample_id'] not in seen, 'duplicate sample_id in supplied batch')
        seen.add(frame['sample_id'])
        r, z = _coordinates(r_all, b, index, nr, 'R'), _coordinates(z_all, b, index, nz, 'Z')
        valid = m if m.ndim == 2 else m[index]
        if phase == 'source_validation':
            group, direction, group_kind = frame.get('group_id'), None, 'source_group'
        elif metadata['protocol_id'] == 'T3-REF-S2R-v1':
            group, direction, group_kind = frame.get('shot_id'), None, 'shot'
        else:
            group, direction, group_kind = frame.get('trajectory_id'), frame.get('direction'), 'trajectory'
            _need(direction in ('A->B', 'B->A'), 'test direction must be A->B or B->A')
            _need(group == direction[-1], 'held-out trajectory must match direction')
        _need(isinstance(group, str) and bool(group), 'explicit actual grouping identity required')
        field, gradient, qc = _field(p[index], y[index], r, z, valid, frame, config)
        requested = config['geometry'] != 'none'
        geo = _geometry(p[index], y[index], r, z, _weights(r, z), frame.get('wall', metadata.get('wall')), requested and field['status'] != 'EXCLUDED', mask=valid)
        if requested and field['status'] == 'EXCLUDED':
            geo.update(status='EXCLUDED', reason='reference_field_qc:' + field['reason'],
                       reference_status='excluded_by_reference_field_qc',
                       metrics={name: _excluded('reference_field_qc:' + field['reason']) for name in GEOMETRY_METRICS})
        row = {key: metadata.get(key) for key in ('protocol_id', 'model_id', 'arm', 'seed', 'draw', 'Q')}
        row.update(schema='rdsbench.ref-frame-metrics.v1', evaluator_version=VERSION,
                   phase=phase, sample_id=frame['sample_id'], group_id=group, group_kind=group_kind,
                   direction=direction, metric_id='E_source_field_rms' if source else 'E_psi_ref',
                   metric_config=dict(config), metric_config_sha256=_digest(config),
                   status=field['status'], field_error=field['value'], E_psi_ref=None if source else field['value'],
                   E_source_field_rms=field['value'] if source else None,
                   mathematical_error=field['mathematical_error'], field=field, gradient=gradient, geometry=geo,
                   reference_qc=qc, reference_sha256=_array_digest(y[index]), mask_sha256=_array_digest(valid),
                   grid_sha256=_digest({'R': _array_digest(r), 'Z': _array_digest(z)}),
                   scope='reference_agreement_only', population_completeness_verified=False,
                   physical_truth_verified=False, independent_audit_verified=False)
        _json(row)
        result.append(row)
    return result


def _summarize(endpoints):
    counts = Counter(e['status'] for e in endpoints)
    eligible = counts['PASS'] + counts['FAIL']
    values = [e['value'] for e in endpoints if e['status'] == 'PASS']
    mean = math.fsum(v / len(values) for v in values) if values else None
    status = 'FAIL' if counts['FAIL'] else 'PASS' if values else 'EXCLUDED'
    return {'status': status, 'value': mean if status == 'PASS' else None,
            'mathematical_error': 'positive_infinity' if any(e.get('mathematical_error') == 'positive_infinity' for e in endpoints) else None,
            'supplied_count': len(endpoints), 'reference_eligible': eligible,
            'reference_excluded': counts['EXCLUDED'], 'not_requested': counts['NOT_REQUESTED'],
            'prediction_passed': counts['PASS'], 'prediction_failed': counts['FAIL'],
            'reference_coverage': eligible / len(endpoints) if endpoints else None,
            'prediction_coverage': counts['PASS'] / eligible if eligible else None,
            'failure_rate': counts['FAIL'] / eligible if eligible else None,
            'successful_only_diagnostic_mean': mean, 'successful_only_diagnostic_count': len(values),
            'exclusion_reasons': dict(Counter(e['reason'] for e in endpoints if e['status'] == 'EXCLUDED')),
            'failure_reasons': dict(Counter(e['reason'] for e in endpoints if e['status'] == 'FAIL'))}


def _row_summary(rows):
    return {'field': _summarize([r['field'] for r in rows]),
            'gradient': _summarize([r['gradient'] for r in rows]),
            'geometry': {name: _summarize([r['geometry']['metrics'][name] for r in rows]) for name in GEOMETRY_METRICS},
            'geometry_failed_frames': sum(r['geometry']['status'] == 'FAIL' for r in rows),
            'supplied_frames': len(rows)}


def _macro(summaries, key):
    # Whole groups remain in the original denominator; groups without eligible
    # references are disclosed as excluded, never silently given zero error.
    eps = []
    for s in summaries:
        e = s[key]
        eps.append(_endpoint(e['status'], e['value'], reason='group_' + e['status'].lower(),
                             eligible=e['status'] in ('PASS', 'FAIL'), infinity=e.get('mathematical_error') == 'positive_infinity'))
    return _summarize(eps)


def aggregate(rows):
    """Partition by run condition; aggregate frames -> groups -> directions."""
    _need(isinstance(rows, list) and bool(rows), 'aggregate requires nonempty frame rows')
    partitions, seen = defaultdict(list), set()
    for row in rows:
        _need(row.get('schema') == 'rdsbench.ref-frame-metrics.v1' and row.get('evaluator_version') == VERSION, 'foreign metric row')
        _json(row)
        _need(_digest(row['metric_config']) == row['metric_config_sha256'], 'metric configuration hash mismatch')
        _need(row['status'] == row['field']['status'] and row['field_error'] == row['field']['value'], 'field summary mismatch')
        for e in [row['field'], row['gradient'], *row['geometry']['metrics'].values()]:
            _endpoint(e['status'], e['value'], e.get('reason'), eligible=e['reference_eligible'], infinity=e['mathematical_error'] is not None)
        identity = {key: row[key] for key in SERIES_KEYS}
        key = _json(identity)
        unique = (key, row['direction'], row['group_id'], row['sample_id'])
        _need(unique not in seen, 'duplicate frame in aggregate')
        seen.add(unique)
        partitions[key].append(row)
    output = []
    for key, part in sorted(partitions.items()):
        identity = json.loads(key)
        by_group = defaultdict(list)
        for row in part:
            by_group[(row['direction'], row['group_id'])].append(row)
        groups = [dict(_row_summary(group), direction=d, group_id=g) for (d, g), group in sorted(by_group.items(), key=lambda x: str(x[0]))]
        folds = []
        for direction in sorted({r['direction'] for r in part}, key=str):
            selected = [g for g in groups if g['direction'] == direction]
            folds.append({'direction': direction, 'group_count': len(selected),
                          'field': _macro(selected, 'field'), 'gradient': _macro(selected, 'gradient'),
                          'geometry': {name: _macro([{'v': g['geometry'][name]} for g in selected], 'v') for name in GEOMETRY_METRICS}})
        needs_two = identity['phase'] == 'test' and identity['protocol_id'] != 'T3-REF-S2R-v1'
        directions = {f['direction'] for f in folds}
        complete = not needs_two or directions == {'A->B', 'B->A'}
        main = _macro(folds, 'field')
        if not complete and main['status'] != 'FAIL':
            main.update(status='INCOMPLETE', value=None, reason='both_directions_required_for_macro')
        overall = {'status': main['status'], 'field': main, 'field_error': main['value'],
                   'E_psi_ref': main['value'] if identity['metric_id'] == 'E_psi_ref' else None,
                   'E_source_field_rms': main['value'] if identity['metric_id'] == 'E_source_field_rms' else None,
                   'gradient': _macro(folds, 'gradient'),
                   'geometry': {name: _macro([{'v': f['geometry'][name]} for f in folds], 'v') for name in GEOMETRY_METRICS},
                   'direction_coverage_complete': complete, 'groups': len(groups),
                   'supplied_frames': len(part), 'frame_coverage': _row_summary(part),
                   'reduction': 'equal_groups_then_equal_directions' if needs_two else 'equal_frames_within_groups_then_equal_groups'}
        output.append({'identity': identity, 'groups': groups, 'folds': folds, 'overall': overall})
    statuses = [p['overall']['status'] for p in output]
    result = {'schema': 'rdsbench.ref-aggregate.v1', 'evaluator_version': VERSION,
              'status': 'FAIL' if 'FAIL' in statuses else 'INCOMPLETE' if 'INCOMPLETE' in statuses else 'PASS' if all(s == 'PASS' for s in statuses) else 'EXCLUDED',
              'partitions': output, 'overall': output[0]['overall'] if len(output) == 1 else None,
              'population_scope': 'supplied_rows_only', 'population_completeness_verified': False,
              'seeds_draws_are_independent_population_samples': False,
              'population_confidence_interval': None, 'iid_frame_bootstrap_performed': False,
              'two_cluster_bootstrap_performed': False}
    _json(result)
    return result


def paired_differences(transfer_rows, scratch_rows):
    """Exact matched frame pairs. Never compute infinity-minus-infinity."""
    def index(rows, arm):
        aggregate(rows)  # strict finite/status and duplicate validation
        result = {}
        for row in rows:
            _need(row['arm'] == arm and row['protocol_id'] == 'T5-REF-QFRAME-v1' and row['phase'] == 'test', 'paired differences require T5 test transfer/scratch')
            key = _json({k: row[k] for k in SERIES_KEYS if k != 'arm'} | {k: row[k] for k in ('direction', 'group_id', 'sample_id')})
            _need(key not in result, 'duplicate paired identity')
            result[key] = row
        return result
    transfer, scratch = index(transfer_rows, 'transfer'), index(scratch_rows, 'scratch')
    _need(set(transfer) == set(scratch), 'transfer/scratch sample sets differ')
    pairs = []
    for key in sorted(transfer):
        t, s = transfer[key], scratch[key]
        for name in ('reference_sha256', 'mask_sha256', 'grid_sha256', 'reference_qc'):
            # additive_shift depends on prediction and is not reference QC.
            a, b = t[name], s[name]
            if name == 'reference_qc':
                a, b = ({k: v for k, v in x.items() if k != 'additive_shift'} for x in (a, b))
            _need(a == b, 'paired reference/grid/mask/QC differs: ' + name)
        tf, sf = t['field']['status'] == 'FAIL', s['field']['status'] == 'FAIL'
        if t['field']['status'] == 'EXCLUDED' or s['field']['status'] == 'EXCLUDED':
            _need(t['field']['status'] == s['field']['status'], 'paired reference eligibility differs')
            state, status, delta = 'reference_excluded', 'EXCLUDED', None
        elif tf or sf:
            state = 'both_failure' if tf and sf else 'transfer_only_failure' if tf else 'scratch_only_failure'
            status, delta = 'FAIL', None
        else:
            state, status = 'both_finite', 'PASS'
            delta = s['field_error'] - t['field_error']
            if not math.isfinite(delta):
                state, status, delta = 'nonfinite_difference', 'FAIL', None
        pairs.append({'identity': json.loads(key), 'status': status, 'pair_status': state,
                      'delta_scratch_minus_transfer': delta, 'transfer': t['field'], 'scratch': s['field']})
    counts = dict(Counter(p['pair_status'] for p in pairs))
    by_series = defaultdict(list)
    for pair in pairs:
        series = {k: v for k, v in pair['identity'].items() if k not in ('direction', 'group_id', 'sample_id')}
        by_series[_json(series)].append(pair)
    summaries = []
    for series, selected in sorted(by_series.items()):
        by_group = defaultdict(list)
        for pair in selected:
            identity = pair['identity']
            by_group[(identity['direction'], identity['group_id'])].append(
                _endpoint(pair['status'], pair['delta_scratch_minus_transfer'], pair['pair_status'],
                          eligible=pair['status'] != 'EXCLUDED'))
        groups = [{'direction': d, 'group_id': g, 'delta': _summarize(values)}
                  for (d, g), values in sorted(by_group.items())]
        folds = [{'direction': d, 'delta': _macro([g for g in groups if g['direction'] == d], 'delta')}
                 for d in sorted({g['direction'] for g in groups})]
        overall = _macro(folds, 'delta')
        if {f['direction'] for f in folds} != {'A->B', 'B->A'} and overall['status'] != 'FAIL':
            overall.update(status='INCOMPLETE', value=None, reason='both_directions_required_for_macro')
        summaries.append({'identity': json.loads(series), 'groups': groups, 'folds': folds, 'overall': overall})
    statuses = [s['overall']['status'] for s in summaries]
    result = {'schema': 'rdsbench.ref-paired-differences.v1', 'evaluator_version': VERSION,
              'status': 'FAIL' if 'FAIL' in statuses else 'INCOMPLETE' if 'INCOMPLETE' in statuses else 'PASS' if all(s == 'PASS' for s in statuses) else 'EXCLUDED',
              'pairing_complete_for_supplied_rows': True,
              'pairs': pairs, 'counts': counts, 'positive_difference_means': 'lower_transfer_error',
              'partitions': summaries, 'overall': summaries[0]['overall'] if len(summaries) == 1 else None,
              'population_confidence_interval': None}
    _json(result)
    return result


def self_check():
    """Small analytic checks, including real geometry and injected failures."""
    r, z = np.linspace(.5, 2.5, 129), np.linspace(-1.3, 1.3, 129)
    rr, zz = np.meshgrid(r, z)
    y = ((rr - 1.55) / .55) ** 2 + ((zz - .08) / .83) ** 2
    mask = np.ones(y.shape, bool)
    angle = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    wall = np.array([1.55, .08]) + np.c_[.55 * np.cos(angle), .83 * np.sin(angle)]
    base = {'protocol_id': PROTOCOLS[0], 'model_id': 'analytic_fixture', 'arm': 'source', 'seed': 7,
            'metric_config': {'amplitude_mode': 'reference_axis_boundary', 'epsilon': 1e-12, 'geometry': 'none'},
            'frames': [{'sample_id': 'B:0', 'trajectory_id': 'B', 'direction': 'A->B', 'psi_axis': 0., 'psi_boundary': 1.}]}
    cases = []
    def yes(name, condition):
        _need(bool(condition), 'self-check failed: ' + name)
        cases.append(name)
    def run(p=y, ref=y, m=mask, meta=None):
        return evaluate_fields(p, ref, r, z, m, copy.deepcopy(base if meta is None else meta))[0]
    same, shifted = run(), run(y + 17.)
    yes('identity', same['field_error'] == 0)
    yes('additive_gauge', shifted['field_error'] < 1e-13 and shifted['gradient']['value'] < 1e-12)
    scaled = run(y * 1.3 - 9.)
    yes('no_free_amplitude_or_sign', scaled['field_error'] > .01 and run(-y)['field_error'] > .01)
    yes('normalized_gradient_relative', abs(scaled['gradient']['value'] - .3) < 1e-10)
    bad = y.copy(); bad[64, 64] = np.nan
    failure = run(bad)
    yes('nonfinite_prediction', failure['status'] == 'FAIL' and failure['E_psi_ref'] is None and failure['mathematical_error'] == 'positive_infinity')
    yes('invalid_reference_excluded', run(y, bad)['status'] == 'EXCLUDED')
    yes('empty_mask_excluded', run(m=np.zeros_like(mask))['status'] == 'EXCLUDED')
    masked = mask.copy(); masked[64, 64] = False
    yes('masked_nan_not_consumed', run(bad, y, masked)['status'] == 'PASS')
    yes('mask_erosion', run(bad, y, masked)['reference_qc']['gradient_points'] == (127 * 127 - 5))
    degenerate = copy.deepcopy(base); degenerate['frames'][0]['psi_boundary'] = 0.
    yes('axis_boundary_no_fallback', run(meta=degenerate)['status'] == 'EXCLUDED')
    nonuniform_r, nonuniform_z = np.array([.5, .6, 1., 1.8, 2.5]), np.array([-1., -.8, .1, .4, 1.])
    nrr, nzz = np.meshgrid(nonuniform_r, nonuniform_z)
    ny = nrr + 2 * nzz
    npred = ny.copy(); npred[2, 2] += 1.
    weighted = evaluate_fields(npred, ny, nonuniform_r, nonuniform_z, np.ones((5, 5), bool), copy.deepcopy(base))[0]
    mass = _weights(nonuniform_r, nonuniform_z)
    probability = mass[2, 2] / mass.sum()
    yes('nonuniform_physical_area_weights', abs(weighted['field_error'] - math.sqrt(probability * (1 - probability)) / (1 + 1e-12)) < 1e-13)
    source_meta = copy.deepcopy(base)
    source_meta.update(protocol_id=PROTOCOLS[2], phase='source_validation')
    source_meta['metric_config']['amplitude_mode'] = 'weighted_centered_reference_rms'
    source_meta['frames'][0]['group_id'] = 'ITER-native-record-group'
    source_score = run(y * 1.3, meta=source_meta)
    yes('separate_source_rms_endpoint', source_score['E_psi_ref'] is None and source_score['metric_id'] == 'E_source_field_rms'
        and abs(source_score['field_error'] - .3) < 1e-10)
    pair_direction = copy.deepcopy(base); pair_direction['frames'][0].update(sample_id='A:0', trajectory_id='A', direction='B->A')
    other = run(y * 1.2, meta=pair_direction)
    folded = aggregate([same, other])
    yes('direction_macro', abs(folded['overall']['field_error'] - other['field_error'] / 2) < 1e-14)
    yes('single_direction_incomplete', aggregate([same])['status'] == 'INCOMPLETE')
    failed = aggregate([failure, other])
    yes('aggregate_failure_not_nanmean', failed['status'] == 'FAIL' and failed['overall']['field_error'] is None)
    yes('strict_json_failures', bool(_json(failed)))
    t3 = copy.deepcopy(base); t3.update(protocol_id=PROTOCOLS[1]); t3['frames'][0].update(shot_id='10')
    a = run(meta=t3); a2 = copy.deepcopy(a); a2['sample_id'] = '10:1'
    t3['frames'][0].update(sample_id='11:0', shot_id='11')
    b = run(y * 1.2, meta=t3)
    yes('t3_shot_macro_not_frame_micro', abs(aggregate([a, a2, b])['overall']['field_error'] - b['field_error'] / 2) < 1e-14)
    t5 = copy.deepcopy(base); t5.update(protocol_id=PROTOCOLS[2], arm='transfer', Q=1, draw=3)
    good_t, bad_t = run(meta=t5), run(bad, meta=t5)
    t5['arm'] = 'scratch'
    good_s, bad_s = run(y * 1.2, meta=t5), run(bad, meta=t5)
    for expected, tr, sr in [('both_finite', good_t, good_s), ('transfer_only_failure', bad_t, good_s),
                             ('scratch_only_failure', good_t, bad_s), ('both_failure', bad_t, bad_s)]:
        pair = paired_differences([tr], [sr])
        yes(expected, pair['pairs'][0]['pair_status'] == expected and (pair['pairs'][0]['delta_scratch_minus_transfer'] is None) == (expected != 'both_finite'))
    geo_meta = copy.deepcopy(base); geo_meta['metric_config']['geometry'] = 't1_symmetric_native'; geo_meta['wall'] = wall
    geo = run(meta=geo_meta)
    yes('real_symmetric_geometry_identity', geo['geometry']['status'] == 'PASS' and geo['geometry']['metrics']['lcfs_hd95_m']['value'] == 0)
    # A constant prediction is a finite field with no axis/closed LCFS.
    flat = run(np.zeros_like(y), meta=geo_meta)
    yes('geometry_failure_keeps_field', flat['status'] == 'PASS' and flat['geometry']['status'] == 'FAIL' and flat['field_error'] is not None)
    gsum = aggregate([flat])['partitions'][0]['groups'][0]
    yes('geometry_failure_keeps_denominator', gsum['geometry']['lcfs_hd95_m']['reference_eligible'] == 1 and gsum['geometry']['lcfs_hd95_m']['status'] == 'FAIL')
    yes('no_population_ci', folded['population_confidence_interval'] is None and not folded['seeds_draws_are_independent_population_samples'])
    _json({'rows': [same, failure, geo, flat], 'aggregate': failed})
    return {'schema': 'rdsbench.ref-metrics-self-check.v1', 'status': 'PASS', 'cases': cases,
            'case_count': len(cases), 'evaluator_version': VERSION, 'synthetic_only': True,
            'raw_read': False, 'training_performed': False, 'scientific_result': False}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true', required=True)
    parser.parse_args()
    print(_json(self_check()))
