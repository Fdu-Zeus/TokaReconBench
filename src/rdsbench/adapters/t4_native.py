"""Pure T4 raw-core adaptation through an explicit physical input contract.

The caller supplies decoded arrays and the already authenticated object identity.
No old candidate mapping, source constant, target statistic, or learned geometry
is inferred here. File access and split permissions belong to the native reader.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from rdsbench.adapters.exl_smoke_bridge import _inside_and_distance
from rdsbench.transforms.ref_normalizer import RefSample
from rdsbench.views.schema import EXLSlice, SmokeGeometry, SmokeSensor, SmokeCoil, SensorType, CoilType


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _conversion(row, target_unit):
    _need(row['canonical_unit'] == target_unit, 'physical quantity/unit mismatch')
    _need(row['native_unit'] and row['conversion_evidence'], 'explicit native unit/conversion evidence required')
    scale, offset = float(row['scale']), float(row['offset'])
    _need(math.isfinite(scale) and scale != 0 and math.isfinite(offset), 'invalid physical conversion')
    return scale, offset


def _nearest(times, anchor, max_error):
    _need(times.ndim == 1 and len(times) and np.isfinite(times).all()
          and np.all(np.diff(times) > 0), 'clock must be finite and strictly increasing')
    _need(math.isfinite(max_error) and max_error >= 0, 'clock tolerance must be frozen')
    _need(times[0] <= anchor <= times[-1], 'clock extrapolation is forbidden')
    index = int(np.argmin(np.abs(times - anchor)))  # Earlier index wins exact ties.
    error = float(times[index] - anchor)
    _need(abs(error) <= max_error, 'clock exceeds its declared absolute tolerance')
    return index, error


def _value(arrays, row, clocks, *, allow_nonfinite=False):
    value = np.asarray(arrays[row['field']])
    axes = list(row['axes'])
    _need(value.ndim == len(axes) and len(set(axes)) == len(axes), 'raw field axes differ')
    selection = []
    for axis, size in zip(axes, value.shape):
        index = clocks[row['clock']][0] if axis == 'time' else row['index'] if axis == 'channel' else None
        _need(type(index) is int and 0 <= index < size, 'raw measurement index/axis invalid')
        selection.append(index)
    _need(selection, 'a measurement must address an explicit raw time or channel')
    result = float(value[tuple(selection)])
    _need(allow_nonfinite or math.isfinite(result), 'selected raw measurement is nonfinite')
    return result


@dataclass(frozen=True)
class T4PhysicalFrame:
    sample_id: str
    shot_id: str
    original_time_index: int
    geometry: SmokeGeometry
    sample: EXLSlice
    reference_psi: np.ndarray
    r: np.ndarray
    z: np.ndarray
    gauge_offset: float
    provenance: dict
    reference_finite_mask: np.ndarray

    def normalized_input(self):
        return RefSample(self.sample_id, self.shot_id, self.sample)


def adapt_core(arrays, mapping, *, source_sha256, shot_id, original_time_index,
               sample_id, mode='research'):
    """Map one original equilibrium frame, before statistical normalization.

    mapping schema ``rdsbench.t4-native-domain-map.v1`` contains named clocks,
    physical conversion rows, ordered sensors/coils, static wall and raw axes.
    Its source SHA list binds actual objects, not a representative other shot.
    ``manufactured`` is an explicit engineering mode, never research readiness.
    """
    _need(mode in ('research', 'manufactured'), 'unknown adaptation mode')
    _need(mapping['schema'] == 'rdsbench.t4-native-domain-map.v1', 'domain mapping schema differs')
    accepted = ('source_code_bound', 'provider_declared_ordered_mapping', 'owner_confirmed_ordered_mapping')
    _need(mapping['binding_status'] in (accepted if mode == 'research' else ('manufactured_fixture',)),
          'actual physical mapping is unresolved')
    _need(mapping['evidence'] and source_sha256 in mapping['raw_source_sha256'],
          'physical mapping does not bind this raw object')
    _need(shot_id and sample_id and type(original_time_index) is int, 'original shot/frame identity required')
    grids = {}
    for axis in ('R', 'Z'):
        row = mapping['coordinates'][axis]
        scale, offset = _conversion(row, 'm')
        grid = np.asarray(arrays[row['field']], dtype=np.float64) * scale + offset
        _need(grid.ndim == 1 and len(grid) >= 5 and np.isfinite(grid).all()
              and np.all(np.diff(grid) > 0), 'invalid native coordinate grid')
        grids[axis] = grid
    r, z = grids['R'], grids['Z']
    cr, cz = (r[0]+r[-1])/2, (z[0]+z[-1])/2
    length = max((r[-1]-r[0])/2, (z[-1]-z[0])/2)
    rbar, zbar = (r-cr)/length, (z-cz)/length
    wall = tuple(tuple(float(x) for x in p) for p in mapping['wall_rz'])
    _need(len(wall) >= 3 and all(len(p) == 2 and all(math.isfinite(x) for x in p) for p in wall),
          'finite static wall polygon required')
    inside_distance = [_inside_and_distance(float(rr), float(zz), wall) for zz in z for rr in r]
    mask = np.array([p[0] for p in inside_distance], dtype=bool).reshape(len(z), len(r))
    _need(mask.any(), 'empty vessel scoring support')
    mask_tuple = tuple(bool(x) for x in mask.ravel())
    geometry = SmokeGeometry(r_bar=tuple(rbar), z_bar=tuple(zbar), vessel_mask=mask_tuple,
        wall_sdf_bar=tuple(p[1]/length for p in inside_distance))
    times = {}
    for name, row in mapping['clocks'].items():
        scale, offset = _conversion(row, 's')
        times[name] = np.asarray(arrays[row['field']], dtype=np.float64)*scale+offset
    eq_clock = mapping['psi']['clock']
    eq = times[eq_clock]
    _need(eq.ndim == 1 and 0 <= original_time_index < len(eq) and np.isfinite(eq).all()
          and np.all(np.diff(eq) > 0), 'invalid original equilibrium clock/index')
    anchor = float(eq[original_time_index])
    clocks = {eq_clock: (original_time_index, 0.)}
    for name, t in times.items():
        if name != eq_clock:
            clocks[name] = _nearest(t, anchor, float(mapping['clocks'][name]['max_abs_error_s']))
    sensors, coils, addressed, missing_sensors = [], [], set(), []
    for row in mapping['sensors']:
        key = (row['field'], row.get('index'))
        _need(key not in addressed and row['name'], 'duplicate or unnamed sensor binding')
        addressed.add(key)
        kind = SensorType(row['type'])
        scale, offset = _conversion(row, 'Wb/rad' if kind is SensorType.FLUX_LOOP else 'T')
        raw = _value(arrays, row, clocks, allow_nonfinite=True)
        valid = math.isfinite(raw)
        value = raw*scale+offset if valid else 0.
        # Missing originals are masked; a finite original overflowing its
        # explicit physical conversion is an error, not a new missing value.
        _need(math.isfinite(value), 'finite sensor conversion overflowed: '+row['name'])
        if not valid:
            missing_sensors.append({'name': row['name'], 'field': row['field'], 'index': row.get('index'),
                'clock': row['clock'], 'original_clock_index': clocks[row['clock']][0],
                'reason': 'raw_nonfinite_measurement', 'raw_kind': 'nan' if math.isnan(raw) else 'positive_infinity' if raw > 0 else 'negative_infinity',
                'raw_value': None, 'installed': True, 'valid': False, 'tensor_placeholder': 0.})
        angle = math.radians(float(row['angle_deg']))
        probe = kind is SensorType.MAGNETIC_PROBE
        sensors.append(SmokeSensor(sensor_type=kind, r_bar=(float(row['r_m'])-cr)/length,
            z_bar=(float(row['z_m'])-cz)/length, direction_cos=math.cos(angle) if probe else 0.,
            direction_sin=math.sin(angle) if probe else 0., orientation_valid=probe,
            value=value, installed=True, valid=valid, sigma=None))
    for row in mapping['coils']:
        key = (row['field'], row.get('index'))
        _need(key not in addressed and row['name'], 'duplicate or unnamed coil binding')
        addressed.add(key)
        scale, offset = _conversion(row, 'A')
        current = _value(arrays, row, clocks)*scale+offset
        turns, multiplier, polarity = float(row['nturns']), float(row['multiplier']), row['polarity']
        _need(turns > 0 and math.isfinite(turns) and multiplier > 0 and math.isfinite(multiplier)
              and type(polarity) is int and polarity in (-1, 1), 'explicit coil NI semantics required')
        coils.append(SmokeCoil(coil_type=CoilType(row['type']),
            r_centroid_bar=(float(row['r_centroid_m'])-cr)/length,
            z_centroid_bar=(float(row['z_centroid_m'])-cz)/length,
            r_rms_spread_bar=float(row['r_rms_spread_m'])/length,
            z_rms_spread_bar=float(row['z_rms_spread_m'])/length,
            ampere_turn=current*turns*multiplier*polarity, nturns=turns,
            multiplier=multiplier, polarity=polarity, installed=True, valid=True))
    _need(sensors and coils, 'empty physical input inventory')
    row = mapping['psi']; axes = row['axes']
    _need(len(axes) == 3 and set(axes) == {'time', 'R', 'Z'}, 'explicit native psi axes required')
    psi = np.asarray(arrays[row['field']], dtype=np.float64)
    _need(psi.ndim == 3 and psi.shape[axes.index('time')] == len(eq), 'native psi clock shape differs')
    psi = np.take(psi, original_time_index, axis=axes.index('time'))
    if [axis for axis in axes if axis != 'time'] == ['R', 'Z']:
        psi = psi.T
    _need(psi.shape == mask.shape, 'native reference shape differs from grid')
    reference_finite_mask = np.isfinite(psi)
    reference_nan_count = int(np.isnan(psi).sum())
    reference_posinf_count = int(np.isposinf(psi).sum())
    reference_neginf_count = int(np.isneginf(psi).sum())
    scale, offset = _conversion(row, 'Wb/rad')
    with np.errstate(invalid='ignore', over='ignore'):
        psi = psi*scale+offset
    _need(np.isfinite(psi[reference_finite_mask]).all(), 'finite reference conversion overflowed')
    valid_mask = mask & reference_finite_mask
    _need(valid_mask.any(), 'no finite reference inside static vessel; entire frame unavailable')
    def quadrature(x):
        w = np.empty_like(x); w[0] = (x[1]-x[0])/2; w[-1] = (x[-1]-x[-2])/2
        w[1:-1] = (x[2:]-x[:-2])/2
        return w
    weights = np.outer(quadrature(z), quadrature(r))*valid_mask
    gauge = float(np.sum(psi[valid_mask]*weights[valid_mask])/weights.sum())
    _need(math.isfinite(gauge), 'nonfinite reference gauge')
    with np.errstate(invalid='ignore', over='ignore'):
        reference = psi-gauge
    _need(np.isfinite(reference[reference_finite_mask]).all(), 'finite reference gauge subtraction overflowed')
    # Keep raw missingness in reference_psi. Only the central finite tensor
    # representation gets zero placeholders, never valid zero supervision.
    target = np.zeros_like(reference)
    target[valid_mask] = reference[valid_mask]
    valid_mask_tuple = tuple(bool(x) for x in valid_mask.ravel())
    sample = EXLSlice(sensors=tuple(sensors), coils=tuple(coils), target_psi=tuple(target.ravel()),
                      target_mask=valid_mask_tuple)
    finite_bits = np.packbits(reference_finite_mask.ravel(order='C'), bitorder='little').tobytes()
    for value in (reference, reference_finite_mask, r, z):
        value.flags.writeable = False
    return T4PhysicalFrame(sample_id, str(shot_id), original_time_index, geometry, sample,
        reference, r, z, gauge, {'mapping_sha256': _digest(mapping), 'source_sha256': source_sha256,
        'clock_indices_and_errors_s': clocks, 'view_axes': ['Z', 'R'],
        'psi_gauge': 'finite_reference_in_static_vessel_trapezoid_mean', 'statistical_normalization_applied': False,
        'missing_data_policy': 't4_raw_missing_mask_v1',
        'measurement_valid': [s.valid for s in sensors], 'missing_measurements': missing_sensors,
        'missing_measurement_count': len(missing_sensors), 'measurement_count': len(sensors),
        'missing_sensor_interpretation': 'installed_but_value_unavailable_not_a_valid_zero',
        'reference_missingness': {'shape': list(reference.shape), 'view_axes': ['Z', 'R'],
            'raw_finite_count': int(reference_finite_mask.sum()), 'raw_nan_count': reference_nan_count,
            'raw_positive_infinity_count': reference_posinf_count, 'raw_negative_infinity_count': reference_neginf_count,
            'raw_finite_mask_encoding': 'packbits_little_bit_order_flat_C',
            'raw_finite_mask_hex': finite_bits.hex(), 'raw_finite_mask_sha256': hashlib.sha256(finite_bits).hexdigest(),
            'static_vessel_count': int(mask.sum()), 'valid_reference_count': int(valid_mask.sum()),
            'invalid_inside_vessel_count': int((mask & ~reference_finite_mask).sum()),
            'target_mask': 'static_vessel_and_raw_reference_finite', 'invalid_tensor_placeholder': 0.,
            'missing_values_promoted_to_valid': False},
        'research_input_binding': mode == 'research', 'mode': mode}, reference_finite_mask)


def self_test_missingness():
    """Five manufactured cases; no shot reads, fitted statistics or models."""
    def physical(field, unit):
        return {'field': field, 'native_unit': unit, 'canonical_unit': unit,
                'scale': 1., 'offset': 0., 'conversion_evidence': 'manufactured'}
    r, z = np.linspace(1., 2., 7), np.linspace(-1., 1., 5)
    zz, rr = np.meshgrid(z, r, indexing='ij')
    arrays = {'r': r, 'z': z, 'time': np.array([0., 1.]),
        'probe': np.array([[0., 2.]]), 'loop': np.array([[3., 4.]]), 'current': np.array([5., 6.]),
        'psi': np.stack((rr*rr+zz, rr*rr+zz+.5), axis=-1)}
    mapping = {'schema': 'rdsbench.t4-native-domain-map.v1', 'binding_status': 'manufactured_fixture',
        'evidence': ['manufactured'], 'raw_source_sha256': ['a'*64],
        'coordinates': {'R': physical('r', 'm'), 'Z': physical('z', 'm')},
        'clocks': {'eq': physical('time', 's')},
        'wall_rz': [[1.1, -.75], [1.9, -.75], [1.9, .75], [1.1, .75]],
        'psi': dict(physical('psi', 'Wb/rad'), axes=['Z', 'R', 'time'], clock='eq'),
        'sensors': [dict(physical('probe', 'T'), name='probe', type='magnetic_probe',
            axes=['channel', 'time'], index=0, clock='eq', r_m=1.5, z_m=0., angle_deg=90.),
            dict(physical('loop', 'Wb/rad'), name='loop', type='flux_loop',
            axes=['channel', 'time'], index=0, clock='eq', r_m=1.6, z_m=0., angle_deg=0.)],
        'coils': [dict(physical('current', 'A'), name='CS', type='cs', axes=['time'], clock='eq', index=None,
            nturns=3., multiplier=1., polarity=-1, r_centroid_m=1.1, z_centroid_m=0.,
            r_rms_spread_m=.01, z_rms_spread_m=.1)]}
    kw = {'source_sha256': 'a'*64, 'shot_id': 'manufactured', 'original_time_index': 0,
          'sample_id': 'manufactured:0', 'mode': 'manufactured'}
    tests = []
    base = adapt_core(arrays, mapping, **kw)
    _need(base.sample.sensors[0].value == 0. and base.sample.sensors[0].valid and
          base.sample.coils[0].ampere_turn == -15. and base.reference_finite_mask.all(),
          'finite original zero/NI changed')
    tests.append('finite_zero_remains_valid_and_NI_unchanged')

    missing = {k:v.copy() for k,v in arrays.items()}
    missing['probe'][0,0] = np.nan; missing['loop'][0,0] = np.inf
    frame = adapt_core(missing, mapping, **kw)
    _need(all(s.installed and not s.valid and s.value == 0. for s in frame.sample.sensors) and
          frame.provenance['missing_measurement_count'] == 2 and np.isnan(missing['probe'][0,0]) and
          np.isposinf(missing['loop'][0,0]) and np.array_equal(frame.reference_psi, base.reference_psi),
          'missing signal must be an invalid placeholder, with original raw values unchanged')
    json.dumps(frame.provenance, allow_nan=False)
    tests.append('raw_NaN_and_Inf_measurements_masked_with_JSON_evidence')

    holes = {k:v.copy() for k,v in arrays.items()}
    holes['psi'][0,0,0] = np.nan  # outside vessel
    holes['psi'][2,3,0] = np.nan  # inside vessel
    holes['psi'][2,4,0] = -np.inf
    frame = adapt_core(holes, mapping, **kw)
    finite = np.isfinite(holes['psi'][:,:,0])
    vessel = np.asarray(frame.geometry.vessel_mask).reshape(5,7)
    valid = np.asarray(frame.sample.target_mask).reshape(5,7)
    target = np.asarray(frame.sample.target_psi).reshape(5,7)
    _need(np.array_equal(frame.reference_finite_mask, finite) and not frame.reference_finite_mask.flags.writeable and
          np.array_equal(valid, vessel & finite) and np.isfinite(target).all() and (target[~valid] == 0).all() and
          np.isnan(frame.reference_psi[0,0]) and np.isnan(frame.reference_psi[2,3]) and
          np.isneginf(frame.reference_psi[2,4]), 'raw reference mask/value evidence or tensor mask differs')
    bits = bytes.fromhex(frame.provenance['reference_missingness']['raw_finite_mask_hex'])
    _need(np.array_equal(np.unpackbits(np.frombuffer(bits,dtype=np.uint8),bitorder='little')[:35].reshape(5,7).astype(bool),finite),
          'serialized finite mask changed')
    json.dumps(frame.provenance, allow_nan=False)
    tests.append('partial_reference_preserves_raw_missingness_and_exact_effective_mask')

    for name, field, value in (('no_valid_reference_refused', 'psi', np.nan),
                               ('nonfinite_current_still_refused', 'current', np.nan)):
        changed = {k:v.copy() for k,v in arrays.items()}; changed[field][...] = value
        try:
            adapt_core(changed, mapping, **kw)
        except ValueError:
            tests.append(name)
        else:
            raise AssertionError(name+' did not reject')
    return {'schema':'rdsbench.t4-missingness-self-test.v1','status':'pass','case_count':len(tests),
        'tests':tests,'scope':'manufactured_only','raw_read':False,'model_updates':0,
        'normalizer_fitted':False,'physical_convention_changed':False,'research_result':False}
