"""Explicit SI ITER source frames for T5; no candidate transform or target fit.

The supplied split records remain the population authority. Records must be in
original file/row order so each selected Parquet file needs one verified
session, without buffering its field tensors. Only selected source rows are
converted from Arrow. Shared pages may decode other rows, as in the frozen
source zero guard; no unselected scalar is inspected or used.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import stat

import numpy as np

from rdsbench.adapters.exl_smoke_bridge import _normalization, _inside_and_distance, _coil_geometry_moments
from tokareconbench.common.types import PhysicalFrame as T5PhysicalFrame
from rdsbench.transforms.ref_normalizer import RefSample
from rdsbench.views.schema import EXLSlice, SmokeGeometry, SmokeSensor, SmokeCoil, SensorType, CoilType

MAPPING_BYTES = 76931
MAPPING_SHA256 = '125621ee6e22b0e8f1ff407254c17c364780cbfc894c7219bd8a2a88208cb6f1'
READER_SHA256 = '50e8a403d866e9c32c28cf68e995d08cafa7a3d09a485c068056d29d84c90dee'
FIELDS = ('mag_measures', 'coils_current', 'flux')
SHAPES = {'mag_measures': (187,), 'coils_current': (14,), 'flux': (64, 64)}
MIB = 1024**2


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode, s.st_nlink


def _read(reference, limit=16*MIB):
    need(type(reference) is dict and set(reference) == {'path', 'bytes', 'sha256'}, 'exact file reference required')
    path = Path(reference['path'])
    need(path.is_absolute() and path.resolve(strict=True) == path, 'canonical evidence path required')
    need(type(reference['bytes']) is int and 0 < reference['bytes'] <= limit, 'evidence byte limit')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as f:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size == reference['bytes'], 'unique bounded regular evidence required')
        raw = f.read(limit+1)
        need(len(raw) == before.st_size and hashlib.sha256(raw).hexdigest() == reference['sha256'], 'evidence SHA/bytes differ')
        need(_identity(before) == _identity(os.fstat(fd)) == _identity(path.lstat()), 'evidence changed during read')
    return raw


class IterPhysicalMapper:
    """One shared geometry and explicit unit/NI/gauge mapping, without raw I/O."""
    def __init__(self, mapping_reference):
        need(mapping_reference['bytes'] == MAPPING_BYTES and mapping_reference['sha256'] == MAPPING_SHA256,
             'the approved original ITER mapping is required')
        self.mapping_reference = dict(mapping_reference)
        self._mapping_bytes = _read(self.mapping_reference)
        self.mapping = m = json.loads(self._mapping_bytes)
        need(m['schema'] == 'rdsbench.t5-iter-mapping.v1' and m['protocol_id'] == 'T5-REF-QFRAME-v1' and
             m['mapping_id'] == digest({k:v for k,v in m.items() if k != 'mapping_id'}), 'mapping identity differs')
        need(m['grid']['axis_order'] == ['z', 'r'] and m['grid']['shape'] == [64, 64] and
             m['grid']['coordinate_unit'] == 'm' and m['grid']['psi_unit'] == 'Wb/rad' and m['grid']['psi_sign'] == 1,
             'native ZR/SI positive convention differs')
        need(len(m['sensors']) == 187 and len(m['coils']) == 14 and len(m['raw_sources']) == 12,
             'original source inventory differs')
        self.r = np.asarray(m['grid']['R'], dtype=np.float64)
        self.z = np.asarray(m['grid']['Z'], dtype=np.float64)
        need(self.r.shape == self.z.shape == (64,) and np.isfinite(self.r).all() and np.isfinite(self.z).all(), 'finite 64-point native grid required')
        cr, cz, length, rbar, zbar = _normalization(tuple(self.r), tuple(self.z))
        wall = tuple(tuple(float(v) for v in p) for p in m['wall_rz'])
        need(len(wall) >= 3 and all(len(p) == 2 and all(math.isfinite(v) for v in p) for p in wall), 'finite provider wall required')
        points = [_inside_and_distance(float(r), float(z), wall) for z in self.z for r in self.r]
        mask = tuple(bool(p[0]) for p in points)
        need(any(mask), 'static vessel mask is empty')
        self.geometry = SmokeGeometry(r_bar=rbar, z_bar=zbar, vessel_mask=mask,
                                      wall_sdf_bar=tuple(p[1]/length for p in points))
        def weights(x):
            w = np.empty_like(x); w[0] = (x[1]-x[0])/2; w[-1] = (x[-1]-x[-2])/2
            w[1:-1] = (x[2:]-x[:-2])/2
            return w
        w = np.outer(weights(self.z), weights(self.r))*np.asarray(mask).reshape(64, 64)
        self.weights = w/w.sum()
        self.sensor_templates, self.coil_templates = [], []
        for i, s in enumerate(m['sensors']):
            need(s['index'] == i and s['field'] == 'mag_measures' and s['sensor_type'] == 'magnetic_probe' and
                 s['valid'] is True and s['unit'] == 'T' and s['projection'] == 'cos(theta)*Br+sin(theta)*Bz', 'ordered B projection differs')
            self.sensor_templates.append(SmokeSensor(sensor_type=SensorType.MAGNETIC_PROBE,
                r_bar=(s['r']-cr)/length, z_bar=(s['z']-cz)/length,
                direction_cos=math.cos(s['angle_rad']), direction_sin=math.sin(s['angle_rad']),
                orientation_valid=True, value=0., installed=True, valid=True, sigma=None))
        for i, c in enumerate(m['coils']):
            need(c['index'] == i and c['field'] == 'coils_current' and c['current_unit'] == 'A' and
                 c['model_current_unit'] == 'A*turn' and c['valid'] is (i < 12) and
                 c['polarity'] == 1 and c['turns'] > 0 and c['coil_type'] == ('CS' if i < 6 else 'PF'), 'ordered coil conversion differs')
            polygon = {'name': c['name'], 'vertices_r': [p[0] for p in c['polygon_rz']], 'vertices_z': [p[1] for p in c['polygon_rz']]}
            rr, zz, sr, sz = _coil_geometry_moments(polygon, center_r=cr, center_z=cz, length_scale=length)
            self.coil_templates.append(SmokeCoil(coil_type=CoilType.CS if c['coil_type'] == 'CS' else CoilType.PF,
                r_centroid_bar=rr, z_centroid_bar=zz, r_rms_spread_bar=sr, z_rms_spread_bar=sz,
                ampere_turn=0., nturns=float(c['turns']), multiplier=1., polarity=c['polarity'], installed=True, valid=c['valid']))
        for x in (self.r, self.z, self.weights):
            x.flags.writeable = False
        self.transform_contract = {'schema': 'rdsbench.t5-iter-physical-transform.v1',
            'mapping_sha256': MAPPING_SHA256, 'mapping_id': m['mapping_id'], 'native_and_view_axes': ['Z', 'R'],
            'coordinate_transform': {'center_r': cr, 'center_z': cz, 'length': length},
            'geometry_sha256': self.geometry.content_digest, 'psi_units': 'Wb/rad', 'magnetic_units': 'T',
            'raw_current_units': 'A', 'coil_operation': 'raw_A * original_turns * polarity',
            'unverified_coil_slots': [12, 13], 'unverified_slots_policy': 'finite_exact_zero_and_valid_false',
            'psi_operation': 'F64_no_transpose_no_scale_then_static_vessel_trapezoid_mean_subtraction',
            'statistical_normalization_applied': False, 'model_input_fields': ['mag_measures', 'coils_current'],
            'supervision_field': 'flux', 'observed_flux_loops': 0,
            'coil_geometry_moments': 'open_polygon_vertex_mean_and_rms_in_same_coordinate_transform'}
        self.transform_sha256 = digest(self.transform_contract)

    def verify_mapping(self):
        need(_read(self.mapping_reference) == self._mapping_bytes, 'mapping changed during source traversal')

    def adapt(self, record, arrays):
        """Convert exactly one selected source row. Never drop/repair bad values."""
        need(set(arrays) == set(FIELDS), 'only declared physical input/label fields may enter this adapter')
        data = {}
        for name in FIELDS:
            a = np.asarray(arrays[name])
            need(a.dtype.kind in 'fiu' and a.shape == SHAPES[name], 'native numeric field shape/type differs: '+name)
            a = np.asarray(a, dtype=np.float64)
            need(np.isfinite(a).all(), 'nonfinite selected source field: '+name)
            data[name] = a
        current, psi = data['coils_current'], data['flux']
        need(bool((current[12:] == 0).all()), 'unverified coil slots must be finite exact zero; entire preparation fails')
        sensors = tuple(replace(s, value=float(data['mag_measures'][i])) for i,s in enumerate(self.sensor_templates))
        coils = tuple(replace(c, ampere_turn=float(current[i])*c.nturns*c.polarity if c.valid else 0.)
                      for i,c in enumerate(self.coil_templates))
        gauge = float(np.sum(psi*self.weights, dtype=np.float64))
        centered = psi-gauge
        need(np.isfinite(centered).all(), 'nonfinite F64 gauge-centered reference')
        sample = EXLSlice(sensors=sensors, coils=coils, target_psi=tuple(centered.ravel()), target_mask=self.geometry.vessel_mask)
        values_hash = hashlib.sha256()
        for name in FIELDS:
            values_hash.update(name.encode()+b'\0'); values_hash.update(data[name].astype('<f8', copy=False).tobytes(order='C'))
        return T5PhysicalFrame(json.loads(canonical(record)), self.geometry, sample, self.r, self.z,
            {},  # ITER axis, LCFS, and physical time are not inferred from row index.
            {'mapping_reference': self.mapping_reference, 'transform_sha256': self.transform_sha256,
             'native_units': {'mag_measures': 'T', 'coils_current': 'A', 'flux': 'Wb/rad'},
             'native_shape': [64, 64], 'native_and_view_axis_order': ['Z', 'R'],
             'gauge_offset': gauge, 'raw_selected_F64_values_sha256': values_hash.hexdigest(),
             'raw_zero_slot_values': [float(v) for v in current[12:]], 'zero_slot_valid': [False, False],
             'zero_slot_geometry_verified': False, 'source_evidence_kind': self.mapping['source_evidence_kind'],
             'source_sha256': record['locator']['source_sha256'], 'statistical_normalization_applied': False,
             'privileged_fields_used': False, 'target_values_used': False, 'scientific_truth_certified': False})


class IterSourceFactory:
    """Repeatable, bounded source traversal plus a fail-closed completion receipt.

    The caller authenticates the split and supplies its actual records; this
    class checks the source mapping and role/group consistency, without making
    up split membership. Each traversal preserves the supplied order. A stopped
    iterator cannot supply source_complete(), including after an earlier pass.
    """
    def __init__(self, mapping_reference, records, *, reader, locator_bytes, locator_sha256, check=None,
                 reader_host_id='4090', execution_host_id='4090'):
        self.check = check or (lambda: None)
        need(reader_host_id == '4090' and execution_host_id in ('4090', '4090-node2'), 'explicit original locator layout and execution host required')
        self.reader_host_id, self.execution_host_id = reader_host_id, execution_host_id
        self.mapper = IterPhysicalMapper(mapping_reference)
        self.geometry, self.transform_sha256 = self.mapper.geometry, self.mapper.transform_sha256
        self.transform_contract = self.mapper.transform_contract
        self.mapping_reference = self.mapper.mapping_reference
        reader_path = Path(reader.__file__)
        self.reader_reference = {'path': str(reader_path), 'bytes': reader_path.stat().st_size, 'sha256': READER_SHA256}
        _read(self.reader_reference, MIB)
        need(type(locator_bytes) is bytes and 0 < len(locator_bytes) <= 16*MIB and
             hashlib.sha256(locator_bytes).hexdigest() == locator_sha256, 'full locator bytes/SHA differ')
        self.reader, self.locator_bytes, self.locator_sha256 = reader, locator_bytes, locator_sha256
        sources = self.mapper.mapping['raw_sources']
        self.sources = {s['relative_path']: s for s in sources}
        order = {s['relative_path']: i for i,s in enumerate(sources)}
        self.records, seen, coordinates, t1_ids, groups = [], set(), set(), set(), {}
        previous = (-1, -1)
        for row in records:
            need(type(row) is dict and set(row) == {'sample_id','group_id','role','locator'}, 'exact original record keys required')
            need(all(type(row[k]) is str and 0 < len(row[k]) <= 1024 for k in ('sample_id','group_id')) and
                 row['role'] in ('source_train','source_validation'), 'only explicit source train/validation records accepted')
            loc = row['locator']
            need(type(loc) is dict and {'t1_index','file_row','relative_path','source_sha256'} <= set(loc), 'original T1/file/row locator required')
            need(type(loc['t1_index']) is int and 0 <= loc['t1_index'] < 81986 and
                 type(loc['file_row']) is int and loc['file_row'] >= 0 and loc['relative_path'] in order, 'invalid original row identity')
            src = self.sources[loc['relative_path']]
            need(loc['source_sha256'] == src['source_sha256'] and
                 ('source_bytes' not in loc or loc['source_bytes'] == src['source_bytes']), 'row/source mapping SHA differs')
            need('file_index' not in loc or type(loc['file_index']) is int and loc['file_index'] == order[loc['relative_path']],
                 'explicit source file index differs from original file order')
            key = order[loc['relative_path']], loc['file_row']
            need(key > previous and key not in coordinates and row['sample_id'] not in seen and loc['t1_index'] not in t1_ids,
                 'records must preserve unique original file/row order; no implicit sorting or repeated rows')
            need(row['group_id'] not in groups or groups[row['group_id']] == row['role'], 'known duplicate group crosses train/validation')
            groups[row['group_id']] = row['role']; previous = key
            coordinates.add(key); seen.add(row['sample_id']); t1_ids.add(loc['t1_index'])
            need(len(self.records) < 81986 and len(canonical(row)) <= 16*1024, 'record population/metadata bound')
            self.records.append(json.loads(canonical(row)))
        need(self.records and len(canonical(self.records)) <= 128*MIB, 'nonempty bounded explicit source population required')
        self.records_sha256 = digest(self.records)
        self.ordered_sample_ids_sha256 = digest([r['sample_id'] for r in self.records])
        self._active, self._last, self._generation = False, None, 0

    def __call__(self):
        need(not self._active, 'overlapping source traversal refused')
        self._active, self._last = True, None
        self._generation += 1
        sessions, yielded = [], 0
        try:
            self.mapper.verify_mapping(); _read(self.reader_reference, MIB)
            need(digest(self.records) == self.records_sha256, 'explicit population changed')
            start = 0
            while start < len(self.records):
                relative = self.records[start]['locator']['relative_path']
                end = start+1
                while end < len(self.records) and self.records[end]['locator']['relative_path'] == relative:
                    end += 1
                wanted = self.records[start:end]
                origin = self.sources[relative]
                by_row = {r['locator']['file_row']: r for r in wanted}
                self.check()
                with self.reader.open_verified_source(self.locator_bytes, locator_sha256=self.locator_sha256,
                        host_id=self.reader_host_id, relative_path=relative, source_sha256=origin['source_sha256']) as source:
                    binding, directory = source.binding, source.describe()
                    need(all(binding[k] == origin[k] for k in ('relative_path','source_sha256','source_bytes','logical_source_path')),
                         'verified reader/mapping source binding differs')
                    need(max(by_row) < directory['rows'], 'selected original file row beyond footer')
                    names = [name for name in source.schema.names if name in FIELDS]
                    need(set(names) == set(FIELDS), 'three exact physical fields required')
                    selected_count, decoded_count = 0, 0
                    request = {'operation': 't5_selected_source_three_column_projection', 'fields': names,
                        'selected_row_count': len(wanted), 'selected_file_rows_sha256': digest(sorted(by_row)),
                        'rows_yielded': 0, 'status': 'reading'}
                    # Public iter_batches decodes all fields; this dedicated
                    # request borrows only the verified Arrow handle. Mark it
                    # complete only after every explicit source row was yielded.
                    source.receipt['requests'].append(request)
                    source.receipt['requests_started'] += 1
                    for group in directory['groups']:
                        low, high = group['file_row_start'], group['file_row_stop']
                        chosen = [i for i in by_row if low <= i < high]
                        if not chosen:
                            continue
                        stop = max(chosen)
                        iterator = source._reader.iter_batches(batch_size=64, row_groups=[group['row_group']], columns=names,
                            use_threads=False, use_pandas_metadata=False)
                        offset = low
                        try:
                            for batch in iterator:
                                self.check()
                                need(0 < batch.num_rows <= 64 and batch.schema.names == names and batch.nbytes <= 8*MIB and
                                     batch.get_total_buffer_size() <= 16*MIB and offset+batch.num_rows <= high,
                                     'bounded projected row-group batch differs')
                                decoded_count += batch.num_rows
                                source.receipt['rows_decoded'] += batch.num_rows
                                source.receipt['peak_batch_logical_bytes'] = max(source.receipt['peak_batch_logical_bytes'], batch.nbytes)
                                source.receipt['peak_batch_buffer_bytes'] = max(source.receipt['peak_batch_buffer_bytes'], batch.get_total_buffer_size())
                                for local in range(batch.num_rows):
                                    index = offset+local
                                    record = by_row.get(index)
                                    if record is None:
                                        continue  # no scalar, as_py or NumPy access for unselected rows
                                    arrays = {}
                                    for name in FIELDS:
                                        scalar = batch.column(batch.schema.get_field_index(name))[local]
                                        need(scalar.is_valid, 'null selected physical field: '+name)
                                        arrays[name] = np.asarray(scalar.as_py(), dtype=np.float64)
                                    frame = self.mapper.adapt(record, arrays)
                                    frame.provenance['reader_source_binding'] = dict(binding)
                                    selected_count += 1; yielded += 1; request['rows_yielded'] += 1
                                    source.receipt['rows_yielded'] += 1
                                    yield frame
                                offset += batch.num_rows
                                if offset > stop:
                                    break
                        finally:
                            if hasattr(iterator, 'close'):
                                iterator.close()
                        need(offset > stop, 'selected rows missing from projected row group')
                    need(selected_count == len(wanted), 'not every explicit file row was returned')
                    request.update(status='complete', projected_arrow_rows_decoded=decoded_count)
                    source.receipt['requests_completed'] += 1
                receipt = source.receipt
                need(receipt['status'] == 'pass' and all(receipt.get(k) is True for k in (
                    'full_source_sha256_verified','source_sha256_verified_before_after',
                    'source_identity_before_after_verified','all_started_requests_completed')), 'source session did not close')
                sessions.append({'binding': binding, 'record_count': selected_count, 'source_integrity_receipt': receipt,
                                 'projected_fields': names, 'projected_arrow_rows_decoded': decoded_count})
                self.check(); start = end
            self.mapper.verify_mapping(); _read(self.reader_reference, MIB)
            need(yielded == len(self.records), 'explicit source population incomplete')
            self._last = {'schema': 'rdsbench.t5-iter-source-closure.v1', 'status': 'pass',
                'record_count': yielded, 'ordered_sample_ids_sha256': self.ordered_sample_ids_sha256,
                'records_sha256': self.records_sha256, 'source_sessions': sessions,
                'mapping_reference': self.mapping_reference, 'reader_reference': self.reader_reference,
                'reader_locator_host_id': self.reader_host_id, 'execution_host_id': self.execution_host_id,
                'transform_sha256': self.transform_sha256, 'locator_sha256': self.locator_sha256,
                'all_selected_zero_slots_finite_exact_zero': True, 'unselected_rows_converted': 0,
                'shared_parquet_pages_may_decode_other_roles': True, 'sealed_test_values_used': False,
                'privileged_fields_used': False, 'target_values_used': False, 'rows_dropped': False,
                'scientific_truth_certified': False, 'completed_traversal': self._generation}
        finally:
            self._active = False

    def normalizer_samples(self):
        need(all(r['role'] == 'source_train' for r in self.records), 'normalizer factory may not include source validation')
        iterator = self()
        try:
            for frame in iterator:
                yield RefSample(frame.record['sample_id'], frame.record['group_id'], frame.sample)
        finally:
            iterator.close()

    def source_complete(self):
        need(not self._active and self._last is not None and self._last['status'] == 'pass', 'latest traversal is not fully exhausted and closed')
        self.mapper.verify_mapping()
        return json.loads(canonical(self._last))


def self_check(mapping_reference):
    """Manufactured values on the actual frozen geometry; no raw/model reads."""
    mapper = IterPhysicalMapper(mapping_reference)
    origin = mapper.mapping['raw_sources'][0]
    record = {'sample_id': 'manufactured:0', 'group_id': 'manufactured', 'role': 'source_train',
              'locator': {'t1_index': 0, 'file_row': 0, 'relative_path': origin['relative_path'], 'source_sha256': origin['source_sha256']}}
    rr, zz = np.meshgrid(mapper.r, mapper.z, indexing='xy')
    arrays = {'mag_measures': np.linspace(-.02, .03, 187, dtype=np.float64),
              'coils_current': np.r_[np.arange(1., 13.), 0., -0.], 'flux': rr*rr+.5*zz}
    frame = mapper.adapt(record, arrays)
    tests = []
    def ok(name, condition):
        need(bool(condition), 'self-check failed: '+name); tests.append(name)
    ok('B_T_no_rescale', all(s.value == arrays['mag_measures'][i] for i,s in enumerate(frame.sample.sensors)))
    ok('NI_A_turns_no_rescale', all(c.ampere_turn == arrays['coils_current'][i]*c.nturns*c.polarity for i,c in enumerate(frame.sample.coils[:12])))
    ok('two_unverified_slots_masked', [c.valid for c in frame.sample.coils] == [True]*12+[False]*2)
    ok('no_source_flux_loops', all(s.sensor_type is SensorType.MAGNETIC_PROBE for s in frame.sample.sensors))
    expected = arrays['flux']-float(np.sum(arrays['flux']*mapper.weights))
    ok('F64_ZR_reference_no_transpose_or_scale', np.array_equal(np.asarray(frame.sample.target_psi).reshape(64,64), expected))
    shifted = dict(arrays, flux=arrays['flux']+8.)
    other = mapper.adapt(record, shifted)
    ok('additive_gauge_invariance', np.allclose(other.sample.target_psi, frame.sample.target_psi, rtol=0., atol=1e-12))
    ok('shared_geometry_and_axes', frame.geometry is mapper.geometry and frame.r is mapper.r and frame.z is mapper.z)
    ok('no_invented_axis_boundary_or_time', frame.metric_metadata == {})
    for name, field, mutate in (
        ('nonzero_unverified_refused','coils_current', lambda x: x.__setitem__(12, 1.)),
        ('nonfinite_unverified_refused','coils_current', lambda x: x.__setitem__(13, np.nan)),
        ('nonfinite_B_refused','mag_measures', lambda x: x.__setitem__(0, np.inf)),
        ('nonfinite_reference_refused','flux', lambda x: x.__setitem__((0,0), np.nan))):
        changed = {k:v.copy() for k,v in arrays.items()}; mutate(changed[field])
        try:
            mapper.adapt(record, changed)
        except ValueError:
            tests.append(name)
        else:
            raise AssertionError(name)
    mapper.verify_mapping()
    return {'schema':'rdsbench.t5-iter-source-self-check.v1','status':'pass','tests':tests,'case_count':len(tests),
        'mapping_reference':mapping_reference,'transform_sha256':mapper.transform_sha256,
        'manufactured_values':True,'raw_values_read':False,'model_updates':0,'research_result':False}
