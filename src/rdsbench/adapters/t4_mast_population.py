"""T4 source-shot QC and repeatable physical frames from closed native events.

No model score, target value or normalization statistic selects this population.
QC preserves every original split shot, including failures and zero eligible
frames. The published counts describe the usable frame population explicitly;
they do not silently redefine the original train/validation shot denominator.
Consumers of the factory must call source_complete() before publishing outputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import stat

import numpy as np

from rdsbench.adapters import t4_mast_source as bridge
from rdsbench.adapters.t4_native import _inside_and_distance

MIB = 1024**2
GIB = 1024**3
PROTOCOL = 'T4-MAST-EXL-v1'
ROLES = ('source_train', 'source_validation')
SPLIT_PINS = {
    'source_train': (6631916, '957ccbdad393dcb5f3b9673edc4521cc5a7a01ba5e3987b1af60ec3a3f6de1f9'),
    'source_validation': (743391, '0351303edb121e1d8a9b293a40af3d129ebd1d7314609fd9d7ebab29d0631eea'),
    'input': (21972545, '34cfa68545f82c68b486b85c4eb3f105338ef9fd5bc01e38ae4edd5ec255ed69'),
}
FLAGS = dict(training_performed=False, normalizer_fitted_here=False,
             target_values_used=False, privileged_fields_used=False,
             model_based_selection=False, missing_values_imputed_as_valid=False)
canonical = bridge.canonical
digest = bridge.digest


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _identity(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns,
            s.st_mode, s.st_nlink)


def _read(ref, limit=64*MIB):
    need(type(ref) is dict and set(ref) == {'path', 'bytes', 'sha256'}, 'exact metadata reference required')
    p = Path(ref['path'])
    need(p.is_absolute() and p.resolve(strict=True) == p, 'canonical metadata path required')
    before = p.lstat()
    need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and
         stat.S_IMODE(before.st_mode) == 0o444 and 0 < before.st_size == ref['bytes'] <= limit,
         'bounded closed metadata required')
    with os.fdopen(os.open(p, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)), 'rb') as f:
        need(_identity(os.fstat(f.fileno())) == _identity(before), 'metadata replaced before open')
        raw = f.read(limit+1)
        need(len(raw) == ref['bytes'] and hashlib.sha256(raw).hexdigest() == ref['sha256'], 'metadata bytes/SHA differ')
        need(_identity(os.fstat(f.fileno())) == _identity(before), 'metadata changed during read')
    need(_identity(p.lstat()) == _identity(before), 'metadata path changed')
    return json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


class _Output:
    def __init__(self, directory, limit):
        self.directory = Path(directory)
        need(self.directory.is_absolute() and self.directory.parent.resolve(strict=True) == self.directory.parent,
             'canonical existing output parent required')
        need(type(limit) is int and 0 < limit <= 4*GIB, 'explicit output bound required')
        self.directory.mkdir(mode=0o700)  # new-only; failures are retained
        self.limit, self.used = limit, 0

    def save(self, name, value):
        need(Path(name).name == name, 'single output filename required')
        raw = canonical(value)
        need(len(raw) <= 64*MIB and self.used+len(raw) <= self.limit, 'QC metadata output budget exceeded')
        path = self.directory/name
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600), 'wb') as f:
            need(f.write(raw) == len(raw), 'short metadata write')
            f.flush(); os.fsync(f.fileno()); os.fchmod(f.fileno(), 0o444)
        self.used += len(raw)
        return {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def load_population(train_reference, validation_reference, split_input_reference):
    """Join the exact existing a2 manifests to original TAR/member provenance."""
    refs = dict(source_train=train_reference, source_validation=validation_reference, input=split_input_reference)
    for key, ref in refs.items():
        need((ref['bytes'], ref['sha256']) == SPLIT_PINS[key], 'frozen a2 split differs: '+key)
    inp = _read(split_input_reference)
    need(inp['schema_version'] == 'rdsbench.t25-split-input.v1', 'original split-input schema differs')
    by_id = {r['sample_id']: r for r in inp['samples']}
    need(len(by_id) == len(inp['samples']) == 11336, 'original population differs')
    rows, seen_shots, seen_hashes, seen_ids = [], set(), {}, set()
    for role in ROLES:
        manifest = _read(refs[role])
        need(manifest['schema_version'] == 'rdsbench.grouped-split-manifest.v1' and
             len(manifest['records']) == (10202 if role == ROLES[0] else 1134), 'split population/count differs')
        for ordinal, item in enumerate(manifest['records']):
            sid, shot = item['sample_id'], item['independent_id']
            original = by_id[sid]; p = original['group_provenance']
            need(item['split'] == role.removeprefix('source_') and item['independent_unit'] == 'shot' and
                 original['source_family'] == 'mast' and original['group_id'] == shot and
                 sid == 'tokamark-v1:shot:'+shot+':all_times' and item['time_index'] is None and
                 item['raw_source_sha256'] == original['raw_source_sha256'] == p['member_sha256'] and
                 p['member_name'] == shot+'.zarr.zip', 'original shot/source identity differs')
            need(sid not in seen_ids and shot not in seen_shots, 'shot appears in multiple roles')
            sha = item['raw_source_sha256']
            need(sha not in seen_hashes or seen_hashes[sha] == role, 'raw duplicate crosses source roles')
            seen_ids.add(sid); seen_shots.add(shot); seen_hashes[sha] = role
            rows.append({'sample_id': sid, 'shot_id': shot, 'role': role, 'role_ordinal': ordinal,
                'member_sha256': sha, 'tar_member': p['member_name'], 'relative_path': p['tar_relative_path'],
                'source_sha256': p['tar_sha256'], 'object_id': p['object_id'],
                'native_time_count': p['native_time_count']})
    need(seen_ids == set(by_id), 'split omits original input shots')
    tars = _groups(rows)
    need(len(tars) == 58 and max(map(len, tars.values())) <= 200, 'original TAR population bound differs')
    result = {'schema': 'rdsbench.t4-mast-shot-population.v1', 'protocol_id': PROTOCOL,
              'split_references': refs, 'rows': rows, 'original_shot_counts': dict(source_train=10202, source_validation=1134)}
    result['population_id'] = digest(result)
    return result


def _groups(rows):
    out = defaultdict(list)
    for row in rows:
        out[row['relative_path']].append(row)
    for name, group in out.items():
        need(len({r['source_sha256'] for r in group}) == 1, 'TAR identity differs within group')
        group.sort(key=lambda r: int(r['shot_id']))
    return dict(sorted(out.items()))


def _population(population):
    value = deepcopy(population)
    pin = value.pop('population_id')
    need(pin == digest(value) and value['protocol_id'] == PROTOCOL, 'population content changed')


def freeze_descriptors(population, verified_family, native_reader, output_dir, *, check=None, max_output_bytes=GIB):
    """Consume closed_native_catalog's authenticated event stream once.

    Every selected descriptor retains the complete original member event and
    checkpoint/part/line evidence. No ZIP directory is fabricated from catalog
    field rows. Family verification must close before DESCRIPTORS.json appears.
    """
    check = check or (lambda: None)
    _population(population)
    need(verified_family.family == 'mast' and verified_family.host_id == '5090', 'local MAST authenticated family required')
    output, groups, parts = _Output(output_dir, max_output_bytes), _groups(population['rows']), []
    seen_tars = set()
    for source in verified_family.sources():
        check(); relative = source.context['relative_path']
        need(relative in groups and relative not in seen_tars, 'unexpected/duplicate authenticated TAR')
        wanted = {r['tar_member']: r for r in groups[relative]}
        descriptors = {}
        with source.open_events() as events:
            for wrapped in events:
                event, provenance = wrapped['outer']['observation'], wrapped['provenance']
                if event.get('kind') != 'mast_member_metadata' or event.get('tar_member') not in wanted:
                    continue
                row = wanted[event['tar_member']]
                need(event['member_sha256'] == row['member_sha256'] and event['source_sha256'] == row['source_sha256'] and
                     event['relative_path'] == relative and row['sample_id'] not in descriptors, 'member event/source join differs')
                descriptor = native_reader.make_member_descriptor(event,
                    checkpoint_sha256=provenance['checkpoint']['sha256'], event_part_sha256=provenance['part']['sha256'])
                descriptors[row['sample_id']] = {'descriptor': descriptor, 'provenance': deepcopy(provenance)}
        need(source.receipt['status'] == 'pass' and len(descriptors) == len(wanted), 'member event population did not close')
        part = output.save('descriptors-'+Path(relative).stem+'.json',
            {'relative_path': relative, 'members': descriptors, 'event_source_receipt': source.receipt})
        parts.append({'relative_path': relative, 'member_count': len(descriptors), 'reference': part})
        seen_tars.add(relative)
    need(seen_tars == set(groups), 'authenticated family omitted a selected TAR')
    receipt = verified_family.verify_complete()
    need(receipt['status'] == 'pass' and receipt['metadata_complete'], 'original family evidence incomplete')
    result = {'schema': 'rdsbench.t4-mast-descriptors.v1', 'status': 'pass', 'protocol_id': PROTOCOL,
              'population_id': population['population_id'], 'parts': parts, 'family_receipt': receipt, **FLAGS}
    ref = output.save('DESCRIPTORS.json', result)
    return {'descriptor_index_reference': ref, 'tar_count': len(parts), 'member_count': len(population['rows'])}


def _descriptor_parts(reference, population):
    index = _read(reference)
    need(index['schema'] == 'rdsbench.t4-mast-descriptors.v1' and index['status'] == 'pass' and
         index['population_id'] == population['population_id'], 'descriptor index population differs')
    parts = {r['relative_path']: r['reference'] for r in index['parts']}
    need(len(parts) == len(index['parts']) == 58 and set(parts) == set(_groups(population['rows'])), 'descriptor TAR coverage differs')
    return parts


def _check_descriptor(row, item):
    event, provenance = item['descriptor']['member_event'], item['provenance']
    need(event['member_sha256'] == row['member_sha256'] and event['tar_member'] == row['tar_member'] and
         event['source_sha256'] == row['source_sha256'] and event['relative_path'] == row['relative_path'] and
         item['descriptor']['checkpoint_sha256'] == provenance['checkpoint']['sha256'] and
         item['descriptor']['event_part_sha256'] == provenance['part']['sha256'], 'descriptor no longer matches split')
    return item['descriptor']


def _preflight(source, descriptor):
    """Metadata-only refusals do not leave an incomplete numeric request."""
    with source.open_member(descriptor) as member:
        total = 0
        for name in bridge.CORE:
            if name not in member.names:
                return 'missing_core_array:'+name
            info = member.describe_array(name)
            if info.get('status') != 'directory_complete':
                return 'unsupported_core_directory:'+name+':'+str(info.get('reason', 'unknown'))
            dtype = np.dtype(info['dtype'])
            if dtype.kind not in ('SU' if name in bridge.CHANNELS.values() else 'fiu'):
                return 'unsupported_core_dtype:'+name
            total += math.prod(info['shape'])*dtype.itemsize
            if total > 128*MIB or info['nominal_decoded_chunk_bytes'] > 8*MIB:
                return 'core_or_chunk_budget_exceeded:'+name
    return None


@contextmanager
def _shot(tar, row, descriptor, mapping_factory, check):
    # The facade's counter is bounded locally; the native Source, FD, request
    # receipts and full TAR before/after hashes remain ONE cumulative session.
    facade = bridge.MastTar(tar.source, check)
    with facade.open_shot(descriptor, row['shot_id'], row['role']) as shot:
        yield shot  # caller handles mapping/QC errors inside this member scope


def _map(shot, mapping_factory):
    mapping = json.loads(canonical(mapping_factory(deepcopy(shot.inventory))))
    bridge.MastTar._check_mapping(mapping, shot.inventory, shot.inventory['channels'])
    need(len(mapping['coils']) == 11 and mapping['sensors'], 'original eleven coil feeds and sensors required')
    shot.mapping = mapping
    return mapping


def uniform_indices(eligible, cap=32):
    """Endpoint-inclusive integer ranks in the original sorted eligible list."""
    need(type(cap) is int and 1 <= cap <= 32 and
         all(type(i) is int and i >= 0 for i in eligible) and eligible == sorted(set(eligible)), 'invalid eligible original indices/cap')
    n = min(cap, len(eligible))
    return [eligible[i*(len(eligible)-1)//(n-1)] for i in range(n)] if n > 1 else eligible[:n]


def _qc(shot, row, mapping, check):
    arrays = shot.arrays
    need(shot.time_count == row['native_time_count'] and shot.time_count <= 10000, 'original time extent changed/exceeds bound')
    coords = {}
    for axis in ('R', 'Z'):
        entry = mapping['coordinates'][axis]
        values = np.asarray(arrays[entry['field']], dtype=np.float64)*entry['scale']+entry['offset']
        need(values.ndim == 1 and len(values) >= 5 and np.isfinite(values).all() and np.all(np.diff(values) > 0), 'invalid original physical grid')
        coords[axis] = values
    wall = tuple(tuple(p) for p in mapping['wall_rz'])
    vessel = np.array([_inside_and_distance(float(r), float(z), wall)[0]
                       for z in coords['Z'] for r in coords['R']], dtype=bool).reshape(len(coords['Z']), len(coords['R']))
    vessel_count = int(vessel.sum()); need(vessel_count > 0, 'empty vessel support')
    times = {name: np.asarray(arrays[entry['field']], dtype=np.float64)*entry['scale']+entry['offset']
             for name, entry in mapping['clocks'].items()}
    valid_clocks = {name: bool(t.ndim == 1 and len(t) and np.isfinite(t).all() and np.all(np.diff(t) > 0))
                    for name, t in times.items()}
    need(mapping['psi']['axes'] == ['Z', 'R', 'time'] and mapping['psi']['clock'] == 'equilibrium', 'explicit original MAST axes required')
    eligible, rows, missing, reasons = [], [], Counter(), Counter()
    eq = times['equilibrium']
    for index in range(shot.time_count):
        check(); why, clocks = [], {'equilibrium': index}
        if not valid_clocks['equilibrium']:
            why.append('invalid_equilibrium_clock')
        for name in ('magnetics', 'pf_active'):
            t, anchor = times[name], eq[index]
            if not valid_clocks[name] or not math.isfinite(float(anchor)) or not t[0] <= anchor <= t[-1]:
                clocks[name] = None; why.append('unavailable_'+name+'_clock'); continue
            ci = int(np.argmin(np.abs(t-anchor))); clocks[name] = ci
            if abs(float(t[ci]-anchor)) > mapping['clocks'][name]['max_abs_error_s']:
                why.append('unmatched_'+name+'_clock')
        psi = arrays['equilibrium/psi'][..., index]
        finite_psi = int(np.isfinite(psi)[vessel].sum())
        if finite_psi != vessel_count:
            why.append('nonfinite_vessel_reference')
        finite = {}
        for kind in ('sensors', 'coils'):
            count = 0
            for entry in mapping[kind]:
                ci = clocks[entry['clock']]
                value = None if ci is None else (arrays[entry['field']][ci] if entry['index'] is None
                          else arrays[entry['field']][entry['index'], ci])
                good = value is not None and bool(np.isfinite(value))
                count += int(good)
                if not good and kind == 'sensors':
                    missing[entry['name']] += 1
            finite[kind] = count
        if finite['coils'] != 11:
            why.append('nonfinite_or_unaddressable_coil')
        if not finite['sensors']:
            why.append('no_valid_sensor')
        if not why:
            eligible.append(index)
        reasons.update(why)
        rows.append([index, finite_psi, finite['coils'], finite['sensors'], clocks['magnetics'], clocks['pf_active'], why])
    return {'time_count': shot.time_count, 'vessel_count': vessel_count,
        'frame_qc_columns': ['original_eq_index', 'vessel_reference_finite_count', 'finite_coils', 'valid_sensors',
                             'magnetics_original_index', 'pf_original_index', 'refusal_reasons'],
        'frame_qc': rows, 'eligible_indices': eligible, 'selected_indices': uniform_indices(eligible),
        'reason_counts': dict(reasons), 'missing_sensor_frame_counts': dict(missing),
        'channel_inventory_sha256': shot.inventory['channel_inventory_sha256'],
        'inventory_sha256': digest(shot.inventory), 'mapping_sha256': digest(mapping),
        'core_bytes': shot.inventory['core_bytes'], 'sensor_count': len(mapping['sensors']), 'coil_count': 11}


def _counts(rows):
    return {role: {'original_shots': sum(r['role'] == role for r in rows),
        'usable_shots': sum(r['role'] == role and bool(r.get('selected_indices')) for r in rows),
        'excluded_shots': sum(r['role'] == role and not r.get('selected_indices') for r in rows),
        'eligible_frames': sum(len(r.get('eligible_indices', [])) for r in rows if r['role'] == role),
        'selected_frames': sum(len(r.get('selected_indices', [])) for r in rows if r['role'] == role)} for role in ROLES}


def freeze_population(reader, population, descriptor_index_reference, mapping_factory, output_dir, *,
                      check=None, max_output_bytes=2*GIB):
    """Read all 58 local source TARs; publish QC after whole-source closure.

    Metadata/QC failures remain per-shot rows. A native integrity/decode failure
    invalidates that TAR's accepted population; other TAR diagnostics continue.
    A failed TAR means the final manifest is incomplete, never train-ready.
    """
    check = check or reader.check
    _population(population)
    parts = _descriptor_parts(descriptor_index_reference, population)
    output = _Output(output_dir, max_output_bytes)
    policy = {'per_shot_cap': 32, 'selection': 'uniform_original_eligible_index_ranks_endpoint_inclusive',
        'reference': 'every_static_vessel_point_finite', 'coils': 'all_11_original_feeds_finite',
        'sensors': 'at_least_one_finite_original_sensor_missing_others_masked',
        'clocks': 'nearest_original_index_with_explicit_mapping_tolerance_no_extrapolation'}
    summaries, compact, failed_tars = [], [], []
    for relative, group in _groups(population['rows']).items():
        check(); descriptors = _read(parts[relative]); results, tar, failure = [], None, None
        try:
            with reader.open_tar(relative, group[0]['source_sha256']) as tar:
                for row in group:
                    check(); item = deepcopy(row)
                    descriptor = _check_descriptor(row, descriptors['members'][row['sample_id']])
                    preflight = _preflight(tar.source, descriptor)
                    if preflight:
                        item.update(status='excluded', reason=preflight, eligible_indices=[], selected_indices=[])
                    else:
                        with _shot(tar, row, descriptor, mapping_factory, check) as shot:
                            try:
                                mapping = _map(shot, mapping_factory)
                                qc = _qc(shot, row, mapping, check)
                                # QC uses the original core directly. Building 32 full
                                # geometries here would repeat the later cache transform;
                                # actual physical frames are produced by the factory.
                                item.update(qc, status='usable' if qc['selected_indices'] else 'excluded',
                                            reason=None if qc['selected_indices'] else 'no_eligible_original_frames')
                            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                                item.update(status='excluded', reason=type(exc).__name__+': '+str(exc)[:2000],
                                            eligible_indices=[], selected_indices=[])
                    results.append(item)
            receipt = tar.receipt
        except (ValueError, KeyError, TypeError, OSError, reader.scanner.Unsupported) as exc:
            if isinstance(exc, (TimeoutError, InterruptedError)):
                raise
            failure = type(exc).__name__+': '+str(exc)[:2000]
            receipt = None if tar is None else tar.receipt
            by_id = {r['sample_id']: r for r in results}
            results = [by_id.get(r['sample_id'], dict(r, status='not_visited', reason=failure)) for r in group]
            for item in results:
                item['provisional_selected_indices'] = item.get('selected_indices', [])
                item.update(status='source_failed', selected_indices=[], eligible_indices=[], source_failure=failure)
            failed_tars.append(relative)
        part_ref = output.save('qc-'+Path(relative).stem+'.json', {'schema': 'rdsbench.t4-mast-tar-qc.v1',
            'relative_path': relative, 'source_sha256': group[0]['source_sha256'],
            'status': 'pass' if failure is None else 'failed', 'failure': failure,
            'source_receipt': receipt, 'descriptor_reference': parts[relative], 'shots': results, **FLAGS})
        summary = {'relative_path': relative, 'reference': part_ref, 'status': 'pass' if failure is None else 'failed',
                   'counts': _counts(results)}
        summaries.append(summary)
        compact.extend({k: item[k] for k in ('role', 'eligible_indices', 'selected_indices')} for item in results)
        print(json.dumps({'event': 't4_source_tar_qc_complete', **summary}, sort_keys=True), flush=True)
    counts = _counts(compact)
    need({r: counts[r]['original_shots'] for r in ROLES} == population['original_shot_counts'], 'QC lost original shot denominator')
    result = {'schema': 'rdsbench.t4-mast-frame-population.v1', 'protocol_id': PROTOCOL,
        'status': 'pass' if not failed_tars else 'incomplete', 'population_id': population['population_id'],
        'split_references': population['split_references'], 'descriptor_index_reference': descriptor_index_reference,
        'policy': policy, 'parts': summaries, 'counts': counts, 'failed_tars': failed_tars,
        'all_original_shots_usable': all(counts[r]['excluded_shots'] == 0 for r in ROLES),
        'qc_population_contract': 'original split denominator retained; only explicitly listed selected frames usable',
        'frame_order': 'TAR relative path, numeric original shot, increasing original eq index',
        'role_changes': 0, 'failed_shots_silently_dropped': False, **FLAGS}
    result['frame_population_id'] = digest(result)
    ref = output.save('FRAME_POPULATION.json', result)
    return {'status': result['status'], 'population_reference': ref, 'counts': counts,
            'frame_population_id': result['frame_population_id'], 'failed_tars': failed_tars}


def _sample_id(row, index):
    return 'tokamark-v1:shot:'+row['shot_id']+':time-index:'+str(index)


class MastPhysicalFactory:
    """Repeatable role-only iterator; at most one shot core resides in memory.

    Yielded frames are provisional until source_complete() succeeds. Cache and
    normalizer callers must defer publication until this closure, as with the
    existing verified-source factories. No target role is accepted.
    """
    def __init__(self, population_reference, role, reader, mapping_factory, *, receipt_dir,
                 check=None, max_receipt_bytes=2*GIB):
        need(role in ROLES, 'source train/validation role required')
        self.reference, self.role, self.reader, self.mapping_factory = deepcopy(population_reference), role, reader, mapping_factory
        self.check = check or reader.check
        manifest = _read(self.reference)
        content = dict(manifest); pin = content.pop('frame_population_id')
        need(pin == digest(content) and manifest['status'] == 'pass' and manifest['protocol_id'] == PROTOCOL and
             manifest['counts'][role]['selected_frames'] > 0, 'closed nonempty source frame population required')
        self.manifest, self.population_id = manifest, pin
        self._active, self._last, self._generation = False, None, 0
        # Full native receipts are large (requests occur both at source and
        # member scope). Preserve each once on disk; cache/normalizer closures
        # contain references, never hundreds of MiB of duplicated JSON.
        self._receipts = _Output(receipt_dir, max_receipt_bytes)

    def records(self):
        """Explicit frame IDs/indices for the caller's frozen sampling plan."""
        for part in self.manifest['parts']:
            value = _read(part['reference'])
            need(value['status'] == 'pass', 'QC TAR not accepted')
            for row in value['shots']:
                if row['role'] == self.role:
                    for index in row['selected_indices']:
                        yield {'sample_id': _sample_id(row, index), 'group_id': row['shot_id'], 'role': self.role,
                            'shot_record_id': row['sample_id'], 'original_time_index': index,
                            'locator': {'member_sha256': row['member_sha256'], 'relative_path': row['relative_path'],
                                'source_sha256': row['source_sha256'], 'object_id': row['object_id'],
                                'tar_member': row['tar_member'], 'original_parent_sample_id': row['sample_id']}}

    def __call__(self):
        need(not self._active, 'factory traversal already active')
        self._active, self._last = True, None
        self._generation += 1
        count, sessions, ordered = 0, [], hashlib.sha256(b'[')
        try:
            _read(self.reference)
            for part in self.manifest['parts']:
                qc = _read(part['reference'])
                wanted = [r for r in qc['shots'] if r['role'] == self.role and r['selected_indices']]
                if not wanted:
                    continue
                descriptor_part = _read(qc['descriptor_reference'])
                with self.reader.open_tar(qc['relative_path'], qc['source_sha256']) as tar:
                    for row in wanted:
                        descriptor = _check_descriptor(row, descriptor_part['members'][row['sample_id']])
                        with _shot(tar, row, descriptor, self.mapping_factory, self.check) as shot:
                            mapping = _map(shot, self.mapping_factory)
                            need(digest(shot.inventory) == row['inventory_sha256'] and digest(mapping) == row['mapping_sha256'],
                                 'original core or physical mapping changed after QC')
                            for index in row['selected_indices']:
                                self.check(); sid = _sample_id(row, index)
                                frame = shot.frame(index, sid)
                                need(sum(frame.sample.target_mask) == row['vessel_count'] and
                                     any(s.valid for s in frame.sample.sensors) and all(c.valid for c in frame.sample.coils),
                                     'frozen QC support differs on reread')
                                frame.provenance.update(frame_population_id=self.population_id,
                                    frame_population_reference=self.reference, original_parent_sample_id=row['sample_id'],
                                    qc_tar_reference=part['reference'], original_time_index=index)
                                if count:
                                    ordered.update(b',')
                                ordered.update(canonical(sid)); count += 1
                                yield frame
                                del frame
                receipt_ref = self._receipts.save(
                    'traversal-%04d-%s.json' % (self._generation, Path(qc['relative_path']).stem), tar.receipt)
                sessions.append({'relative_path': qc['relative_path'], 'source_receipt_reference': receipt_ref,
                    'source_sha256': qc['source_sha256'], 'status': tar.receipt['status'],
                    'full_source_sha256_verified': tar.receipt['full_source_sha256_verified'],
                    'source_identity_before_after_verified': tar.receipt['source_identity_before_after_verified'],
                    'all_started_requests_completed': tar.receipt['all_started_requests_completed']})
            need(count == self.manifest['counts'][self.role]['selected_frames'], 'factory did not yield exact frozen frame count')
            ordered.update(b']')
            _read(self.reference)
            self._last = {'schema': 'rdsbench.t4-mast-population-source-closure.v1', 'status': 'pass',
                'protocol_id': PROTOCOL, 'role': self.role, 'record_count': count, 'frame_population_id': self.population_id,
                'population_reference': self.reference, 'ordered_sample_ids_sha256': ordered.hexdigest(),
                'ordered_sample_ids_representation': 'SHA256 canonical JSON ordered sample ID list',
                'original_and_usable_counts': self.manifest['counts'][self.role], 'source_sessions': sessions,
                'completed_traversal': self._generation, **FLAGS}
        finally:
            self._active = False

    def normalizer_samples(self):
        need(self.role == 'source_train', 'normalizer may only consume MAST source train')
        iterator = self()
        try:
            for frame in iterator:
                yield frame.normalized_input()
        finally:
            iterator.close()

    def source_complete(self):
        need(not self._active and self._last is not None, 'latest traversal not fully exhausted/closed')
        _read(self.reference)
        return deepcopy(self._last)
