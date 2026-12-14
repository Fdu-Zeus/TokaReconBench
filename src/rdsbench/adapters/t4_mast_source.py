"""Local T4 MAST core reader and explicit channel-name geometry join.

The frozen native reader authenticates the TAR, ZIP, metadata and original
chunks. A caller can visit several shots in one TAR session. Frames must not be
published as accepted inputs until that session's receipt has closed. This
module does not choose train/validation shots or times, fit statistics, or read
plasma-current, j_tor, pressure or target-domain values.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math

import numpy as np

from rdsbench.adapters.t4_native import adapt_core

MIB = 1024**2
CHANNELS = {
    'magnetics/b_field_pol_probe_ccbv_field': 'magnetics/b_field_pol_probe_ccbv_channel',
    'magnetics/b_field_pol_probe_obr_field': 'magnetics/b_field_pol_probe_obr_channel',
    'magnetics/b_field_pol_probe_obv_field': 'magnetics/b_field_pol_probe_obv_channel',
    'magnetics/flux_loop_flux': 'magnetics/flux_loop_channel',
    'pf_active/coil_current': 'pf_active/current_channel',
}
CORE = ('equilibrium/psi', 'equilibrium/major_radius', 'equilibrium/z', 'equilibrium/time',
        'magnetics/time', *tuple(CHANNELS)[:4], 'pf_active/time',
        'pf_active/coil_current', 'pf_active/solenoid_current', *CHANNELS.values())
COIL_NAMES = {
    'AMC_P2IL FEED CURRENT': 'p2_inner_lower',
    'AMC_P2IU FEED CURRENT': 'p2_inner_upper',
    'AMC_P2OL FEED CURRENT': 'p2_outer_lower',
    'AMC_P2OU FEED CURRENT': 'p2_outer_upper',
    'AMC_P3L FEED CURRENT': 'p3_lower', 'AMC_P3U FEED CURRENT': 'p3_upper',
    'AMC_P4L FEED CURRENT': 'p4_lower', 'AMC_P4U FEED CURRENT': 'p4_upper',
    'AMC_P5L FEED CURRENT': 'p5_lower', 'AMC_P5U FEED CURRENT': 'p5_upper',
}
ACCEPTED = ('source_code_bound', 'provider_declared_ordered_mapping',
            'owner_confirmed_ordered_mapping')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _conversion(field, native, canonical_unit, scale, evidence):
    return {'field': field, 'native_unit': native, 'canonical_unit': canonical_unit,
            'scale': scale, 'offset': 0., 'conversion_evidence': deepcopy(evidence)}


def make_mapping(inventory, named_geometry, *, clock_tolerances, unit_evidence):
    """Join original data names to an explicitly sourced geometry inventory.

    ``named_geometry`` has binding_status/evidence, probes keyed by lower-case
    geometry channels (e.g. ccbv01), flux_loops keyed by FL_CC03/FL_P3L_4,
    coils keyed by the published descriptive coil names and sol, and wall_rz.
    Probes supply r_m/z_m/angle_deg, loops r_m/z_m, coils the six NI/moment
    fields below. Geometry directions and turns have no default. These names
    follow the provider's AMB_{channel}/FL nomenclature; no positional gather
    from the old candidate is used. Extra geometry channels remain unused.
    """
    need(named_geometry.get('binding_status') in ACCEPTED and named_geometry.get('evidence'),
         'explicit named physical geometry evidence is required')
    if 'shot_range' in named_geometry:
        lower, upper = named_geometry['shot_range']
        need(type(lower) is int and type(upper) is int and
             lower <= int(inventory['shot_id']) <= upper, 'shot outside the declared static geometry range')
    need(unit_evidence, 'owner-confirmed native units/conversion declaration required')
    fields, channels = inventory['fields'], inventory['channels']
    for axis in ('major_radius', 'z'):
        need(fields['equilibrium/'+axis]['attributes'].get('units') == 'm', 'native coordinate units differ')
    expected_units = {'equilibrium/psi': 'Wb / rad', 'magnetics/flux_loop_flux': 'Wb',
                      'pf_active/coil_current': 'A', 'pf_active/solenoid_current': 'A'}
    expected_units.update({field: 'T' for field in CHANNELS if 'probe' in field})
    for field, units in expected_units.items():
        need(fields[field]['attributes'].get('units') == units, 'native units differ: '+field)
    clocks = {}
    for group in ('equilibrium', 'magnetics', 'pf_active'):
        field = group+'/time'
        need(fields[field]['attributes'].get('units') == 's', 'native clock units differ')
        tolerance = clock_tolerances[group]
        need(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance >= 0,
             'explicit finite absolute clock tolerance required')
        clocks[group] = dict(_conversion(field, 's', 's', 1., unit_evidence), max_abs_error_s=tolerance)
    mapping = {'schema': 'rdsbench.t4-native-domain-map.v1',
        'binding_status': named_geometry['binding_status'],
        'evidence': deepcopy(named_geometry['evidence'])+[deepcopy(unit_evidence)],
        'raw_source_sha256': [inventory['member_sha256']],
        'coordinates': {axis: _conversion('equilibrium/'+name, 'm', 'm', 1., unit_evidence)
                        for axis, name in (('R', 'major_radius'), ('Z', 'z'))},
        'clocks': clocks, 'wall_rz': deepcopy(named_geometry['wall_rz']), 'sensors': [], 'coils': [],
        'psi': dict(_conversion('equilibrium/psi', 'Wb / rad', 'Wb/rad', 1., unit_evidence),
                    axes=['Z', 'R', 'time'], clock='equilibrium'),
        'channel_inventory_sha256': inventory['channel_inventory_sha256'],
        'named_geometry_sha256': digest(named_geometry),
        'name_join': 'provider_AMB_prefix_and_FL_separators_to_explicit_geometry_names'}
    geometry_seen = set()
    for field in tuple(CHANNELS)[:4]:
        for index, original in enumerate(channels[field]):
            flux = field == 'magnetics/flux_loop_flux'
            if flux:
                need(original.startswith('AMB_FL/'), 'unexpected original flux channel name')
                key = 'FL_'+original[len('AMB_FL/'):].replace('/', '_')
                geometry = named_geometry['flux_loops'][key]
                row = _conversion(field, 'Wb', 'Wb/rad', 1./(2.*math.pi), unit_evidence)
            else:
                need(original.startswith('AMB_'), 'unexpected original probe channel name')
                key = original[len('AMB_'):].lower()
                geometry = named_geometry['probes'][key]
                row = _conversion(field, 'T', 'T', 1., unit_evidence)
            need(key not in geometry_seen, 'multiple data channels alias the same geometry')
            geometry_seen.add(key)
            keys = ('r_m', 'z_m') if flux else ('r_m', 'z_m', 'angle_deg')
            need(all(type(geometry[k]) in (int, float) and math.isfinite(geometry[k]) for k in keys),
                 'finite sourced sensor geometry/direction required')
            row.update(name=original, geometry_name=key, index=index, axes=['channel', 'time'],
                       clock='magnetics', type='flux_loop' if flux else 'magnetic_probe',
                       r_m=geometry['r_m'], z_m=geometry['z_m'],
                       angle_deg=0. if flux else geometry['angle_deg'])
            mapping['sensors'].append(row)
    coils = [('pf_active/solenoid_current', None, 'AMC_SOL CURRENT', 'sol')]
    coils.extend(('pf_active/coil_current', index, original, COIL_NAMES[original])
                 for index, original in enumerate(channels['pf_active/coil_current']))
    need(fields['pf_active/solenoid_current']['attributes'].get('uda_name') == 'AMC_SOL CURRENT',
         'original solenoid identity differs')
    for field, index, original, name in coils:
        geometry = named_geometry['coils'][name]
        row = _conversion(field, 'A', 'A', 1., unit_evidence)
        for key in ('r_centroid_m', 'z_centroid_m', 'r_rms_spread_m', 'z_rms_spread_m',
                    'nturns', 'multiplier', 'polarity'):
            value = geometry[key]
            need(type(value) in (int, float) and math.isfinite(value), 'explicit finite coil NI/geometry required')
            row[key] = value
        need(row['nturns'] > 0 and row['multiplier'] > 0 and type(row['polarity']) is int and
             row['polarity'] in (-1, 1) and row['r_rms_spread_m'] >= 0 and row['z_rms_spread_m'] >= 0,
             'invalid sourced coil turns/sign/moments')
        row.update(name=original, geometry_name=name, index=index, clock='pf_active',
                   type='cs' if name == 'sol' else 'pf',
                   axes=['time'] if index is None else ['channel', 'time'])
        mapping['coils'].append(row)
    return mapping


def _read_array(member, name, check, remaining):
    info = member.describe_array(name)
    need(info.get('status') == 'directory_complete', 'original core array directory unsupported: '+name)
    shape, dtype = tuple(info['shape']), np.dtype(info['dtype'])
    size = math.prod(shape)*dtype.itemsize
    is_channel = name in CHANNELS.values()
    need(dtype.kind in ('SU' if is_channel else 'fiu') and size <= remaining,
         'core dtype or 128MiB member scope exceeded')
    need(not is_channel or len(shape) == 1 and shape[0] <= 4096, 'bounded original channel vector required')
    value, copied = np.empty(shape, dtype=dtype), 0
    for block in member.iter_array_blocks(name):
        check()
        need(block.status == 'defined' and block.array is not None and block.array.nbytes <= 8*MIB,
             'native undefined or oversized core chunk: '+name)
        value[tuple(slice(lo, hi) for lo, hi in block.selection_slices)] = block.array
        copied += block.array.nbytes
    need(copied == size, 'incomplete native core coverage')
    value.flags.writeable = False
    attributes = deepcopy(member.metadata[name+'/.zattrs'])
    return value, {'dtype': dtype.str, 'shape': list(shape), 'attributes': attributes,
                   'native_description': info, 'native_bytes_sha256': hashlib.sha256(value.tobytes()).hexdigest()}


class MastShot:
    def __init__(self, arrays, inventory, mapping, check):
        self.arrays, self.inventory, self.mapping, self.check = arrays, inventory, mapping, check
        self.time_count = len(arrays['equilibrium/time'])
        self._inventory_sha256 = digest(inventory)
        self._open = True

    def frame(self, original_time_index, sample_id):
        need(self._open, 'shot core scope already closed')
        need(self.mapping is not None, 'core inspection has no bound physical mapping; cannot produce training frame')
        self.check()
        frame = adapt_core(self.arrays, self.mapping, source_sha256=self.inventory['member_sha256'],
            shot_id=self.inventory['shot_id'], original_time_index=original_time_index,
            sample_id=sample_id, mode='research')
        frame.provenance.update(tar_source_sha256=self.inventory['tar_source_sha256'],
            native_inventory_sha256=self._inventory_sha256, source_role=self.inventory['role'],
            source_session_closure_required=True)
        return frame


class MastTar:
    def __init__(self, source, check):
        self.source, self.check = source, check
        self.receipt = source.receipt
        self._count = 0

    @contextmanager
    def open_shot(self, descriptor, shot_id, role, mapping_factory=None):
        """Read the 12 physical core arrays and five actual channel vectors.

        ``mapping_factory(inventory)`` supplies the exact mapping for this ZIP.
        Source role is restricted to already split MAST train/validation. The
        caller supplies each original frame index and its frozen sample ID.
        Without mapping_factory only the original core/inventory is available;
        frame() refuses. This permits actual read-path checks before geometry
        resolution without passing guessed geometry into a research adapter.
        """
        need(role in ('source_train', 'source_validation'), 'MAST reader is source-only')
        need(type(shot_id) is str and shot_id.isdecimal() and self._count < 128,
             'original shot ID and at most128 members per complete TAR session required')
        event = descriptor['member_event']
        need(event['tar_member'] == shot_id+'.zarr.zip', 'member name and original shot differ')
        self._count += 1
        with self.source.open_member(descriptor) as member:
            arrays, fields, total = {}, {}, 0
            for name in CORE:
                value, meta = _read_array(member, name, self.check, 128*MIB-total)
                arrays[name], fields[name] = value, meta
                total += value.nbytes
            channels = {}
            for field, coordinate in CHANNELS.items():
                channels[field] = [v.decode('utf-8') if isinstance(v, bytes) else str(v)
                                   for v in arrays[coordinate].tolist()]
                need(len(set(channels[field])) == len(channels[field]) and all(channels[field]),
                     'duplicate/empty original channel names')
                group = field.split('/')[0]
                need(fields[field]['attributes'].get('_ARRAY_DIMENSIONS') == [coordinate.split('/')[-1], 'time']
                     and arrays[field].shape == (len(channels[field]), len(arrays[group+'/time'])),
                     'original channel/time dimensions differ: '+field)
            need(fields['equilibrium/psi']['attributes'].get('_ARRAY_DIMENSIONS') == ['z', 'major_radius', 'time']
                 and arrays['equilibrium/psi'].shape == (len(arrays['equilibrium/z']),
                    len(arrays['equilibrium/major_radius']), len(arrays['equilibrium/time'])), 'native psi axes differ')
            need(fields['pf_active/solenoid_current']['attributes'].get('_ARRAY_DIMENSIONS') == ['time']
                 and arrays['pf_active/solenoid_current'].shape == arrays['pf_active/time'].shape,
                 'solenoid original clock dimensions differ')
            inventory = {'schema': 'rdsbench.t4-mast-physical-core.v1', 'shot_id': shot_id, 'role': role,
                'member_sha256': event['member_sha256'], 'tar_member': event['tar_member'],
                'tar_source_sha256': event['source_sha256'], 'fields': fields, 'channels': channels,
                'channel_inventory_sha256': digest(channels), 'core_bytes': total,
                'descriptor_sha256': digest(descriptor), 'original_indices_preserved': True,
                'privileged_fields_read': False}
            mapping = None if mapping_factory is None else json.loads(canonical(mapping_factory(deepcopy(inventory))))
            if mapping is not None:
                self._check_mapping(mapping, inventory, channels)
            shot = MastShot(arrays, inventory, mapping, self.check)
            try:
                yield shot
            finally:
                shot._open = False
                shot.arrays = {}

    @staticmethod
    def _check_mapping(mapping, inventory, channels):
        need(mapping.get('channel_inventory_sha256') == inventory['channel_inventory_sha256'],
             'mapping does not bind actual original channel names')
        expected = {(field, index) for field, names in channels.items() for index in range(len(names))}
        expected.add(('pf_active/solenoid_current', None))
        actual = []
        for collection in ('sensors', 'coils'):
            for row in mapping[collection]:
                field, index = row['field'], row.get('index')
                actual.append((field, index))
                if field in channels:
                    need(type(index) is int and 0 <= index < len(channels[field]) and
                         row['name'] == channels[field][index], 'mapping changed original channel identity')
        need(len(actual) == len(set(actual)) and set(actual) == expected,
             'mapping omitted, duplicated or added original physical channels')

class MastSourceReader:
    def __init__(self, locator_bytes, locator_sha256, native_reader, scanner, check=None):
        self.locator_bytes, self.locator_sha256 = locator_bytes, locator_sha256
        self.native_reader, self.scanner = native_reader, scanner
        self.check = check or (lambda: None)

    @contextmanager
    def open_tar(self, relative_path, tar_sha256):
        self.check()
        with self.native_reader.open_verified_source(self.locator_bytes,
                locator_sha256=self.locator_sha256, host_id='5090', relative_path=relative_path,
                source_sha256=tar_sha256, scanner=self.scanner,
                max_block_bytes=8*MIB, max_metadata_bytes=8*MIB) as source:
            session = MastTar(source, self.check)
            yield session
        need(source.receipt['status'] == 'pass' and source.receipt['full_source_sha256_verified']
             and source.receipt['source_identity_before_after_verified']
             and source.receipt['all_started_requests_completed'], 'full original TAR session did not close')
        self.check()
