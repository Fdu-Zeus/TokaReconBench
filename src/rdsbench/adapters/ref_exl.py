"""EXL REF input adapter with explicit column bindings and native RZ layout.

This module never promotes the old candidate bridge. Its mapping must explicitly
bind physical rows to the exact raw release. Numeric fields remain in SI-derived
units until the separate train-only semantic normalizer is applied.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np

from rdsbench.adapters.exl_smoke_bridge import (
    _normalization, _inside_and_distance, _coil_geometry_moments,
)
from rdsbench.transforms.ref_normalizer import RefSample
from rdsbench.views.schema import EXLSlice, SmokeGeometry, SmokeSensor, SmokeCoil, SensorType, CoilType


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024**2):h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def load_mapping(reference):
    path=Path(reference['path'])
    if path.stat().st_size!=reference['bytes'] or sha(path)!=reference['sha256']:
        raise ValueError('physical mapping file identity changed')
    m=json.loads(path.read_bytes())
    if (m['schema']!='rdsbench.ref-exl-mapping.v1' or
        m['column_binding_status'] not in ('source_code_bound','provider_declared_ordered_mapping','owner_confirmed_ordered_mapping') or
        not m['evidence'] or not m['raw_source_sha256']):
        raise ValueError('REF requires explicit physical column correspondence and its source evidence')
    if m['psi_native_axes']!=['R','Z'] or m['psi_view_axes']!=['Z','R']:
        raise ValueError('this adapter is the documented PTEFIT RZ-to-ZR branch')
    sensors=m['sensors'];coils=m['coils']
    if len(sensors)!=147 or len(coils)!=15:
        raise ValueError('EXL Common requires 47 flux + 100 physical probes and 15 coils')
    seen=set()
    counts={k:0 for k in ('chns/flux','chns/mpt','chns/mpn')}
    limits={'chns/flux':47,'chns/mpt':84,'chns/mpn':80}
    for row in sensors:
        key,index=row['dataset'],row['index']
        if key not in limits or type(index) is not int or not 0<=index<limits[key] or (key,index) in seen:
            raise ValueError('invalid/repeated raw sensor column')
        if not row['name'] or not all(math.isfinite(row[k]) for k in ('r','z','angle_deg')):
            raise ValueError('actual sensor name/position/direction required')
        if row['unit']!=('Wb/rad' if key=='chns/flux' else 'T'):
            raise ValueError('sensor unit mismatch')
        seen.add((key,index));counts[key]+=1
    if counts!={'chns/flux':47,'chns/mpt':52,'chns/mpn':48}:
        raise ValueError('Common physical inventory differs')
    if [(r['dataset'],r['index']) for r in coils]!=[('chns/CS',0)]+[('chns/PF',i) for i in range(14)]:
        raise ValueError('CS/PF circuit binding differs')
    for row in coils:
        if row['unit']!='A' or row['nturns']<=0 or row['polarity'] not in (-1,1) or not math.isfinite(row['multiplier']):
            raise ValueError('coil current-to-effective-NI semantics missing')
    return m


@dataclass(frozen=True)
class RefExlFrame:
    sample_id: str
    trajectory_id: str
    original_time_index: int
    time_ms: float
    sample: EXLSlice
    psi_axis: float
    psi_boundary: float
    gauge_offset: float

    def normalized_input(self):
        return RefSample(self.sample_id,self.trajectory_id,self.sample)


class ExlRefReader:
    """Read immutable original frames; no normalizer, model, or result selection."""
    def __init__(self,raw_dir,source_manifest_sha256,mapping_reference):
        self.root=Path(raw_dir)
        p=self.root/'REF_SOURCE_MANIFEST.json'
        if sha(p)!=source_manifest_sha256:raise ValueError('raw source manifest changed')
        self.sources=json.loads(p.read_bytes())['files']
        self.mapping=load_mapping(mapping_reference)
        self.mapping_reference=dict(mapping_reference)
        self.files={'A':'920566.h5','B':'920598.h5'}
        self.arrays={};self.geometries={};self.grids={};self.weights={}
        self.transforms={}
        for group,name in self.files.items():
            path=self.root/name;expected=self.sources[name]
            if path.stat().st_size!=expected['bytes'] or sha(path)!=expected['sha256']:
                raise ValueError('original trajectory object changed')
            if expected['sha256'] not in self.mapping['raw_source_sha256']:
                raise ValueError('mapping does not bind this exact trajectory')
            with h5py.File(path,'r') as f:
                keys=['R','Z','time','chns/flux','chns/mpt','chns/mpn','chns/CS','chns/PF',
                      'inv_result/psi','inv_result/psi_a','inv_result/psi_b']
                arrays={key:np.asarray(f[key][()]) for key in keys}
                for key in keys:
                    if key in ('R','Z','time'):continue
                    expected_unit='Wb/rad' if key in ('chns/flux','inv_result/psi','inv_result/psi_a','inv_result/psi_b') else 'A' if key in ('chns/CS','chns/PF') else 'T'
                    unit=f[key].attrs.get('units')
                    if isinstance(unit,bytes):unit=unit.decode()
                    if unit!=expected_unit:raise ValueError('raw units differ: '+key)
            if sha(path)!=expected['sha256']:raise ValueError('trajectory changed while reading')
            r,z=arrays['R'].astype(float),arrays['Z'].astype(float)
            if r.shape!=(129,) or z.shape!=(129,) or not np.all(np.diff(r)>0) or not np.all(np.diff(z)>0):
                raise ValueError('invalid native R/Z grid')
            cr,cz,length,rbar,zbar=_normalization(tuple(r),tuple(z))
            wall=tuple((float(a),float(b)) for a,b in self.mapping['wall_rz'])
            if len(wall)<3:raise ValueError('static wall geometry missing')
            mask=[];sdf=[]
            for zz in z:
                for rr in r:
                    inside,distance=_inside_and_distance(float(rr),float(zz),wall)
                    mask.append(inside);sdf.append(distance/length)
            geo=SmokeGeometry(r_bar=rbar,z_bar=zbar,vessel_mask=tuple(mask),wall_sdf_bar=tuple(sdf))
            def quadrature(x):
                w=np.empty_like(x);w[0]=(x[1]-x[0])/2;w[-1]=(x[-1]-x[-2])/2
                w[1:-1]=(x[2:]-x[:-2])/2;return w
            weight=np.outer(quadrature(z),quadrature(r))*np.asarray(mask).reshape(129,129)
            if weight.sum()<=0:raise ValueError('empty static scoring mask')
            self.arrays[group]=arrays;self.geometries[group]=geo;self.grids[group]=(r,z)
            self.weights[group]=weight/weight.sum()
            self.transforms[group]={'center_r':cr,'center_z':cz,'length':length}
        self.transform_contract={'schema':'rdsbench.ref-exl-transform.v1','mapping_sha256':mapping_reference['sha256'],
            'native_axes':['R','Z'],'view_axes':['Z','R'],'psi_operation':'transpose_once_then_static_area_gauge',
            'coordinate_transform':self.transforms,'units':'physical_Wb_per_rad_T_A_turn',
            'psi_gauge':'subtract_static_vessel_trapezoid_weighted_mean',
            'mask':'static_geometry_vessel','rfm_calibration':'not_reapplied_to_invert_input',
            'geometry_sha256':{g:v.content_digest for g,v in self.geometries.items()}}
        self.transform_sha256=hashlib.sha256(canonical(self.transform_contract)).hexdigest()

    def frame(self,group,index):
        a=self.arrays[group];g=self.geometries[group];t=self.transforms[group]
        if type(index) is not int or not 0<=index<len(a['time']):raise ValueError('original time index out of range')
        sensors=[]
        for row in self.mapping['sensors']:
            flux=row['dataset']=='chns/flux';angle=math.radians(row['angle_deg'])
            value=float(a[row['dataset']][index,row['index']])
            if not math.isfinite(value):raise ValueError('frame failed declared finite-input QC')
            sensors.append(SmokeSensor(sensor_type=SensorType.FLUX_LOOP if flux else SensorType.MAGNETIC_PROBE,
                r_bar=(row['r']-t['center_r'])/t['length'],z_bar=(row['z']-t['center_z'])/t['length'],
                direction_cos=0. if flux else math.cos(angle),direction_sin=0. if flux else math.sin(angle),
                orientation_valid=not flux,value=value,installed=True,valid=True,sigma=None))
        coils=[]
        for row in self.mapping['coils']:
            current=float(a[row['dataset']][index] if row['dataset']=='chns/CS' else a[row['dataset']][index,row['index']])
            cr,cz,sr,sz=_coil_geometry_moments(row,center_r=t['center_r'],center_z=t['center_z'],length_scale=t['length'])
            coils.append(SmokeCoil(coil_type=CoilType.CS if row['dataset']=='chns/CS' else CoilType.PF,
                r_centroid_bar=cr,z_centroid_bar=cz,r_rms_spread_bar=sr,z_rms_spread_bar=sz,
                ampere_turn=current*row['nturns']*row['multiplier']*row['polarity'],nturns=row['nturns'],
                multiplier=row['multiplier'],polarity=row['polarity'],installed=True,valid=True))
        psi=a['inv_result/psi'][index].astype(float).T.copy()
        pa,pb=float(a['inv_result/psi_a'][index]),float(a['inv_result/psi_b'][index])
        if psi.shape!=(129,129) or not np.isfinite(psi).all() or not math.isfinite(pa+pb) or abs(pb-pa)<=1e-12:
            raise ValueError('frame failed reference QC')
        offset=float(np.sum(psi*self.weights[group]))
        psi-=offset
        sample=EXLSlice(sensors=tuple(sensors),coils=tuple(coils),target_psi=tuple(psi.ravel()),target_mask=g.vessel_mask)
        return RefExlFrame(f'{group}:{index}',group,index,float(a['time'][index]),sample,pa-offset,pb-offset,offset)
