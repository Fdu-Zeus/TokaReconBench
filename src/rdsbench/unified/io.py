"""Digest-bound local artifacts shared by the unified execution path."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')


def digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def file_reference(path):
    path=Path(path).resolve(strict=True)
    h=hashlib.sha256()
    with path.open('rb') as source:
        before=os.fstat(source.fileno())
        while block:=source.read(8*1024**2): h.update(block)
        after=os.fstat(source.fileno())
    if stat_identity(before)!=stat_identity(after) or stat_identity(after)!=stat_identity(path.stat()):
        raise ValueError('artifact changed while hashing')
    return {'path':str(path),'bytes':before.st_size,'sha256':h.hexdigest()}


def stat_identity(info):
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def read_json(reference, *, max_bytes=128*1024**2):
    path=Path(reference['path'])
    if path.is_symlink() or not path.is_file() or path.stat().st_size>max_bytes:
        raise ValueError('bounded regular JSON artifact required')
    raw=path.read_bytes()
    if len(raw)!=reference['bytes'] or hashlib.sha256(raw).hexdigest()!=reference['sha256']:
        raise ValueError('JSON artifact digest/length mismatch')
    return json.loads(raw)


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    raw=canonical(value)+b'\n'
    with path.open('xb') as target:
        target.write(raw);target.flush();os.fsync(target.fileno())
    path.chmod(0o444)
    return {'path':str(path.resolve()),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
