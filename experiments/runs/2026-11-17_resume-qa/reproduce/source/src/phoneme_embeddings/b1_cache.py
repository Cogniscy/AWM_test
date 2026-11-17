"""Per-utterance atomic extraction cache with explicit protocol and input identity."""
import hashlib
import json
import os
import uuid
import time
from pathlib import Path
import numpy as np


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def replace_with_retry(source,target):
    # Windows readers/antivirus may briefly deny rename while holding a handle.
    for attempt in range(10):
        try:
            os.replace(source,target)
            return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.025*(attempt+1))


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        with temporary.open('w',encoding='utf-8',newline='\n') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')
            stream.flush();os.fsync(stream.fileno())
        replace_with_retry(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


class B1Cache:
    def __init__(self,root,protocol):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.protocol=protocol
        marker=self.root/'protocol.json'
        if marker.exists():
            if json.loads(marker.read_text(encoding='utf-8'))!=protocol:
                raise ValueError('Cache protocol mismatch: use a new output directory')
        else:
            if list(self.root.iterdir()):raise ValueError('Nonempty unversioned cache')
            atomic_json(marker,protocol)

    def paths(self,stem):
        stem=Path(stem)
        if stem.is_absolute() or '..' in stem.parts:raise ValueError('Unsafe utterance ID')
        base=self.root/'utterances'/stem
        return base.with_suffix('.npz'),base.with_suffix('.json')

    def load(self,stem,inputs):
        arrays,marker=self.paths(stem)
        if not arrays.is_file() or not marker.is_file():return None
        try:
            record=json.loads(marker.read_text(encoding='utf-8'))
            if record['inputs']!=inputs or digest(arrays)!=record['npz_sha256']:return None
            with np.load(arrays,allow_pickle=False) as data:
                frames,means,centers=data['frames'],data['means'],data['centers']
                if frames.ndim!=2 or means.ndim!=2 or frames.shape[1]!=means.shape[1]:return None
                if len(centers)!=len(frames) or not all(np.isfinite(a).all() for a in [frames,means,centers]):return None
                if len(means)!=sum(r['row'] is not None for r in record['segments']):return None
            return record
        except (OSError,ValueError,KeyError,TypeError):return None

    def store(self,stem,inputs,frames,means,centers,segments,metrics):
        arrays,marker=self.paths(stem);arrays.parent.mkdir(parents=True,exist_ok=True)
        if not all(np.isfinite(a).all() for a in [frames,means,centers]):raise ValueError('Nonfinite extraction')
        temporary=arrays.with_name(arrays.name+'.'+uuid.uuid4().hex+'.partial')
        try:
            with temporary.open('wb') as stream:
                np.savez(stream,frames=frames,means=means,centers=centers)
                stream.flush();os.fsync(stream.fileno())
            replace_with_retry(temporary,arrays)
        finally:temporary.unlink(missing_ok=True)
        record={'stem':stem,'inputs':inputs,'npz_sha256':digest(arrays),
                'segments':segments,'metrics':metrics}
        atomic_json(marker,record)
        return record
