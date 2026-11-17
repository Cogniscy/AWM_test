"""Prepare a train-speaker pilot from an audited split archive; extract frozen units."""
import argparse
import csv
import importlib.util
import io
import json
import os
import random
import sqlite3
import sys
import tarfile
import time
import wave
from pathlib import Path

from research_common import ROOT, save_json, sha256, environment, code_snapshot, artifact_inventory, utc_now

sys.path.insert(0,str(ROOT/'src'))


def prepare(args):
    connection=sqlite3.connect('file:'+args.index.resolve().as_posix()+'?mode=ro',uri=True)
    candidates={speaker:[] for speaker in ['Alexander','Galina','Maria','Petr','Vladimir']}
    invalid={row[0] for row in connection.execute("SELECT DISTINCT stem FROM issues WHERE category LIKE 'B1:%'")}
    query="""SELECT w.stem,w.duration FROM wav w JOIN layers l ON w.stem=l.stem
    WHERE l.layer='B1' AND w.duration BETWEEN 1 AND 6 ORDER BY w.stem"""
    for stem,duration in connection.execute(query):
        speaker=stem.split('/')[1]
        if speaker in candidates and stem not in invalid: candidates[speaker].append((stem,duration))
    rng=random.Random(17)
    selected=[]
    for speaker,values in candidates.items():
        for stem,duration in rng.sample(values,min(args.per_speaker,len(values))):
            selected.append({'stem':stem,'speaker':speaker,'duration':duration})
    if not selected: raise ValueError('No eligible pilot files')
    args.output.mkdir(parents=True,exist_ok=False)
    save_json(args.output/'selection.json',{'seed':17,'role':'training_speaker_development_only',
        'index_sha256':sha256(args.index),'selection':selected})
    spec=importlib.util.spec_from_file_location('archive_reader',ROOT/'experiments/runs/2026-11-16_corpus-audit/reproduce/audit/audit_corpres.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    wanted={row['stem'] for row in selected}; found=set()
    parts=sorted(args.parts.glob('CORPRES.tar.gz.part_*'))
    source_manifest=json.loads((ROOT/'experiments/runs/2026-11-16_corpus-audit/results/summary.json').read_text())
    expected=source_manifest['part_hashes']
    if [p.name for p in parts]!=[r['name'] for r in expected]: raise ValueError('Archive parts differ')
    for part,record in zip(parts,expected):
        if sha256(part)!=record['sha256']: raise ValueError('Archive hash mismatch: '+part.name)
    start=time.perf_counter()
    with module.PartsReader(parts) as stream, tarfile.open(fileobj=stream,mode='r|gz') as archive:
        for member in archive:
            name=member.name.removeprefix('./')
            p=Path(name)
            if p.suffix.lower() not in ('.wav','.seg_b1') or p.with_suffix('').as_posix() not in wanted: continue
            destination=args.output/'audio'/p
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(archive.extractfile(member).read())
            found.add(name)
    save_json(args.output/'prepared.json',{'seconds':time.perf_counter()-start,'files':len(found),
        'inputs':{p.relative_to(args.output).as_posix():sha256(p) for p in (args.output/'audio').rglob('*') if p.is_file()}})
    print('Prepared',len(selected),'utterances;',len(found),'WAV/B1 files',flush=True)


def extract(args):
    import numpy as np
    import torch
    from phoneme_embeddings.audio import read_wav
    from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
    from phoneme_embeddings.audited_b1 import read_b1, pool_centers
    torch.manual_seed(17);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    encoder=HubertSoftEncoder(str(args.checkpoint),args.device)
    selection=json.loads((args.output/'selection.json').read_text())['selection']
    if args.resume:
        saved=json.loads((args.run/'external_artifacts.json').read_text())
        if saved['checkpoint_sha256']!=sha256(args.checkpoint): raise ValueError('Resume checkpoint mismatch')
        for name,digest in saved['files'].items():
            if sha256(args.output/name)!=digest: raise ValueError('Resume artifact mismatch: '+name)
        print('Verified completed pilot cache:',len(saved['files']),'files; no inference repeated.')
        return
    args.run.mkdir(parents=True,exist_ok=False)
    save_json(args.run/'environment.json',environment())
    fingerprint={'checkpoint':sha256(args.checkpoint),'prepared':sha256(args.output/'prepared.json'),
        'protocol':'b1-center-20ms-v1-raw-f32','encoder_source':sha256(ROOT/'src/phoneme_embeddings/encoders/hubert_model.py')}
    save_json(args.run/'config.json',fingerprint)
    records=[];all_segments=[]
    torch.cuda.reset_peak_memory_stats() if args.device=='cuda' else None
    for item in selection:
        stem=item['stem'];path=args.output/'audio'/Path(stem+'.wav')
        b1=next((p for p in path.parent.glob(path.stem+'.*') if p.suffix.lower()=='.seg_b1'),None)
        if b1 is None: raise ValueError('Missing B1 '+stem)
        audio=read_wav(path)
        with wave.open(str(path),'rb') as wav:
            segments=read_b1(b1,wav.getframerate(),wav.getsampwidth(),wav.getnchannels(),wav.getnframes())
        torch.cuda.synchronize() if args.device=='cuda' else None
        start=time.perf_counter();frames=encoder.encode(audio)
        torch.cuda.synchronize() if args.device=='cuda' else None
        elapsed=time.perf_counter()-start
        # HuBERT.units applies 40-sample padding; expected output count floor(N/320).
        centers=(np.arange(len(frames.vectors))*320+160)/16000
        if centers[-1]>audio.duration+.021: raise ValueError('Frame geometry mismatch')
        means,rows=pool_centers(frames.vectors,segments)
        output=args.output/'embeddings'/Path(stem+'.npz');output.parent.mkdir(parents=True,exist_ok=True)
        np.savez(output,frames=frames.vectors,means=means,centers=centers)
        for row in rows: all_segments.append({'stem':stem,'speaker':item['speaker'],**row})
        records.append({**item,'frames':len(frames.vectors),'segments':len(rows),'pooled':len(means),
            'inference_seconds':elapsed,'output_sha256':sha256(output),'bytes':output.stat().st_size,
            'finite':bool(np.isfinite(means).all()),'path':output.resolve().relative_to(ROOT).as_posix()})
        print(stem,len(frames.vectors),'frames',flush=True)
    save_json(args.output/'segments.json',all_segments)
    save_json(args.run/'results/utterances.json',records)
    seconds=sum(r['inference_seconds'] for r in records);audio_seconds=sum(r['duration'] for r in records)
    summary={'utterances':len(records),'audio_seconds':audio_seconds,'inference_seconds':seconds,
        'real_time_factor':seconds/audio_seconds,'frames':sum(r['frames'] for r in records),
        'segments':len(all_segments),'pooled_segments':sum(r['pooled'] for r in records),
        'no_frame_center':sum(r['exclusion']=='no_frame_center' for r in all_segments),
        'empty_labels':sum(r['exclusion']=='empty_label' for r in all_segments),
        'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None,
        'checkpoint_sha256':fingerprint['checkpoint'],'external_segments_sha256':sha256(args.output/'segments.json'),
        'full_54h_inference_seconds_linear_estimate':54.257*3600*seconds/audio_seconds,
        'full_frame_f32_bytes_formula':54.257*3600*50*256*4,
        'limitations':['Training-speaker development subset only; no final test accessed.',
            'No acoustic boundary validation; no classifier checkpoint inference.',
            'Estimate excludes archive I/O and long-utterance attention cost; not a full-run budget approval.',
            'No resume implementation or complete split/IPA review yet; P3 gate remains closed.']}
    save_json(args.run/'results/summary.json',summary)
    save_json(args.run/'external_artifacts.json',{'checkpoint_sha256':fingerprint['checkpoint'],
        'files':{p.relative_to(args.output).as_posix():sha256(p) for directory in ['audio','embeddings']
                 for p in (args.output/directory).rglob('*') if p.is_file()} |
                {name:sha256(args.output/name) for name in ['segments.json','selection.json','prepared.json']}})
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','extract'])
    parser.add_argument('--output',type=Path,default=ROOT/'local-data/b1-pilot-20261117')
    parser.add_argument('--index',type=Path,default=ROOT.parent/'inspection/corpres_full/corpres_index.sqlite')
    parser.add_argument('--parts',type=Path,default=Path(os.environ.get('CORPRES_PARTS_DIR',str(Path.home()/'Downloads/Telegram Desktop'))))
    parser.add_argument('--per-speaker',type=int,default=20)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'local-models/hubert-soft/hubert-soft-0d54a1f4.pt')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--resume',action='store_true',help='Verify and reuse a completed pilot; interrupted runs require a fresh run directory.')
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_b1-extraction-pilot')
    args=parser.parse_args()
    (prepare if args.action=='prepare' else extract)(args)


if __name__=='__main__': main()
