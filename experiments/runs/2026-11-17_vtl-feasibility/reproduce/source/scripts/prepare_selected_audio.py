"""Extract selected WAV/B1 members safely from verified archive parts."""
import argparse
import importlib.util
import json
import tarfile
from pathlib import Path
from research_common import ROOT,sha256,save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--parts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    value=json.loads(args.selection.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True,exist_ok=False)
    save_json(args.output/'selection.json',value)
    expected=json.loads((ROOT/'experiments/runs/2026-11-16_corpus-audit/results/summary.json').read_text())['part_hashes']
    parts=sorted(args.parts.glob('CORPRES.tar.gz.part_*'))
    if [p.name for p in parts]!=[r['name'] for r in expected]:raise ValueError('Archive part inventory mismatch')
    for path,record in zip(parts,expected):
        if sha256(path)!=record['sha256']:raise ValueError('Archive part checksum mismatch')
    spec=importlib.util.spec_from_file_location('archive_reader',ROOT/'experiments/runs/2026-11-16_corpus-audit/reproduce/audit/audit_corpres.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    wanted={row['stem'] for row in value['selection']};found={}
    for stem in wanted:
        p=Path(stem)
        if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe selection member')
    with module.PartsReader(parts) as stream,tarfile.open(fileobj=stream,mode='r|gz') as archive:
        for member in archive:
            name=member.name.removeprefix('./');p=Path(name)
            if p.with_suffix('').as_posix() not in wanted or p.suffix.lower() not in ('.wav','.seg_b1'):continue
            if not member.isfile():raise ValueError('Expected regular archive member')
            destination=args.output/'audio'/p
            if destination.exists():raise ValueError('Duplicate archive member')
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(archive.extractfile(member).read())
            found.setdefault(p.with_suffix('').as_posix(),set()).add(p.suffix.lower())
    missing=[stem for stem in wanted if found.get(stem)!=set(['.wav','.seg_b1'])]
    if missing:raise ValueError('Incomplete audio/segmentation pairs: '+str(missing[:5]))
    save_json(args.output/'prepared.json',{'utterances':len(wanted),'selection_sha256':sha256(args.selection),
        'parts':expected,'files':len(wanted)*2})
    print('Prepared',len(wanted),'complete WAV/B1 pairs',flush=True)


if __name__=='__main__':main()
