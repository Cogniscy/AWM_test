"""Build train/validation individual embeddings with exact family/speaker isolation.

Does not load final-test embeddings. Arrays remain external; small QA report retained.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np
from research_common import ROOT,sha256,save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--inventory',type=Path,default=ROOT/'experiments/runs/2026-11-17_b1-design-audit/tables/inventory.csv')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);args.run.mkdir(parents=True,exist_ok=False)
    features=json.loads((ROOT/'configs/corpres_b1_features_v1.json').read_text(encoding='utf-8'))
    labels=sorted(features['labels']);codes={label:i for i,label in enumerate(labels)}
    inventory=list(csv.DictReader(args.inventory.open(encoding='utf-8')))
    folds={'train':[],'validation':[]}
    for row in inventory:
        if row['structural_exclusion']:continue
        if row['speaker_split']=='train' and row['family_split']=='train':folds['train'].append(row)
        if row['speaker_split']=='validation' and row['family_split']=='validation':folds['validation'].append(row)
    speakers=sorted({r['speaker'] for rows in folds.values() for r in rows})
    utterances=[];summary={}
    for fold,items in folds.items():
        count=0;missing=[];selected=[];shard_hashes={}
        for item in items:
            metadata=args.cache/'utterances'/Path(item['stem']+'.json')
            if not metadata.exists():missing.append(item['stem']);continue
            record=json.loads(metadata.read_text(encoding='utf-8'))
            rows=[r for r in record['segments'] if r['row'] is not None and r['label'] in codes]
            count+=len(rows);selected.append((item,record,rows));shard_hashes[item['stem']]=record['npz_sha256']
        if missing:raise ValueError('Extraction incomplete: '+str(len(missing))+' missing '+fold+' shards')
        directory=args.output/fold;directory.mkdir()
        x=np.lib.format.open_memmap(directory/'x.npy',mode='w+',dtype=np.float32,shape=(count,256))
        meta={key:np.lib.format.open_memmap(directory/(key+'.npy'),mode='w+',dtype=np.int32,shape=(count,))
              for key in ['label','speaker','utterance','segment','left','right']}
        position=0;distribution=collections.Counter()
        for item,record,rows in selected:
            source=args.cache/'utterances'/Path(item['stem']+'.npz')
            if sha256(source)!=record['npz_sha256']:raise ValueError('Corrupt extraction shard: '+item['stem'])
            with np.load(source,allow_pickle=False) as archive:means=archive['means']
            u=len(utterances);utterances.append({'stem':item['stem'],'family':item['family'],'speaker':item['speaker'],'fold':fold})
            raw=record['segments']
            for row in rows:
                vector=means[row['row']];norm=float(np.linalg.norm(vector))
                if not np.isfinite(vector).all() or norm<=1e-12:raise ValueError('Invalid segment vector')
                x[position]=vector/norm
                segment=row['id'];meta['label'][position]=codes[row['label']]
                meta['speaker'][position]=speakers.index(item['speaker']);meta['utterance'][position]=u
                meta['segment'][position]=segment
                meta['left'][position]=codes.get(raw[segment-1]['label'],len(labels)) if segment else len(labels)
                meta['right'][position]=codes.get(raw[segment+1]['label'],len(labels)) if segment+1<len(raw) else len(labels)
                distribution[row['label']]+=1;position+=1
        x.flush()
        for array in meta.values():array.flush()
        summary[fold]={'segments':count,'utterances':len(selected),'label_counts':dict(distribution),
            'arrays':{p.name:sha256(p) for p in directory.glob('*.npy')},
            'input_shard_manifest_sha256':__import__('hashlib').sha256(json.dumps(shard_hashes,sort_keys=True).encode()).hexdigest()}
        print(fold,count,'individual segments',flush=True)
    train_families={r['family'] for r in utterances if r['fold']=='train'}
    val_families={r['family'] for r in utterances if r['fold']=='validation'}
    assert not train_families&val_families
    save_json(args.output/'index.json',{'labels':labels,'speakers':speakers,'utterances':utterances,
        'inventory_sha256':sha256(args.inventory),'features_sha256':sha256(ROOT/'configs/corpres_b1_features_v1.json'),
        'normalization':'per-segment L2; no pooled prototypes used as examples'})
    save_json(args.run/'results/summary.json',{'folds':summary,'train_val_family_overlap':0,
        'train_val_speaker_overlap':0,'final_test_embeddings_loaded':False,'index_sha256':sha256(args.output/'index.json')})


if __name__=='__main__':main()
