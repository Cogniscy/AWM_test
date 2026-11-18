"""Audit exact paired examples, action semantics and crossed family dependence.

Reads only the run's train/validation arrays. Does not access final-test data.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from research_common import ROOT,sha256,save_json
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.feature_actions import apply_feature_action


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--compare-run',type=Path)
    args=parser.parse_args()
    config=json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    assert sha256(args.arrays/'index.json')==config['array_index_sha256']
    index=json.loads((args.arrays/'index.json').read_text(encoding='utf-8'))
    labels=index['labels'];utterances=index['utterances']
    assert {row['fold'] for row in utterances}=={'train','validation'}
    families={fold:{r['family'] for r in utterances if r['fold']==fold} for fold in ['train','validation']}
    speakers={fold:{r['speaker'] for r in utterances if r['fold']==fold} for fold in ['train','validation']}
    assert not families['train']&families['validation'] and not speakers['train']&speakers['validation']
    design_path=ROOT/'configs/corpres_b1_benchmark_paths_v1.json'
    assert sha256(design_path)==config['path_design_sha256']
    design=json.loads(design_path.read_text(encoding='utf-8'))
    graph=json.loads((ROOT/'configs/corpres_b1_graph_v1.json').read_text(encoding='utf-8'))
    actions=sorted({json.dumps(a,sort_keys=True) for exp in ['application','composition'] for paths in design[exp].values() for path in paths for a in path['actions']})
    output=[];matches=[]
    for experiment in ['application','composition']:
        file=args.arrays/(args.run.name+'-'+experiment+'-pairs.npz')
        with np.load(file,allow_pickle=False) as source:paired={key:source[key] for key in source.files}
        for fold in ['train','validation']:
            directory=args.arrays/fold
            arrays={key:np.load(directory/(key+'.npy'),mmap_mode='r') for key in ['label','speaker','utterance']}
            s,t=paired['train_pairs'].T if fold=='train' else (paired['validation_sources'],paired['validation_targets'])
            assert (s>=0).all() and (t>=0).all() and (s<len(arrays['label'])).all() and (t<len(arrays['label'])).all()
            su=arrays['utterance'][s];tu=arrays['utterance'][t]
            sf=np.array([utterances[int(u)]['family'] for u in su]);tf=np.array([utterances[int(u)]['family'] for u in tu])
            assert np.all(arrays['speaker'][s]==arrays['speaker'][t])
            if config['pairing']=='disjoint_utterance':assert np.all(su!=tu) and np.all(sf!=tf)
            allowed={(p['source'],p['target']) for p in design[experiment][fold]}
            endpoints={(labels[int(a)],labels[int(b)]) for a,b in zip(arrays['label'][s],arrays['label'][t])}
            assert endpoints<=allowed
            if fold=='validation':
                assert 'validation_intermediate_ids' in paired
                for source,target,codes,mid in zip(arrays['label'][s],arrays['label'][t],paired['validation_actions'],paired['validation_intermediate_ids']):
                    state=labels[int(source)]
                    for step,code in enumerate(codes):
                        state=apply_feature_action(graph['labels'],state,json.loads(actions[int(code)]))
                        if step==0:assert state==labels[int(mid)]
                    assert state==labels[int(target)]
            output.append({'experiment':experiment,'fold':fold,'pairs_including_orders':len(s),
                'unique_segment_pairs':len(set(zip(s.tolist(),t.tolist()))),
                'source_utterances':len(set(su.tolist())),'target_utterances':len(set(tu.tolist())),
                'source_families':len(set(sf.tolist())),'target_families':len(set(tf.tolist())),
                'family_pairs':len(set(zip(sf.tolist(),tf.tolist()))),'endpoint_types':len(endpoints),
                'all_pairs_match_split':True,'all_validation_actions_match_targets':True if fold=='validation' else None})
        if args.compare_run:
            other=args.arrays/(args.compare_run.name+'-'+experiment+'-pairs.npz')
            with np.load(other,allow_pickle=False) as previous:
                same=paired.keys()==set(previous.files) and all(np.array_equal(array,previous[key]) for key,array in paired.items())
            matches.append({'experiment':experiment,'exact_pairs_and_orders_match':same})
            assert same,'Depth comparison has different paired examples'
    save_json(args.run/'results/pair_integrity.json',{'passed':True,'folds':output,'comparison':matches,
        'final_test_loaded':False,'train_val_family_overlap':0,'train_val_speaker_overlap':0,
        'scope':'Structural pairing/action audit. Crossed source/target dependencies remain; observational pairs are not interventions.'})
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
