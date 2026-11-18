"""Measure exact conflicting targets for each observed deterministic input.

No fitting and no final-test access; bounds apply only to the empirical train
pair objective, not to future examples or interventional conditional variance.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from research_common import ROOT,save_json
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.capacity_bounds import grouped_mse_floor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays',type=Path,required=True);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    index=json.loads((args.arrays/'index.json').read_text(encoding='utf-8'));labels=index['labels']
    config=json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    design=json.loads((ROOT/'configs/corpres_b1_benchmark_paths_v1.json').read_text(encoding='utf-8'))
    actions=sorted({json.dumps(a,sort_keys=True) for exp in ['application','composition'] for paths in design[exp].values() for p in paths for a in p['actions']})
    action_id={a:i for i,a in enumerate(actions)}
    x=np.load(args.arrays/'train/x.npy',mmap_mode='r');y=np.load(args.arrays/'train/label.npy',mmap_mode='r')
    rows=[]
    for experiment in ['application','composition']:
        routes={}
        for path in design[experiment]['train']:
            routes.setdefault((path['source'],path['target']),[]).append(tuple(action_id[json.dumps(a,sort_keys=True)] for a in path['actions']))
        with np.load(args.arrays/(args.run.name+'-'+experiment+'-pairs.npz'),allow_pickle=False) as archive:pairs=archive['train_pairs']
        for condition in config['conditions']:
            identifiers={};groups=[];targets=[];weights=[]
            for source,target in pairs:
                options=routes[labels[int(y[source])],labels[int(y[target])]]
                chosen=options if condition=='variable_paths' else options[:1]
                for sequence in chosen:
                    if condition=='no_action':key=(int(source),len(sequence))
                    elif condition=='action_only':key=sequence
                    else:key=(int(source),sequence)
                    groups.append(identifiers.setdefault(key,len(identifiers)));targets.append(int(target));weights.append(1/len(chosen))
            bound=grouped_mse_floor(x[np.array(targets)],groups,weights)
            rows.append({'experiment':experiment,'condition':condition,'pairs':len(pairs),'expanded_orders':len(targets),**bound})
    save_json(args.run/'results/training_collision_floor.json',{'rows':rows,'final_test_loaded':False,
        'scope':'Empirical train objective only. Unconstrained lookup floor; shared-T constraints can make the attainable loss larger.',
        'normalization':'sum weighted squared error / total weight / embedding dimension',
        'limitations':['Equal input segment IDs imply exactly equal source vectors; collisions between different IDs with equal vectors are not searched, so this bound can be loose.',
            'Not a population noise floor or lower bound for validation. Does not measure encoder causal understanding.']})
    with (args.run/'tables/training_collision_floor.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
