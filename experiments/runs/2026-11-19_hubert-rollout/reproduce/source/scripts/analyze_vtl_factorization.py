"""Diagnostic additive identifiability from composite endpoints, without fitting T.

Uses hidden atoms for analysis only, after the endpoint-only training pilot.
Per-base oracles use that base's true composite endpoints, so they are neither
deployable predictors nor held-out generalization baselines.
"""
import argparse
import collections
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from research_common import ROOT,save_json,sha256,environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'local-data/controlled-vtl-pilot')
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();args.run.mkdir(parents=True,exist_ok=False)
    records=json.loads((args.data/'index.json').read_text(encoding='utf-8'))
    archive=np.load(args.data/'embeddings.npz',allow_pickle=False)
    groups=collections.defaultdict(dict)
    for row in records:groups[row['base_id'],row['noise_seed']][tuple(row['bits'])]=row
    rows=[];interactions=[]
    for (base,seed),states in sorted(groups.items()):
        z={bits:archive[row['id']].astype(np.float64) for bits,row in states.items()}
        assert len(z)==8
        zero=z[0,0,0];d01=z[1,1,0]-zero;d02=z[1,0,1]-zero;d12=z[0,1,1]-zero
        recovered=[(d01+d02-d12)/2,(d01+d12-d02)/2,(d02+d12-d01)/2]
        fold=states[0,0,0]['fold']
        for a in range(3):
            bits=tuple(int(i==a) for i in range(3));truth=z[bits]
            rows.append({'fold':fold,'base':base,'noise_seed':seed,'target':['LP','TCY','JA'][a],
                'contrast_oracle_mse':float(np.mean((zero+recovered[a]-truth)**2)),
                'identity_mse':float(np.mean((zero-truth)**2))})
        rows.append({'fold':fold,'base':base,'noise_seed':seed,'target':'ABC',
            'contrast_oracle_mse':float(np.mean((zero+sum(recovered)-z[1,1,1])**2)),
            'identity_mse':float(np.mean((zero-z[1,1,1])**2))})
        # Exact Boolean-cube finite differences of the frozen representation.
        # They are coordinate/scale dependent, not invariant causal quantities.
        for order in [1,2,3]:
            for subset in itertools.combinations(range(3),order):
                value=np.zeros_like(zero)
                for k in range(order+1):
                    for active in itertools.combinations(subset,k):
                        bits=tuple(int(a in active) for a in range(3))
                        value+=(-1)**(order-k)*z[bits]
                interactions.append({'fold':fold,'base':base,'noise_seed':seed,
                    'subset':''.join('ABC'[a] for a in subset),'order':order,
                    'mean_squared_component':float(np.mean(value**2))})
    aggregate=[]
    for fold in ['train','validation']:
        for target in ['LP','TCY','JA','ABC']:
            selected=[r for r in rows if r['fold']==fold and r['target']==target]
            base_values={base:[r for r in selected if r['base']==base] for base in sorted({r['base'] for r in selected})}
            oracle=np.array([np.mean([r['contrast_oracle_mse'] for r in values]) for values in base_values.values()])
            identity=np.array([np.mean([r['identity_mse'] for r in values]) for values in base_values.values()])
            aggregate.append({'fold':fold,'target':target,'independent_bases':len(base_values),
                'contrast_oracle_mse':float(oracle.mean()),'identity_mse':float(identity.mean()),
                'oracle_sd_across_bases':float(oracle.std(ddof=1)),
                'ratio_of_mean_mse':float(oracle.mean()/identity.mean())})
    for name,items in [('contrast_errors',rows),('interactions',interactions),('aggregate',aggregate)]:
        path=args.run/f'tables/{name}.csv';path.parent.mkdir(exist_ok=True)
        with path.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    save_json(args.run/'results/summary.json',{'groups':len(groups),'signals':len(records),'aggregate':aggregate,
        'model_fitting_performed':False,'hidden_atoms_used_for_diagnostics_only':True,'final_test_evaluated':False,
        'limitations':['Oracle uses true composite endpoints of the evaluated base; no generalization score.',
            'Interaction magnitudes depend on intervention size, embedding coordinates and L2 normalization.',
            'Only four validation bases, one anatomy; no confirmatory confidence intervals or H4 acceptance.']})
    save_json(args.run/'data_manifest.json',[{'id':'controlled-vtl-224','corpres_used':False,
        'upstream_run':'experiments/runs/2026-11-17_controlled-vtl-pilot/manifest.json',
        'embedding_sha256':sha256(args.data/'embeddings.npz'),'index_sha256':sha256(args.data/'index.json')}])
    save_json(args.run/'environment.json',environment())
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
