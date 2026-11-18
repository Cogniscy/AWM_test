"""Empirically test a Windows CRT seed hook, without assuming it controls VTL."""
import itertools
import sys
import json
from pathlib import Path
import numpy as np
from research_common import ROOT,sha256,save_json,environment
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.vtl import VocalTractLab


def main():
    run=ROOT/'experiments/runs/2026-11-17_vtl-seed-control';run.mkdir(parents=True,exist_ok=False)
    output=ROOT/'local-data/vtl-seed-control';output.mkdir(parents=True,exist_ok=False)
    vtl=VocalTractLab(ROOT/'local-models/vtl/API');rows=[]
    try:
        for base in ['a','i','u']:
            initial=vtl.shape(base)
            for flags in itertools.product([0,1],repeat=2):
                q=initial.copy()
                for flag,name,scale in zip(flags,['LP','TCY'],[.15,.08]):
                    i=vtl.names.index(name);q[i]=np.clip(q[i]+flag*scale*(vtl.maximum[i]-vtl.minimum[i]),vtl.minimum[i],vtl.maximum[i])
                for seed in [17,42]:
                    signals=[vtl.synthesize(q,c_seed=seed) for _ in range(2)]
                    difference=float(np.max(np.abs(signals[0]-signals[1])))
                    tag=base+'-'+''.join(map(str,flags))+'-'+str(seed)
                    np.savez(output/(tag+'.npz'),first=signals[0],second=signals[1],q=q)
                    rows.append({'base':base,'flags':list(flags),'seed':seed,'wave_max_difference':difference,
                        'npz_sha256':sha256(output/(tag+'.npz'))})
        save_json(run/'results/checks.json',rows)
        save_json(run/'results/summary.json',{'comparisons':len(rows),'max_difference':max(r['wave_max_difference'] for r in rows),
            'exact_repeatability_observed':all(r['wave_max_difference']==0 for r in rows),
            'hook':'ucrtbase.dll srand(seed), then official vtlResetTractSynthesis',
            'dll_sha256':sha256(ROOT/'local-models/vtl/API/VocalTractLabApi.dll'),
            'speaker_sha256':sha256(ROOT/'local-models/vtl/API/JD2.speaker'),
            'scope':'Empirical repeatability of exact Windows binary; no causal predictor or H4 decision.'})
        save_json(run/'environment.json',environment());print('Maximum repeated waveform difference:',max(r['wave_max_difference'] for r in rows))
    finally:vtl.close()


if __name__=='__main__':main()
