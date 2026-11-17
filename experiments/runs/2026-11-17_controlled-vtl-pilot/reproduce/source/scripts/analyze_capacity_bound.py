"""Diagnose the shared output bottleneck; do not treat target-fitted PCA as a baseline."""
import json
import sys
from pathlib import Path
import numpy as np
from research_common import ROOT,save_json,sha256
sys.path.insert(0,str(ROOT/'src'))
from phoneme_embeddings.capacity_bounds import displacement_bounds


def main():
    run=ROOT/'experiments/runs/2026-11-17_output-rank-diagnostic';run.mkdir(parents=True,exist_ok=False)
    arrays=ROOT/'local-data/b1-strict-arrays'
    x=np.load(arrays/'validation/x.npy',mmap_mode='r')
    result={}
    for experiment in ['application','composition']:
        path=arrays/(experiment+'-validation-predictions.npz')
        with np.load(path,allow_pickle=False) as archive:
            source,target=archive['sources'],archive['targets']
        result[experiment]={'pairs':len(source),'lower_bounds':displacement_bounds(x[target]-x[source],[0,3,8,16,32,64,128,256]),
            'pair_file_sha256':sha256(path)}
    save_json(run/'results/summary.json',{'experiments':result,
        'assumptions':['Same output matrix at every step','Fixed path length K','No output normalization/nonlinearity after residual addition'],
        'statement':'After centering, predicted displacement matrix rank <= output bottleneck width. Eckart-Young PCA residual gives a necessary MSE lower bound.',
        'limitations':['Oracle uses validation targets to characterize rank, not to fit an evaluated model.',
            'Bound does not ensure a function of z/action can attain it, or remove stochastic target ambiguity.',
            'No causal or minimum-network proof.']})
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
