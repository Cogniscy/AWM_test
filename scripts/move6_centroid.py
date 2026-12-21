"""Post-hoc control. Supply one of only two training centroids instead of each source recording."""
import sys
import numpy as np
from move6_panel import RUN, ENCODERS, arrays, table, check_lock
from move6_cal import blocks
from move6_fit import MODES
from move6_freeze import norm, learned, controls
from move6_score import retrieval, candidate_dist, hit, rate, l2


def side(stage):
    # Oracle group selection, never an input to the original predictors.
    q = np.array([b["roots"] for b in blocks(stage)])
    assert np.all(q[:,0,8]!=q[:,1,8])
    return np.argsort(q[:,:,8],axis=1).argsort(1)


def compute(key,tau):
    train = arrays("train",key)[:,0,:,0].astype(float)
    start = side("train")
    centers = norm(np.stack([train[start==k].mean(0) for k in (0,1)]))
    x = np.repeat(centers[side("source")][:,None],2,axis=1)
    assert len(np.unique(x.reshape(-1,768),axis=0))==2
    p = np.concatenate([norm(learned(key,x).astype(float).mean(1)),controls(key,x)])
    truth = arrays("test",key)[...,1:,:].astype(float)
    return dict(err=l2(p-truth)/tau,candidates=candidate_dist(p,truth)/tau)


def main(replay):
    if not replay:
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        check_lock()
    rows = []
    for key in ENCODERS:
        d = np.load(RUN/f"distances/{key}.npz")
        mask = d["mask"]
        if not mask.any():
            continue
        dest = RUN/f"distances/centroid-{key}.npz"
        if not replay:
            np.savez_compressed(dest,**compute(key,float(d["meta_tau"])))
        fixed = np.load(dest)
        old,new = [retrieval(z["candidates"]) for z in (d,fixed)]
        known = (d["commands"][:,:,2]!=0).any(1)
        for group,keep in (("all",mask),("familiar",mask&known),("novel",mask&~known)):
            for j,k in enumerate(MODES):
                def metric(z):
                    return z["err"][j,keep,...,2:6].mean((1,2,3))
                orig,mean = metric(d),metric(fixed)
                rows.append(dict(encoder=key,mode=k,group=group,n=int(keep.sum()),
                     choice=rate(old[j,keep]),centroid_choice=rate(new[j,keep]),
                     error=orig.mean(),centroid_error=mean.mean(),
                     closer_blocks=int((mean-orig>1e-6).sum()),farther_blocks=int((orig-mean>1e-6).sum()),
                     centroid_joint=rate(hit(fixed["err"])[2][j,keep])))
    table("centroid",rows)


if __name__=="__main__":
    main("--replay" in sys.argv)
