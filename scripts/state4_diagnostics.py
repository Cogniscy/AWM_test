"""Descriptive analysis of partial-supervision proximity and state substitution."""
import numpy as np
from state4_panel import RUN, CELLS, read
from state4_fit import MODES, vectors
from state4_score import write, l2


def proximity():
    lock = read(RUN/"freeze.json")
    rows = []
    for key,f in CELLS:
        tau = lock["thresholds"][key+"-"+f]
        x = vectors("train",key,f)
        for tag,h in [("H",0.),("V",.5),("V",.9)]:
            keep = np.ones(36,bool) if not h else (np.arange(36)%2==int(h>.5))
            def pair(t):
                return np.stack([l2(x[tag+"A"+t]-x["BA"+t]),l2(x[tag+"B"+t]-x["AB"+t])],axis=-1)[keep,0]/tau
            prior,endpoint = pair("1"),pair("2")
            agreement = (l2(x[tag+"A2"]-x[tag+"B2"])[keep,0]<=tau)
            both = (endpoint<=1).all(1)
            rows.append(dict(encoder=key,route=f,prior_fraction=h,n=int(keep.sum()),
                         input_a=int((prior[:,0]<=1).sum()),input_b=int((prior[:,1]<=1).sum()),
                         end_a=int((endpoint[:,0]<=1).sum()),end_b=int((endpoint[:,1]<=1).sum()),
                         both=int(both.sum()),joint=int((both&agreement).sum()),
                         median_a=np.median(endpoint[:,0]),median_b=np.median(endpoint[:,1])))
    write("proximity_train",rows)


def substitution():
    # Ignore order agreement when measuring dependence on identity. An invariant
    # prediction has equal distances on original and cyclically shifted inputs.
    rows = []
    for key,f in CELLS:
        with np.load(RUN/"distances"/f"{key}-{f}.npz") as r:
            err,swap = [r[k][...,2:4].mean((-1,-2)) for k in ("err","swap")]
        for j,k in enumerate(MODES):
            d = swap[j]-err[j]
            rows.append(dict(encoder=key,route=f,mode=k,mean_original=err[j].mean(),
                        mean_swapped=swap[j].mean(),mean_advantage=d.mean(),
                        closer=int((d>1e-6).sum()),farther=int((d< -1e-6).sum())))
    write("substitution",rows)


if __name__=="__main__":
    import sys
    if "--replay" not in sys.argv:
        proximity()
    if "--train-only" not in sys.argv:
        substitution()
