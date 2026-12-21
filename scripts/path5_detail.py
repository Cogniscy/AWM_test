"""Descriptive analysis only. Separate choosing an outcome from predicting its realization."""
import sys
import numpy as np
from path5_panel import check_lock, RUN, WORK, ENCODERS, arrays, table, read
from path5_fit import MODES
from path5_freeze import norm


def distances(p,t):
    # Rows are forecasts, columns are references.
    return np.sqrt(np.maximum(0,(p*p).sum(-1)[...,None]+(t*t).sum(-1)[...,None,:]-2*(p@t.swapaxes(-1,-2))))


def compute(key,mask):
    p = norm(np.load(WORK/f"forecast-{key}.npy").astype(float).mean(1))[:,mask,...,2:,:]
    y = arrays("test",key)[mask,:,:,3:7].astype(float)
    tau = read(RUN/"thresholds.json")[key]["tau"]
    n = len(y)
    pp = p.reshape(len(p),n,2,8,768)
    yy = y.reshape(n,2,8,768)
    choice = distances(pp,yy)/tau
    individual = distances(pp.transpose(0,2,3,1,4),yy.transpose(1,2,0,3))/tau
    # Compare against an independent synthetic noise. The initial and final
    # windows in the primary task share a generator seed inside each repeat.
    opposite = distances(pp.transpose(0,2,3,1,4),yy[:,::-1].transpose(1,2,0,3))/tau
    # Class prototypes from separate train blocks, never used to fit transfer operators.
    templates = norm(arrays("train",key).astype(float)[:,0,:,3:7].mean(0)).reshape(8,768)
    prototypes = distances(pp,templates)/tau
    np.testing.assert_allclose(np.diagonal(choice,axis1=-2,axis2=-1),
           np.diagonal(individual,axis1=-2,axis2=-1).transpose(0,3,1,2),atol=1e-6)
    return dict(choice=choice,prototypes=prototypes,individual=individual,opposite=opposite)


def nearest(d):
    return (d<np.partition(d,1,axis=-1)[...,1,None]) & (d==d.min(-1,keepdims=True))


def main(replay):
    if not replay:
        check_lock()
    rows = []
    for key in ENCODERS:
        data = np.load(RUN/f"distances/{key}.npz")
        mask = data["mask"]
        n = int(mask.sum())
        if not n:
            continue
        path = RUN/f"distances/detail-{key}.npz"
        if not replay:
            np.savez_compressed(path,**compute(key,mask))
        z = np.load(path)
        fields = {}
        for tag in ("choice","prototypes"):
            best = nearest(z[tag])
            for label,offset in (("original",0),("start",4),("first",2),("last",1)):
                hits = best[...,np.arange(8)^offset,np.arange(8)].all(2)
                if tag=="choice" and offset==0:
                    np.testing.assert_array_equal(hits,data["nearest"][:,mask].all(2).reshape(len(MODES),n,8))
                fields[tag+"_"+label] = hits.mean((1,2))
        for tag in ("individual","opposite"):
            d = z[tag].mean(1)
            own = np.diagonal(d,axis1=-2,axis2=-1)
            fields[tag+"_own"] = own.mean((1,2))
            fields[tag+"_others"] = ((d.sum(-1)-own)/(n-1)).mean((1,2))
            fields[tag+"_identification"] = np.diagonal(nearest(d),axis1=-2,axis2=-1).mean((1,2))
        for i,k in enumerate(MODES):
            rows.append(dict(encoder=key,mode=k,n=n,**{field:value[i] for field,value in fields.items()}))
    table("detail",rows)


if __name__=="__main__":
    main("--replay" in sys.argv)
