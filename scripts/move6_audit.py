"""Audit graph geometry and re-run all trained forecasts in double precision."""
import math
import numpy as np
from move6_panel import RUN, WORK, ENCODERS, arrays, save_json, read
from move6_fit import TRAINED, SEEDS
from move6_cal import commands, blocks


def audit(key):
    x = arrays("source",key)[...,0,:].astype(float)
    archive = np.load(WORK/f"forecast-{key}.npy")
    with np.load(WORK/f"weights-{key}.npz") as r:
        w,b,v = [r[k].astype(float) for k in ("w","b","v")]
    z = x.reshape(-1,768)
    erf = np.vectorize(math.erf,otypes=[float])
    worst = 0.
    # Obtain normalized increments directly from the source records, independently of batching.
    raw = np.array([a["moves"] for a in blocks("source")])
    a,c = [np.repeat(d,4,0)/[10.,12.,22.] for d in raw.transpose(1,0,2)]
    for i,mode in enumerate(TRAINED):
        for j in range(len(SEEDS)):
            ix = i*len(SEEDS)+j
            def command(y,d):
                h = y@w[ix,:768]+d@w[ix,768:]+b[ix]
                g = .5*h*(1+erf(h/math.sqrt(2)))
                if mode.startswith("J") or mode=="FJ":
                    g = (g.reshape(-1,3,48)*d[:,:,None]).reshape(-1,144)
                t = y+g@v[ix]
                return t/np.linalg.norm(t,axis=1,keepdims=True)
            first = [command(z,d) for d in (-a,a)]
            full = first+[command(r,d) for r in first for d in (-c,c)]+[command(z,d/2) for d in (-a,a)]
            diff = np.stack(full,1)-archive[i,j].reshape(-1,8,768)
            worst = max(worst,float(np.linalg.norm(diff,axis=-1).max()))
    assert np.isfinite(archive).all() and worst<1e-5,worst
    return dict(max_l2=worst,vectors=len(z)*len(TRAINED)*len(SEEDS)*8)


def isolation():
    poses = set()
    for stage in ("train","cal","source"):
        for record in blocks(stage):
            a,c = np.asarray(record["moves"])
            for p in record["roots"]:
                for s in (-1,-.5,0,.5,1):
                    for t in (-1,0,1):
                        q = np.array(p)
                        q[[8,9,4]] += (s*a+t*c)*[.07,.04,.02]
                        name = tuple(np.round(q,10))
                        assert name not in poses
                        poses.add(name)
    return len(poses)


if __name__=="__main__":
    result = {k:audit(k) for k in ENCODERS}
    result["distinct_control_settings"] = isolation()
    print(result)
    save_json(RUN/"audit.json",result)
