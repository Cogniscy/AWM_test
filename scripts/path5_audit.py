"""Re-evaluate every seeded MLP forecast on CPU, without access to any test endpoint."""
import math
import numpy as np
from path5_panel import RUN, WORK, ENCODERS, arrays, save_json
from path5_fit import TRAINED, SEEDS, MODES


def audit(key):
    x = arrays("source",key)[...,0,:].astype(float)
    archive = np.load(WORK/f"forecast-{key}.npy")
    with np.load(WORK/f"weights-{key}.npz") as r:
        w,b,v = [r[k].astype(float) for k in ("w","b","v")]
    z = x.reshape(-1,768)
    erf = np.vectorize(math.erf,otypes=[float])
    worst = 0.
    for i,mode in enumerate(TRAINED):
        for j in range(len(SEEDS)):
            idx = i*len(SEEDS)+j
            def command(a,k):
                cols = slice(32*k,32*k+32) if mode in ("J0","J","JR","D6J") else slice(None)
                h = a@w[idx,:768,cols]+w[idx,768+k,cols]+b[idx,:,cols]
                g = .5*h*(1+erf(h/math.sqrt(2)))
                t = a+g@v[idx,cols]
                return t/np.linalg.norm(t,axis=1,keepdims=True)
            first = [command(z,k) for k in (0,1)]
            full = first+[command(a,k) for a in first for k in (2,3)]
            diff = np.stack(full,1)-archive[i,j].reshape(-1,6,768)
            worst = max(worst,float(np.linalg.norm(diff,axis=-1).max()))
    assert worst<1e-5,worst
    assert np.isfinite(archive).all()
    np.testing.assert_array_equal(archive[MODES.index("copy"),0,...,0,:],x)
    return dict(max_l2=worst,vectors=len(z)*len(TRAINED)*len(SEEDS)*6)


if __name__=="__main__":
    result = {k:audit(k) for k in ENCODERS}
    print(result)
    save_json(RUN/"audit.json",result)
