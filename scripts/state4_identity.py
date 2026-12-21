"""Exploratory controls after scoring. No new fits or decisions on the held data."""
import sys
import numpy as np
from state4_panel import RUN, WORK, CELLS, check_lock, read
from state4_fit import MODES, vectors
from state4_score import write, l2
from state4_freeze import norm


def distances(pred, truth):
    # Axes of the result are predictor, target pose and source pose.
    # Average the errors across two orders and both noise draws.
    total = np.zeros((len(pred),48,48))
    worst = l2(pred[:,:,:,0]-pred[:,:,:,1]).max(-1)[:,None,:]
    for r in range(2):
        for order in range(2):
            x = pred[:,:,r,order]
            y = truth[:,r,order]
            square = (x*x).sum(-1)[:,None,:] + (y*y).sum(-1)[None,:,None] - 2*(y@x.transpose(0,2,1))
            d = np.sqrt(np.maximum(0.,square))
            total += d/4
            worst = np.maximum(worst,d)
    return total,worst


def compute(key,f,tau):
    v = vectors("train",key,f)
    # Pool the two orders, train noise only. The same vector for every input.
    partial = np.stack([v["VA2"][:,0],v["VB2"][:,0]],1).astype(float)
    centroids = norm(np.stack([z.mean((0,1)) for z in (partial,partial[::2],partial[1::2])]))
    with np.load(WORK/f"pred-{key}-{f}.npz") as pack:
        x = norm(pack["pred"].astype(float).mean(1)[:,:,:,2:])
    y = vectors("target",key,f)
    truth = np.stack([y["AB2"],y["BA2"]],2).astype(float)
    avg,worst = distances(x,truth)
    fixed = l2(centroids[:,None,None,None,:]-truth[None])
    # A separation greater than 2 tau at even one endpoint and repeat excludes
    # a shared solution for a pair of poses by the triangle inequality.
    gap = l2(truth[None]-truth[:,None]).max((-1,-2))
    return dict(mean=avg/tau,hit=worst<=tau,fixed=fixed/tau,gap=gap/tau)


def controls(replay):
    lock = read(RUN/"freeze.json")
    if not replay:
        check_lock()
    identity,templates = [],[]
    diag = np.arange(48)
    mask = ~np.eye(48,dtype=bool)
    for key,f in CELLS:
        path = RUN/"distances"/f"identity-{key}-{f}.npz"
        if not replay:
            np.savez_compressed(path,**compute(key,f,lock["thresholds"][key+"-"+f]))
        with np.load(path) as data:
            avg,hit,fixed,gap = [data[k] for k in ("mean","hit","fixed","gap")]
        assert np.isfinite(avg).all() and np.isfinite(fixed).all()
        with np.load(RUN/"distances"/f"{key}-{f}.npz") as data:
            for field,cols in (("err",diag),("swap",diag-1)):
                expected = data[field][:,:,:,2:]
                np.testing.assert_allclose(avg[:,diag,cols],expected[...,:2].mean((-1,-2)),atol=1e-5)
                np.testing.assert_array_equal(hit[:,diag,cols],expected.max((-1,-2))<=1)
        for j,k in enumerate(MODES):
            own,other = avg[j,diag,diag],avg[j][mask].reshape(48,47)
            identity.append(dict(encoder=key,route=f,mode=k,hits=hit[j,diag,diag].sum(),
                    other_hits=hit[j][mask].sum(),other_total=mask.sum(),
                    mean_own=own.mean(),mean_other=other.mean(),
                    mean_advantage=(other.mean(1)-own).mean(),
                    closer_than_other_mean=((other.mean(1)-own)>1e-6).sum()))
        gaps = gap[np.triu_indices(48,1)]
        for name,d in zip(("both","50","90"),fixed):
            templates.append(dict(encoder=key,route=f,prior_percent=name,
                    hits=(d.max((-1,-2))<=1).sum(),mean=d.mean(),
                    disjoint=(gaps>2).sum(),pairs=gaps.size,max_gap=gaps.max()))
    write("identity",identity)
    write("templates",templates)


if __name__=="__main__":
    controls("--replay" in sys.argv)
