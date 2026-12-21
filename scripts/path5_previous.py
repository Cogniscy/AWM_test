"""Descriptive reanalysis of archived forecasts. Do not treat pairs sharing a root as independent."""
from itertools import combinations
import numpy as np
from path5_panel import RUN, ROOT, sha256, read, table

FOUR = RUN.parent/"2026-12-21_state-dynamics"
ONE = RUN.parent/"2026-12-21_rules-transfer"


def verified(path):
    meta = read(path.parent/"manifest.json")
    assert sha256(path)==next(a["sha256"] for a in meta["artifacts"] if a["path"]==path.name)
    return dict(np.load(path))


def state():
    lock = read(FOUR/"freeze.json")
    work = ROOT/"local-data/h4-state-dynamics"
    hashes = {a["id"]:a["sha256"] for a in read(FOUR/"manifest.json")["data"]}
    rows = []
    for key,f in lock["cells"]:
        uid = key+"-"+f
        file = work/f"vectors/target-{uid}.npz"
        assert sha256(file)==hashes[file.relative_to(ROOT).as_posix()]
        raw = np.load(file)
        tau = lock["thresholds"][uid]
        y = np.stack([raw[k].astype(float) for k in ("AB2","BA2")],axis=1)
        i,j = np.triu_indices(48,1)
        def far(x,y):
            return np.linalg.norm(x[:,:,None]-y[:,None,:],axis=-1).min((1,2))>2*tau
        different = far(y[:,0],y[:,1])
        fixed = far(y[i,0],y[j,0]) & far(y[i,1],y[j,1])
        whole = fixed & different[i] & different[j] & far(y[i,0],y[j,1]) & far(y[i,1],y[j,0])
        d = np.load(FOUR/f"distances/{uid}.npz")
        hits = (d["err"][...,2:]<=1).all((-1,-2))
        assert not whole.any()
        for k,m in enumerate(lock["modes"]):
            rows.append(dict(encoder=key,route=f,mode=m,original=hits[k].sum(),
                    starts_with_distinct_orders=different.sum(),pairs=len(i),
                    both_paths_separate_starts=fixed.sum(),all_four_distinct=whole.sum(),
                    hit_both_starts=((hits[k,i]&hits[k,j])&fixed).sum()))
    table("previous_state",rows)


def physical():
    lock = read(ONE/"freeze.json")
    a,b = verified(ONE/"forecasts.npz"),verified(ONE/"truth.npz")
    grid = {tuple(p):f for p,f in zip(b["grid"],b["f2"].T)}
    category = a["category"]
    keys = ("seen","held","outside")
    rows,summary = [],[]
    results = {}
    for route,paths in lock["paths"].items():
        totals = {(sum(k for k in p if k<0),sum(k for k in p if k>0)) for p in paths}
        assert len(totals)==1
        truth = grid[next(iter(totals))]-grid[0,0]
        results[route] = truth
        summary.append(dict(route=route,paths=len(paths),totals=len(totals),
                        available=np.isfinite(truth).sum(),distinct_orders=0))
    table("previous_orders",summary)
    for left,right in combinations(keys,2):
        truth = np.stack([results[left],results[right]],1)
        # One canonical order per dose, negative axis first. Two matched paths from each start.
        assert all(lock["paths"][k][0][0]<0 for k in (left,right))
        pred = np.stack([a[k][...,0,-1] for k in (left,right)],-1)
        errors = abs(pred-truth[:,None,:])
        hits = (errors<=15).all(-2)
        i,j = np.triu_indices(len(category),1)
        same = category[i]==category[j]
        i,j = i[same],j[same]
        targets = np.column_stack([truth[i],truth[j]])
        finite = np.isfinite(targets).all(1)
        eligible = finite & (np.diff(np.sort(targets,axis=1),axis=1)>30).all(1)
        for k,label in enumerate(lock["inputs"]):
            for m,variant in enumerate(lock["modes"]):
                h = hits[k,:,m].astype(float)
                ok = h[:,:,0]*h[:,:,1]
                rate = both = None
                if eligible.any():
                    left_hit,right_hit = h[:,i[eligible]],h[:,j[eligible]]
                    rate = (left_hit+right_hit).mean()/2
                    both = (ok[:,i[eligible]]*ok[:,j[eligible]]).mean()
                rows.append(dict(doses=left+"-"+right,encoder=label,mode=variant,
                            all_pairs=len(i),finite=finite.sum(),eligible=eligible.sum(),
                            distinct_starts=len(np.unique(np.r_[i[eligible],j[eligible]])),
                            trajectory_rate=rate,all_four_rate=both))
    table("previous_physical",rows)


if __name__=="__main__":
    state()
    physical()
