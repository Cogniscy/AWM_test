"""Prespecified paired comparisons, conditional on the fitted operators."""
import csv
import numpy as np
from rules_b_panel import RUN, PATHS, points
from research_common import sha256,save_json
from h4_atomic_panel import read_json

TABLES = RUN/"tables"


def write(name,rows):
    TABLES.mkdir(parents=True,exist_ok=True)
    with (TABLES/name).open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def scores(pred,target):
    # input, seed, mode, geometry, noise, order, prefix
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(target[:,:,-1],np.repeat(target[:,0:1,-1],target.shape[1],1))
    e = np.abs(pred-target[:,None,:,:])
    end = e[..., -1]
    spread = np.ptp(pred[..., -1],axis=-1)
    both = end.max(-1)<=15
    quantities = dict(joint=100*(both & (spread<=15)),mae=end.mean(-1),
                      individual=100*(end<=15).mean(-1),all_hits=100*both,
                      gap=spread, prefix_mae=e[...,:-1].mean((-1,-2)),
                      single_hit=100*(e[...,0]<=15).mean(-1),
                      all_steps=100*((e.max((-1,-2))<=15)&(spread<=15)))
    return {k:v.mean(-1) for k,v in quantities.items()}


def bootstrap(c):
    rng = np.random.default_rng(292088)
    w = np.zeros((40000,len(c)))
    for i in range(3):
        ix = np.flatnonzero(c==i)
        w[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(w))/(3*len(ix))
    return w


def group(x,c):
    return np.mean([x[...,c==i].mean(-1) for i in range(3)],axis=0)


def main():
    lock = read_json(RUN/"freeze.json")
    assert sha256(RUN/"forecasts.npz")==lock["hashes"][(RUN/"forecasts.npz").relative_to(RUN.parents[2]).as_posix()]
    archive = dict(np.load(RUN/"forecasts.npz"))
    raw = np.load(RUN/"truth.npz")
    grid = {tuple(p):f for p,f in zip(raw["grid"],raw["f2"].T)}
    targets = {}
    valid = {}
    for key,paths in PATHS.items():
        assert [list(p) for p in paths]==lock["paths"][key]
        targets[key] = np.array([[grid[p]-grid[0,0] for p in line] for line in points(paths)]).transpose(2,0,1)
        valid[key] = np.isfinite(targets[key]).all((1,2))
    common = valid["held"] & valid["three"] & valid["four"]
    summary,individual,primary,coverage = [],[],[],[]
    for name in ["seen","held","outside","two_common","three","four"]:
        key = "held" if name=="two_common" else name
        keep = common if name in ("two_common","three","four") else valid[key]
        c = archive["category"][keep]
        sizes = np.bincount(c,minlength=3)
        print(name,sizes)
        coverage.append(dict(route=name,valid_raw=int(valid[key].sum()),scored=int(keep.sum()),
                             a=sizes[0],i=sizes[1],u=sizes[2],adequate=bool(sizes.min()>=.8*96)))
        assert sizes.min()>0
        data = scores(archive[key][:,:,:,keep],targets[key][keep])
        means = {k:group(v,c) for k,v in data.items()}
        for i,model in enumerate(lock["inputs"]):
            for m,mode in enumerate(lock["modes"]):
                fields = dict(route=name,input=model,mode=mode,n=len(c))
                summary.append(dict(**fields,**{k:v[i,:,m].mean() for k,v in means.items()}))
                for j,seed in enumerate(lock["seeds"]):
                    individual.append(dict(**fields,seed=seed,**{k:v[i,j,m] for k,v in means.items()}))
        if name=="held":
            weights = bootstrap(c)
            for ref in "AG":
                for metric in ("joint","mae"):
                    v = data[metric].mean((0,1))
                    d = (v[4]-v[lock["modes"].index(ref)])*(1 if metric=="joint" else -1)
                    lo,hi = np.quantile(weights@d,[.00625,.99375])
                    row = dict(control=ref,metric=metric,gain=group(d,c),lower=lo,upper=hi,
                               passed=bool(lo>0 and sizes.min()>=.8*96))
                    print(row)
                    primary.append(row)
    for name,rows in [("summary",summary),("by_seed",individual),("primary",primary),("coverage",coverage)]:
        write(name+".csv",rows)


if __name__=="__main__":
    main()
