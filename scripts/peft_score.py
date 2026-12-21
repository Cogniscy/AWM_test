"""Prespecified six comparisons on the same initial physical configurations."""
import csv
import numpy as np
from peft_panel import ROOT, RUN, sha256, base
from rules_b_panel import PATHS, points
from rules_b_score import group, scores


def write(name,rows):
    folder = RUN/"tables"
    folder.mkdir(exist_ok=True)
    with (folder/f"{name}.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def intervals(data,c):
    rng = np.random.default_rng(292124)
    w = np.zeros((40000,len(c)))
    for i in range(3):
        ix = np.flatnonzero(c==i)
        w[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(w))/(3*len(ix))
    rows = []
    for left,right in [(3,2),(5,4),(6,2)]:
        for metric in ("joint","mae"):
            v = data[metric].mean((0,1))
            delta = (v[left]-v[right])*(1 if metric=="joint" else -1)
            lo,hi = np.quantile(w@delta,[.05/12,1-.05/12])
            rows.append(dict(contrast=f"P{left}-P{right}",metric=metric,gain=group(delta,c),
                             lower=lo,upper=hi,passed=bool(lo>0 and np.bincount(c).min()>=.8*96)))
    return rows


def main():
    lock = base.read_json(RUN/"freeze.json")
    with np.load(RUN/"truth.npz") as raw:
        grid = {tuple(p):f for p,f in zip(raw["grid"],raw["f2"].T)}
    targets,valid = {},{}
    for key,paths in PATHS.items():
        assert [list(p) for p in paths]==lock["paths"][key]
        targets[key] = np.array([[grid[p]-grid[0,0] for p in line] for line in points(paths)]).transpose(2,0,1)
        valid[key] = np.isfinite(targets[key]).all((1,2))
    common = valid["held"] & valid["three"] & valid["four"]
    summary,individual,aggregate,coverage = [],[],[],[]
    for phase in ["joint","fresh"]:
        path = RUN/f"{phase}.npz"
        assert sha256(path)==lock["hashes"][path.relative_to(ROOT).as_posix()]
        archive = dict(np.load(path))
        for name in ["seen","held","outside","two_common","three","four"]:
            key = "held" if name=="two_common" else name
            keep = common if name in ("two_common","three","four") else valid[key]
            c = archive["category"][keep]
            sizes = np.bincount(c,minlength=3)
            if phase=="fresh":
                coverage.append(dict(route=name,valid_raw=int(valid[key].sum()),scored=int(keep.sum()),
                                     a=sizes[0],i=sizes[1],u=sizes[2],adequate=bool(sizes.min()>=.8*96)))
                np.testing.assert_array_equal(archive[key][:,:,0],archive[key][:,:,1])
            assert sizes.min()>0
            x = archive[key][:,:,:,keep]
            y = targets[key][keep]
            data = scores(x,y)
            # Independent scoring by span of the union of prediction and reference.
            endpoint = x[..., -1]
            truth = y[:,0,-1][None,None,None,:,None]
            span = np.maximum(endpoint.max(-1),truth)-np.minimum(endpoint.min(-1),truth)
            np.testing.assert_allclose(data["joint"],100*(span<=15).mean(-1))
            np.testing.assert_allclose(data["mae"],abs(endpoint-truth[...,None]).mean((-1,-2)))
            means = {k:group(v,c) for k,v in data.items()}
            for m in range(7):
                fields = dict(phase=phase,route=name,mode=f"P{m}",n=len(c))
                aggregate.append(dict(**fields,**{k:v[:,:,m].mean() for k,v in means.items()}))
                for i,model in enumerate(lock["inputs"]):
                    summary.append(dict(**fields,input=model,**{k:v[i,:,m].mean() for k,v in means.items()}))
                    for j,seed in enumerate(lock["seeds"]):
                        individual.append(dict(**fields,input=model,seed=seed,
                            **{k:v[i,j,m] for k,v in means.items()}))
            if name=="held" and phase=="fresh":
                primary = intervals(data,c)
    for name,rows in [("aggregate",aggregate),("by_input",summary),("by_seed",individual),
                      ("primary",primary),("coverage",coverage)]:
        write(name,rows)
    for r in primary:
        print(r)


if __name__=="__main__":
    main()
