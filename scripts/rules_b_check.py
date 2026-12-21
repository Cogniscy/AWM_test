"""Cross-check on open data and audit the physical score independently."""
import sys
import csv
import numpy as np
from rules_b_freeze import observations,predict,select
from rules_b_panel import RUN,PATHS,WORK,coords
from rules_b_fit import KEYS
from research_common import ROOT


def pilot():
    data,c = observations("qualification")
    reference = np.load(ROOT/"experiments/runs/2026-12-21_transition-rules/forecasts.npz")["predictions"]
    import torch
    from transition_rules import step
    torch.set_num_threads(1)
    for i,name in enumerate(KEYS):
        p = dict(np.load(WORK/f"{name}_params.npz"))
        pred = predict(data[i],c,p,PATHS["held"])
        # Replay every validation model directly with the original PyTorch transition.
        theta = [torch.as_tensor(p[f"p{k}"],dtype=torch.float64) for k in range(4)]
        shape = (55,len(c),-1)
        z = torch.tensor((data[i].reshape(len(c),-1)-p["mu"])@p["w"]).expand(*shape)
        labels = torch.tensor(c).expand(*shape)
        a = torch.tensor([-.75,0.],dtype=torch.float64).expand(*shape)
        b = torch.tensor([0.,.75],dtype=torch.float64).expand(*shape)
        for index,(u,v) in enumerate(((a,b),(b,a))):
            mid = step(theta,z,labels,u)
            end = mid+step(theta,z+mid[...,:32],labels,v)
            np.testing.assert_allclose(end[...,32].numpy()*100,pred[...,index,-1].reshape(55,-1),atol=1e-8)
        print(name,select(pred)[1]["chosen"],flush=True)
        if i<3:
            delta = abs(pred[:,:7,...,-1]-reference[-1,:,i,:,1,...,2:])
            print("pilot mean / max absolute difference in Hz",delta.mean(),delta.max(),flush=True)
    for paths in PATHS.values():
        assert len({coords(path) for path in paths})==1


def audit():
    saved = dict(np.load(RUN/"forecasts.npz"))
    raw = np.load(RUN/"truth.npz")
    def index(a,b):
        return raw["grid"].tolist().index([a,b])
    categories = saved["category"]
    with (RUN/"tables/summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==378
    def references(key):
        paths = PATHS[key]
        steps = np.asarray(paths)
        a = np.minimum(steps,0).cumsum(axis=1)
        b = np.maximum(steps,0).cumsum(axis=1)
        ix = [index(t,l) for t,l in zip(a.flat,b.flat)]
        alive = np.isfinite(raw["f2"][:,ix+[index(0,0)]]).all(1)
        return alive,raw["f2"][:,ix[-1]]-raw["f2"][:,index(0,0)]
    common = np.logical_and.reduce([references(k)[0] for k in ("held","three","four")])
    for key in PATHS:
        alive,y = references(key)
        for row in rows:
            if row["route"]!=key and not (key=="held" and row["route"]=="two_common"):
                continue
            ok = common if row["route"] in ("two_common","three","four") else alive
            x = saved[key][KEYS.index(row["input"]),:,"ABCDEFG".index(row["mode"]),..., -1]
            diff = x-y[None,:,None,None]
            hits = (np.maximum(diff.max(-1),0)-np.minimum(diff.min(-1),0))<=15
            for field,t in [("joint",100*hits),("mae",abs(diff))]:
                check = np.mean([t[:,ok&(categories==g)].mean() for g in range(3)])
                assert abs(float(row[field])-check)<1e-8
    print("Verified 378 pairs of primary metrics")


if __name__=="__main__":
    {"pilot":pilot,"audit":audit}[sys.argv[1]]()
