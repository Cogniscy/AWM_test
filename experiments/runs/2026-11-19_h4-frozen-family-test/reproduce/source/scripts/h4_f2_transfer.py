"""Estimate transfer-function F2 using state, intervention and noise-invariance losses."""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from h4_resonance import EDGES, physical_panel
from hubert_hidden_observer import OLD, REP, OBS, RUNS, cached
from replicate_vtl_tcy import distances
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv

FIT = RUNS/"2026-11-19_h4-f2-fit"
CAL = RUNS/"2026-11-19_h4-qualified-calibration"
ATLAS = ROOT/"local-data/h4-atlas-development"
NAMES = ("old", "rep", "obs", "atlas", "cal")


def records(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    stored = {r["id"]:float(r["f2_hz"]) for r in records(FIT/"tables/training_states.csv")}
    stored.update({r["id"]:float(r["f2_hz"]) for r in records(FIT/"development/tables/resonance_states.csv")})
    provenance = []
    for name, run in zip(NAMES, (OLD, REP, OBS, ATLAS/"run", CAL)):
        states_file = run/"results/states.json"
        if name in ("old","rep","obs"):
            states, z = cached(run)
            y = np.array([stored[s["id"]] for s in states])
        else:
            states = load_json(states_file)
            if name == "cal":
                meta = load_json(run/"results/encoded.json")
                file, expected = ROOT/meta["external"], meta["sha256"]
            else:
                meta = load_json(ATLAS/"digest.json")
                file, expected = ATLAS/"features/embeddings.npz", meta["embeddings_npz_sha256"]
                assert sha256(states_file) == meta["state_manifest_sha256"]
            assert sha256(file) == expected
            with np.load(file) as a:
                assert list(a["ids"]) == [s["id"] for s in states]
                z = a["z"]
            y = physical_panel(states, load_json(run/"results/summary.json"))
        np.savez(output/(name+".npz"), z=z, y=y, ids=[s["id"] for s in states],
                 flags=[s["flags"] for s in states], cat=[s["category"] for s in states],
                 base=[s["base"] for s in states], noise=[s["noise_seed"] for s in states])
        provenance.append(dict(id=name,run=run.relative_to(ROOT).as_posix(),states_sha256=sha256(states_file),
                               cache_sha256=sha256(output/(name+".npz")), n=len(z)))
        print("Prepared",name,len(z),flush=True)
    save_json(output/"data.json",provenance)


def combine(panels):
    return {k:np.concatenate([p[k] for p in panels]) for k in panels[0]}


def edge_indices(panel):
    idx={(b,n,tuple(f)):i for i,(b,n,f) in enumerate(zip(panel["base"],panel["noise"],panel["flags"]))}
    assert len(idx)==len(panel["z"])
    edges={}
    for name,flags in EDGES.items():
        pairs=[(idx[(b,n,(0,0,0))],j) for (b,n,f),j in idx.items() if f==flags]
        edges[name]=np.array(pairs,dtype=int).T
    return edges


def geometry_groups(panel):
    groups=defaultdict(list)
    for i,(b,f) in enumerate(zip(panel["base"],panel["flags"])):
        groups[(b,tuple(f))].append(i)
    return list(groups.values())


def design(train, clean):
    z=train["z"].astype(float)
    groups=geometry_groups(train)
    denoised=np.stack([z[idx].mean(0) for idx in groups])
    # The transform and centers use only training embeddings and repeated-geometry IDs.
    diffs=np.concatenate([z[idx]-mu for idx,mu in zip(groups,denoised)])
    if clean:
        val,vec=np.linalg.eigh(diffs.T@diffs)
        transform=(vec*np.sqrt(val.mean()*clean/(np.maximum(val,0)+val.mean()*clean))) @ vec.T
    else:
        transform=np.eye(z.shape[1])
    x=z@transform
    centers=denoised@transform
    selected=np.linspace(0,len(centers)-1,num=min(640,len(centers)),dtype=int)
    centers=centers[selected]
    dist=distances(centers,centers)
    scale=np.median(dist[dist>0])
    zero=np.array([pair for idx in groups for pair in itertools.combinations(idx,2)],dtype=int).T
    intervention=np.concatenate(list(edge_indices(train).values()),axis=1)
    return (transform,centers,distances(x,centers),dist,scale,zero,intervention)


def normal_equations(info, y, width):
    transform,centers,sq,cc,scale,zero,inter=info
    bandwidth=width*scale
    phi=np.exp(-sq/bandwidth)
    dphi=phi[inter[1]]-phi[inter[0]]
    nphi=phi[zero[1]]-phi[zero[0]]
    labels=y[inter[1]]-y[inter[0]]
    assert np.max(abs(y[zero[1]]-y[zero[0]]))<1e-8
    # State rows anchor the scalar readout. Edges supervise the errors used in H4,
    # and repeated noise draws of one geometry have an exact zero transfer contrast.
    blocks=(phi.T@phi,dphi.T@dphi,nphi.T@nphi,np.exp(-cc/bandwidth),phi.T@(y-y.mean()),dphi.T@labels)
    return blocks, dict(transform=transform,z=centers,origin=y.mean(),bandwidth=bandwidth)


def solve(equations, penalty, contrast_weight, noise_weight):
    (state,inter,noise,kernel,u,v),meta=equations
    gram=state + contrast_weight*inter + noise_weight*noise + penalty*kernel + 1e-9*np.eye(len(state))
    rhs=u + contrast_weight*v
    weights=np.linalg.solve(gram,rhs)
    return dict(**meta,weights=weights)


def project(z, model):
    z=np.asarray(z,dtype=float)
    flat=z.reshape(-1,z.shape[-1])@model["transform"]
    preds=model["origin"]+np.exp(-distances(flat,model["z"])/model["bandwidth"])@model["weights"]
    return preds.reshape(z.shape[:-1])


def predict_f2_v2(z, weights_path):
    with np.load(weights_path) as model:
        return project(z,model)


def eval_fold(test,pred):
    rows={}
    for action,(a,b) in edge_indices(test).items():
        error=abs((pred[b]-pred[a])-(test["y"][b]-test["y"][a]))
        rows[action]=float(np.quantile(error,.9))
    return rows


def grid():
    # The ratios are per observed row, without reusing evaluation panel pairs.
    return list(itertools.product((0,0.5,2.),(0.18,0.5),(1e-5,.0002),((2.,2.),(5.,8.))))


def fit(data, run, external):
    inventory=load_json(data/"data.json")
    panels={}
    for entry in inventory:
        path=data/(entry["id"]+".npz")
        assert sha256(path)==entry["cache_sha256"]
        with np.load(path) as archive:
            panels[entry["id"]]={k:archive[k] for k in archive.files}
    assert set(panels)==set(NAMES)
    bases=[set(p["base"]) for p in panels.values()]
    assert all(a.isdisjoint(b) for a,b in itertools.combinations(bases,2))
    options=grid()
    rows=[]
    for held in NAMES:
        train=combine([panels[n] for n in NAMES if n!=held])
        test=panels[held]
        for clean in sorted({param[0] for param in options}):
            info=design(train,clean)
            systems={width:normal_equations(info,train["y"],width)
                     for width in sorted({p[1] for p in options})}
            for option,(c,w,pen,(ic,nw)) in enumerate(options):
                if c!=clean:
                    continue
                model=solve(systems[w],pen,ic,nw)
                metrics=eval_fold(test,project(test["z"],model))
                rows.append(dict(option=option,held=held,noise_shrinkage=c,width=w,penalty=pen,
                                 edge_weight=ic,noise_weight=nw,**metrics))
        print("Scored panel",held,flush=True)
    def risk(i):
        scores=[r[x] for r in rows if r["option"]==i for x in EDGES]
        return max(scores),np.mean(scores),i
    best=min(range(len(options)),key=risk)
    c,w,pen,(ic,nw)=options[best]
    train=combine([panels[n] for n in NAMES])
    model=solve(normal_equations(design(train,c),train["y"],w),pen,ic,nw)
    external.mkdir(parents=True,exist_ok=False)
    file=external/"frozen_f2_transfer.npz"
    np.savez(file,**model)
    (run/"tables").mkdir(parents=True,exist_ok=True)
    write_csv(run/"tables/cross_panel.csv",rows)
    write_csv(run/"tables/training_states.csv",[
        dict(panel=n,state_id=state,y_hz=y)
        for n in NAMES for state,y in zip(panels[n]["ids"],panels[n]["y"])])
    save_json(run/"results/fit.json",dict(selected_option=best,noise_shrinkage=c,width=w,
              penalty=pen,edge_weight=ic,noise_weight=nw,rank_criterion="min max(P90) across 5 panels and 2 edges",
              training_states=len(train["y"]),selected_folds=[r for r in rows if r["option"]==best],
              model_sha256=sha256(file)))
    save_json(run/"data.json",inventory)
    save_json(run/"models.json",[load_json(OLD/"models.json")[0],dict(id="vtl-f2-transfer-v2",
              revision="panel-held-out contrast KRR v2",relative_path=file.resolve().relative_to(ROOT).as_posix(),
              weights_sha256=sha256(file))])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["prepare","fit"])
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.phase=="prepare":
        prepare(args.data)
    else:
        if args.run is None or args.output is None:
            p.error("fit requires --run and --output")
        fit(args.data,args.run,args.output)
