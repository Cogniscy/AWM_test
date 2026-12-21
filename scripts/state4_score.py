"""State 4 held diagnostics. Distances are stored per physical configuration and repeat."""
import sys
import math
import csv
from functools import lru_cache
import numpy as np
from state4_panel import RUN, WORK, CAL, CELLS, read, check_lock
from state4_fit import MODES, SEEDS, vectors
from state4_freeze import Forecast, norm

PAIRS = (("V","D1"),("J","J0"),("D2","D1"),("VR","V"),("J","V"),("D6","D1"),
         ("V","Vswap"),("J","Jswap"))
FAMILY = len(CELLS)*len(MODES)


def write(name,rows):
    dest = RUN/"tables"/f"{name}.csv"
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def l2(x):
    return np.linalg.norm(x,axis=-1)


@lru_cache(None)
def upper(k,n):
    if k==n:
        return 1.
    lo,hi = 0.,1.
    for _ in range(60):
        p = (lo+hi)/2
        if sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))>.05/(2*FAMILY):
            lo = p
        else:
            hi = p
    return (lo+hi)/2


def mcnemar(x,y):
    wins,losses = int((x&~y).sum()),int((y&~x).sum())
    n = wins+losses
    p = min(1.,2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n)
    return wins,losses,p,min(1.,p*len(PAIRS)*len(CELLS))


def errors(x,y,tau):
    return np.stack([l2(x[...,i,:]-y[i]) for i in range(4)]+
                    [l2(x[...,2,:]-x[...,3,:])],axis=-1)/tau


def held_cell(key,f,tau):
    held = vectors("target",key,f)
    src = vectors("source",key,f)
    for name in ("start","HH1"):
        np.testing.assert_allclose(held[name],src[name],atol=1e-5)
    y = [held[k].astype(float) for k in ("AB1","BA1","AB2","BA2")]
    converged = l2(y[2]-y[3])<=tau
    separate = np.minimum(l2(y[2]-held["AH2"]),l2(y[3]-held["BH2"]))>tau
    qualified = (converged&separate).all(-1)
    r = read(RUN.parent/CAL[key]/"results/timing_calibration.json")
    effect_tau, = [v["effect_tau"] for v in r["families"] if v["family"]==f]
    actual = [held["HA2"]-held["HH2"],held["BA2"]-held["BH2"]]
    distinct = l2(actual[0]-actual[1])>effect_tau
    observable = l2(held["HH1"]-held["BH1"])>1e-6
    probe = np.maximum(l2(src["pA1"]-src["HH1"]),l2(src["pB1"]-src["HH1"]))
    metadata = dict(tau=tau,converged=int(converged.all(1).sum()),separate=int(separate.all(1).sum()),
                    joint=int(qualified.sum()),eligible=bool(qualified.sum()>=36),
                    effect_tau=effect_tau,distinct=int(distinct.all(1).sum()),
                    observable=int(observable.all(1).sum()),
                    varied_probes=int((probe>1e-6).all(1).sum()),
                    matched=int((observable&distinct).all(1).sum()))
    model = Forecast(key,f)
    with np.load(WORK/f"pred-{key}-{f}.npz") as pack:
        x = pack["pred"].astype(float)
        donor = pack["donor"].astype(float)
    replay = model.predict()
    np.testing.assert_allclose(x,replay,atol=1e-5)
    np.testing.assert_allclose(np.roll(x,1,axis=2),donor,atol=1e-5)
    err = errors(norm(x.mean(1)),y,tau)
    swap = errors(norm(donor.mean(1)),y,tau)
    seeded = errors(x,y,tau)
    # Teacher forcing is diagnostic only. Both second actions use the actual preceding vector.
    def teach(tag,cmd,prior):
        z = model.broadcast(held[tag])
        return norm(model.apply(z,cmd,prior).astype(float).mean(1)).reshape(len(MODES),48,2,-1)
    ab,ba = teach("AB1",1,0),teach("BA1",0,1)
    truth_step = np.stack([l2(ab-y[2]),l2(ba-y[3]),l2(ab-ba)],axis=-1)/tau
    # Compare predicted and real intervention effects relative to time-matched holds.
    ha = teach("HH1",0,None)
    # No learned hold command. Use identity as the predicted hold for BOTH states.
    a0,a1 = ha-held["HH1"],ba-held["BH1"]
    aligned = l2(a0-actual[0])**2+l2(a1-actual[1])**2
    exchanged = l2(a0-actual[1])**2+l2(a1-actual[0])**2
    differences = exchanged-aligned
    held_a = l2(ha-held["HA2"])/tau
    repeats = np.stack([l2(t[:,0]-t[:,1]) for t in y[2:]],-1)/tau
    return metadata,dict(err=err,swap=swap,seeded=seeded,teacher=truth_step,
                         paired=observable&distinct,margin=differences,hold_a=held_a,repeats=repeats,
                         target_ok=qualified,probe=probe)


def summarize(key,f,meta,dist):
    eligible = meta["eligible"]
    err = dist["err"]
    assert err.shape==(16,48,2,5) and np.isfinite(err).all()
    endpoint = err[...,2:].max((-1,-2))
    hits = endpoint<=1
    swaps = dist["swap"][...,2:].max((-1,-2))<=1
    forced = dist["teacher"].max((-1,-2))
    first = err[...,:2].max((-1,-2))
    paired = dist["paired"].all(1)
    summary,individual,comparisons = [],[],[]
    contrasts = {}
    for i,name in enumerate(MODES):
        row = dict(encoder=key,route=f,mode=name)
        count = int(hits[i].sum())
        low,high = 1-upper(48-count,48),upper(count,48)
        status = "unrated" if not eligible else "below" if high<.75 else "above" if low>.75 else "open"
        summary.append(dict(**row,hits=count,n=48,lower=low,upper=high,status=status,
                    first=int((first[i]<=1).sum()),teacher=int((forced[i]<=1).sum()),
                    donor=int(swaps[i].sum()),order=int((err[i,...,4]<=1).all(1).sum()),
                    ends=int((err[i,...,2:4]<=1).all((1,2)).sum()),
                    worst_p50=np.median(endpoint[i]),first_p50=np.median(first[i]),
                    teacher_p50=np.median(forced[i]),hold_a_p50=np.median(dist["hold_a"][i]),
                    after_b_p50=np.median(dist["teacher"][i,...,1]),
                    effect_hits=int(((dist["margin"][i]>1e-10).all(1)&paired).sum()),
                    effect_n=int(paired.sum())))
        for j,s in enumerate(SEEDS):
            z = dist["seeded"][i,j,...,2:].max((-1,-2))
            individual.append(dict(**row,seed=s,hits=int((z<=1).sum()),worst_p50=np.median(z)))
        contrasts[name] = hits[i]
        contrasts[name+"swap"] = swaps[i]
    for a,b in PAIRS:
        w,l,p,adj = mcnemar(contrasts[a],contrasts[b])
        comparisons.append(dict(encoder=key,route=f,contrast=a+"-"+b,gain_pp=100*(w-l)/48,
                           wins=w,losses=l,p=p,adjusted_p=adj,eligible=eligible,
                           significant=bool(eligible and adj<.05)))
    return summary,individual,comparisons


def main(replay):
    lock = read(RUN/"freeze.json")
    assert lock["modes"]==list(MODES) and lock["seeds"]==list(SEEDS)
    if not replay:
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        check_lock()
    meta_rows,aggregate,individual,contrasts = [],[],[],[]
    for key,f in CELLS:
        tau = lock["thresholds"][key+"-"+f]
        dest = RUN/"distances"/f"{key}-{f}.npz"
        if replay:
            saved = dict(np.load(dest))
            meta = {k[5:]:v.item() for k,v in saved.items() if k.startswith("meta_")}
        else:
            meta,saved = held_cell(key,f,tau)
            dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest,**saved,**{"meta_"+k:v for k,v in meta.items()})
        assert meta["tau"]==tau
        meta_rows.append(dict(encoder=key,route=f,**meta))
        rows,seeds,tests = summarize(key,f,meta,saved)
        print(key,f,meta["joint"],{r["mode"]:r["hits"] for r in rows},flush=True)
        aggregate.extend(rows)
        individual.extend(seeds)
        contrasts.extend(tests)
    write("qualification",meta_rows)
    write("summary",aggregate)
    write("by_seed",individual)
    write("contrasts",contrasts)


if __name__=="__main__":
    main("--replay" in sys.argv)
