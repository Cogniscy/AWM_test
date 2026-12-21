"""Evaluate the frozen graph, keeping all eight dependent paths inside each block."""
import math
import sys
import numpy as np
from path5_panel import RUN, WORK, ENCODERS, check_lock, arrays, read, table
from path5_cal import geometry, phonetics
from path5_freeze import norm, learned, controls
from path5_fit import TRAINED, SEEDS, MODES

PAIRS = (("V","D1"),("VR","V"),("D2","D1"),("J","V"),("JR","J"),("D6","D1"),
         ("VR","swap_start"),("VR","swap_first"),("VR","swap_second"))
NTEST = 27


def upper(k,n):
    if k==n:
        return 1.
    lo,hi = 0.,1.
    for _ in range(60):
        p = .5*(lo+hi)
        cdf = sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if cdf>.025/NTEST:
            lo = p
        else:
            hi = p
    return .5*(lo+hi)


def sign(x,y):
    wins,losses = int((x>y).sum()),int((x<y).sum())
    n = wins+losses
    p = min(1.,2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n)
    return dict(wins=wins,losses=losses,ties=len(x)-n,p=p,adjusted_p=min(1.,p*NTEST))


def errors(x,y,tau):
    return np.linalg.norm(x-y,axis=-1)/tau


def identify(x,y):
    # Every current path against all eight candidate final states of the same block and noise.
    p = x[...,2:,:].reshape(len(MODES),48,2,8,-1)
    t = y[...,2:,:].reshape(48,2,8,-1)
    d2 = (p*p).sum(-1)[...,None]+(t*t).sum(-1)[...,None,:]-2*(p@t.swapaxes(-2,-1))
    # Count ties as failures.
    actual = np.diagonal(d2,axis1=-2,axis2=-1).copy()
    i = np.arange(8)
    d2[...,i,i] = np.inf
    return (actual<d2.min(-1)).reshape(len(MODES),48,2,2,4)


def get(key,tau):
    x = arrays("source",key)[...,0,:]
    y = arrays("test",key)[...,1:,:].astype(float)
    archive = np.load(WORK/f"forecast-{key}.npy").astype(float)
    np.testing.assert_allclose(archive[:len(TRAINED)],learned(key,x),atol=2e-6)
    p = norm(archive.mean(1))
    mid = y[...,:2,:]
    teach = np.concatenate([norm(learned(key,x,mid).astype(float).mean(1)),controls(key,x,mid)])
    return dict(original=errors(p,y,tau),swap_start=errors(p[:,:,:,::-1],y,tau),
                swap_first=errors(p[:,:,:,:,[1,0,4,5,2,3]],y,tau),
                swap_second=errors(p[:,:,:,:,[0,1,3,2,5,4]],y,tau),
                donor=errors(np.roll(p,1,axis=1),y,tau),teacher=errors(teach,y,tau),
                seeded=errors(archive,y,tau),nearest=identify(p,y))


def outcomes(err):
    # Last axes are noise, initial consonant and node. Require both repeats.
    exact = (err<=1).all(-3)
    first,ends = exact[...,:2],exact[...,2:]
    return first,ends,ends&np.repeat(first,2,-1)


def rate(x):
    return 100*float(x.mean()) if x.size else None


def summarize(key,eligible,mask,d):
    rows,tests,seeds,paths = [],[],[],[]
    a,b,c = outcomes(d["original"])
    # The command-only, state-only and copy controls cannot beat their combinatorial ceilings.
    assert not b[MODES.index("copy"),mask].any()
    assert (b[MODES.index("path"),mask].sum((1,2))<=4).all()
    assert (b[MODES.index("state"),mask].sum((1,2))<=2).all()
    assert d["original"].shape==(14,48,2,2,6)
    swaps = {s:outcomes(d[s])[2] for s in ("swap_start","swap_first","swap_second","donor")}
    teacher = outcomes(d["teacher"])[1]
    individual = outcomes(d["seeded"])[2]
    all_nodes = d["nearest"].all(2)
    n = int(mask.sum())
    counts = {}
    for j,k in enumerate(MODES):
        correct = c[j,mask].sum((1,2))
        counts[k] = correct
        if k=="VR":
            counts.update({s:v[j,mask].sum((1,2)) for s,v in swaps.items()})
        successes = int((correct>=6).sum())
        low,high,status = None,None,"control" if k not in TRAINED else "unrated"
        if eligible and k in TRAINED:
            low,high = 1-upper(n-successes,n),upper(successes,n)
            status = "above" if low>.75 else "below" if high<.75 else "open"
        row = dict(encoder=key,mode=k,n=n,qualified=eligible,status=status,
                   blocks_ge6=successes,lower=low,upper=high,first=rate(a[j,mask]),
                   end=rate(b[j,mask]),hits=int(correct.sum()),joint=rate(c[j,mask]),
                   joint_full_denominator=100*correct.sum()/(48*8),nearest=rate(all_nodes[j,mask]),
                   teacher_end=rate(teacher[j,mask]),unfiltered_joint=rate(c[j]),
                   end_error=d["original"][j,mask,...,2:].mean() if n else None,
                   donor_error=d["donor"][j,mask,...,2:].mean() if n else None)
        row.update({s:rate(v[j,mask]) for s,v in swaps.items()})
        rows.append(row)
        for t,seed in enumerate(SEEDS):
            seeds.append(dict(encoder=key,mode=k,seed=seed,n=n,joint=rate(individual[j,t,mask])))
        for i,start in enumerate("ts"):
            for t,route in enumerate(("VI","VU","EI","EU")):
                paths.append(dict(encoder=key,mode=k,start=start,route=route,n=n,
                    joint=rate(c[j,mask,i,t]),end=rate(b[j,mask,i,t]),
                    first=rate(a[j,mask,i,t//2]),nearest=rate(all_nodes[j,mask,i,t])))
    if eligible:
        for m,r in PAIRS:
            u,v = counts[m],counts[r]
            tests.append(dict(encoder=key,contrast=m+"-"+r,n=n,gain_pp=100*(u-v).mean()/8,**sign(u,v)))
    return rows,tests,seeds,paths


def main(replay):
    lock = read(RUN/"freeze.json")
    assert list(MODES)==lock["modes"]
    limits = read(RUN/"thresholds.json")
    if not replay:
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        check_lock()
        table("voicing",phonetics("cal")+phonetics("test"))
    import csv
    with (RUN/"tables/voicing.csv").open() as file:
        acoustic = all(int(r["positive"])>=.75*int(r["n"]) for r in csv.DictReader(file))
    totals = [[],[],[],[]]
    qualify = []
    for key in ENCODERS:
        tau = limits[key]["tau"]
        dest = RUN/"distances"/f"{key}.npz"
        if replay:
            d = dict(np.load(dest))
            meta = {k[5:]:v.item() for k,v in d.items() if k.startswith("meta_")}
        else:
            meta,mask,gap = geometry("test",key,tau)
            d = dict(**get(key,tau),mask=mask,gap=gap,**{"meta_"+k:v for k,v in meta.items()})
            dest.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(dest,**d)
        assert meta["tau"]==tau and np.array_equal(d["mask"],(d["gap"]>2).all(1))
        eligible = bool(acoustic and limits[key]["eligible"] and meta["complete"]>=36)
        qualify.append(dict(**meta,acoustic=acoustic,eligible=eligible))
        result = summarize(key,eligible,d["mask"],d)
        print(key,meta["complete"],eligible,{r["mode"]:r["hits"] for r in result[0]})
        for dest,part in zip(totals,result,strict=True):
            dest.extend(part)
    table("qualification",qualify)
    for name,rows in zip(("summary","contrasts","by_seed","paths"),totals,strict=True):
        if rows:
            table(name,rows)


if __name__=="__main__":
    main("--replay" in sys.argv)
