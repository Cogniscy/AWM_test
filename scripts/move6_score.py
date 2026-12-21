"""Evaluate absolute paths, matched alternatives, dose dependence and relative responses."""
import sys
import math
import numpy as np
from move6_panel import RUN, WORK, ENCODERS, AXES, arrays, table, check_lock, read
from move6_cal import graph, commands
from move6_fit import TRAINED, SEEDS, MODES
from move6_freeze import norm, learned, controls

CONTRASTS = (("D2","D1"),("VR","V"),("J0R","J0"),("JR","J"),("V","D1"),("J","J0"),
             ("J","V"),("F","D1"),("FJ","J0"),("J","other"),("J","flip1"),("J","flip2"))


def upper(k,n):
    if k==n:
        return 1.
    lo,hi = 0.,1.
    for _ in range(60):
        p = .5*(lo+hi)
        cdf = sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if cdf>.025/30:
            lo = p
        else:
            hi = p
    return .5*(lo+hi)


def sign(x,y):
    wins,losses = int((x>y).sum()),int((x<y).sum())
    n = wins+losses
    p = min(1.,2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n)
    return dict(wins=wins,losses=losses,ties=len(x)-n,p=p,adjusted_p=min(1.,p*36))


def l2(x):
    return np.linalg.norm(x,axis=-1)


def candidate_dist(p,y):
    a = p[...,2:6,:].reshape(len(p),48,2,8,-1)
    b = y[...,2:6,:].reshape(48,2,8,-1)
    d = (a*a).sum(-1)[...,None]+(b*b).sum(-1)[...,None,:]-2*(a@b.swapaxes(-1,-2))
    return np.sqrt(np.maximum(d,0))


def get(key,tau):
    raw = arrays("test",key).astype(float)
    info,mask,gap = graph(raw,tau)
    x,y = arrays("source",key)[...,0,:],raw[...,1:,:]
    archive = np.load(WORK/f"forecast-{key}.npy").astype(float)
    np.testing.assert_allclose(archive[:len(TRAINED)],learned(key,x),atol=2e-6)
    p = norm(archive.mean(1))
    mid = y[...,:2,:]
    teach = np.concatenate([norm(learned(key,x,mid).astype(float).mean(1)),controls(key,x,mid)])
    # Full vs half of the same relative motion, matched even across noise repetitions.
    half,full = y[...,6:8,:],y[...,:2,:]
    separation = l2(full[:,:,None]-half[:,None,:]).min((1,2))
    cross = np.stack([l2(p[...,:2,:]-half),l2(p[...,6:8,:]-full)],-1)
    # Does the change at one start match its measured effect better than the other start?
    truth = y[...,2:6,:]-raw[...,0:1,:]
    pred = p[...,2:6,:]-norm(x.astype(float))[...,None,:]
    # The difference in the two assignment costs equals twice the inner product.
    diff = truth[:,:,0]-truth[:,:,1]
    alignment = ((pred[:,:,:,0]-pred[:,:,:,1])*diff).sum(-1)
    return dict(err=l2(p-y)/tau,teacher=l2(teach-y)/tau,seeded=l2(archive-y)/tau,
              other=l2(p[:,:,:,::-1]-y)/tau,flip1=l2(p[:,:,:,:,[1,0,4,5,2,3,7,6]]-y)/tau,
              flip2=l2(p[:,:,:,:,[0,1,3,2,5,4,6,7]]-y)/tau,
              candidates=candidate_dist(p,y)/tau,dose_gap=separation/tau,cross=cross/tau,
              effect_alignment=alignment,effect_gap=l2(diff)/tau,
              mask=mask,gap=gap,commands=commands("source"),
              **{"meta_"+k:v for k,v in info.items()})


def hit(d):
    good = (d<=1).all(-3)
    first,ends = good[...,:2],good[...,2:6]
    return first,ends,ends&np.repeat(first,2,-1)


def retrieval(d,xor=0):
    # Ordering of the 8 outcomes is start, first sign, second sign. Ties fail.
    idx = np.arange(8)
    q = d[...,idx^xor,:]
    match = q[...,idx,idx]
    q[...,idx,idx] = np.inf
    return (match<q.min(-1)).all(2).reshape(len(d),48,2,4)


def rate(x):
    return 100*float(x.mean()) if x.size else None

def summary(key,d,rated):
    rows,details,seeds,tests = [],[],[],[]
    mask = d["mask"]
    n = int(mask.sum())
    a,b,c = hit(d["err"])
    assert not c[MODES.index("copy"),mask].any()
    assert (b[MODES.index("blind"),mask].sum((1,2))<=2).all()
    swaps = {s:hit(d[s])[2] for s in ("other","flip1","flip2")}
    nearest = {s:retrieval(d["candidates"],v) for s,v in (("nearest",0),("wrong_root",4),
                                                          ("wrong_first",2),("wrong_last",1))}
    dose_mask = (d["dose_gap"]>2)&mask[:,None,None]
    full,half = d["err"][...,:2],d["err"][...,6:8]
    match = (full**2+half**2+1e-10<(d["cross"]**2).sum(-1)).all(2)
    both = (np.maximum(full,half)<=1).all(2)
    # A model ignoring magnitude gives identical predictions for both assignments.
    assert not match[MODES.index("copy")].any()
    effect_mask = (d["effect_gap"]>4).all(1)&mask[:,None]
    effect_hit = (d["effect_alignment"]>1e-9).all(2)
    assert not effect_hit[MODES.index("copy")].any()
    teacher = hit(d["teacher"])[1]
    per_seed = hit(d["seeded"])[2]
    first_axis,second_axis = d["commands"].argmax(-1).T
    pair = np.minimum(first_axis,second_axis)*3+np.maximum(first_axis,second_axis)
    subsets = {"prior_pair":pair!=1,"novel_pair":pair==1}
    for i,j in [(0,2),(1,2),(0,1)]:
        subsets[AXES[i]+"-"+AXES[j]] = pair==3*i+j
    assert (pair==1).sum()==16
    counts = {}
    for j,k in enumerate(MODES):
        correct = c[j,mask].sum((1,2))
        counts[k] = correct
        if k=="J":
            counts.update({s:v[j,mask].sum((1,2)) for s,v in swaps.items()})
        successes = int((correct>=6).sum())
        low,high,status = None,None,"control" if k not in TRAINED else "unrated"
        if rated and k in TRAINED:
            low,high = 1-upper(n-successes,n),upper(successes,n)
            status = "above" if low>.75 else "below" if high<.75 else "open"
        row = dict(encoder=key,mode=k,n=n,qualified=rated,status=status,blocks_ge6=successes,
                   lower=low,upper=high,first=rate(a[j,mask]),end=rate(b[j,mask]),
                   hits=int(correct.sum()),joint=rate(c[j,mask]),full_denominator=100*correct.sum()/384,
                   unfiltered=rate(c[j]),teacher_end=rate(teacher[j,mask]),
                   end_error=d["err"][j,mask,...,2:6].mean() if n else None,
                   dose_n=int(dose_mask.sum()),dose_hits=int(match[j,dose_mask].sum()),
                   dose_assignment=rate(match[j,dose_mask]),dose_both=rate(both[j,dose_mask]),
                   effect_n=int(effect_mask.sum()),effect_assignment=rate(effect_hit[j,effect_mask]))
        row.update({s:rate(v[j,mask]) for s,v in {**swaps,**nearest}.items()})
        rows.append(row)
        for t,seed in enumerate(SEEDS):
            seeds.append(dict(encoder=key,mode=k,seed=seed,n=n,joint=rate(per_seed[j,t,mask])))
        for name,subset in subsets.items():
            keep = mask&subset
            details.append(dict(encoder=key,mode=k,axes=name,all_blocks=int(subset.sum()),n=int(keep.sum()),
                hits=int(c[j,keep].sum()),joint=rate(c[j,keep]),first=rate(a[j,keep]),end=rate(b[j,keep]),
                nearest=rate(nearest["nearest"][j,keep]),error=d["err"][j,keep,...,2:6].mean() if keep.any() else None))
    if rated:
        for m,r in CONTRASTS:
            u,v = counts[m],counts[r]
            tests.append(dict(encoder=key,contrast=m+"-"+r,n=n,gain_pp=100*(u-v).mean()/8,**sign(u,v)))
    return rows,details,seeds,tests


def main(replay):
    lock = read(RUN/"freeze.json")
    assert list(MODES)==lock["modes"]
    limits = read(RUN/"thresholds.json")
    if not replay:
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        check_lock()
    totals = [[],[],[],[]]
    qualify = []
    for key in ENCODERS:
        tau = limits[key]["tau"]
        dest = RUN/"distances"/f"{key}.npz"
        if not replay:
            dest.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(dest,**get(key,tau))
        d = dict(np.load(dest))
        meta = {k[5:]:v.item() for k,v in d.items() if k.startswith("meta_")}
        assert meta["tau"]==tau and np.array_equal(d["mask"],(d["gap"]>2).all(1))
        eligible = bool(limits[key]["eligible"] and meta["complete"]>=36)
        qualify.append(dict(encoder=key,**meta,eligible=eligible))
        result = summary(key,d,eligible)
        print(key,meta["complete"],eligible,{r["mode"]:r["hits"] for r in result[0]})
        for dest,part in zip(totals,result,strict=True):
            dest.extend(part)
    table("qualification",qualify)
    for name,rows in zip(("summary","axes","by_seed","contrasts"),totals,strict=True):
        if rows:
            table(name,rows)


if __name__=="__main__":
    main("--replay" in sys.argv)
