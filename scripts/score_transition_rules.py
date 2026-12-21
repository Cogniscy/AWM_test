"""Evaluate archived open forecasts. No training or tuning here."""
import csv
import shutil
import numpy as np
from transition_rules import (OUT, RUN, CACHE, PAIRS, SEEDS, SIZES, NAMES, MODES,
                              blocks, read_json, sha256, save_json, ROOT)

TABLES = RUN/"tables"


def table(name,rows):
    with (TABLES/name).open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def truth(route):
    i,c,_,_ = blocks("qualification")
    path = CACHE/"qualification/targets.npz"
    assert sha256(path)==read_json(path.with_suffix(".json"))["arrays"]
    with np.load(path) as arrays:
        t,l = PAIRS[route]
        columns = [arrays["dose"].tolist().index(pair) for pair in [[0,0],[t,0],[0,l],[t,l]]]
        y = arrays["f2"][i][:,columns]
    return y[:,1:]-y[:,:1],c


def metrics(x,y):
    # x: budget, seed, encoder, mode, block, noise, [A,B,AB,BA]
    e = np.abs(x-y[:,None,[0,1,2,2]])
    d = abs(x[...,2]-x[...,3])
    interaction = x[...,2:] - x[...,:2].sum(-1,keepdims=True)
    physical = y[:,2]-y[:,0]-y[:,1]
    return dict(single=(e[...,:2]<=15).mean((-1,-2))*100,
                joint=((e[...,2:]<=15).all(-1)&(d<=15)).mean(-1)*100,
                order_hit=(e[...,2:]<=15).mean((-1,-2))*100,
                both_hit=(e[...,2:]<=15).all(-1).mean(-1)*100,
                first_mae=e[...,:2].mean((-1,-2)),end_mae=e[...,2:].mean((-1,-2)),
                interaction_mae=abs(interaction-physical[:,None,None]).mean((-1,-2)),
                order_gap=d.mean(-1))


def boot_weights(c):
    rng = np.random.default_rng(20261221)
    n = 10000
    by_block = np.zeros((n,len(c)))
    for k in range(3):
        ids = np.flatnonzero(c==k)
        by_block[:,ids] = rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=n)/(3*len(ids))
    by_seed = rng.multinomial(5,np.ones(5)/5,size=n)/5
    return by_block,by_seed


def summarize(x,c,route):
    b,s = boot_weights(c)
    groups = [x[...,c==k].mean(-1) for k in range(3)]
    result = np.mean(groups,axis=0)
    contrasts = []
    for i,size in enumerate(SIZES):
        for j,name in enumerate(NAMES):
            for m,ref in [('E','A'),('E','F'),('E','G'),('B','A'),('C','A'),('D','A')]:
                left,right = MODES.index(m), MODES.index(ref)
                gap = x[i,:,j,left]-x[i,:,j,right]
                sample = ((b@gap.T)*s).sum(1)
                lo,hi = np.quantile(sample,[.025,.975])
                dif = result[i,:,j,left]-result[i,:,j,right]
                contrasts.append(dict(route=route,blocks=size*3,input=name,contrast=m+'-'+ref,
                                      gain=dif.mean(),lower=lo,upper=hi,positive_seeds=int((dif>0).sum())))
    return contrasts


def score():
    TABLES.mkdir(parents=True,exist_ok=True)
    execution = read_json(OUT/"execution.json")
    for f,h in execution["files"].items():
        assert sha256(OUT/f)==h
    shutil.copyfile(OUT/"execution.json",RUN/"execution.json")
    forecast,counts,losses = [],[],[]
    for size in SIZES:
        with np.load(OUT/f"pred_{size}.npz") as saved:
            forecast.append(saved["pred"])
            counts.append(saved["counts"])
            losses.append(saved["loss"][-1].reshape(5,3,7,2))
    predictions = np.stack(forecast).astype(float)
    assert np.isfinite(predictions).all()
    # Compact physical predictions only, no embeddings, PCM or network weights.
    np.savez_compressed(RUN/"forecasts.npz",predictions=predictions.astype("float32"),
                        seen=truth(0)[0],held=truth(1)[0],category=truth(0)[1])
    summary,individual,comparisons = [],[],[]
    diagnostics = []
    for route,label in enumerate(["seen","held"]):
        y,c = truth(route)
        ok = np.isfinite(y).all(1)
        data = metrics(predictions[:,:,:,:,route],y)
        c = c[ok]
        print(label,np.bincount(c))
        data = {k:v[...,ok] for k,v in data.items()}
        comparisons.extend(summarize(data["joint"],c,label))
        for key in ["order_hit","both_hit","end_mae","interaction_mae"]:
            diagnostics.extend(dict(metric=key,**r) for r in summarize(data[key],c,label)
                               if r["contrast"]=="E-A")
        stats = {k:np.mean([v[...,c==g].mean(-1) for g in range(3)],axis=0) for k,v in data.items()}
        for i,size in enumerate(SIZES):
            for j,name in enumerate(NAMES):
                for m,mode in enumerate(MODES):
                    fields = dict(route=label,blocks=size*3,input=name,mode=mode,n=len(c))
                    summary.append(dict(**fields,**{k:v[i,:,j,m].mean() for k,v in stats.items()}))
                    for a,seed in enumerate(SEEDS):
                        individual.append(dict(**fields,seed=seed,training_rows=counts[i][a],
                            final_batch_step=losses[i][a,j,m,0],final_batch_penalty=losses[i][a,j,m,1],
                            **{k:v[i,a,j,m] for k,v in stats.items()}))
    table("diagnostics.csv",diagnostics)
    table("summary.csv",summary)
    table("by_seed.csv",individual)
    table("comparisons.csv",comparisons)
    for row in comparisons:
        if row["route"]=="held" and row["blocks"]==216 and row["contrast"].startswith("E"):
            print(row["input"],row["contrast"],*(round(row[k],2) for k in ("gain","lower","upper","positive_seeds")))


if __name__=="__main__":
    score()
