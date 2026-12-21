"""Calibrate only the main vertices. The dose pairs are outside the 14-node graph."""
import numpy as np
from path5_cal import gaps
from move6_panel import RUN, WORK, ENCODERS, AXES, PERCENT, arrays, table, save_json, read


def graph(x,tau=None):
    v = x[:,:,:,:7].astype(float)
    repeat = np.linalg.norm(v[:,0]-v[:,1],axis=-1)
    if tau is None:
        tau = float(np.quantile(repeat,.9))
    gap,i,j = gaps(v)
    ratio = gap/tau
    good = ratio>2
    roots = (i%7==0)&(j%7==0)
    prefix = np.isin(i%7,[1,2])&np.isin(j%7,[1,2])
    ends = (i%7>=3)&(j%7>=3)
    path = ends&(i%7==j%7)
    mask = good.all(1)
    row = dict(n=len(x),tau=tau,p90=np.quantile(repeat,.9),roots=good[:,roots].all(1).sum(),
           first=good[:,prefix].all(1).sum(),fixed_path=good[:,path].all(1).sum(),
           leaves=good[:,ends].all(1).sum(),complete=mask.sum(),minimum=ratio.min(),
           p50_minimum=np.median(ratio.min(1)))
    return row,mask,ratio


def blocks(stage):
    return read(WORK/f"{stage}.json")["blocks"]


def commands(stage):
    return np.array([b["moves"] for b in blocks(stage)])/PERCENT


def audit():
    seeds,roots = set(),set()
    for stage in ("dev","cal","train","source"):
        for b in blocks(stage):
            for seed in b["noises"]:
                assert seed not in seeds
                seeds.add(seed)
            for pose in b["roots"]:
                assert tuple(pose) not in roots
                roots.add(tuple(pose))
        c = commands(stage)
        assert np.all((c!=0).sum(-1)==1) and not (c[:,0]*c[:,1]).any()
        if stage=="train":
            assert (c[:,:,2]!=0).any(1).all()
            assert np.all((c.max(2)<.94)|(c.max(2)>1.06))
        if stage in ("source","cal"):
            assert np.all((c.max(2)>=.94)&(c.max(2)<=1.06))
            assert ((c[:,:,2]==0).all(1)).sum()*3==len(c)
    print("Distinct roots and noise seeds",len(roots),len(seeds))


if __name__=="__main__":
    assert not (RUN/"thresholds.json").exists()
    rows,thresholds = [],{}
    for key in ENCODERS:
        for stage in ("dev","cal"):
            row,mask,ratio = graph(arrays(stage,key))
            rows.append(dict(encoder=key,split=stage,**row))
        thresholds[key] = dict(tau=row["tau"],eligible=bool(mask.mean()>=.75))
    table("calibration",rows)
    save_json(RUN/"thresholds.json",thresholds)
