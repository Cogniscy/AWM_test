"""Identify pools in which every vertex of the binary intervention tree is separated."""
import numpy as np
from path5_panel import ENCODERS, arrays, PLACES, TREE, RUN, CFG, save_json, table
from jd2_mfcc_voicing import Mfcc


def gaps(x):
    # Compare every node to all others in a matched block, at either noise.
    # Touching balls still count as ambiguous.
    z = x.astype(float).reshape(len(x),2,14,-1)
    a,b = np.triu_indices(14,1)
    distances = np.stack([np.linalg.norm(z[:,i,a]-z[:,j,b],axis=-1) for i in range(2) for j in range(2)])
    return distances.min(0),a,b

def phonetics(stage):
    # Same low-band criterion as in the JD2 voicing pilot, checked before release.
    x = arrays(stage).astype(float)/32768
    meter = Mfcc(48000,CFG["mfcc"])
    centers = 48*np.array([115,125,135])
    rows = []
    for p,label in enumerate(PLACES):
        for origin,changed in [("R","V"),("R","VI"),("R","VU")]:
            def level(node):
                wav = x[:,:,p,TREE.index(node)]
                return np.array([meter.feature(z,centers)[1] for z in wav.reshape(-1,14400)]).reshape(len(x),2)
            effect = level(changed)-level(origin)
            rows.append(dict(stage=stage,start=label,node=changed,n=len(x),
                        positive=int((effect>3).all(1).sum()),median_db=np.median(effect)))
    return rows


def geometry(stage,key,tau=None):
    x = arrays(stage,key).astype(float)
    repeat = np.linalg.norm(x[:,0]-x[:,1],axis=-1)
    if tau is None:
        tau = float(np.quantile(repeat,.9))
    gap,a,b = gaps(x)
    ratio = gap/tau
    good = ratio>2
    roots = (a%7==0)&(b%7==0)
    prefix = np.isin(a%7,[1,2])&np.isin(b%7,[1,2])
    ends = (a%7>=3)&(b%7>=3)
    path = ends&(a%7==b%7)
    each = np.stack([good[:,(a==i)|(b==i)].all(1) for i in range(14)],1)
    flags = good.all(1)
    assert np.array_equal(flags,each.all(1))
    row = dict(stage=stage,encoder=key,n=len(x),tau=tau,repeat_p90=np.quantile(repeat,.9),
               roots=good[:,roots].all(1).sum(),first=good[:,prefix].all(1).sum(),
               fixed_path=good[:,path].all(1).sum(),leaves=good[:,ends].all(1).sum(),
               complete=flags.sum(),minimum=ratio.min(),p50_minimum=np.median(ratio.min(1)))
    return row,flags,ratio


if __name__=="__main__":
    assert not (RUN/"thresholds.json").exists()
    limits,rows = {},[]
    for key in ENCODERS:
        for stage in ("dev","cal"):
            r,_,_ = geometry(stage,key)
            print(r)
            rows.append(r)
        limits[key] = dict(tau=r["tau"],eligible=bool(r["complete"]>=.75*r["n"]))
    table("calibration",rows)
    save_json(RUN/"thresholds.json",limits)
    print(phonetics("cal"))
