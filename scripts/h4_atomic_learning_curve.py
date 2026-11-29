"""Compare source representations at nested open training sizes."""

import argparse
from pathlib import Path

import numpy as np

from h4_atomic_forecast import (CONTROL, SSL, feature_data, labels, parse_doses, project, ridge, stack,
                                training_pairs, transform, validation_mae)
from h4_atomic_panel import CACHE, CONFIG, ORIGIN, read_json
from score_h4_atomic import table

METHODS = ("acoustic","articulation","acoustic_logic","contentvec","hubert",
           "acoustic_contentvec","acoustic_hubert")


def display_curve(cache, target):
    cfg = read_json(CONFIG)
    weights = read_json(cache/"weights/all.json")["models"]
    train,tfields = feature_data(cache/"train","targets",True)
    dev,dfields = feature_data(cache/"dev","targets",True)
    lt,ld = [labels(cfg,cache/split) for split in ("train","dev")]
    train_dose,dev_dose = map(parse_doses,(train,dev))
    ix = train_dose.index(ORIGIN)
    src = read_json(cache/"train/sources.json")
    rng = np.random.default_rng(291990)
    groups = {c:rng.permutation([b["block"] for b in src["blocks"] if b["category"]==c])
              for c in cfg["categories"]}
    variants = {**CONTROL,**SSL}
    results = []
    for fraction in (.25,.5,1.):
        held = {c:set(index[:round(len(index)*fraction)]) for c,index in groups.items()}
        ids = np.array([r["block"] in held[r["category"]] for r in src["records"]])
        fit_features, eval_features = {}, {}
        for key in sorted({k for m in METHODS for k in variants[m]}):
            mu,w = transform(tfields[key][ids,ix],cfg["feature_dimensions"])
            fit_features[key] = project(tfields[key][ids],mu,w)
            eval_features[key] = project(dfields[key],mu,w)
        for name in METHODS:
            x = stack(variants[name],fit_features,train["acoustic"][ids].shape[:-1])
            z = stack(variants[name],eval_features,dev["acoustic"].shape[:-1])
            for axis,action in enumerate(cfg["actions"]):
                f2 = train["f2"][ids]
                data,y = training_pairs(x,f2,lt[ids],train_dose,axis,True)
                penalty = weights[name][axis]["alpha"]
                fit = ridge(data,y,penalty)
                risk = validation_mae(z,dev["f2"],ld,dev_dose,axis,True,fit)
                results.append(dict(model=name,action=action,training_fraction=fraction,
                                    independent_blocks=sum(map(len,held.values())),source_geometries=int(ids.sum()),
                                    atomic_wave_pairs=len(data),penalty=penalty,dev_mae_hz=risk))
    table(target,results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--cache",type=Path,default=CACHE)
    args=p.parse_args()
    display_curve(args.cache,args.output)
