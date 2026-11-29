"""Diagnose whether explicitly adding local action responses helps SSL rollouts."""

import argparse
from pathlib import Path

import numpy as np

from h4_atomic_forecast import (
    checked, feature_data, labels, model_step, parse_doses, per_route, project, residual_parameters,
    ridge, substitution, taylor_step, training_pairs, validation_mae,
)
from h4_atomic_panel import CACHE, CONFIG, read_json, read_protocol
from research_common import ROOT, save_json, sha256
from score_h4_atomic import ClusterIntervals, bounds_floor, per_route_metrics, table, truth_matrix

BASE = ROOT/"configs/h4_atomic_intervention_confirmatory_v1.json"
RUN = ROOT/"experiments/runs/2026-11-29_h4-ssl-explicit-response"
PRIOR = ROOT/"experiments/runs/2026-11-29_h4-atomic-composition"
ENCODERS = ("contentvec", "hubert")
VARIANTS = {"response":("reaction",), **{f"{m}_logic":(m,"reaction") for m in ENCODERS}}


def read_weights(path, meta):
    if sha256(path) != read_json(meta)["sha256"]:
        raise ValueError("Frozen operator fingerprint changed")
    with np.load(path) as data:
        return dict(data)


def projected(fields, weights, key):
    return project(fields[key], weights[f"{key}.center"], weights[f"{key}.project"])


def fit(cfg, cache, output):
    original = cache/"weights"
    original_fit = read_json(original/"all.json")
    original_lock = read_json(PRIOR/"results/frozen_predictions.json")
    if original_fit["sha256"] != original_lock["weights_sha256"]:
        raise ValueError("Original heads differ from the archived result")
    weights = read_weights(original/"all.npz", original/"all.json")
    training, development = [feature_data(cache/part, "targets", True) for part in ("train","dev")]
    labels_train, labels_dev = [labels(cfg,cache/part) for part in ("train","dev")]
    raw_train, fields_train = training
    raw_dev, fields_dev = development
    doses, dev_doses = map(parse_doses, (raw_train,raw_dev))
    states = {}
    for name, keys in VARIANTS.items():
        x = np.concatenate([projected(fields_train,weights,k) for k in keys], axis=-1)
        b = np.concatenate([projected(fields_dev,weights,k) for k in keys], axis=-1)
        states[name] = {"ridge": [], "residual": []}
        for axis in range(2):
            features, answers = training_pairs(x,raw_train["f2"],labels_train,doses,axis,True)
            grid = []
            for penalty in cfg["ridge_penalties"]:
                weight = ridge(features,answers,penalty)
                risk = validation_mae(b,raw_dev["f2"],labels_dev,dev_doses,axis,True,weight)
                grid.append((risk,-penalty,weight))
            risk, penalty, weight = min(grid,key=lambda choice:choice[:2])
            weights[f"{name}.{axis}"] = weight
            states[name]["ridge"].append(dict(mae_hz=risk,alpha=-penalty,n=len(features),size=weight.size))
            if name=="response":
                continue
            residual_grid = []
            for width in cfg["residual_widths"]:
                for seed in cfg["residual_seeds"]:
                    par = residual_parameters(features,answers,weight,width,seed,cfg)
                    risk = validation_mae(b,raw_dev["f2"],labels_dev,dev_doses,axis,True,weight,par)
                    residual_grid.append((risk,width,seed,par))
            risk, width, seed, par = min(residual_grid,key=lambda choice:choice[:3])
            prefix = f"{name}_residual.{axis}"
            weights[prefix] = weight
            for j,array in enumerate(par):
                weights[f"{prefix}.{j}"] = array
            states[name]["residual"].append(dict(mae_hz=risk,width=width,seed=seed,n=len(features),
                                                  size=weight.size+sum(a.size for a in par)))
    origin = doses.index((0,0))
    reaction = fields_train["reaction"][:,origin,0]
    weights["typical_reaction"] = np.stack([
        np.nanmean(reaction[np.argmax(labels_train[:,0],axis=-1)==c],axis=0)
        for c in range(len(cfg["categories"]))
    ])
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/"weights.npz", **weights)
    save_json(output/"weights.json", dict(models=states,sha256=sha256(output/"weights.npz"),
              original=original_fit["sha256"], fit_panels={
                  part:sha256(cache/part/"targets.npz") for part in ("train","dev")
              }))


def kept_probe_or_base(candidate, baseline):
    usable = np.isfinite(candidate).all(axis=(2,3),keepdims=True)
    return np.where(usable,candidate,baseline)


def forecast(cfg, cache, output):
    folder = cache/"test"
    lock = read_json(PRIOR/"results/frozen_predictions.json")
    for name,digest in lock["files"].items():
        if sha256(folder/name)!=digest:
            raise ValueError(f"Original forecast input changed: {name}")
    weights = read_weights(output/"weights.npz",output/"weights.json")
    _, fields = feature_data(folder,"sources",True)
    label = labels(cfg,folder)
    src = read_json(folder/"sources.json")
    donors = substitution(src["blocks"],len(label))
    reactions = fields["reaction"]
    typical = weights["typical_reaction"][np.argmax(label,axis=-1)]
    with np.load(folder/"predictions.npz") as old:
        predictions = {k:old[k] for k in (*ENCODERS,*(f"{m}_residual" for m in ENCODERS),
                                         "acoustic_logic_fallback","zero")}

    def learned(model,state):
        return np.stack([per_route(state,label,r,lambda x,c,a,d:model_step(weights,model,x,c,a,d))
                         for r in cfg["routes"]],axis=2)

    predictions["response"] = learned("response",projected(fields,weights,"reaction"))
    predictions["response_fallback"] = kept_probe_or_base(predictions["response"],predictions["zero"])
    for name in ENCODERS:
        base = projected(fields,weights,name)
        model = f"{name}_logic"
        for suffix in ("","_residual"):
            head = model+suffix
            pred = learned(head,np.concatenate((base,projected(fields,weights,"reaction")),axis=-1))
            predictions[head] = pred
            predictions[head+"_fallback"] = kept_probe_or_base(pred,predictions[name+suffix])
        for suffix,rates in (("_swap",reactions[donors]),("_typical",typical)):
            state = np.concatenate((base,projected({"reaction":rates},weights,"reaction")),axis=-1)
            pred = learned(model,state)
            # Keep the same eligibility for the typical-probe comparison.
            pred = np.where(np.isfinite(predictions[model]),pred,np.nan)
            predictions[model+suffix] = pred
            predictions[model+suffix+"_fallback"] = kept_probe_or_base(pred,predictions[name])
        state = np.concatenate((base,reactions),axis=-1)
        width = base.shape[-1]

        def explicit_step(x,c,a,d):
            physical = x[...,width:]
            virtual = np.concatenate((x[...,:width],projected({"reaction":physical},weights,"reaction")),axis=-1)
            f2,next_x = model_step(weights,model,virtual,c,a,d)
            _,next_reaction = taylor_step("local_full",physical,c,a,d)
            return f2,np.concatenate((next_x[...,:width],next_reaction),axis=-1)

        pred = np.stack([per_route(state,label,r,explicit_step) for r in cfg["routes"]],axis=2)
        predictions[model+"_explicit"] = pred
        predictions[model+"_explicit_fallback"] = kept_probe_or_base(pred,predictions[name])
    np.savez_compressed(output/"predictions.npz",**predictions)
    save_json(output/"predictions.json",dict(sha256=sha256(output/"predictions.npz"),
              sources=sha256(folder/"sources.npz"),source_ssl=sha256(folder/"sources_ssl.npz"),
              weights=sha256(output/"weights.npz"), original_panel="previously_opened_diagnostic"))


def score(cfg, cache, output, run):
    prediction = read_json(output/"predictions.json")
    if sha256(output/"predictions.npz")!=prediction["sha256"]:
        raise ValueError("Forecast archive changed")
    folder = cache/"test"
    src = read_json(folder/"sources.json")
    original = read_json(PRIOR/"results/panel.json")
    if sha256(folder/"targets.npz") != original["qa_targets_sha256"]:
        raise ValueError("Targets differ from the archived experiment")
    truth = checked(folder,"targets")
    with np.load(output/"predictions.npz") as data:
        pred = dict(data)
    comparisons, summaries, pair_counts = [], [], []
    for i,route in enumerate(cfg["routes"]):
        units, errors = per_route_metrics(cfg,i,src["records"],src["blocks"],truth_matrix(truth,route),pred,{})
        summaries.extend(dict(route=route["name"],**row) for row in errors)
        for name, key in units:
            if key in ("tcy","lp","composition","both_steps","interaction","rank_tcy","rank_composition"):
                comparisons.append((route["name"],name,key,"",units[name,key],(0,1)))
        for name in ENCODERS:
            for method,control in (
                (f"{name}_logic_fallback",name),
                (f"{name}_logic_residual_fallback",f"{name}_residual"),
                (f"{name}_logic_fallback","acoustic_logic_fallback"),
                (f"{name}_logic", "response"),
                (f"{name}_logic_fallback",f"{name}_logic_typical_fallback"),
                (f"{name}_logic_explicit_fallback",f"{name}_logic_fallback"),
                (f"{name}_logic",f"{name}_logic_swap"),
            ):
                for key in ("composition","both_steps","interaction","rank_tcy","rank_composition"):
                    gain = units[method,key]-units[control,key]
                    comparisons.append((route["name"],method,key,control,gain,(-1,1)))
        for key in ("rank_tcy","rank_composition"):
            pair_counts.append(dict(route=route["name"],metric=key,blocks=int(np.isfinite(units["contentvec",key]).sum())))
    family = max(762,len(comparisons))
    bounds = ClusterIntervals(src["blocks"],cfg,family)
    interaction = ClusterIntervals(src["blocks"],{**cfg,"categories":cfg["interaction_categories"]},family)
    rows = []
    for route,name,key,control,unit,endpoints in comparisons:
        result = (interaction if key=="interaction" else bounds).summarize(
            unit,bounds_floor(cfg,key,control),endpoints)
        if key in ("tcy","lp","composition","both_steps"):
            n = np.fromstring(result["by_category"],dtype=int,sep="/")
            if np.min(n/[len(x) for x in bounds.subsets])<cfg["min_reference_coverage"]:
                result["decision"] = "insufficient_coverage"
        rows.append(dict(route=route,model=name,metric=key,control=control,**result))
    table(run/"tables/intervals.csv",rows)
    table(run/"tables/errors_hz.csv",summaries)
    table(run/"tables/matched_coverage.csv",pair_counts)
    save_json(run/"results/diagnostic.json",dict(phase="retrospective",comparisons=len(rows),
              bootstrap_family_floor=family,predictions=prediction,train_weights=read_json(output/"weights.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","predict","score"))
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--cache",type=Path,default=CACHE)
    args=p.parse_args()
    output = args.cache/"ssl-explicit-response"
    if args.phase=="fit":
        fit(read_json(CONFIG),args.cache,output)
    elif args.phase=="predict":
        forecast(read_protocol(BASE),args.cache,output)
    else:
        score(read_protocol(BASE),args.cache,output,args.run)
