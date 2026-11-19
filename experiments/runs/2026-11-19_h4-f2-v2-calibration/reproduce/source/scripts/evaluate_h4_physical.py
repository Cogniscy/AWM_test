"""Check independent physical instruments and score frozen, terminal-only predictors."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from build_formal_b1_design import load_json
from calibrate_vtl_observer import encode
from h4_action_specificity import panel_grid
from h4_band_contrasts import EDGES, predict as predict_band
from h4_resonance import physical_panel, predict_f2
from hubert_hidden_observer import band_powers, RUNS
from phoneme_embeddings.compositional import SharedPredictor
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv
from train_hubert_hidden_steps import rollout

CAPACITY = RUNS/"2026-11-19_hubert-capacity"
FLAGS = {"TCY": (0,1,0), "LP+TCY": (1,1,0)}
ROUTES = {"TCY":[1], "LP-TCY":[0,1], "TCY-LP":[1,0]}


def cache(run, audio, external):
    states = load_json(run/"results/states.json")
    model = load_json(CAPACITY/"models.json")[0]
    file = ROOT/model["relative_path"]
    assert sha256(file)==model["weights_sha256"]
    assert load_json(run/"results/summary.json")["shuffled_pcm_exact"]==len(states)
    external.parent.mkdir(parents=True,exist_ok=True)
    z = encode(states,audio,file,"cuda")
    assert np.isfinite(z).all()
    np.savez(external,ids=[s["id"] for s in states],z=z)
    save_json(run/"results/encoded.json",dict(sha256=sha256(external),encoder=model,
              external=external.relative_to(ROOT).as_posix() if external.is_absolute() else external.as_posix()))


def instruments(config):
    result={}
    for name,meta in config["instruments"].items():
        path=ROOT/meta["path"]
        assert sha256(path)==meta["sha256"], path
        if meta.get("revision")=="cross_noise_f2_v2":
            from h4_f2_transfer import predict_f2_v2
            result[name]=lambda z,p=path: predict_f2_v2(z,p)
        elif name=="resonance_hz":
            with np.load(path) as data:
                weights={k:data[k].copy() for k in data.files}
            result[name]=lambda z,p=weights: predict_f2(z,p)
        else:
            result[name]=lambda z,p=path: predict_band(z,p)
    return result


def assess(args):
    run=args.run
    protocol=load_json(args.protocol)
    cfg=load_json(run/"config.json")
    assert cfg["protocol_sha256"]==sha256(args.panel_config)
    assert sha256(args.embeddings)==load_json(run/"results/encoded.json")["sha256"]
    states,idx,keys,z=panel_grid(run,args.embeddings)
    expected={(b["base"],n) for b in load_json(run/"results/bases.json") for n in cfg["noise_held"]}
    assert expected==set(keys)
    src=np.array([idx[b,n,(0,0,0)] for b,n in keys])
    q={tuple(states[i]["q"]) for i in src}
    assert len(q)*2==len(keys)
    for prior in protocol["excluded_panels"]:
        p=ROOT/prior
        if p.resolve()==run.resolve():
            continue
        earlier=load_json(p/"results/bases.json")
        assert q.isdisjoint(tuple(s["q"]) for s in earlier)
        old_design=load_json(p/"config.json")
        assert set(cfg["noise_held"]).isdisjoint(old_design["noise_train"]+old_design["noise_held"])
    oracle={"resonance_hz":physical_panel(states,load_json(run/"results/summary.json"))}
    if {"lp_db","tcy_db"} & protocol["instruments"].keys():
        powers=band_powers(states,args.audio,EDGES)
        oracle.update(lp_db=powers[:,2]-powers[:,4],tcy_db=powers[:,0]-powers[:,1])
    h=instruments(protocol)
    observed={m:fn(z) for m,fn in h.items()}
    cats=np.array([states[i]["category"] for i in src])
    audit, contrasts, passed = [],[],{}
    for crit in protocol["qualifications"]:
        m,edge,scope=crit["metric"],crit["edge"],crit["stratum"]
        mask=np.isin(cats,list("aiu" if scope=="all" else scope))
        dst=np.array([idx[b,n,FLAGS[edge]] for b,n in keys])
        truth=(oracle[m][dst]-oracle[m][src])[mask]
        est=(observed[m][dst]-observed[m][src])[mask]
        err=np.abs(est-truth)
        medians={c:float(np.median(abs(truth[cats[mask]==c]))) for c in sorted(set(cats[mask]))}
        p90=float(np.quantile(err,.9))
        n=len(truth)
        assert n==cfg["bases_per_category"]*len(medians)*len(cfg["noise_held"])
        ok=p90<=crit["tau"] and min(medians.values())>=crit["min_effect"]
        passed[crit["id"]]=bool(ok)
        audit.append(dict(metric=m,edge=edge,stratum=scope,n=n,p90=p90,tau=crit["tau"],
                          min_effect=min(medians.values()),min_required=crit["min_effect"],qualified=bool(ok),
                          **{f"median_{c}":medians.get(c) for c in "aiu"}))
        contrasts.extend(dict(metric=m,edge=edge,stratum=scope,base=b,noise=noise,category=c,truth=y,estimate=v)
                         for (b,noise),c,y,v in zip([k for k,keep in zip(keys,mask) if keep],cats[mask],truth,est))
    write_csv(run/"tables/instrument.csv",audit)
    write_csv(run/"tables/true_contrasts.csv",contrasts)
    save_json(run/"results/instrument.json",dict(qualifications=passed))
    family_models=load_json(CAPACITY/"models.json")
    ids={family_models[0]["id"]}
    if protocol.get("specificity_on_calibration",True):
        ids.update(("variable-128-17-native","no_action-128-17-native"))
    models=family_models.copy() if args.calibration else [item for item in family_models if item["id"] in ids]
    for name,item in protocol["instruments"].items():
        models.append(dict(id=name, revision=item.get("revision",args.protocol.name), relative_path=item["path"],
                           weights_sha256=item["sha256"]))
    save_json(run/"models.json",models)
    sources=[run/"results/states.json",args.panel_config,args.protocol,CAPACITY/"models.json"]
    if args.calibration:
        sources.append(args.calibration)
    save_json(run/"data.json",[dict(id=p.as_posix(),sha256=sha256(p)) for p in sources])
    if args.calibration is None:
        return
    before=load_json(args.calibration)["qualifications"]
    joint={k:v and before[k] for k,v in passed.items()}
    save_json(run/"results/joint_qualification.json",dict(qualifications=joint))
    family=protocol["family_audit"]
    meta={m["id"]:m for m in load_json(CAPACITY/"models.json")}
    x=torch.from_numpy(z[src].copy())
    torch.set_num_threads(2)
    reqs=family["requirements"]
    fields=["model","metric","route","base","category","noise","truth","pred","unit_norm_pred"]
    with (run/"tables/acoustic_predictions.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        for model_id in family["models"]:
            mode,width,seed,_=model_id.split("-")
            path=ROOT/meta[model_id]["relative_path"]
            assert sha256(path)==meta[model_id]["weights_sha256"]
            net=SharedPredictor(256,3,width=int(width),depth=1,conditional=mode!="no_action")
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            net.eval()
            for route in ROUTES:
                available=[r for r in reqs if r["route"]==route and joint[r["qualification_id"]]]
                if not available:
                    continue
                endpoint=rollout(net,x,ROUTES[route]).numpy()
                norm=np.linalg.norm(endpoint,axis=1,keepdims=True)
                assert np.min(norm)>0
                edge="TCY" if route=="TCY" else "LP+TCY"
                dst=[idx[b,n,FLAGS[edge]] for b,n in keys]
                for rule in available:
                    m=rule["metric"]
                    pred=h[m](endpoint)-observed[m][src]
                    alternative=h[m](endpoint/norm)-observed[m][src]
                    truth=oracle[m][dst]-oracle[m][src]
                    for i,(b,n) in enumerate(keys):
                        if cats[i] in rule["categories"]:
                            writer.writerow(dict(model=model_id,metric=m,route=route,base=b,category=cats[i],
                                                 noise=n,truth=truth[i],pred=pred[i],unit_norm_pred=alternative[i]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["encode","measure"])
    for name in ("run","audio","embeddings"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("protocol","panel-config","calibration"):
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if args.phase=="encode":
        cache(args.run,args.audio,args.embeddings)
    else:
        assess(args)
