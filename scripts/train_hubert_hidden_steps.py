"""Terminal-only hidden-action validation on real held HuBERT-Soft embeddings."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from hubert_hidden_observer import OLD, OBS, RUNS, LOCAL, PROTOCOL, cached
from research_common import ROOT, save_json, sha256
from build_formal_b1_design import load_json
from sweep_vtl_tcy import write_csv
from phoneme_embeddings.compositional import SharedPredictor

TRAIN = ((0,0,1),(1,0,1),(0,1,1))
HELD = {"LP":(1,0,0), "TCY":(0,1,0), "LP-TCY":(1,1,0), "TCY-LP":(1,1,0)}
ROUTES = {"LP":[0], "TCY":[1], "LP-TCY":[0,1], "TCY-LP":[1,0]}


def panel(run, flags):
    states, z = cached(run)
    return panel_vectors(states, z, flags)


def panel_vectors(states, z, flags):
    idx = {(r["base"],r["noise_seed"],tuple(r["flags"])):i for i,r in enumerate(states)}
    keys = sorted((b,n) for b,n,f in idx if f==(0,0,0))
    assert len(idx)==len(states) and len(keys)==len(set(keys))
    take = lambda f: [idx[b,n,f] for b,n in keys]
    sources = [states[i] for i in take((0,0,0))]
    idxs = {f:take(f) for f in set(flags)}
    return dict(z=torch.tensor(z[take((0,0,0))]), sources=sources,
                targets={f:torch.tensor(z[ix]) for f,ix in idxs.items()},
                target_ids={f:[states[i]["id"] for i in ix] for f,ix in idxs.items()},
                cat=torch.tensor(["aiu".index(s["category"]) for s in sources]))


def prototype_inputs(panel_data, train):
    x = train["z"]
    cat_means = torch.stack([x[train["cat"]==j].mean(0) for j in range(3)])
    return {"native":panel_data["z"], "category":cat_means[panel_data["cat"]],
            "action_only":x.mean(0).expand_as(panel_data["z"])}


def fit(train,cfg,width,mode,seed,source):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SharedPredictor(train["z"].shape[1],3,width=width,depth=1,conditional=mode!="no_action")
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg["lr"])
    inputs = prototype_inputs(train,train)[source]
    targets = torch.stack([train["targets"][f] for f in TRAIN])
    for _ in range(cfg["updates"]):
        idx = torch.from_numpy(rng.integers(len(inputs),size=cfg["batch"]))
        target = torch.from_numpy(rng.integers(3,size=cfg["batch"]))
        flip = torch.from_numpy(rng.random(cfg["batch"]) < .5)
        first = torch.tensor([2,0,1])[target]
        second = torch.full_like(first,2)
        if mode=="variable":
            first,second = torch.where(flip,second,first),torch.where(flip,first,second)
        step = model.step(inputs[idx],first)
        end = torch.where((target==0)[:,None],step, model.step(step,second))
        loss = (end-targets[target,idx]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def donor_indices(test):
    pools = {}
    sources = test["sources"]
    for i,s in enumerate(sources):
        pools.setdefault((s["category"],s["noise_seed"]),[]).append(i)
    idx = np.empty(len(sources),int)
    for pool in pools.values():
        assert len(pool)==18
        idx[pool]=np.roll(pool,-1)
    assert all(sources[i]["base"]!=sources[j]["base"] for i,j in enumerate(idx))
    return idx


@torch.no_grad()
def rollout(model,x,actions):
    seq = torch.tensor(actions).expand(len(x),-1)
    return model(x,seq)


def evaluate(model,train,test,source,settings,keep_pairs):
    inputs = prototype_inputs(test,train)
    x = inputs[source]
    donor = donor_indices(test)
    rows,summary = [],[]
    for name,flags in HELD.items():
        route = ROUTES[name]
        output = rollout(model,x,route)
        primary = "native" if source=="native" else "trained_"+source
        outputs = {primary:output}
        if source=="native":
            outputs.update(substitution=rollout(model,x[donor],route),
                           category=rollout(model,inputs["category"],route),
                           action_only=rollout(model,inputs["action_only"],route),
                           identity=x, wrong_action=rollout(model,x,[1-route[0],*route[1:]]))
            if len(route)==2:
                delta=(output-rollout(model,x,route[::-1])).square().mean().item()
            else:
                delta=None
        else:
            delta=None
        for control,prediction in outputs.items():
            err=(prediction-test["targets"][flags]).square().mean(dim=1).numpy()
            summary.append(dict(**settings,route=name,input=control,mse=float(err.mean()),
                                median=float(np.median(err)),p90=float(np.quantile(err,.9)),
                                order_mse=delta if control=="native" else None))
            if keep_pairs or control=="native":
                rows.extend(dict(**settings,route=name,input=control,source=s["id"],target=t,mse=e,
                                 donor=test["sources"][donor[i]]["id"] if control=="substitution" else "")
                            for i,(s,t,e) in enumerate(zip(test["sources"],test["target_ids"][flags],err)))
    return summary,rows

def main(stage):
    cfg=load_json(PROTOCOL)
    gate=load_json(OBS/"results/observer_gate.json")
    if gate["all_qualified"] or any(v["qualified"] for v in gate["edges"].values()):
        raise ValueError("This MSE diagnostic applies only to the unqualified measurement panel")
    run=RUNS/("2026-11-19_hubert-"+stage)
    out=LOCAL/("hubert-hidden-"+stage)
    train=panel(OLD,TRAIN)
    test=panel(OBS,HELD.values())
    assert set(TRAIN).isdisjoint(HELD.values())
    assert {tuple(s["q"]) for s in train["sources"]}.isdisjoint(tuple(s["q"]) for s in test["sources"])
    assert {s["noise_seed"] for s in train["sources"]}.isdisjoint(s["noise_seed"] for s in test["sources"])
    assert len(train["sources"])==120 and len(test["sources"])==108
    run.mkdir(parents=True,exist_ok=False)
    (run/"tables").mkdir()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    jobs = [(64,"variable",17,src) for src in ("native","category","action_only")]
    if stage=="capacity":
        jobs = [(*job,"native") for job in itertools.product(cfg["widths"],("no_action","fixed","variable"),cfg["train_seeds"])]
    metrics, errors = [],[]
    models = [load_json(OLD/"models.json")[0]]
    for width,mode,seed,source in jobs:
        model=fit(train,cfg,width,mode,seed,source)
        filename=out/f"{mode}-{width}-{seed}-{source}.pt"
        torch.save(model.state_dict(),filename)
        models.append(dict(id=filename.stem,revision="hidden steps v1",relative_path=filename.relative_to(ROOT).as_posix(),
                           weights_sha256=sha256(filename)))
        settings=dict(width=width,depth=1,mode=mode,seed=seed,trained_input=source,
                      parameters=sum(p.numel() for p in model.parameters()))
        summary,rows=evaluate(model,train,test,source,settings,stage=="rollout")
        metrics.extend(summary)
        errors.extend(rows)
        print(filename.stem,flush=True)
    write_csv(run/"tables/metrics.csv",metrics)
    write_csv(run/"tables/errors.csv",errors)
    write_csv(run/"tables/training_targets.csv",[
        dict(source=s["id"],target=t,flags="".join(map(str,f)))
        for f in TRAIN for s,t in zip(train["sources"],train["target_ids"][f])])
    save_json(run/"models.json",models)
    save_json(run/"data.json",load_json(OBS/"data.json"))
    save_json(run/"config.json",dict(protocol=cfg,protocol_sha256=sha256(PROTOCOL),device="cpu",depth=1))
    save_json(run/"results/design.json",dict(training_bases=30,validation_bases=54,train_pairs=360,
        held_pairs_per_route=108,train_masks=TRAIN,hidden_masks=HELD,fit_count=len(jobs),
        acoustically_qualified=False,validation_only=True, held_composition_orders=["LP,TCY","TCY,LP"],
        trained_variable_orders=["JA","LP,JA","JA,LP","TCY,JA","JA,TCY"],
        evaluated_lengths=[1,2], length_extrapolation=False))
    if stage=="capacity":
        import csv
        prior_path=RUNS/"2026-11-19_hubert-rollout/tables/metrics.csv"
        with prior_path.open(encoding="utf-8") as stream:
            prior={(r["route"],r["input"]):float(r["mse"]) for r in csv.DictReader(stream) if r["trained_input"]=="native"}
        replay=[r for r in metrics if (r["width"],r["mode"],r["seed"])==(64,"variable",17)]
        assert len(replay)==len(prior) and all(abs(r["mse"]-prior[r["route"],r["input"]])<1e-12 for r in replay)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["rollout","capacity"])
    main(parser.parse_args().stage)
