"""Audit assignment of distinct same-length predicted and physical endpoints.

All distances here concern frozen encoder vectors. One bootstrap cluster is a
source tract configuration with its complete set of registered noise repeats.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from build_formal_b1_design import load_json
from hubert_hidden_observer import ROOT, RUNS
from phoneme_embeddings.compositional import SharedPredictor
from research_common import save_json, sha256
from sweep_vtl_tcy import write_csv
from train_hubert_hidden_steps import TRAIN, rollout


CAPACITY = RUNS / "2026-11-19_hubert-capacity"
ROUTES = {"LP-TCY": (0, 1), "TCY-LP": (1, 0), "TCY-TCY": (1, 1), "LP-LP": (0, 0)}
FLAGS = {"LP-TCY": (1, 1, 0), "TCY-LP": (1, 1, 0), "TCY-TCY": (0, 2, 0), "LP-LP": (2, 0, 0)}
CONTRASTS = (
    ("primary", "LP-TCY", "TCY-TCY", "aiu"),
    ("order", "TCY-LP", "TCY-TCY", "aiu"),
    ("double_lp_mixed", "LP-LP", "LP-TCY", "ai"),
    ("double_lp_double_tcy", "LP-LP", "TCY-TCY", "ai"),
)


def paired_metrics(p_a, p_b, t_a, t_b):
    """Return metrics per base/noise before clustering; arguments are row matrices."""
    p_a, p_b, t_a, t_b = (np.asarray(x, dtype=np.float64) for x in (p_a, p_b, t_a, t_b))
    if p_a.ndim != 2 or any(x.shape != p_a.shape for x in (p_b, t_a, t_b)):
        raise ValueError("Expected four equally sized (pairs, coordinates) matrices")
    if not all(np.isfinite(x).all() for x in (p_a, p_b, t_a, t_b)):
        raise ValueError("Nonfinite prediction or endpoint")
    mse = lambda x: np.mean(x * x, axis=1)
    correct = (mse(p_a-t_a) + mse(p_b-t_b)) / 2
    crossed = (mse(p_a-t_b) + mse(p_b-t_a)) / 2
    # Use the dot product to preserve exact ties for identity and no-action.
    pred_delta, true_delta = p_a-p_b, t_a-t_b
    difference = (pred_delta*true_delta).mean(axis=1)
    np.testing.assert_allclose(difference, crossed-correct, atol=2e-14, rtol=1e-10)
    return {"mse_correct":correct, "mse_crossed":crossed, "assignment_gain":difference,
            "target_separation":mse(true_delta), "contrast_error":mse(pred_delta-true_delta),
            "assignment_accuracy":(np.sign(difference)+1)/2}


def panel_grid(panel, archive):
    states = load_json(panel/"results/states.json")
    bases = load_json(panel/"results/bases.json")
    config = load_json(panel/"config.json")
    with np.load(archive, allow_pickle=False) as data:
        id_key, vec_key = ("ids","z") if "ids" in data.files else ("state_ids","embeddings")
        ids, z = data[id_key].tolist(), data[vec_key].copy()
    by_id = {s["id"]:s for s in states}
    if len(by_id)!=len(states) or len(ids)!=len(set(ids)) or set(ids)!=set(by_id):
        raise ValueError("Expected one embedding for every registered physical state")
    if z.shape!=(len(ids),256) or not np.isfinite(z).all():
        raise ValueError("Expected 256 finite HuBERT-Soft coordinates for each state")
    np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,atol=1e-4,rtol=0)
    states = [by_id[i] for i in ids]
    indices = {(s["base"],int(s["noise_seed"]),tuple(s["flags"])):i for i,s in enumerate(states)}
    if len(indices)!=len(states):
        raise ValueError("Duplicate base/noise/endpoint in state manifest")
    noise = sorted(int(n) for n in config["noise_held"])
    if len(noise)!=2 or len(set(noise))!=2:
        raise ValueError("Expected two preregistered shared noise seeds")
    keys = sorted((b["base"],n) for b in bases for n in noise)
    if len(keys)!=len(set(keys)) or not keys:
        raise ValueError("Invalid base manifest")
    cols = [config["parameter_indices"][a] for a in ("LP","TCY","JA")]
    step = np.array([config["base_step"][a] for a in ("LP","TCY","JA")])
    for s in states:
        key = (s["base"],int(s["noise_seed"]),(0,0,0))
        source = states[indices[key]]
        dq = np.zeros(len(s["q"]))
        dq[cols] = step*np.array(s["flags"])
        np.testing.assert_allclose(np.subtract(s["q"],source["q"]),dq,atol=1e-12,rtol=0)
        if s["category"]!=source["category"]:
            raise ValueError("Mismatched source and endpoint category")
    return states, indices, keys, z


def frozen_predictions(x):
    manifest = load_json(CAPACITY/"models.json")
    models = {m["id"]:m for m in manifest}
    predictions = {"identity":{r:x.numpy() for r in ROUTES}}
    provenance = []
    for mode in ("variable","no_action"):
        model_id = f"{mode}-128-17-native"
        meta = models[model_id]
        file = ROOT/meta["relative_path"]
        if sha256(file)!=meta["weights_sha256"]:
            raise ValueError(f"Unexpected weights for {model_id}")
        model = SharedPredictor(256,3,width=128,depth=1,conditional=mode!="no_action")
        model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        model.eval()
        predictions[mode] = {r:rollout(model,x,route).numpy() for r,route in ROUTES.items()}
        provenance.append(meta)
    return predictions,provenance


def aggregate(rows, seed, replicates):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["contrast"],row["model"],row["category"],row["base"])].append(row)
    unit = []
    for (contrast,model,category,base), block in sorted(groups.items()):
        mean = lambda field: float(np.mean([r[field] for r in block]))
        separation = mean("target_separation")
        if len(block)!=2 or separation<=0:
            raise ValueError(f"Incomplete or indistinguishable endpoint pair at {base}, {contrast}")
        unit.append(dict(contrast=contrast,model=model,category=category,base=base,
                         separation=separation,raw_gain=mean("assignment_gain"),
                         normalized_gain=mean("assignment_gain")/separation,
                         contrast_skill=1-mean("contrast_error")/separation,
                         assignment_accuracy=mean("assignment_accuracy"),
                         mse_correct=mean("mse_correct"),mse_crossed=mean("mse_crossed")))
    summary = []
    for contrast,_,_,eligible in CONTRASTS:
        for model in ("variable","no_action","identity"):
            block = [r for r in unit if r["contrast"]==contrast and r["model"]==model]
            if not block:
                continue
            for scope in ["all",*eligible]:
                strata = eligible if scope=="all" else scope
                rng = np.random.default_rng(seed)  # matched draws across models
                boot,point = [],[]
                for c in strata:
                    members = [r for r in block if r["category"]==c]
                    if not members:
                        raise ValueError(f"Missing {c} stratum in {contrast}")
                    values = np.array([[r[k] for k in ("normalized_gain","raw_gain","contrast_skill",
                                       "assignment_accuracy","mse_correct","mse_crossed")] for r in members])
                    ids = rng.integers(len(values),size=(replicates,len(values)))
                    point.append(values.mean(axis=0))
                    # Avoid an unnecessary bootstrap x base x statistic temporary.
                    boot.append(np.stack([values[:,j][ids].mean(axis=1) for j in range(values.shape[1])],axis=1))
                ci = np.quantile(np.mean(boot,axis=0),[.025,.975],axis=0)
                for j,k in enumerate(("normalized_gain","raw_gain","contrast_skill","assignment_accuracy",
                                      "mse_correct","mse_crossed")):
                    summary.append(dict(contrast=contrast,scope=scope,model=model,metric=k,
                                   bases=sum(r["category"] in strata for r in block),
                                   mean=float(np.mean(point,axis=0)[j]),low95=float(ci[0,j]),high95=float(ci[1,j])))
    return unit,summary


def main(args):
    if set(FLAGS.values()).intersection(TRAIN):
        raise ValueError("A tested endpoint is among the historical supervised targets")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    states, idx, keys, z = panel_grid(args.panel,args.embeddings)
    source_indices = [idx[b,n,(0,0,0)] for b,n in keys]
    pred, models = frozen_predictions(torch.tensor(z[source_indices],dtype=torch.float32))
    rows = []
    unavailable_ll = {r["base"] for r in load_json(args.panel/"results/exclusions.json")
                      if r["flags"] == [2,0,0] and r["reason"] == "geometry"}
    for contrast,a,b,eligible in CONTRASTS:
        pick = [j for j,i in enumerate(source_indices) if states[i]["category"] in eligible]
        if contrast.startswith("double_lp") and args.skip_double_lp:
            continue
        if contrast.startswith("double_lp"):
            pick = [j for j in pick if keys[j][0] not in unavailable_ll]
        ia,ib = ([idx[(*keys[j],FLAGS[route])] for j in pick] for route in (a,b))
        for model,routes in pred.items():
            metrics = paired_metrics(routes[a][pick],routes[b][pick],z[ia],z[ib])
            if model in ("no_action","identity"):
                np.testing.assert_array_equal(metrics["assignment_gain"],0)
            for k,j in enumerate(pick):
                source = states[source_indices[j]]
                rows.append(dict(contrast=contrast,model=model,base=source["base"],category=source["category"],
                                 noise=source["noise_seed"],source=source["id"],route_a=a,route_b=b,
                                 target_a=states[ia[k]]["id"],target_b=states[ib[k]]["id"],
                                 **{name:float(value[k]) for name,value in metrics.items()}))
    units, summary = aggregate(rows,args.bootstrap_seed,args.replicates)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,table in (("observations",rows),("per_base",units),("summary",summary)):
        write_csv(args.out/(name+".csv"),table)
    save_json(args.out/"evaluation.json",dict(models=models,
              state_sha256=sha256(args.panel/"results/states.json"),embeddings_sha256=sha256(args.embeddings),
              bootstrap_seed=args.bootstrap_seed,replicates=args.replicates,
              double_lp_included=not args.skip_double_lp,
              double_lp_geometry_exclusions=sorted(unavailable_ll),
              scope="latent equal-length command assignment; fixed HuBERT-Soft and predictor"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","embeddings","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--bootstrap-seed",type=int,required=True)
    parser.add_argument("--replicates",type=int,default=20000)
    parser.add_argument("--skip-double-lp",action="store_true",
                        help="Only use if the protocol omitted supplementary LP-LP endpoints.")
    main(parser.parse_args())
