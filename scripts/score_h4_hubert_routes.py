"""Freeze residual operators and evaluate the held continuous JD2 route panel."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

from phoneme_embeddings.compositional import SharedPredictor
from research_common import ROOT, environment, save_json, sha256
from synthesize_h4_hubert_routes import ROUTES

ARCH_MODES = ("command", "no_action", "family")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_bytes())


def open_split(config, directory):
    states_path = directory / "states.json"
    provenance = read_json(directory / "provenance.json")
    cache = directory / "vectors.npz"
    encoding = read_json(directory / "encoding.json")
    if (provenance["config_sha256"] != sha256(config) or provenance["states_sha256"] != sha256(states_path)
            or encoding["vectors_sha256"] != sha256(cache)):
        raise ValueError(f"Hash mismatch on {directory}")
    cfg = read_json(config)
    records = read_json(states_path)
    part = cfg["splits"][directory.name]
    with np.load(cache) as a:
        if list(a["ids"]) != [r["id"] for r in records]:
            raise ValueError("Mismatch between encoded IDs and WAV manifest")
        z, acoustic, names = a["z"], a["acoustic"], list(a["acoustic_names"])
    data = {}
    for name, family in cfg["families"].items():
        levels = sorted({r["basis"] for r in records if r["family"] == name})
        index = {(r["basis"], r["noise"], r["route"]): i for i, r in enumerate(records) if r["family"] == name}
        if len(levels) != part["bases"] or len(index) != len(levels)*len(part["noise"])*len(ROUTES):
            raise ValueError(f"Incomplete routes in {name}")
        by_route = {key: np.array([[index[b, noise, key] for noise in part["noise"]] for b in levels])
                    for key in ROUTES}
        data[name] = dict(bases=levels, noises=part["noise"],
                          z={k: z[v] for k, v in by_route.items()},
                          acoustic={k: acoustic[v][..., names.index(family["metric"])] for k, v in by_route.items()})
        for i, j in zip(by_route["AB"].flat, by_route["BA"].flat, strict=True):
            controls_name = "tract" if "tract" in records[i] else "geom"
            if records[i][controls_name][-1] != records[j][controls_name][-1]:
                raise ValueError("Terminal geometries differ across the two orders")
    return data


def verify_independence(cache, splits):
    occupied = set()
    noises = set()
    for split in splits:
        rows = read_json(cache / split / "states.json")
        geometry = {geometry_key for row in rows for geometry_key in geometry_keys(row)}
        noise = {r["noise"] for r in rows}
        if occupied & geometry or noises & noise:
            raise ValueError(f"Overlapping geometries or noise across data splits: {split}")
        occupied.update(geometry)
        noises.update(noise)


def geometry_keys(row):
    if "tract" in row:
        return [tuple(sorted(controls.items())) for controls in row["tract"]]
    return [(tuple(state["tract"]), tuple(state["glottis"])) for state in row["geom"]]


def reference_profiles(directory):
    records = read_json(directory / "states.json")
    with np.load(directory / "vectors.npz") as a:
        values, names = a["acoustic"], list(a["acoustic_names"])
    rows = []
    for name in dict.fromkeys(r["family"] for r in records):
        for route in ROUTES:
            subset = [i for i,r in enumerate(records) if r["family"]==name and r["route"]==route]
            for stage, key in enumerate(ROUTES[route]):
                data = values[subset,stage]
                geom = [records[i]["geom"][stage] for i in subset if "geom" in records[i]]
                rows.append(dict(family=name, route=route, stage=stage, state=key, n=len(subset),
                                 area_p50=float(np.median([g["min_area"] for g in geom])) if geom else "",
                                 velum_p50=float(np.median([g["velum"] for g in geom])) if geom else "",
                                 **{label:float(np.median(data[:,j])) if np.isfinite(data[:,j]).all() else ""
                                    for j,label in enumerate(names)}))
    return rows


def l2(a, b):
    return np.linalg.norm(a-b, axis=-1)


def quantile(values, p):
    return float(np.quantile(values, p))


def observe(data, threshold, frozen=None):
    rows = []
    for name, panel in data.items():
        for m, mode in enumerate(("crop", "context")):
            f = {r:z[..., m, 2, :] for r, z in panel["z"].items()}
            repeat = np.concatenate([l2(z[:, 0], z[:, 1]) for z in f.values()])
            tau = quantile(repeat, .90) if frozen is None else frozen[name, mode]["tau"]
            converges = l2(f["AB"], f["BA"]) <= tau
            separate = np.minimum(l2(f["AB"], f["AH"]), l2(f["BA"], f["BH"])) > tau
            joint = np.all(converges & separate, axis=1)
            e0, e1 = f["AH"]-f["HH"], f["BA"]-f["BH"]
            repeat_effect = np.concatenate([l2(e[:,0],e[:,1]) for e in (e0,e1)])
            effect_tau = quantile(repeat_effect,.90) if frozen is None else frozen[name,mode]["effect_tau"]
            distinct_effect = (l2(e0,e1) > effect_tau).all(1)
            y = {r:v[..., 2] for r, v in panel["acoustic"].items()}
            first, second = y["AH"]-y["HH"], y["BA"]-y["BH"]
            interaction = second-first
            interaction_p50 = quantile(abs(interaction), .50)
            noise_p90 = quantile(abs(interaction[:, 0]-interaction[:, 1]), .90)
            noise_limit = noise_p90 if frozen is None else frozen[name, mode]["noise_p90"]
            rows.append(dict(family=name, mode=mode, n=len(joint), tau=tau,
                             repeat_p90=quantile(repeat, .90),
                             cross_order_p90=quantile(l2(f["AB"], f["BA"]), .90),
                             converges=int(converges.all(1).sum()), distinct=int(separate.all(1).sum()),
                             joint=int(joint.sum()), endpoint_qualified=bool(joint.mean() >= threshold),
                             effect_tau=effect_tau, latent_effect_distinct=int(distinct_effect.sum()),
                             effect_a_p50=quantile(first, .50), effect_a_after_b_p50=quantile(second,.50),
                             interaction_p50=interaction_p50, noise_p90=noise_p90,
                             interaction_qualified=bool(interaction_p50 > max(noise_limit, noise_p90, 1e-6))))
    return rows


def ids(family_index):
    return family_index*2, family_index*2+1


def train_dataset(data):
    x, y, codes, families = [], [], [], []
    train_means = []
    hold = 2*len(data)
    for fi, (_, p) in enumerate(data.items()):
        a, b = ids(fi)
        original = p["z"]["HH"][:, 0, 0, 0]
        train_means.append(original.mean(axis=0))
        for key, code in (("AH",a), ("BH",b), ("HH",hold)):
            x.extend(original)
            y.extend(p["z"][key][:, 0, 0, 1])
            codes.extend([code]*len(original))
            families.extend([fi]*len(original))
    return tuple(torch.as_tensor(np.asarray(array), device="cuda") for array in (x,y,codes,families,train_means))


def step(model, z, code):
    return F.normalize(model.step(z, torch.full((len(z),), code, device=z.device, dtype=torch.long)), dim=-1)


def fit(cfg, cache, run, weights):
    verify_independence(cache, ("train","cal"))
    train = open_split(cfg, cache / "train")
    cal = open_split(cfg, cache / "cal")
    config = read_json(cfg)
    rows = observe(cal, config["threshold"])
    write_rows(run / "tables/calibration.csv", rows)
    x,y,actions,families,means = train_dataset(train)
    manifest = []
    weights.mkdir(parents=True, exist_ok=False)
    means_path = weights / "means.npy"
    np.save(means_path, means.cpu().numpy())
    for mode in ARCH_MODES:
        inputs = means[families] if mode == "family" else x
        for width in config["widths"]:
            for seed in config["train_seeds"]:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = SharedPredictor(x.shape[1], 2*len(train)+1, width,
                                        depth=1, conditional=mode != "no_action").cuda()
                opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
                for _ in range(config["updates"]):
                    idx = torch.as_tensor(rng.integers(len(x), size=config["batch"]), device="cuda")
                    answer = F.normalize(model.step(inputs[idx],actions[idx]),dim=-1)
                    loss = (answer-y[idx]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                name = f"{mode}-{width}-{seed}"
                file = weights / f"{name}.pt"
                torch.save(model.cpu().state_dict(), file)
                manifest.append(dict(id=name, mode=mode, width=width, seed=seed,
                                     path=file.as_posix(), weights_sha256=sha256(file),
                                     parameters=sum(p.numel() for p in model.parameters())))
                print("trained", name, flush=True)
    indexed = [cache / split / name for split in ("train","cal")
               for name in ("states.json","vectors.npz","encoding.json","provenance.json")]
    save_json(run / "results/frozen.json", dict(config_sha256=sha256(cfg), models=manifest,
                                               calibration=rows,
                                               means=dict(path=means_path.as_posix(), sha256=sha256(means_path)),
                                               inputs=[dict(path=p.as_posix(),sha256=sha256(p)) for p in indexed],
                                               train_atomic_pairs=len(x)))
    save_json(run / "environment.json", environment())


def binomial_upper(k, n, alpha):
    if k == n:
        return 1.
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo+hi)/2
        tail = sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
        if tail > alpha:
            lo = p
        else:
            hi = p
    return (lo+hi)/2


@torch.inference_mode()
def predict(model, fi, panel, mean, mode, hold):
    z = {k: np.reshape(v[...,0,:,:],(-1,3,v.shape[-1])) for k,v in panel["z"].items()}
    a,b = ids(fi)
    x = z["HH"][:,0]
    before_b = z["BH"][:,1]
    before_hold = z["HH"][:,1]
    if mode == "family":
        x = np.broadcast_to(mean, x.shape).copy()
        before_b = before_hold = x
    elif mode == "donor":
        def swap(values):
            return np.roll(values.reshape(len(panel["bases"]),len(panel["noises"]),-1),1,axis=0).reshape(values.shape)
        x, before_b, before_hold = (swap(item) for item in (x,before_b,before_hold))
    x,t_b,t_h = [torch.as_tensor(v,device="cuda") for v in (x,before_b,before_hold)]
    pa,pb = step(model,x,a),step(model,x,b)
    a0 = step(model,t_h,a)-step(model,t_h,hold)
    a1 = step(model,t_b,a)-step(model,t_b,hold)
    return z, [v.cpu().numpy() for v in (pa,pb,step(model,pa,b),step(model,pb,a),a0,a1)]


def score_rows(model, fi, panel, mean, mode, family, tau, hold):
    z, (pa,pb,pab,pba,a0,a1) = predict(model, fi, panel, mean, mode, hold)
    y0 = z["AH"][:,2]-z["HH"][:,2]
    y1 = z["BA"][:,2]-z["BH"][:,2]
    aligned = l2(a0,y0)**2+l2(a1,y1)**2
    swapped = l2(a0,y1)**2+l2(a1,y0)**2
    margin = (swapped-aligned).astype(float)
    branch = margin > 1e-10
    branch_a_error, branch_b_error = l2(a0,y0),l2(a1,y1)
    correct_ab = l2(pab,z["AB"][:,2])
    correct_ba = l2(pba,z["BA"][:,2])
    converge = l2(pab,pba)
    first_a = l2(pa,z["AB"][:,1])
    first_b = l2(pb,z["BA"][:,1])
    joint = np.maximum.reduce((correct_ab,correct_ba,converge)) <= tau
    shape = len(panel["bases"]), len(panel["noises"])
    for i,basis in enumerate(panel["bases"]):
        for j,noise in enumerate(panel["noises"]):
            k = i*shape[1]+j
            yield dict(family=family, basis=basis, noise=noise, end_ab=float(correct_ab[k]),
                       end_ba=float(correct_ba[k]), order=float(converge[k]),
                       intermediate_a=float(first_a[k]), intermediate_b=float(first_b[k]),
                       endpoint=int(joint[k]), branch=int(branch[k]), branch_margin=float(margin[k]),
                       effect_a_error=float(branch_a_error[k]), effect_a_after_b_error=float(branch_b_error[k]))


@torch.inference_mode()
def true_intermediate(frozen, test, refs):
    rows = []
    for info in frozen["models"]:
        if info["mode"] != "command":
            continue
        weights = Path(info["path"])
        if sha256(weights) != info["weights_sha256"]:
            raise ValueError("Predictor weights changed")
        width = int(info["width"])
        dimension = next(iter(test.values()))["z"]["AB"].shape[-1]
        model = SharedPredictor(dimension, 2*len(test)+1, width, depth=1).cuda().eval()
        model.load_state_dict(torch.load(weights, weights_only=True))
        for i,(family,panel) in enumerate(test.items()):
            ref = refs[family]
            a,b = ids(i)
            errors, predictions = [], []
            for route, action in (("AB",b),("BA",a)):
                z = panel["z"][route][...,0,:,:]
                intermediate = torch.as_tensor(z[...,1,:].reshape(-1,dimension),device="cuda")
                answer = step(model,intermediate,action).cpu().numpy().reshape(z[...,2,:].shape)
                predictions.append(answer)
                errors.append(l2(answer,z[...,2,:]))
            maximum = np.maximum.reduce((*errors,l2(*predictions)))
            rows.append(dict(model=info["id"],family=family,qualified=ref["qualified"],n=len(maximum),
                             hits=int((maximum<=ref["tau"]).all(1).sum()),l2_p50=float(np.median(maximum))))
    return rows


def evaluate(config, cache, run, layer_comparisons=1):
    cfg = read_json(config)
    freeze = read_json(run / "results/frozen.json")
    if freeze["config_sha256"] != sha256(config):
        raise ValueError("Protocol changed after freeze")
    for item in freeze["inputs"]:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError(f'Previously frozen input changed: {item["path"]}')
    verify_independence(cache, ("train","cal","test"))
    test = open_split(config, cache / "test")
    calibrated = {(r["family"],r["mode"]):r for r in freeze["calibration"]}
    refs = observe(test,cfg["threshold"],calibrated)
    write_rows(run / "tables/held_reference.csv",refs)
    write_rows(run / "tables/waveform_profiles.csv",reference_profiles(cache/"test"))
    ref = {r["family"]:r for r in refs if r["mode"] == "crop"}
    means_meta = freeze["means"]
    if sha256(Path(means_meta["path"])) != means_meta["sha256"]:
        raise ValueError("Family prototypes have changed")
    means = np.load(means_meta["path"])
    variants = len(freeze["models"])+sum(m["mode"]=="command" for m in freeze["models"])
    alpha = cfg["alpha"]/(2*2*len(test)*variants*layer_comparisons)
    all_rows, statistics = [], []
    for info in freeze["models"]:
        path = Path(info["path"])
        if sha256(path) != info["weights_sha256"]:
            raise ValueError(f"{path} changed after freeze")
        model = SharedPredictor(means.shape[1],2*len(test)+1,info["width"],
                                depth=1,conditional=info["mode"]!="no_action").cuda()
        model.load_state_dict(torch.load(path,weights_only=True))
        model.eval()
        for mode in ([info["mode"],"donor"] if info["mode"]=="command" else [info["mode"]]):
            for fi,(name,panel) in enumerate(test.items()):
                tau = ref[name]["tau"]
                readings = list(score_rows(model,fi,panel,means[fi],mode,name,tau,2*len(test)))
                all_rows.extend(dict(model=info["id"], input=mode,**r) for r in readings)
                eligible = dict(endpoint=ref[name]["endpoint_qualified"] and calibrated[name,"crop"]["endpoint_qualified"],
                                branch=ref[name]["interaction_qualified"] and calibrated[name,"crop"]["interaction_qualified"])
                n = len(panel["bases"])
                for metric,target in (("endpoint",cfg["threshold"]),("branch",.50)):
                    per_basis = np.array([r[metric] for r in readings]).reshape(n,-1).all(axis=1)
                    k = int(per_basis.sum())
                    hi = binomial_upper(k,n,alpha)
                    lo = 1-binomial_upper(n-k,n,alpha)
                    statistics.append(dict(model=info["id"], input=mode, family=name, metric=metric,
                                           qualified=eligible[metric], hits=k,n=n,rate=k/n,lower=lo,upper=hi,
                                           threshold=target,
                                           decision=("reject" if hi<target else "support" if lo>target else "open")
                                           if eligible[metric] else "unqualified"))
    write_rows(run / "tables/held_predictions.csv",all_rows)
    write_rows(run / "tables/held_decisions.csv",statistics)
    eligible_models = {m["id"] for m in freeze["models"] if m["mode"]=="command"}
    failed_models = {row["model"] for row in statistics if row["input"]=="command" and row["decision"]=="reject"}
    save_json(run / "results/decision.json", dict(conditional_models=len(eligible_models),
                                               rejected_models=sorted(eligible_models & failed_models),
                                               all_rejected=eligible_models <= failed_models, alpha_per_bound=alpha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit","evaluate"), required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--layer-comparisons", type=int, default=1)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.phase == "fit":
        fit(args.config,args.cache,args.run,args.weights)
    else:
        if args.layer_comparisons < 1:
            parser.error("--layer-comparisons must be positive")
        evaluate(args.config,args.cache,args.run,args.layer_comparisons)
