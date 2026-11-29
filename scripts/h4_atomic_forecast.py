"""Fit small atomic operators and freeze source-only forecasts for both orders."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from h4_atomic_panel import CACHE, CONFIG, ORIGIN, protocol_digest, read_json, read_protocol
from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, save_json, sha256

ACOUSTIC = ("acoustic",)
CONTROL = {"dose": (), "label": (), "formants": ("formants",), "acoustic": ACOUSTIC,
           "articulation": ("articulation",),
           "acoustic_local": (*ACOUSTIC, "local"), "acoustic_logic": (*ACOUSTIC, "reaction")}
SSL = {name: keys for model in ("contentvec", "hubert") for name, keys in
       [(model, (model,)), (f"acoustic_{model}", (*ACOUSTIC, model))]}
TAYLOR = ("zero", "local_linear", "local_quadratic", "local_full")
NONLINEAR = {"acoustic", "acoustic_logic", *SSL.keys()}


def checked(folder, stage):
    meta = read_json(folder/f"{stage}.json")
    file = folder/f"{stage}.npz"
    if sha256(file) != meta["arrays"]:
        raise ValueError(f"Corrupt {stage} arrays")
    with np.load(file) as values:
        return {key: values[key] for key in values if key != "audio"}


@lru_cache(maxsize=1)
def actuator_steps():
    cfg = read_json(CONFIG)
    vtl = VocalTractLab(ROOT/cfg["api"],cfg["speaker"])
    try:
        axes = [vtl.names.index(name) for name in cfg["actions"]]
        step = np.zeros((2,len(vtl.names)))
        span = np.asarray(vtl.maximum)-np.asarray(vtl.minimum)
        step[np.arange(2),axes] = span[axes]/100
        return step
    finally:
        vtl.close()


def feature_data(folder, stage, include_ssl):
    raw = checked(folder, stage)
    acoustic = raw["acoustic"]
    reaction = np.broadcast_to(raw["reaction"][..., None, :], acoustic.shape[:-1]+(5,))
    features = dict(acoustic=acoustic, formants=acoustic[..., :20],
                    local=reaction[..., :2], reaction=reaction)
    q = np.array([r["q"] for r in read_json(folder/"sources.json")["records"]])
    if stage == "targets":
        q = q[:,None,:] + (raw["dose"] @ actuator_steps())[None,:,:]
    features["articulation"] = np.broadcast_to(q[...,None,:], acoustic.shape[:-1]+q.shape[-1:])
    if include_ssl:
        path = folder/f"{stage}_ssl.npz"
        meta = read_json(folder/f"{stage}_ssl.json")
        if sha256(path) != meta["sha256"] or meta["source"] != read_json(folder/f"{stage}.json")["arrays"]:
            raise ValueError("Mismatch between frozen SSL and waveform inputs")
        with np.load(path) as vectors:
            features.update({key: vectors[key] for key in vectors})
    return raw, features


def project(x, mu, weight):
    return (x-mu) @ weight


def transform(train, dimension):
    flat = train.reshape(-1,train.shape[-1])
    valid = flat[np.isfinite(flat).all(1)]
    mu, stand = valid.mean(0), valid.std(0)
    std = np.maximum(stand, 1e-5)
    _, singular, basis = np.linalg.svd((valid-mu)/std, full_matrices=False)
    basis = basis.T[:, :dimension]
    # Keep stable, variance-scaled components. This leaves almost-null directions small.
    scale = np.maximum(singular[:dimension]/np.sqrt(len(valid)), .30)
    return mu, basis / (std[:,None]*scale)


def action_design(x, label, dose, labelled):
    d = np.broadcast_to(dose/8, label.shape[:-1]+(1,))
    if not labelled:
        label = np.zeros_like(label)
    return np.concatenate((np.ones_like(d), d, abs(d), label, label*d, label*abs(d),
                           x, x*d), axis=-1)


def labels(cfg, folder):
    rows = read_json(folder/"sources.json")["records"]
    codes = [cfg["categories"].index(r["category"]) for r in rows]
    return np.repeat(np.eye(len(cfg["categories"]))[codes,None,:], 2, axis=1)


def zero_features(shape):
    return np.empty(shape+(0,), float)


def stack(keys, features, shape):
    return np.concatenate([features[k] for k in keys], axis=-1) if keys else zero_features(shape)


def training_pairs(x, truth, label, doses, action, labelled):
    origin = doses.index(ORIGIN)
    design, target = [], []
    for j, combo in enumerate(doses):
        d = combo[action]
        if d == 0:
            continue
        if combo[1-action] != 0:
            raise ValueError("Training admits only independent single actions")
        effects = np.broadcast_to((truth[:,j]-truth[:,origin])[:,None,None], x[:,origin].shape[:2]+(1,))
        out = np.concatenate((effects, x[:,j]-x[:,origin]), axis=-1) / d
        predictors = action_design(x[:,origin], label, d, labelled)
        valid = np.isfinite(out).all(axis=-1) & np.isfinite(predictors).all(axis=-1)
        design.append(predictors[valid])
        target.append(out[valid])
    return np.concatenate(design), np.concatenate(target)


def ridge(features, answers, alpha):
    if not len(features):
        raise ValueError("No eligible atomic training examples")
    regularizer = np.eye(features.shape[-1]) * alpha * len(features)
    regularizer[0, 0] = 0
    weight = np.linalg.solve(features.T@features+regularizer, features.T@answers)
    return weight


def residual_parameters(features, answers, linear, width, seed, cfg):
    import torch
    import torch.nn as nn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(features.astype(np.float32))
    y = torch.from_numpy((answers-features@linear).astype(np.float32))
    scale = torch.from_numpy(np.maximum(np.sqrt(np.mean(answers**2,axis=0)),.01).astype(np.float32))
    model = nn.Sequential(nn.Linear(x.shape[1],width),nn.Tanh(),nn.Linear(width,y.shape[1]))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optim = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    for _ in range(cfg["residual_updates"]):
        ids = torch.randint(len(x),(cfg["residual_batch"],),generator=sampler)
        error = (model(x[ids])-y[ids]/scale).square()
        loss = error[:,0].mean()
        if error.shape[1]>1:
            loss = loss+.5*error[:,1:].mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return tuple(a.detach().numpy().copy() for a in (model[0].weight.T, model[0].bias,
                                                   model[2].weight.T * scale, model[2].bias * scale))


def effect(design, d, weight, residual=None):
    slope = design @ weight
    if residual is not None:
        w,b,v,c = residual
        slope += np.tanh(design@w+b)@v+c
    return d*slope


def validation_mae(x, truth, label, doses, axis, labelled, weight, residual=None):
    origin = doses.index(ORIGIN)
    errors = []
    for j, combo in enumerate(doses):
        d = combo[axis]
        if d:
            design = action_design(x[:,origin],label,d,labelled)
            prediction = effect(design,d,weight,residual)[...,0]
            true = (truth[:,j]-truth[:,origin])[:,None]
            errors.append(abs(prediction-true))
    return float(np.nanmean(errors))


def parse_doses(raw):
    return [tuple(int(d) for d in row) for row in raw["dose"]]


def fit(cfg, cache, weights, include_ssl):
    train, train_features = feature_data(cache/"train", "targets", include_ssl)
    dev, dev_features = feature_data(cache/"dev", "targets", include_ssl)
    tag = "all" if include_ssl else "controls"
    used = {**CONTROL, **SSL} if include_ssl else CONTROL
    train_label, dev_label = [labels(cfg, cache/p) for p in ("train", "dev")]
    doses, dev_doses = map(parse_doses,(train,dev))
    arrays, selected = {}, {}
    for key in sorted(set(k for keys in used.values() for k in keys)):
        mu, weight = transform(train_features[key][:,doses.index(ORIGIN)], cfg["feature_dimensions"])
        arrays[f"{key}.center"], arrays[f"{key}.project"] = mu, weight
        train_features[key] = project(train_features[key], mu, weight)
        dev_features[key] = project(dev_features[key], mu, weight)
    for model, keys in used.items():
        a = stack(keys, train_features, train_features["acoustic"].shape[:-1])
        b = stack(keys, dev_features, dev_features["acoustic"].shape[:-1])
        labelled = model != "dose"
        details, nonlinear = [], []
        for axis in range(2):
            x, y = training_pairs(a,train["f2"],train_label,doses,axis,labelled)
            candidates = []
            for alpha in cfg["ridge_penalties"]:
                weight = ridge(x,y,alpha)
                mae = validation_mae(b,dev["f2"],dev_label,dev_doses,axis,labelled,weight)
                candidates.append((mae, -alpha, weight))
            mae, penalty, weight = min(candidates, key=lambda row: row[:2])
            arrays[f"{model}.{axis}"] = weight
            details.append(dict(dev_mae=mae, alpha=-penalty, exposures=len(x), coefficients=weight.size,
                                grid=[dict(alpha=-x[1], dev_mae=x[0]) for x in candidates]))
            if model not in NONLINEAR:
                continue
            grid = []
            for width in cfg["residual_widths"]:
                for seed in cfg["residual_seeds"]:
                    params = residual_parameters(x,y,weight,width,seed,cfg)
                    val = validation_mae(b,dev["f2"],dev_label,dev_doses,axis,labelled,weight,params)
                    grid.append((val,width,seed,params))
            val,width,seed,params = min(grid,key=lambda row:row[:3])
            alt = f"{model}_residual"
            arrays[f"{alt}.{axis}"] = weight
            for number,item in enumerate(params):
                arrays[f"{alt}.{axis}.{number}"] = item
            nonlinear.append(dict(dev_mae=val,width=width,seed=seed,exposures=len(x),
                                  coefficients=weight.size+sum(p.size for p in params),
                                  grid=[dict(dev_mae=g[0],width=g[1],seed=g[2]) for g in grid]))
        selected[model] = details
        if nonlinear:
            selected[f"{model}_residual"] = nonlinear
    weights.mkdir(parents=True, exist_ok=True)
    if include_ssl:
        with np.load(weights/"controls.npz") as frozen:
            mismatches = [key for key in frozen if not np.array_equal(frozen[key],arrays[key])]
        if mismatches:
            raise ValueError(f"Previously qualified controls changed: {mismatches}")
    np.savez(weights/f"{tag}.npz", **arrays)
    save_json(weights/f"{tag}.json", dict(models=selected, sha256=sha256(weights/f"{tag}.npz"),
              train=sha256(cache/"train"/"targets.npz"), dev=sha256(cache/"dev"/"targets.npz"),
              ssl=include_ssl))
    print("fitted", tag, len(selected), "systems", flush=True)


def per_route(state, label, route, run_step, intermediate=None):
    d = (route["tcy"], route["lp"])
    first = [run_step(state, label, axis, dose) for axis, dose in enumerate(d)]
    second = []
    for axis in range(2):
        middle = first[axis][1] if intermediate is None else intermediate[axis]
        other = 1-axis
        second.append(run_step(middle, label, other, d[other])[0])
    return np.stack((first[0][0], first[1][0], second[0], second[1]), axis=-1)


def taylor_step(mode, state, _, axis, dose):
    gradient, diagonal, cross = state[...,:2], state[...,2:4], state[...,4]
    if mode == "zero":
        return np.zeros_like(cross), state
    update = np.zeros_like(state)
    change = dose*gradient[...,axis]
    if mode in ("local_quadratic","local_full"):
        change += .5*diagonal[...,axis]*dose**2
        update[...,axis] = diagonal[...,axis]*dose
    if mode == "local_full":
        update[...,1-axis] = cross*dose
    return change, state+update


def model_step(weights, model, x, label, axis, dose):
    prefix = f"{model}.{axis}"
    params = tuple(weights[f"{prefix}.{j}"] for j in range(4)) if model.endswith("_residual") else None
    output = effect(action_design(x,label,dose,model!="dose"),dose,weights[prefix],params)
    return output[...,0], x+output[...,1:]


def substitution(blocks, n):
    ix = np.arange(n)
    for group in blocks:
        pair = group["match"]
        if pair:
            i, j = pair["i"], pair["j"]
            ix[i], ix[j] = j, i
    return ix


def forecast(cfg, folder, weights, tag, true_middle=False):
    use_ssl = tag == "all"
    lock = None
    if true_middle and folder.name == "test":
        lock = read_json(folder/"prediction_lock.json")
        if lock["protocol_sha256"] != protocol_digest(cfg):
            raise ValueError("The measured-intermediate diagnostic changed protocol")
        if not all(sha256(folder/f) == digest for f,digest in lock["files"].items()):
            raise ValueError("Frozen predictions missing before diagnostic")
    src, features = feature_data(folder, "sources", use_ssl)
    codes = labels(cfg,folder)
    rows = read_json(folder/"sources.json")
    swap = substitution(rows["blocks"],len(codes))
    weights_file = weights/f"{tag}.npz"
    if sha256(weights_file) != read_json(weights/f"{tag}.json")["sha256"]:
        raise ValueError("Fitted head SHA256 mismatch")
    if lock and sha256(weights_file) != lock["weights_sha256"]:
        raise ValueError("Frozen heads changed before the measured-intermediate diagnostic")
    with np.load(weights_file) as archive:
        arrays = {name: archive[name] for name in archive}
    used = {**CONTROL,**SSL} if use_ssl else CONTROL
    used = {**used,**{f"{m}_residual":k for m,k in used.items() if m in NONLINEAR}}
    if true_middle:
        target, later = feature_data(folder, "targets", use_ssl)
        doses = parse_doses(target)
    else:
        later = {}
    for k in sorted(set(k for names in used.values() for k in names)):
        for store in (features, later) if true_middle else (features,):
            store[k] = project(store[k], arrays[f"{k}.center"], arrays[f"{k}.project"])
    output = {}
    for mode in TAYLOR:
        base = np.broadcast_to(src["reaction"][:,None,:], codes.shape[:-1]+(5,))
        for name, incoming in [(mode,base)]+([(mode+"_swap",base[swap])] if mode!="zero" else []):
            chunks = []
            for route in cfg["routes"]:
                mids = None
                if true_middle:
                    mids = [np.broadcast_to(target["reaction"][:,doses.index(d),None,:], base.shape)
                            for d in ((route["tcy"],0),(0,route["lp"]))]
                chunks.append(per_route(incoming,codes,route,lambda *args:taylor_step(mode,*args),mids))
            output[name] = np.stack(chunks,axis=2)
    probe_path = folder/"directional.npz"
    if folder.name=="qualification" and not true_middle and not (folder/"directional.json").exists():
        from probe_h4_atomic_direction import run as prepare_probes
        prepare_probes(cfg,folder,4)
    if probe_path.exists() and not true_middle:
        pmeta = read_json(folder/"directional.json")
        if pmeta["sha256"] != sha256(probe_path) or pmeta["source"] != sha256(folder/"sources.json"):
            raise ValueError("Directional signatures changed")
        with np.load(probe_path) as values:
            directional = values["reaction"]
        for mode, kind, j in [("directed_linear","local_linear",0),
                              ("directed_quadratic","local_quadratic",1),
                              ("directed_full","local_full",1)]:
            base = np.broadcast_to(directional[:,j,None,:],codes.shape[:2]+(5,))
            for name, incoming in ((mode,base),(mode+"_swap",base[swap])):
                output[name] = np.stack([per_route(incoming,codes,r,lambda *a:taylor_step(kind,*a))
                                         for r in cfg["routes"]],axis=2)
    for model, keys in used.items():
        alternatives = [(model,features)]
        if keys and keys[-1] in ("local","reaction","hubert","contentvec"):
            alternatives.append((model+"_swap",{**features,keys[-1]:features[keys[-1]][swap]}))
        for name, design in alternatives:
            chunks = []
            for route in cfg["routes"]:
                mids = None
                if true_middle:
                    mids = [stack(keys,{k:later[k][:,doses.index(d)] for k in keys},codes.shape[:2])
                            for d in ((route["tcy"],0),(0,route["lp"]))]
                x = stack(keys,design,codes.shape[:2])
                chunks.append(per_route(x,codes,route,lambda *args:model_step(arrays,model,*args),mids))
            output[name] = np.stack(chunks,axis=2)
    if folder.name=="test" and not true_middle:
        for name in ("acoustic_local","acoustic_logic"):
            for suffix in ("","_swap"):
                preferred = output[name+suffix]
                usable = np.isfinite(preferred).all(axis=(2,3),keepdims=True)
                output[name+"_fallback"+suffix] = np.where(usable,preferred,output["acoustic"])
    path = folder/("intermediate.npz" if true_middle else "predictions.npz")
    if path.exists():
        raise FileExistsError(f"Forecast already exists: {path}")
    np.savez_compressed(path, **output)
    if not true_middle:
        inputs = ["sources.json","sources.npz","predictions.npz"]
        if use_ssl:
            inputs += ["sources_ssl.json","sources_ssl.npz"]
        if probe_path.exists():
            inputs += ["directional.json","directional.npz"]
        save_json(folder/"prediction_lock.json", dict(files={name:sha256(folder/name) for name in inputs}, tag=tag,
                  weights_sha256=sha256(weights_file), routes=cfg["routes"],
                  protocol_sha256=protocol_digest(cfg),
                  content="No target arrays opened", models=list(output)))
    print(folder.name, path.name, len(output), "systems", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit","predict","intermediate"))
    cli.add_argument("--split", default="qualification")
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--models", choices=("controls","all"), default="controls")
    arg = cli.parse_args()
    cfg = read_protocol(arg.config)
    weights = arg.cache/"weights"
    if arg.phase == "fit":
        fit(cfg,arg.cache,weights,arg.models=="all")
    else:
        forecast(cfg,arg.cache/arg.split,weights,arg.models,arg.phase=="intermediate")
