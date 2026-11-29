"""Fit small atomic operators and freeze source-only forecasts for both orders."""

import argparse
from pathlib import Path

import numpy as np

from h4_atomic_panel import CACHE, CONFIG, ORIGIN, read_json
from research_common import save_json, sha256

ACOUSTIC = ("acoustic",)
CONTROL = {"dose": (), "label": (), "formants": ("formants",), "acoustic": ACOUSTIC,
           "acoustic_local": (*ACOUSTIC, "local"), "acoustic_logic": (*ACOUSTIC, "reaction")}
SSL = {name: keys for model in ("contentvec", "hubert") for name, keys in
       [(model, (model,)), (f"acoustic_{model}", (*ACOUSTIC, model))]}
TAYLOR = ("zero", "local_linear", "local_quadratic", "local_full")


def checked(folder, stage):
    meta = read_json(folder/f"{stage}.json")
    file = folder/f"{stage}.npz"
    if sha256(file) != meta["arrays"]:
        raise ValueError(f"Corrupt {stage} arrays")
    with np.load(file) as values:
        return {key: values[key] for key in values if key != "audio"}


def feature_data(folder, stage, include_ssl):
    raw = checked(folder, stage)
    acoustic = raw["acoustic"]
    reaction = np.broadcast_to(raw["reaction"][..., None, :], acoustic.shape[:-1]+(5,))
    features = dict(acoustic=acoustic, formants=acoustic[..., :20],
                    local=reaction[..., :2], reaction=reaction)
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


def train_action(x, truth, label, doses, action, alpha, labelled):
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
    features, answers = np.concatenate(design), np.concatenate(target)
    if not len(features):
        raise ValueError("No eligible atomic training examples")
    regularizer = np.eye(features.shape[-1]) * alpha * len(features)
    regularizer[0, 0] = 0
    weight = np.linalg.solve(features.T@features+regularizer, features.T@answers)
    return weight, len(features)


def step(x, label, d, weight, labelled):
    out = d*(action_design(x, label, d, labelled) @ weight)
    return out[...,0], x+out[...,1:]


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
        details = []
        for axis in range(2):
            candidates = []
            for alpha in cfg["ridge_penalties"]:
                weight, n = train_action(a, train["f2"], train_label, doses, axis, alpha, labelled)
                error = []
                for j, combo in enumerate(dev_doses):
                    d = combo[axis]
                    if d == 0:
                        continue
                    origin = dev_doses.index(ORIGIN)
                    prediction, _ = step(b[:,origin], dev_label, d, weight, labelled)
                    error.append(abs(prediction - (dev["f2"][:,j]-dev["f2"][:,origin])[:,None]))
                mae = float(np.nanmean(error))
                candidates.append((mae, -alpha, weight, n))
            mae, penalty, weight, n = min(candidates, key=lambda row: row[:2])
            arrays[f"{model}.{axis}"] = weight
            details.append(dict(dev_mae=mae, alpha=-penalty, exposures=n, coefficients=weight.size,
                                grid=[dict(alpha=-x[1], dev_mae=x[0]) for x in candidates]))
        selected[model] = details
    weights.mkdir(parents=True, exist_ok=True)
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
    return step(x, label, dose, weights[f"{model}.{axis}"], model != "dose")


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
    if true_middle and folder.name == "test":
        lock = read_json(folder/"prediction_lock.json")
        if not all(sha256(folder/f) == digest for f,digest in lock["files"].items()):
            raise ValueError("Frozen predictions missing before diagnostic")
    src, features = feature_data(folder, "sources", use_ssl)
    codes = labels(cfg,folder)
    rows = read_json(folder/"sources.json")
    swap = substitution(rows["blocks"],len(codes))
    weights_file = weights/f"{tag}.npz"
    if sha256(weights_file) != read_json(weights/f"{tag}.json")["sha256"]:
        raise ValueError("Fitted head SHA256 mismatch")
    with np.load(weights_file) as archive:
        arrays = {name: archive[name] for name in archive}
    used = {**CONTROL,**SSL} if use_ssl else CONTROL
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
    path = folder/("intermediate.npz" if true_middle else "predictions.npz")
    if path.exists():
        raise FileExistsError(f"Forecast already exists: {path}")
    np.savez_compressed(path, **output)
    if not true_middle:
        inputs = ["sources.json","sources.npz","predictions.npz"]
        if use_ssl:
            inputs += ["sources_ssl.json","sources_ssl.npz"]
        save_json(folder/"prediction_lock.json", dict(files={name:sha256(folder/name) for name in inputs}, tag=tag,
                  weights_sha256=sha256(weights_file), content="No target arrays opened", models=list(output)))
    print(folder.name, path.name, len(output), "systems", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit","predict","intermediate"))
    cli.add_argument("--split", default="qualification")
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--models", choices=("controls","all"), default="controls")
    arg = cli.parse_args()
    cfg = read_json(arg.config)
    weights = arg.cache/"weights"
    if arg.phase == "fit":
        fit(cfg,arg.cache,weights,arg.models=="all")
    else:
        forecast(cfg,arg.cache/arg.split,weights,arg.models,arg.phase=="intermediate")
