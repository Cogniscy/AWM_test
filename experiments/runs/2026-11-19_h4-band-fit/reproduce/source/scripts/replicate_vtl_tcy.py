"""Fit an observer on the old panel, then score the preregistered frozen TCY probe."""
import argparse
import csv
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from calibrate_vtl_observer import encode
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def distances(a, b):
    return np.maximum((a*a).sum(1)[:, None] + (b*b).sum(1) - 2*a @ b.T, 0)


def fit_observer(pilot, external, output):
    states = load_json(pilot / "results/states.json")
    cfg = load_json(pilot / "config.json")
    manifest = load_json(pilot / "results/observer.json")
    file = external / "embeddings.npz"
    assert sha256(file) == manifest["external_embeddings_sha256"]
    with np.load(file) as a:
        assert list(a["state_ids"]) == [s["id"] for s in states]
        use = [i for i,s in enumerate(states) if s["noise_seed"] in cfg["noise_train"]]
        z = a["embeddings"][use].astype(float)
    states = [states[i] for i in use]
    y = np.array([s["centroid_100_5000_hz"] for s in states])
    folds = np.array([int(s["base"][-2:]) % 5 for s in states])
    ix = {(s["base"], s["noise_seed"], tuple(s["flags"])): i for i,s in enumerate(states)}
    contrasts = {}
    for action, flags in (("TCY", (0,1,0)), ("LP", (1,0,0))):
        contrasts[action] = np.array([(ix[b,n,(0,0,0)], j) for (b,n,f),j in ix.items() if f == flags]).T
    d = distances(z, z)
    scale = np.median(d[d > 0])
    records = []
    for multiplier in (.125, .5, 2.):
        bandwidth = scale * multiplier
        kernel = np.exp(-d / bandwidth)
        for penalty in (.00001, .0001, .001, .01):
            estimates = np.zeros_like(y)
            for f in range(5):
                train = np.flatnonzero(folds != f)
                held = np.flatnonzero(folds == f)
                center = y[train].mean()
                w = np.linalg.solve(kernel[np.ix_(train,train)] + penalty*np.eye(len(train)), y[train]-center)
                estimates[held] = center + kernel[np.ix_(held,train)] @ w
            residual = estimates - y
            risks = {a: float(np.quantile(abs(residual[t]-residual[s]), .9)) for a,(s,t) in contrasts.items()}
            records.append(dict(bandwidth=float(bandwidth), penalty=penalty, **risks))
    best = min(records, key=lambda r: (r["TCY"], r["LP"]))
    kernel = np.exp(-d / best["bandwidth"])
    w = np.linalg.solve(kernel + best["penalty"]*np.eye(len(z)), y-y.mean())
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output/"observer.npz", z=z, w=w, center=y.mean(), bandwidth=best["bandwidth"])
    save_json(output/"selection.json", {"old_embedding_sha256":sha256(file),"selected":best,
              "grid":records,"primary_cv_loss":"TCY grouped out-of-fold P90; LP breaks ties",
              "weights_sha256":sha256(output/"observer.npz")})


def analyze(run, audio, output, protocol):
    cfg = load_json(protocol)
    design = load_json(run/"config.json")
    assert design["protocol_sha256"] == sha256(protocol) and design["noise_held"] == cfg["noise_seeds"]
    pilot = ROOT / "experiments/runs" / cfg["pilot_run"]
    local = ROOT / "local-data"
    probe = local / "vtl-signed-tcy-source-probe/source_probe.npz"
    assert sha256(probe) == cfg["probe_sha256"]
    states = load_json(run/"results/states.json")
    bases = load_json(run/"results/bases.json")
    old_q = {tuple(b["q"]) for b in load_json(pilot/"results/bases.json")}
    assert not old_q.intersection(tuple(b["q"]) for b in bases)
    by_pair = {}
    for b in bases:
        by_pair.setdefault(b["pair_id"], {})[b["role"]] = b
    assert len(by_pair) == 99 and len({b["base"] for b in bases}) == 198
    checkpoint = ROOT / "local-models/hubert-soft/hubert-soft-0d54a1f4.pt"
    assert sha256(checkpoint) == load_json(pilot/"results/observer.json")["checkpoint_sha256"]
    z = encode(states, audio, checkpoint, "cuda").astype(float)
    np.savez(output/"embeddings.npz", ids=[r["id"] for r in states], z=z.astype(np.float32))
    with np.load(probe) as p:
        j = list(p["fields"]).index(cfg["measure"])
        offset = p["TCY_offsets"][:,j]
        centroids, weight = p["TCY_centroids"], p["TCY_weights"][:,j]
    prior = load_json(pilot/"results/observer.json")
    linear = local/"vtl-signed-tcy-observer/observer.npz"
    assert sha256(linear) == prior["observer_sha256"]
    with np.load(linear) as p:
        lin_est = z @ p["weight"][:,list(p["fields"]).index(cfg["measure"])]
    assert sha256(output/"observer.npz") == load_json(output/"selection.json")["weights_sha256"]
    with np.load(output/"observer.npz") as p:
        kernel_est = p["center"] + np.exp(-distances(z,p["z"]) / p["bandwidth"]) @ p["w"]
    ix = {(s["base"], s["noise_seed"], tuple(s["flags"])): i for i,s in enumerate(states)}
    true = np.array([s[cfg["measure"]] for s in states])
    raw, obs = [], []
    for pair, bundle in sorted(by_pair.items()):
        base, donor = bundle["focal"], bundle["donor"]
        cat = base["category"]
        c = "aiu".index(cat)
        assert donor["category"] == cat and donor["base"] != base["base"]
        for noise in cfg["noise_seeds"]:
            start = ix.get((base["base"],noise,(0,0,0)))
            other = ix.get((donor["base"],noise,(0,0,0)))
            if start is None:
                continue
            for action, flags in (("TCY",(0,1,0)), ("LP",(1,0,0)), ("LP+TCY",(1,1,0))):
                end = ix.get((base["base"],noise,flags))
                if end is None:
                    continue
                delta = true[end] - true[start]
                delta_q = np.subtract(states[end]["q"], states[start]["q"])
                expected = np.zeros_like(delta_q)
                for flag, control in zip(flags, ("LP", "TCY", "JA")):
                    expected[design["parameter_indices"][control]] = flag * design["base_step"][control]
                np.testing.assert_allclose(delta_q, expected, atol=1e-12)
                key = dict(pair=pair, category=cat, base=base["base"], donor=donor["base"], noise=noise,
                           source=states[start]["id"], target=states[end]["id"], effect=float(delta))
                obs.append(dict(**key,action=action,linear=float(lin_est[end]-lin_est[start]),
                                kernel=float(kernel_est[end]-kernel_est[start])))
                if action == "TCY" and other is not None:
                    raw.append(dict(**key,native=offset[c]+(z[start]-centroids[c]) @ weight,
                                    substitution=offset[c]+(z[other]-centroids[c]) @ weight,
                                    category_mean=offset[c], action_only=float(offset.mean())))
    write_csv(run/"tables/frozen_probe.csv", raw)
    write_csv(run/"tables/observer_replication.csv", obs)
    tau = cfg["tau_hz"]
    metrics = {}
    for m in ("native","substitution","category_mean","action_only"):
        errors = np.array([abs(r[m]-r["effect"]) for r in raw])
        metrics[m] = dict(hits=int(sum(errors <= tau)), n=len(raw), mae=float(errors.mean()))
    # Analyze independent disjoint focal/donor pairs with both assigned noises.
    ids = sorted(p for p in by_pair if sum(r["pair"] == p for r in raw) == len(cfg["noise_seeds"]))
    categories = np.array([by_pair[p]["focal"]["category"] for p in ids])
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    samples = []
    for c in "aiu":
        k = np.flatnonzero(categories == c)
        samples.append(rng.choice(k, (cfg["bootstrap"]["replicates"],len(k)), replace=True))
    draw = np.concatenate(samples, axis=1)
    gains = {}
    for control in ("substitution","category_mean"):
        per_pair = np.array([np.mean([int(abs(r["native"]-r["effect"])<=tau)-int(abs(r[control]-r["effect"])<=tau)
                                     for r in raw if r["pair"]==p]) for p in ids])*100
        lower = np.quantile(per_pair[draw].mean(axis=1),cfg["bootstrap"]["lower_quantile"])
        gains[control] = dict(gain_pp=float(per_pair.mean()),lower_pp=float(lower))
    checks = {}
    for action, tolerance in (("TCY",tau),("LP",2.0)):
        selected = [r for r in obs if r["action"]==action]
        weakest = min(np.median([abs(r["effect"]) for r in selected if r["category"]==c]) for c in "aiu")
        checks[action] = {"n":len(selected), "weakest_median":float(weakest),"tau":tolerance}
        for model in ("kernel","linear"):
            absolute = [abs(r[model]-r["effect"]) for r in selected]
            checks[action][model+"_p90"] = float(np.quantile(absolute,.9))
        checks[action]["qualified"] = bool(len(selected)==198 and weakest>=4*tolerance
                                            and checks[action]["kernel_p90"]<=tolerance)
    save_json(run/"results/replication.json",dict(metrics=metrics,gains=gains,complete_base_pairs=len(ids),
              reproduced=bool(len(ids)==99 and all(r["lower_pp"]>cfg["min_gain_pp"] for r in gains.values())),
              observers=checks,embedding_sha256=sha256(output/"embeddings.npz"),
              observer_sha256=sha256(output/"observer.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit","score"))
    parser.add_argument("--run", required=True,type=Path)
    parser.add_argument("--output", required=True,type=Path)
    parser.add_argument("--audio", required=True,type=Path)
    parser.add_argument("--protocol", required=True,type=Path)
    args = parser.parse_args()
    if args.phase == "fit":
        pilot = ROOT/"experiments/runs"/load_json(args.protocol)["pilot_run"]
        fit_observer(pilot, ROOT/"local-data/vtl-signed-tcy-observer", args.output)
    else:
        analyze(args.run,args.audio,args.output,args.protocol)
