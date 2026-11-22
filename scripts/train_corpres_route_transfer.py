"""Fit on natural B1 contrasts, compare matched JD2 initializations, then score."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from build_formal_b1_design import inventory
from phoneme_embeddings.compositional import PhonemeReadout, SharedPredictor
from research_common import environment, save_json, sha256
from score_h4_hubert_routes import (
    binomial_upper, observe, open_split, read_json, score_rows,
    train_dataset, verify_independence, write_rows,
)


RUNS = Path("experiments/runs")
LOCAL = Path("local-data")
JD2 = {
    "hubert": (Path("configs/h4_hubert_routes_v1.json"), LOCAL / "h4-hubert-routes", RUNS / "2026-11-21_h4-hubert-continuous-routes"),
    "contentvec-l0": (LOCAL / "h4-contentvec-routes-cuda/scoring_config.json", LOCAL / "h4-contentvec-routes-cuda/l0", RUNS / "2026-11-21_h4-contentvec-continuous-routes/l0"),
    "contentvec-l12": (LOCAL / "h4-contentvec-routes-cuda/scoring_config.json", LOCAL / "h4-contentvec-routes-cuda/l12", RUNS / "2026-11-21_h4-contentvec-continuous-routes/l12"),
    "wavjepa": (LOCAL / "h4-wavjepa-routes/scoring_config.json", LOCAL / "h4-wavjepa-routes/l12", RUNS / "2026-11-21_h4-wavjepa-continuous-routes/l12"),
}
INITIALIZATIONS = ("scratch", "corpres", "corpres_no_action")


def fingerprint(path):
    return dict(path=path.as_posix(), sha256=sha256(path))


def check(item):
    path = Path(item["path"])
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen file changed: {path}")
    return path


def atom(edge):
    return tuple(str(edge[field]) for field in ("feature", "from", "to"))


def prepare_design(cfg, cache):
    graph = read_json(Path(cfg["graph"]))
    labels = sorted(graph["labels"])
    names = {label: i for i, label in enumerate(labels)}
    tokens = read_json(cache / "tokens.json")
    codes = {code: i for i, code in enumerate(sorted({atom(edge) for edge in graph["train_edges"]}))}
    edges = {(e["source"], e["target"]): (codes[atom(e)],) for e in graph["train_edges"]}
    hold = len(codes)
    token_labels = np.array([names[row["label"]] for row in tokens])
    families = np.array([row["family"] for row in tokens])
    buckets, splits = defaultdict(list), defaultdict(list)
    for i, row in enumerate(tokens):
        buckets[row["fold"], row["speaker"], row["label"]].append(i)
        splits[row["fold"]].append(i)
    speakers = {fold: sorted({tokens[i]["speaker"] for i in ids}) for fold, ids in splits.items()}

    def pairs(fold, a, b, limit, generator, donor=False):
        result = []
        for speaker in speakers[fold]:
            source = np.asarray(buckets.get((fold, speaker, a), ()), dtype=int)
            target = np.asarray(buckets.get((fold, speaker, b), ()), dtype=int)
            i, j = np.where(families[source, None] != families[target])
            if donor:
                # At least three families are needed to give all three different observations.
                if len(np.unique(families[source])) < 3:
                    continue
            selection = generator.choice(len(i), min(limit, len(i)), replace=False)
            for s, t in zip(source[i[selection]], target[j[selection]], strict=True):
                d = -1
                if donor:
                    eligible = source[(families[source] != families[s]) & (families[source] != families[t])]
                    d = int(generator.choice(eligible))
                result.append((int(s), int(t), d))
        return result

    rng = np.random.default_rng(cfg["seed"])
    training = [(s,t,c[0]) for (a,b),c in sorted(edges.items())
                for s,t,_ in pairs("train",a,b,cfg["pairs_per_speaker_edge"],rng)]
    training.extend((i,i,hold) for i in splits["train"])
    paths = defaultdict(list)
    for endpoints, code in edges.items():
        paths[1, endpoints].append(code)
    routes, route_sources = inventory()
    for route in routes:
        steps = route["steps"]
        pair = route["source"], route["target"]
        if len(steps) in cfg["composition_lengths"] and pair not in edges and all(code in codes for code in steps):
            paths[len(steps), pair].append(tuple(codes[step] for step in steps))
    # Fixed-size batches of all orders; group is the unique observational token pair.
    evaluation, coverage = {}, []
    for fold in ("validation", "test"):
        for length in [1, *cfg["composition_lengths"]]:
            arrays, groups = [], 0
            for (steps, (a,b)), orders in sorted(paths.items()):
                if steps != length:
                    continue
                selected = pairs(fold,a,b,cfg["evaluation_pairs"],rng,donor=True)
                if selected:
                    coverage.append(dict(fold=fold, steps=length, source=a, target=b,
                                         pairs=len(selected), orders=len(orders)))
                for s,t,d in selected:
                    arrays.extend((s,t,d,groups,*order) for order in orders)
                    groups += 1
            if not groups:
                raise ValueError(f"No usable evaluation pairs in {fold}, length {length}")
            evaluation[fold,length] = np.asarray(arrays, dtype=np.int64)
    return dict(labels=labels, token_labels=token_labels, codes=codes, n_actions=hold+1,
                train=np.asarray(training, dtype=np.int64), splits=splits,
                evaluation=evaluation, coverage=coverage, route_sources=route_sources)


def embeddings(cache, name):
    file = cache / f"{name}.npy"
    group = "contentvec" if name.startswith("contentvec") else name
    expected = read_json(cache / f"{group}-encoding.json")["vectors"][name]
    if sha256(file) != expected:
        raise ValueError(f"Invalid CORPRES vector file: {file}")
    return np.load(file, mmap_mode="r")


def create_model(dims, actions, width, seed, conditional=True):
    torch.manual_seed(seed)
    return SharedPredictor(dims, actions, width, depth=1, conditional=conditional).cuda()


def fit_adam(model, objective, count, cfg, seed):
    rng = np.random.default_rng(seed)
    samples = torch.as_tensor(rng.integers(count, size=(cfg["updates"],cfg["batch"])),device="cuda")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], capturable=True, foreach=False)
    warm_steps = 3
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in samples[:warm_steps]:
            opt.zero_grad(set_to_none=True)
            objective(i).backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(stream)
    if len(samples) > warm_steps:
        static = samples[warm_steps].clone()
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        # Capture records the static graph. Each replay uses one registered minibatch.
        with torch.cuda.graph(graph):
            objective(static).backward()
            opt.step()
        for indices in samples[warm_steps:]:
            static.copy_(indices)
            graph.replay()
        torch.cuda.current_stream().synchronize()
    return model


def fit_operator(model, x, y, codes, cfg, seed):
    def objective(i):
        predicted = F.normalize(model.step(x[i], codes[i]), dim=-1)
        return (predicted-y[i]).square().mean()
    return fit_adam(model,objective,len(x),cfg,seed)


def fit_readout(x, y, classes, cfg, seed):
    torch.manual_seed(seed)
    model = PhonemeReadout(x.shape[1], classes).cuda()
    return fit_adam(model,lambda i:F.cross_entropy(model(x[i]),y[i]),len(x),cfg,seed)


def save_weights(model, root, name):
    path = root / (name + ".pt")
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, path)
    return fingerprint(path)


def transfer_body(target, origin, dim):
    # Keep the fresh JD2 command columns exactly as initialized for scratch.
    old = origin.state_dict()
    merged = target.state_dict()
    merged.update({k:v for k,v in old.items() if k != "input.weight"})
    merged["input.weight"][:, :dim] = old["input.weight"][:, :dim]
    target.load_state_dict(merged)


def pair_digests(design):
    batches = {"train": design["train"], **{f"{fold}-{length}": a for (fold,length),a in design["evaluation"].items()}}
    return {name:hashlib.sha256(a.tobytes()).hexdigest() for name,a in batches.items()}


def fit(cfg, protocol, cache, run, design, routes=JD2):
    output = run / "fit.json"
    if output.exists():
        raise FileExistsError(f"Fit already frozen: {output}")
    training = design["train"]
    selected = np.array(design["splits"]["train"])
    ix = np.full(len(design["token_labels"]), -1, dtype=np.int64)
    ix[selected] = np.arange(len(selected))
    s,t = ix[training[:, :2]].T
    if min(s.min(),t.min()) < 0:
        raise ValueError("Non-training token in the fit design")
    codes = torch.as_tensor(training[:,2], device="cuda")
    classes = len(design["labels"])
    y = torch.as_tensor(design["token_labels"][selected], device="cuda")
    metadata = {}
    train_parts = [protocol, cache / "tokens.json", Path(cfg["graph"]), Path(cfg["inventory"])]
    for name,(jdconfig, directory, previous) in routes.items():
        bank = torch.as_tensor(embeddings(cache,name)[selected], device="cuda")
        dim = bank.shape[1]
        weights = cache / "weights" / name
        prior_cfg = read_json(jdconfig)
        if any(cfg[k] != prior_cfg[k] for k in ("widths","updates","batch","learning_rate")) or cfg["seeds"] != prior_cfg["train_seeds"]:
            raise ValueError(f"JD2 training budget differs from the archive for {name}")
        verify_independence(directory, ("train", "cal"))
        jdtrain = open_split(jdconfig, directory / "train")
        jx,jy,ja,_,_ = train_dataset(jdtrain)
        n_jd = len(jdtrain)*2+1
        train_parts.extend([cache / f"{name}.npy", jdconfig, previous / "results/frozen.json"])
        train_parts.extend(directory / "train" / f for f in ("states.json","vectors.npz","encoding.json","provenance.json"))
        readouts, operators = [], []
        for seed in cfg["seeds"]:
            readout = fit_readout(bank, y, classes, cfg, seed)
            readouts.append(dict(seed=seed, **save_weights(readout,weights,f"readout-{seed}")))
        source, target = bank[s], bank[t]
        for width in cfg["widths"]:
            for seed in cfg["seeds"]:
                real, initialized = {}, {}
                for mode in ("command","no_action"):
                    model = create_model(dim,design["n_actions"],width,seed,conditional=mode=="command")
                    real[mode] = fit_operator(model,source,target,codes,cfg,seed)
                for mode,origin in zip(INITIALIZATIONS, (None,real["command"],real["no_action"]), strict=True):
                    model = create_model(dim,n_jd,width,seed)
                    if origin is not None:
                        transfer_body(model,origin,dim)
                    fit_operator(model,jx,jy,ja,cfg,seed)
                    initialized[mode] = save_weights(model,weights,f"jd2-{mode}-{width}-{seed}")
                operators.append(dict(width=width,seed=seed,
                                      parameters=sum(p.numel() for p in real["command"].parameters()),
                                      real={mode:save_weights(model,weights,f"corpres-{mode}-{width}-{seed}")
                                            for mode,model in real.items()}, jd2=initialized))
                print(name, width, seed, "CORPRES/JD2 weights frozen", flush=True)
        metadata[name] = dict(dim=dim, jd_actions=n_jd, jd2_pairs=len(jx), readouts=readouts, operators=operators)
    write_rows(run / "tables/route_support.csv", design["coverage"])
    save_json(output, dict(n_actions=design["n_actions"], train_pairs=len(training), hold_pairs=len(selected),
                           training_inputs=[fingerprint(p) for p in dict.fromkeys(train_parts)],
                           models=metadata, route_sources=design["route_sources"],
                           pair_sha256=pair_digests(design),
                           device=torch.cuda.get_device_name(), environment=environment()))


def restore(model, item):
    model.load_state_dict(torch.load(check(item), map_location="cpu", weights_only=True))
    return model.eval()


def quantiles(values):
    return dict(mse=float(values.mean()), mse_p50=float(np.median(values)), mse_p90=float(np.quantile(values,.9)))


@torch.inference_mode()
def corpus_metrics(vectors, labels, means, readout, trained, paths, mode):
    s,t,d,groups = paths[:, :4].T
    order = torch.as_tensor(paths[:, 4:], device="cuda")
    all_mse, all_correct, all_spread = [], [], []
    counts = np.bincount(groups)
    orders = int(counts[0])
    if not np.all(counts == orders):
        raise ValueError("Missing order in a formal composition")
    for i in range(0,len(paths),512*orders):
        j = i+512*orders
        source, target = s[i:j], t[i:j]
        truth = vectors[target]
        if mode == "true_target":
            answer = truth
        elif mode == "target_mean":
            answer = means[labels[target]]
        else:
            answer = (vectors[d[i:j]] if mode=="donor" else means[labels[source]] if mode=="source_mean"
                      else vectors[source])
            if mode != "identity":
                model = trained["no_action" if mode=="no_action" else "command"]
                for code in order[i:j].T:
                    answer = F.normalize(model.step(answer,code), dim=-1)
        mse = (answer-truth).square().mean(1)
        correct = readout(answer).argmax(1) == labels[target]
        all_mse.append(mse.reshape(-1,orders).mean(1).cpu().numpy())
        all_correct.append(correct.reshape(-1,orders).float().mean(1).cpu().numpy())
        if orders > 1:
            spread = 2*answer.reshape(-1,orders,answer.shape[-1]).var(1,correction=1).mean(1)
            all_spread.append(spread.cpu().numpy())
    return dict(pairs=len(counts), route_rows=len(paths), accuracy=float(np.concatenate(all_correct).mean()),
                order_mse=float(np.concatenate(all_spread).mean()) if all_spread else "",
                **quantiles(np.concatenate(all_mse)))


@torch.inference_mode()
def evaluate(cfg, cache, run, design, routes=JD2):
    frozen = read_json(run / "fit.json")
    for item in frozen["training_inputs"]:
        check(item)
    if frozen["n_actions"] != design["n_actions"]:
        raise ValueError("Action inventory changed")
    if frozen["pair_sha256"] != pair_digests(design):
        raise ValueError("Token or route pair sampling changed after fit")
    labels = torch.as_tensor(design["token_labels"],device="cuda")
    readout_rows, natural, causal = [], [], []
    inputs = []
    if set(frozen["models"]) != set(routes):
        raise ValueError("Evaluation does not reference the same registered encoders")
    for name,(jdconfig,directory,previous) in routes.items():
        z = torch.as_tensor(np.array(embeddings(cache,name)),device="cuda")
        stored = frozen["models"][name]
        dim = z.shape[1]
        classes = len(design["labels"])
        train_ids = design["splits"]["train"]
        means = torch.stack([z[np.asarray(train_ids)[design["token_labels"][train_ids]==i]].mean(0)
                             for i in range(classes)])
        means = F.normalize(means,dim=-1)
        if not torch.isfinite(means).all():
            raise ValueError("Missing training target label")
        readouts = {info["seed"]:restore(PhonemeReadout(dim,classes).cuda(),info) for info in stored["readouts"]}
        for fold in ("validation","test"):
            idx = design["splits"][fold]
            for seed, decoder in readouts.items():
                gold = labels[idx]
                matches = decoder(z[idx]).argmax(1) == gold
                macro = [matches[gold==i].float().mean().item() for i in gold.unique()]
                readout_rows.append(dict(encoder=name,fold=fold,seed=seed,n=len(idx),labels=len(macro),
                                         accuracy=matches.float().mean().item(),macro_accuracy=float(np.mean(macro))))
        verify_independence(directory, ("train","cal","test"))
        panel = open_split(jdconfig,directory/"test")
        prior = read_json(previous/"results/frozen.json")
        calibration = {(r["family"],r["mode"]):r for r in prior["calibration"]}
        target = read_json(jdconfig)["threshold"]
        reference = {r["family"]:r for r in observe(panel,target,calibration) if r["mode"]=="crop"}
        alpha = .05/(2*len(routes)*len(panel)*len(INITIALIZATIONS)*len(stored["operators"]))
        inputs.extend(directory/"test"/f for f in ("states.json","vectors.npz","encoding.json","provenance.json"))
        for entry in stored["operators"]:
            width, seed = entry["width"], entry["seed"]
            models = {mode:restore(create_model(dim,design["n_actions"],width,seed,mode=="command"),info)
                      for mode,info in entry["real"].items()}
            for (fold,length), paths in design["evaluation"].items():
                modes = ["command","no_action","donor","source_mean"]
                if width == cfg["widths"][0]:
                    modes.extend(("identity","target_mean","true_target"))
                for mode in modes:
                    real = corpus_metrics(z,labels,means,readouts[seed],models,paths,mode)
                    natural.append(dict(encoder=name,width=width,seed=seed,fold=fold,steps=length,mode=mode,**real))
            scratch = {}
            for mode,item in entry["jd2"].items():
                model = restore(create_model(dim,stored["jd_actions"],width,seed),item)
                for fi,(family,data) in enumerate(panel.items()):
                    ref, n = reference[family], len(data["bases"])
                    tau = ref["tau"]
                    rows = list(score_rows(model,fi,data,None,"command",family,tau,stored["jd_actions"]-1))
                    ab, ba, order, first_a, first_b = (np.array([r[k] for r in rows]).reshape(n,-1)
                                                       for k in ("end_ab","end_ba","order","intermediate_a","intermediate_b"))
                    joint = (np.maximum.reduce((ab,ba,order)) <= tau).all(1)
                    error = ((ab**2+ba**2)/2).mean(1)
                    if mode=="scratch":
                        scratch[family] = (joint,error)
                    base, base_error = scratch[family]
                    hits = int(joint.sum())
                    causal.append(dict(encoder=name,width=width,seed=seed,mode=mode,family=family,n=n,
                                       qualified=ref["endpoint_qualified"] and calibration[family,"crop"]["endpoint_qualified"],
                                       tau=tau, hits=hits, lower=1-binomial_upper(n-hits,n,alpha),
                                       upper=binomial_upper(hits,n,alpha), target=target,
                                       ab_hits=int((ab<=tau).all(1).sum()), ba_hits=int((ba<=tau).all(1).sum()),
                                       order_hits=int((order<=tau).all(1).sum()),
                                       intermediate_hits=int((np.maximum(first_a,first_b)<=tau).all(1).sum()),
                                       gain=int((joint&~base).sum()), loss=int((~joint&base).sum()),
                                       mean_error_vs_scratch=float((error-base_error).mean()),
                                       **quantiles(error)))
            print(name,width,seed,"scored CORPRES and JD2",flush=True)
        write_rows(run/"tables/phoneme_readouts.csv",readout_rows)
        write_rows(run/"tables/corpres.csv",natural)
        write_rows(run/"tables/jd2.csv",causal)
    save_json(run/"evaluation_inputs.json",[fingerprint(p) for p in inputs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit","evaluate"), required=True)
    parser.add_argument("--config",type=Path,default=Path("configs/corpres_route_transfer_v1.json"))
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--ssl-run","--wavlm-run",dest="ssl_run",type=Path,
                        help="Use only the encoder selected in this JD2 run.")
    parser.add_argument("--ssl-cache","--wavlm-cache",dest="ssl_cache",type=Path)
    parser.add_argument("--ssl-name",choices=("wavlm","mms"),default="wavlm")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    config = read_json(args.config)
    design = prepare_design(config,args.cache)
    routes = JD2
    if args.ssl_run is not None:
        if args.ssl_cache is None:
            parser.error("--ssl-cache is required with --ssl-run")
        preceding = read_json(RUNS/"2026-11-21_corpres-route-transfer/fit.json")
        if pair_digests(design) != preceding["pair_sha256"]:
            raise ValueError("CORPRES pairs differ from the common benchmark")
        layer = f'l{read_json(args.ssl_run/"layer_selection.json")["layer"]}'
        routes = {args.ssl_name: (args.ssl_cache/"scoring_config.json", args.ssl_cache/layer, args.ssl_run/layer)}
    if args.phase=="fit":
        fit(config,args.config,args.cache,args.run,design,routes)
    else:
        evaluate(config,args.cache,args.run,design,routes)
