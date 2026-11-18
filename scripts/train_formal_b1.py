"""Train one shared residual predictor on audited formal B1 development routes."""
import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_b1_saved_predictions import stats, write_rows
from build_formal_b1_design import load_json
from research_common import ROOT, environment, save_json, sha256

sys.path.insert(0, str(ROOT / "src"))
from phoneme_embeddings.compositional import PhonemeReadout, SharedPredictor


def route_groups(indices, routes):
    groups = defaultdict(list)
    for i in indices:
        row = routes[i]
        groups[row["source"], row["target"]].append(i)
    return groups


def substitutions(labels, speakers, families):
    """Choose a different-family embedding of the same label and speaker."""
    substitute = np.full(len(labels), -1, dtype=np.int64)
    for cls in np.unique(labels):
        for speaker in np.unique(speakers):
            indices = np.flatnonzero((labels == cls) & (speakers == speaker))
            groups = defaultdict(list)
            for i in indices:
                groups[families[i]].append(i)
            if len(groups) > 1:
                members = list(groups.values())
                for i, group in enumerate(members):
                    other = members[(i + 1) % len(members)]
                    substitute[group] = np.resize(other, len(group))
    return substitute


def training_batches(groups, routes, pairs, codes, device):
    batches = {}
    for length in sorted({len(routes[ii[0]]["steps"]) for ii in groups.values()}):
        keys = [key for key, ii in groups.items() if len(routes[ii[0]]["steps"]) == length]
        max_orders = max(len(groups[key]) for key in keys)
        options = np.zeros((len(keys), max_orders, length), dtype=np.int64)
        counts = np.array([len(groups[key]) for key in keys])
        for j, key in enumerate(keys):
            options[j, :counts[j]] = codes[groups[key], :length]
        max_pairs = max(len(pairs[key]) for key in keys)
        recordings = np.zeros((len(keys), max_pairs, 2), dtype=np.int64)
        counts_pairs = np.array([len(pairs[key]) for key in keys])
        for j, key in enumerate(keys):
            recordings[j, :counts_pairs[j]] = pairs[key]
        batches[length] = (counts, counts_pairs, torch.as_tensor(options, device=device),
                           torch.as_tensor(recordings, device=device))
    return batches


def evaluate(predictions, inputs, readout, truth, labels, records, metadata, device):
    acoustic, routes, virtual = records
    source, target = acoustic.T
    mse = ((predictions - truth[target]) ** 2).mean(1)
    with torch.inference_mode():
        cls = readout(torch.as_tensor(predictions, device=device)).argmax(1).cpu().numpy()
    errors = cls != labels[target]
    boundaries = np.r_[0, np.flatnonzero((acoustic[1:] != acoustic[:-1]).any(1)) + 1]
    groups = acoustic[boundaries]
    counts = np.diff(np.r_[boundaries, len(acoustic)])
    avg_mse = np.add.reduceat(mse, boundaries, dtype=np.float64) / counts
    avg_error = np.add.reduceat(errors, boundaries, dtype=np.int64) / counts
    base = np.add.reduceat(inputs, boundaries) / counts
    if (counts > 1).any():
        centers = np.add.reduceat(predictions, boundaries, axis=0, dtype=np.float64) / counts[:, None]
        squares = ((predictions - np.repeat(centers, counts, axis=0)) ** 2).mean(1)
        dispersion = float((2 * np.add.reduceat(squares, boundaries)[counts > 1] / (counts[counts > 1] - 1)).mean())
    else:
        dispersion = None
    strata = [("all", np.ones(len(acoustic), dtype=bool)), ("virtual", virtual), ("real", ~virtual)]
    summary = []
    for name, mask in strata:
        used = np.add.reduceat(mask, boundaries, dtype=np.int64)
        keep = used > 0
        if not keep.any():
            continue
        group_mse = np.add.reduceat(mse * mask, boundaries, dtype=np.float64)[keep] / used[keep]
        group_error = np.add.reduceat(errors & mask, boundaries, dtype=np.int64)[keep] / used[keep]
        summary.append(dict(stratum=name, orders=len(set(routes[mask])), route_rows=int(mask.sum()),
                            pairs=int(keep.sum()), families=len(set(metadata[acoustic[mask].ravel()])),
                            phoneme_error=float(group_error.mean()), **stats(group_mse),
                            order_dispersion=dispersion if name == "all" else None))
    return summary, (groups, avg_mse, avg_error, base)


def validation_batches(groups, routes, pairs, codes, device):
    for length in sorted({len(routes[ii[0]]["steps"]) for ii in groups.values()}):
        flat = [(pair, route) for key, ids in groups.items() if len(routes[ids[0]]["steps"]) == length
                for pair in pairs[key] for route in ids]
        acoustic = np.array([pair for pair, _ in flat])
        route = np.array([i for _, i in flat])
        virtual = np.array([None in routes[i]["intermediate"] for i in route])
        yield length, (acoustic, route, virtual), torch.as_tensor(codes[route, :length], device=device)


def optimizer_step(model, optimizer, initial, actions, target):
    optimizer.zero_grad(set_to_none=True)
    loss = (model(initial, actions) - target).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return loss


def captured_step(cache, model, optimizer, initial, actions, target):
    length = actions.shape[1]
    if length not in cache:
        inputs = tuple(value.clone() for value in (initial, actions, target))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            loss = optimizer_step(model, optimizer, *inputs)
        cache[length] = (inputs, graph, loss)
    inputs, graph, loss = cache[length]
    for buffer, value in zip(inputs, (initial, actions, target)):
        buffer.copy_(value)
    graph.replay()
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arrays", "design", "readout", "run", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--axes", nargs="+", default=["order", "composition", "length2", "length3"])
    parser.add_argument("--widths", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 2026])
    args = parser.parse_args()
    if args.cuda_graphs and args.device != "cuda":
        parser.error("--cuda-graphs requires --device cuda")
    device = torch.device(args.device)
    if args.cuda_graphs:
        torch.cuda.set_stream(torch.cuda.Stream(device=device))
    torch.set_num_threads(4)
    design = load_json(args.design)
    assert sha256(args.arrays / "index.json") == design["array_index_sha256"]
    for relative, digest in design["array_sha256"].items():
        assert sha256(args.arrays / relative) == digest, relative
    for relative, digest in design["source_sha256"].items():
        assert sha256(ROOT / relative) == digest, relative
    folds = {fold: {key: np.load(args.arrays / fold / f"{key}.npy")
                    for key in ("x", "label", "speaker", "utterance")}
             for fold in ("train", "validation")}
    x = {k: torch.as_tensor(v["x"], device=device) for k, v in folds.items()}
    index = load_json(args.arrays / "index.json")
    labels = index["labels"]
    old_readout = ROOT / "experiments/runs/2026-11-18_full-development-capacity/results/readout.json"
    assert sha256(args.readout) == load_json(old_readout)["weights_sha256"]
    assert labels == load_json(old_readout)["labels"]
    readout = PhonemeReadout(x["train"].shape[1], len(labels)).to(device)
    readout.load_state_dict(torch.load(args.readout, map_location=device, weights_only=True))
    readout.eval().requires_grad_(False)
    family_ids = np.unique([r["family"] for r in index["utterances"]], return_inverse=True)[1]
    families = {f: family_ids[v["utterance"]] for f, v in folds.items()}
    with torch.inference_mode():
        source_prediction = {f: torch.cat([readout(chunk).argmax(1) for chunk in v.split(8192)])
                             for f, v in x.items()}
    prototypes = torch.stack([x["train"][folds["train"]["label"] == i].mean(0) for i in range(len(labels))])
    assert torch.isfinite(prototypes).all()
    class_input = {f: prototypes[code] for f, code in source_prediction.items()}
    substitute = {f: substitutions(v["label"], v["speaker"], families[f]) for f, v in folds.items()}
    routes = design["routes"]
    vocabulary = sorted({tuple(edit) for row in routes if row["known"] for edit in row["steps"]})
    vocabulary_ids = {edit: i for i, edit in enumerate(vocabulary)}
    codes = np.full((len(routes), 5), -1, dtype=np.int64)
    for i, row in enumerate(routes):
        if row["known"]:
            codes[i, :len(row["steps"])] = [vocabulary_ids[tuple(edit)] for edit in row["steps"]]
    pairs = {f: {(a, b): rows for a, b, rows in data} for f, data in design["pairs"].items()}
    old_features = load_json(ROOT / "configs/corpres_b1_features_v1.json")["labels"]
    states = [{k: str(v) for k, v in old_features[name]["features"].items()} for name in labels]
    by_state = {tuple(sorted(state.items())): i for i, state in enumerate(states)}
    target_data = folds["validation"]
    target_error = (source_prediction["validation"].cpu().numpy() != target_data["label"]).astype(float)
    predicted_source = source_prediction["validation"].cpu().numpy()
    args.output.mkdir(parents=True, exist_ok=False)
    args.run.mkdir(parents=True, exist_ok=False)
    save_json(args.run / "environment.json", environment())
    save_json(args.run / "config.json", {**vars(args), "arrays": str(args.arrays), "design": str(args.design),
              "readout": str(args.readout), "run": str(args.run), "output": str(args.output),
              "design_sha256": sha256(args.design), "readout_sha256": sha256(args.readout),
              "batch_size": 256, "lr": .001, "depth_rule": "depth 1; depth 2 at largest width, seed 17",
              "loss": "terminal MSE; disjoint recordings; no final test", "actions": vocabulary})
    models = [{"id": "frozen-development-readout", "relative_path": args.readout.as_posix(),
               "weights_sha256": sha256(args.readout)}]
    rows, learning = [], []
    paired_file = args.output / "paired_metrics.csv"
    for axis in args.axes:
        split = design["splits"][axis]
        groups = route_groups(split["train"], routes)
        validations = {"held": route_groups(split["validation"], routes),
                       "reference": route_groups(split["known_reference"], routes)}
        common = {key: ids for key, ids in groups.items()
                  if any(None in routes[i]["intermediate"] for i in ids)
                  and any(None not in routes[i]["intermediate"] for i in ids)}
        batches = training_batches(groups, routes, pairs["train"], codes, device)
        if axis == "order":
            observed = {key: [i for i in ids if None not in routes[i]["intermediate"]]
                        for key, ids in common.items()}
            matched = {suite: {key: ids for key, ids in selected.items() if key in common}
                       for suite, selected in validations.items()}
            comparisons = {"real_training": training_batches(observed, routes, pairs["train"], codes, device),
                           "formal_training": training_batches(common, routes, pairs["train"], codes, device)}
        else:
            comparisons, matched = {}, {}
        val = {suite: list(validation_batches(selected, routes, pairs["validation"], codes, device))
               for suite, selected in validations.items()}
        val_matched = {suite: list(validation_batches(selected, routes, pairs["validation"], codes, device))
                       for suite, selected in matched.items()}
        conditions = ["no_action", "fixed_path", "variable_paths", "action_only", "class_input"]
        fits = [(condition, width, 1, seed, batches) for condition in conditions
                for width in args.widths for seed in args.seeds
                if condition in ("no_action", "fixed_path", "variable_paths") or width == max(args.widths)]
        fits.extend((c, max(args.widths), 2, args.seeds[0], batches) for c in ("fixed_path", "variable_paths"))
        fits.extend((c, max(args.widths), 1, seed, batch) for c, batch in comparisons.items() for seed in args.seeds)
        fits.extend((c, 0, 0, 0, None) for c in ("identity", "symbolic_prototype", "oracle_prototype", "real_target"))
        baseline = {}
        for condition, width, depth, seed, batches_for_fit in fits[-4:] + fits[:-4]:
            info = dict(axis=axis, model=condition, width=width, depth=depth, seed=seed)
            parameters, calls, draws, model = 0, 0, 0, None
            draw_hash = hashlib.sha256()
            if batches_for_fit is not None:
                torch.manual_seed(seed)
                pair_rng = np.random.default_rng(seed)
                order_rng = np.random.default_rng(seed + 10000)
                model = SharedPredictor(x["train"].shape[1], len(vocabulary), width=width, depth=depth,
                                        conditional=condition != "no_action").to(device)
                parameters = sum(p.numel() for p in model.parameters())
                optimizer = torch.optim.Adam(model.parameters(), lr=.001, capturable=args.cuda_graphs)
                captured = {}
                lengths = sorted(batches_for_fit)
                weights = np.array([len(batches_for_fit[d][0]) for d in lengths])
                for step in range(args.steps):
                    length = pair_rng.choice(lengths, p=weights / weights.sum())
                    count, n_pairs, options, recordings = batches_for_fit[length]
                    endpoint = pair_rng.integers(len(count), size=256)
                    pair = np.floor(pair_rng.random(256) * n_pairs[endpoint]).astype(int)
                    draw_hash.update(np.array([length], dtype="<i8").tobytes())
                    draw_hash.update(np.asarray([endpoint, pair], dtype="<i8").tobytes())
                    order = np.floor(order_rng.random(256) * count[endpoint]).astype(int)
                    if condition in ("fixed_path", "no_action"):
                        order[:] = 0
                    source, target = recordings[endpoint, pair].T
                    initial = class_input["train"][source] if condition == "class_input" else x["train"][source]
                    if condition == "action_only":
                        initial = torch.zeros_like(initial)
                    sequence = options[endpoint, order]
                    if step == 0:
                        with torch.no_grad():
                            terminal = model(initial[:8], sequence[:8])
                            independent = torch.cat([model(z[None], action[None])
                                                     for z, action in zip(initial[:8], sequence[:8])])
                            torch.testing.assert_close(terminal, independent, atol=1e-6, rtol=1e-5)
                    target_vectors = x["train"][target]
                    if args.cuda_graphs and step >= 3:
                        loss = captured_step(captured, model, optimizer, initial, sequence, target_vectors)
                    else:
                        loss = optimizer_step(model, optimizer, initial, sequence, target_vectors)
                    calls += length * len(source)
                    draws += len(source)
                    if step % 100 == 0 or step + 1 == args.steps:
                        learning.append({**info, "step": step + 1, "loss": float(loss.detach())})
                assert all(int(state["step"].item()) == args.steps for state in optimizer.state.values())
                model.eval()
                output = args.output / f"{axis}-{condition}-{width}-d{depth}-{seed}.pt"
                torch.save(model.state_dict(), output)
                models.append({"id": output.stem, "relative_path": output.as_posix(), "weights_sha256": sha256(output)})
            scopes = [("matched", val_matched)] if condition in comparisons else [("all", val)]
            if condition == "symbolic_prototype" and val_matched:
                scopes.append(("matched", val_matched))
            paired = []
            for scope, suites in scopes:
                for suite, collections in suites.items():
                    for length, records, steps in collections:
                        acoustic, route_ids, virtual = records
                        s, t = acoustic.T
                        device_source = torch.as_tensor(s, device=device)
                        with torch.inference_mode():
                            if model is not None:
                                initial = (class_input["validation"][s] if condition == "class_input"
                                           else x["validation"][s])
                                if condition == "action_only":
                                    initial = torch.zeros_like(initial)
                                prediction = model(initial, steps)
                            elif condition == "real_target":
                                prediction = x["validation"][t]
                            elif condition == "oracle_prototype":
                                prediction = prototypes[target_data["label"][t]]
                            elif condition == "symbolic_prototype":
                                cache = {}
                                for route_id, cls in set(zip(route_ids, predicted_source[s])):
                                    state = states[cls].copy()
                                    for feature, start, end in routes[route_id]["steps"]:
                                        if state.get(feature) != start:
                                            break
                                        state[feature] = end
                                    else:
                                        cache[route_id, cls] = by_state.get(tuple(sorted(state.items())), cls)
                                        continue
                                    cache[route_id, cls] = cls
                                prediction = prototypes[[cache[i, j] for i, j in zip(route_ids, predicted_source[s])]]
                            else:
                                prediction = x["validation"][device_source]
                        key = (scope, suite, length)
                        summary, compact = evaluate(prediction.cpu().numpy(), target_error[t], readout,
                                                    target_data["x"], target_data["label"], records,
                                                    families["validation"], device)
                        for row in summary:
                            rows.append({**info, "scope": scope, "suite": suite, "length": length,
                                         "parameters": parameters, "operator_calls": calls,
                                         "terminal_draws": draws, "draw_sha256": draw_hash.hexdigest(), **row})
                        groups_eval, mse, error, real_error = compact
                        if condition == "symbolic_prototype":
                            baseline[key] = compact
                        ref_groups, ref_mse, ref_error, _ = baseline.get(key, compact)
                        assert np.array_equal(groups_eval, ref_groups)
                        for (a, b), gm, ge, re, bm, be in zip(groups_eval, mse, error, real_error, ref_mse, ref_error):
                            paired.append({**info, "scope": scope, "suite": suite, "length": length,
                                           "source": a, "target": b, "source_family": families["validation"][a],
                                           "target_family": families["validation"][b], "mse": gm, "error": ge,
                                           "real_error": re, "symbolic_mse_gain": bm - gm,
                                           "symbolic_error_gain": be - ge})
                        if condition == "variable_paths":
                            available = substitute["validation"][s] >= 0
                            if available.any():
                                with torch.inference_mode():
                                    replacement = model(x["validation"][substitute["validation"][s[available]]], steps[available])
                                selected = (acoustic[available], route_ids[available], virtual[available])
                                for variant, state in (("substituted", replacement), ("native_matched", prediction[available])):
                                    sub_rows, _ = evaluate(state.cpu().numpy(), target_error[t[available]], readout,
                                                           target_data["x"], target_data["label"], selected,
                                                           families["validation"], device)
                                    for row in sub_rows:
                                        rows.append({**info, "model": variant, "scope": scope, "suite": suite,
                                                     "length": length, "parameters": parameters,
                                                     "operator_calls": calls, "terminal_draws": draws,
                                                     "draw_sha256": draw_hash.hexdigest(), **row})
            if paired:
                first = not paired_file.exists()
                with paired_file.open("a", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
                    if first:
                        writer.writeheader()
                    writer.writerows(paired)
            print(axis, condition, width, depth, seed, flush=True)
        write_rows(args.run / "tables" / "metrics.csv", rows)
        write_rows(args.run / "tables" / "learning.csv", learning)
        save_json(args.run / "models.json", models)
    save_json(args.run / "results" / "external.json",
              {"paired_metrics_sha256": sha256(args.output / "paired_metrics.csv"),
               "paired_metrics_path": (args.output / "paired_metrics.csv").as_posix()})


if __name__ == "__main__":
    main()
