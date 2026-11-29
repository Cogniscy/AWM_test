"""Audit the frozen formal B1 baseline and validate one prototype-residual revision."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_b1_saved_predictions import stats, write_rows
from phoneme_embeddings.compositional import PhonemeReadout, SharedPredictor
from research_common import ROOT, artifact_inventory, environment, save_json, sha256, utc_now
from train_formal_b1 import (captured_step, evaluate, load_json, optimizer_step, route_groups, substitutions,
                             training_batches, validation_batches)

EARLIER = Path("experiments/runs/2026-11-18_formal-b1-transfer")
RUN = Path("experiments/runs/2026-11-29_corpres-confirmatory-selection")
ARRAYS = Path("local-data/corpres-b1-individual-arrays")
OLD_WEIGHTS = Path("local-data/formal-b1-transfer-models")
PROTOCOL = Path("configs/corpres_b1_prototype_residual_v1.json")


def check(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def file_ref(path):
    return dict(path=path.as_posix(), sha256=sha256(path))


def verify_inputs():
    previous = load_json(EARLIER / "manifest.json")
    for artifact in previous["artifacts"]:
        check(EARLIER / artifact["path"], artifact["sha256"])
    cfg = load_json(EARLIER / "config.json")
    design_path = Path(cfg["design"])
    check(design_path, cfg["design_sha256"])
    design = load_json(design_path)
    check(ARRAYS / "index.json", design["array_index_sha256"])
    inputs = [file_ref(path) for path in (EARLIER / "manifest.json", design_path, ARRAYS / "index.json")]
    for base, source in ((ARRAYS, "array_sha256"), (ROOT, "source_sha256")):
        for relative, digest in design[source].items():
            path = base / relative
            check(path, digest)
            inputs.append(dict(path=Path(relative).as_posix() if base == ROOT else path.as_posix(), sha256=digest))
    models = load_json(EARLIER / "models.json")
    for item in models:
        check(Path(item["relative_path"]), item["weights_sha256"])
    check(Path(cfg["readout"]), cfg["readout_sha256"])
    paired = load_json(EARLIER / "results/external.json")
    check(Path(paired["paired_metrics_path"]), paired["paired_metrics_sha256"])
    inputs.append(dict(path=paired["paired_metrics_path"], sha256=paired["paired_metrics_sha256"]))
    if design["final_test_loaded"] or set(design["pairs"]) != {"train", "validation"}:
        raise ValueError("Only the registered development design is permitted")
    return cfg, design, inputs, models


def symbolic_table(labels, routes):
    desc = load_json(Path("configs/corpres_b1_features_v1.json"))["labels"]
    states = [{k: str(v) for k, v in desc[label]["features"].items()} for label in labels]
    registered = {tuple(sorted(state.items())): i for i, state in enumerate(states)}
    table = np.tile(np.arange(len(labels)), (len(routes), 1))
    for i, route in enumerate(routes):
        if not route["known"]:
            continue
        for cls, state in enumerate(states):
            edited = state.copy()
            for feature, start, end in route["steps"]:
                if edited.get(feature) != start:
                    break
                edited[feature] = end
            else:
                table[i, cls] = registered.get(tuple(sorted(edited.items())), cls)
    return table


def load_development(cfg, design, device):
    index = load_json(ARRAYS / "index.json")
    labels = index["labels"]
    reference = load_json(Path("experiments/runs/2026-11-18_full-development-capacity/results/readout.json"))
    if labels != reference["labels"] or cfg["readout_sha256"] != reference["weights_sha256"]:
        raise ValueError("Frozen readout has a different label order or checkpoint")
    families = np.unique([r["family"] for r in index["utterances"]], return_inverse=True)[1]
    folds = {}
    for name in ("train", "validation"):
        data = {k: np.load(ARRAYS / name / f"{k}.npy", allow_pickle=False)
                for k in ("x", "label", "speaker", "utterance")}
        data["family"] = families[data["utterance"]]
        data["vectors"] = torch.as_tensor(data["x"], device=device)
        folds[name] = data
    train, validation = folds.values()
    for key in ("speaker", "utterance", "family"):
        if np.intersect1d(train[key], validation[key]).size:
            raise ValueError(f"Train and validation share {key} identities")
    readout = PhonemeReadout(train["x"].shape[1], len(labels)).to(device)
    readout.load_state_dict(torch.load(cfg["readout"], map_location=device, weights_only=True))
    readout.eval().requires_grad_(False)
    prototypes = torch.stack([train["vectors"][train["label"] == i].mean(0) for i in range(len(labels))])
    if not torch.isfinite(prototypes).all():
        raise ValueError("A train-only class prototype is invalid")
    with torch.inference_mode():
        for data in folds.values():
            data["predicted"] = torch.cat([readout(v).argmax(1) for v in data["vectors"].split(8192)])
            data["centered"] = data["vectors"] - prototypes[data["predicted"]]
    vocab = {tuple(a): i for i, a in enumerate(cfg["actions"])}
    routes = design["routes"]
    codes = np.full((len(routes), 5), -1, dtype=np.int64)
    for i, row in enumerate(routes):
        if row["known"]:
            codes[i, :len(row["steps"])] = [vocab[tuple(edit)] for edit in row["steps"]]
    sym = torch.as_tensor(symbolic_table(labels, routes), device=device)
    pairs = {fold: {(a, b): seq for a, b, seq in data} for fold, data in design["pairs"].items()}
    for fold, path_pairs in pairs.items():
        data = folds[fold]
        known = {label: i for i, label in enumerate(labels)}
        for (left_label, right_label), seq in path_pairs.items():
            left, right = np.asarray(seq).T
            if (np.any(data["family"][left] == data["family"][right])
                    or np.any(data["utterance"][left] == data["utterance"][right])
                    or np.any(data["speaker"][left] != data["speaker"][right])
                    or np.any(data["label"][left] != known[left_label])
                    or np.any(data["label"][right] != known[right_label])):
                raise ValueError(f"Invalid development pair: {fold} {left_label} {right_label}")
    return folds, readout, prototypes, codes, sym, pairs


def clean_substitutions(panel):
    """Pick same-speaker/class donors whose families differ from both clips."""
    groups = defaultdict(list)
    for i, key in enumerate(zip(panel["label"], panel["speaker"], strict=True)):
        groups[key].append(i)
    pool = {k: np.asarray(v) for k, v in groups.items()}

    def select(source, target):
        choices = []
        for a, b in zip(source, target, strict=True):
            members = pool[panel["label"][a], panel["speaker"][a]]
            families = panel["family"][members]
            eligible = members[(families != panel["family"][a]) & (families != panel["family"][b])]
            key = hashlib.blake2b(f"2026/{a}/{b}".encode("ascii"), digest_size=8).digest()
            choices.append(eligible[int.from_bytes(key, "little") % len(eligible)] if len(eligible) else -1)
        return np.asarray(choices)

    return select


def diagnostics(run, cfg, design, data, device, inputs, models):
    folds, readout, prototypes, codes, sym, pairs = data
    val = folds["validation"]
    historical_sub = substitutions(val["label"], val["speaker"], val["family"])
    donor = clean_substitutions(val)
    goal_error = val["predicted"].cpu().numpy() != val["label"]
    old = {(r["axis"], r["model"], int(r["width"]), int(r["seed"]), int(r["length"])): r
           for r in csv_rows(EARLIER / "tables/metrics.csv") if r["suite"] == "held" and r["scope"] == "all"
           and r["stratum"] == "all" and int(r["depth"]) in (0, 1)}
    aggregate, paired_rows, directions = [], [], []
    checked = 0
    routes = design["routes"]
    for axis, split in design["splits"].items():
        sets = route_groups(split["validation"], routes)
        blocks = list(validation_batches(sets, routes, pairs["validation"], codes, device))
        per_pair = defaultdict(list)
        controls = ("fixed_path", "variable_paths", "class_input", "action_only", "no_action")
        configs = [(m, 256, seed) for m in controls for seed in cfg["seeds"]] + [
            (m, 0, 0) for m in ("symbolic_prototype", "oracle_prototype", "real_target")]
        for method, width, seed in configs:
            model = None
            if width:
                model = SharedPredictor(val["x"].shape[1], len(cfg["actions"]), width, depth=1,
                                        conditional=method != "no_action").to(device)
                model.load_state_dict(torch.load(OLD_WEIGHTS / f"{axis}-{method}-{width}-d1-{seed}.pt",
                                                 map_location=device, weights_only=True))
                model.eval()
            for length, records, steps in blocks:
                acoustic, route, virtual = records
                s, t = acoustic.T
                base = prototypes[sym[route, val["predicted"][s]]]
                x = val["vectors"][s]
                with torch.inference_mode():
                    if model is not None:
                        initial = {"class_input": prototypes[val["predicted"][s]], "action_only": torch.zeros_like(x)}
                        prediction = model(initial.get(method, x), steps)
                    else:
                        prediction = {"symbolic_prototype": base, "oracle_prototype": prototypes[val["label"][t]],
                                      "real_target": val["vectors"][t]}[method]
                    variants = [(method, prediction, np.ones(len(t), dtype=bool))]
                    if method == "variable_paths":
                        for suffix, replacement in (("historical", historical_sub[s]), ("clean", donor(s,t))):
                            good = replacement >= 0
                            selected = model(val["vectors"][replacement[good]], steps[good])
                            variants.extend([(f"substituted_{suffix}", selected, good),
                                             (f"native_{suffix}", prediction[good], good)])
                for condition, vectors, mask in variants:
                    if not mask.any():
                        raise ValueError(f"No evaluation pairs for {axis} {condition}")
                    p = vectors.cpu().numpy()
                    records_mask = (acoustic[mask], route[mask], virtual[mask])
                    summary, compact = evaluate(p, goal_error[t[mask]], readout, val["x"], val["label"],
                                                records_mask, val["family"], device)
                    result = next(row for row in summary if row["stratum"] == "all")
                    original = condition.removesuffix("_historical")
                    if original == "native":
                        original = "native_matched"
                    if (axis, original, width, seed, length) in old:
                        saved = old[axis, original, width, seed, length]
                        if (not np.isclose(result["mean"], float(saved["mean"]), rtol=0, atol=2e-8)
                                or abs(result["phoneme_error"] - float(saved["phoneme_error"])) > 1e-6):
                            raise ValueError(f"Original metric replay differs for {axis} {condition} {seed} {length}")
                        checked += 1
                    group_ids, mse, error, _ = compact
                    base_np = base[mask].cpu().numpy()
                    displacement = p - base_np
                    delta_norm = (displacement**2).mean(axis=1)
                    cross = (2 * displacement * (base_np - val["x"][t[mask]])).mean(axis=1)
                    aggregate.append(dict(axis=axis, length=length, model=condition, seed=seed,
                                          displacement_mse=float(delta_norm.mean()), cross_term=float(cross.mean()),
                                          **result))
                    for (a, b), loss, err in zip(group_ids, mse, error, strict=True):
                        per_pair[length, condition, int(a), int(b)].append((float(loss), float(err)))
        group_rows = []
        for (length, condition, a, b), values in per_pair.items():
            mse, error = np.mean(values, axis=0)
            group_rows.append(dict(axis=axis, length=length, model=condition, source=a, target=b,
                                   source_label=int(val["label"][a]), target_label=int(val["label"][b]),
                                   source_family=int(val["family"][a]), target_family=int(val["family"][b]),
                                   mse=float(mse), phoneme_error=float(error)))
        paired_rows.extend(r for r in group_rows if r["length"] == 3 and axis in ("order", "composition"))
        by_direction = defaultdict(list)
        for r in group_rows:
            by_direction[r["length"], r["model"], r["source_label"], r["target_label"]].append(r["mse"])
        for (length, condition, left, right), values in sorted(by_direction.items()):
            directions.append(dict(axis=axis, length=length, model=condition, source_label=left, target_label=right,
                                   pairs=len(values), **stats(values)))
        print(f"Replayed {axis}: {len(group_rows)} pair/control rows", flush=True)
    write_rows(run / "tables/audit_metrics.csv", aggregate)
    write_rows(run / "tables/audit_per_pair.csv", paired_rows)
    write_rows(run / "tables/audit_by_transition.csv", directions)
    save_json(run / "results/audit.json", dict(inputs=inputs, checkpoints=len(models), metrics_replayed=checked,
              development_arrays={k: len(v["x"]) for k,v in folds.items()}, final_test_loaded=False))


class PrototypeCorrection(torch.nn.Module):
    def __init__(self, dimension, n_actions, width):
        super().__init__()
        self.shared = SharedPredictor(dimension, n_actions, width, depth=1)
        torch.nn.init.zeros_(self.shared.output.weight)
        torch.nn.init.zeros_(self.shared.output.bias)

    def forward(self, centered, actions):
        return self.shared(centered, actions) - centered


def symbolic_endpoints(groups, routes, symbol):
    """Verify all available training orders have an identical symbolic endpoint map."""
    tables = defaultdict(list)
    for route_ids in groups.values():
        reference = symbol[route_ids[0]]
        if not torch.all(symbol[route_ids] == reference):
            raise ValueError("Symbolic endpoint depends on the order of independent edits")
        tables[len(routes[route_ids[0]]["steps"])].append(reference)
    return {size: torch.stack(rows) for size, rows in tables.items()}


def train_revision(spec, train, prototypes, tables, batches, mode, width, seed, n_actions):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    route_rng = np.random.default_rng(seed + 10000)
    model = PrototypeCorrection(train["x"].shape[1], n_actions, width).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"], capturable=True)
    lengths = sorted(batches)
    count = np.asarray([len(batches[n][0]) for n in lengths])
    graphs, learning = {}, []
    pair_hash = hashlib.sha256()
    batch_size = spec["batch_size"]
    for i in range(spec["updates"]):
        length = rng.choice(lengths, p=count/count.sum())
        orders, n_pairs, options, recordings = batches[length]
        endpoint = rng.integers(len(orders), size=batch_size)
        pair = np.floor(rng.random(batch_size) * n_pairs[endpoint]).astype(int)
        order = np.floor(route_rng.random(batch_size) * orders[endpoint]).astype(int)
        if mode == "fixed_path":
            order.fill(0)
        pair_hash.update(np.asarray([length], dtype="<i8").tobytes())
        pair_hash.update(np.asarray([endpoint, pair], dtype="<i8").tobytes())
        s, t = recordings[endpoint, pair].T
        actions = options[endpoint, order]
        base = prototypes[tables[length][endpoint, train["predicted"][s]]]
        x = train["centered"][s]
        y = train["vectors"][t] - base
        if i == 0:
            with torch.no_grad():
                if torch.count_nonzero(model(x[:8], actions[:8])):
                    raise ValueError("Untrained correction must be zero")
        if i < 3:
            loss = optimizer_step(model, opt, x, actions, y)
        else:
            loss = captured_step(graphs, model, opt, x, actions, y)
        if i % 100 == 0 or i + 1 == spec["updates"]:
            learning.append(dict(update=i+1, loss=float(loss.detach())))
    if not all(int(state["step"].item()) == spec["updates"] for state in opt.state.values()):
        raise ValueError("Optimizer ran with an unexpected update budget")
    return model.eval(), pair_hash.hexdigest(), learning


@torch.inference_mode()
def evaluate_revision(model, mode, blocks, val, prototypes, sym, donor, readout, metadata):
    summary, details = [], []
    goal_errors = val["predicted"].cpu().numpy() != val["label"]
    for length, records, actions in blocks:
        acoustic, route, virtual = records
        s, t = acoustic.T
        cls = val["predicted"][s]
        base = prototypes[sym[route, cls]]
        x = val["centered"][s]
        predictions = base + model(x, actions)
        variants = [(mode, predictions, np.ones(len(s), dtype=bool))]
        if mode == "variable_paths":
            other = donor(s, t)
            available = other >= 0
            displaced = val["vectors"][other[available]] - prototypes[cls[available]]
            variants.extend([
                ("prototype_input", base + model(torch.zeros_like(x), actions), np.ones(len(s), dtype=bool)),
                ("native_matched", predictions[available], available),
                ("substituted_matched", base[available] + model(displaced, actions[available]), available)])
        for method, vectors, good in variants:
            rows, compact = evaluate(vectors.cpu().numpy(), goal_errors[t[good]], readout, val["x"], val["label"],
                                     (acoustic[good], route[good], virtual[good]), val["family"], val["vectors"].device)
            summary.extend(dict(model=method, length=length, **row) for row in rows)
            if length == 3 and metadata["axis"] in ("order", "composition"):
                pair_ids, mse, err, _ = compact
                details.extend(dict(**metadata, model=method, length=length, source=int(a), target=int(b),
                                    source_family=int(val["family"][a]), target_family=int(val["family"][b]),
                                    mse=float(m), phoneme_error=float(e))
                               for (a, b), m, e in zip(pair_ids, mse, err, strict=True))
    return summary, details


def select_width(run, rows, spec, audit):
    def full(table, axis, model):
        return [r for r in table if r["axis"] == axis and r["model"] == model and int(r["length"]) == 3
                and (r.get("stratum") == "all" or "stratum" not in r)]

    def values(items):
        return tuple(float(np.mean([float(r[name]) for r in items])) for name in ("mean", "phoneme_error"))

    symbol = {a: values(full(audit, a, "symbolic_prototype")) for a in ("order", "composition")}
    real = values(full(audit, "order", "real_target"))
    decisions = []
    for width in spec["widths"]:
        sub = [r for r in rows if r["width"] == width]
        order_var = values(full(sub, "order", "variable_paths"))
        order_fixed = values(full(sub, "order", "fixed_path"))
        comp = values(full(sub, "composition", "variable_paths"))
        checks = dict(order_mse=order_var[0] <= .99 * min(order_fixed[0], symbol["order"][0]),
                      order_phoneme=order_var[1] <= min(order_fixed[1], symbol["order"][1], real[1]+.05),
                      composition_mse=comp[0] <= symbol["composition"][0],
                      composition_phoneme=comp[1] <= symbol["composition"][1])
        decisions.append(dict(width=width, passed=all(checks.values()), checks=checks,
                              order_variable=order_var, order_fixed=order_fixed, order_symbolic=symbol["order"],
                              order_true=real, composition_variable=comp, composition_symbolic=symbol["composition"]))
    chosen = next((r["width"] for r in decisions if r["passed"]), None)
    save_json(run / "results/selection.json", dict(tested=decisions, selected_width=chosen, final_test_loaded=False))
    print("Selection", chosen, [r["checks"] for r in decisions], flush=True)


def revision(run, cfg, design, data, spec, cache):
    folds, readout, prototypes, codes, sym, pairs = data
    train, val = (folds[k] for k in ("train", "validation"))
    donor = clean_substitutions(val)
    routes = design["routes"]
    cache.mkdir(parents=True, exist_ok=True)
    weights = {}
    original = csv_rows(EARLIER / "tables/metrics.csv")
    history = {(r["axis"], int(r["width"]), int(r["seed"])): r["draw_sha256"]
               for r in original if r["model"] == "variable_paths" and r["scope"] == "all" and r["depth"] == "1"}
    rows, details, learning = [], [], []
    for axis in spec["axes"]:
        split = design["splits"][axis]
        groups = route_groups(split["train"], routes)
        symbol = symbolic_endpoints(groups, routes, sym)
        batches = training_batches(groups, routes, pairs["train"], codes, "cuda")
        blocks = list(validation_batches(route_groups(split["validation"], routes), routes,
                                         pairs["validation"], codes, "cuda"))
        for width in spec["widths"]:
            for seed in spec["seeds"]:
                for mode in ("fixed_path", "variable_paths"):
                    key = f"{axis}-{mode}-{width}-{seed}"
                    model, draw, trace = train_revision(spec, train, prototypes, symbol, batches,
                                                       mode, width, seed, len(cfg["actions"]))
                    if draw != history[axis, width, seed]:
                        raise ValueError(f"Different acoustic draw stream from registered experiment: {key}")
                    path = cache / f"{key}.pt"
                    torch.save(model.state_dict(), path)
                    parameters = sum(p.numel() for p in model.parameters())
                    weights[key] = dict(**file_ref(path), draw_sha256=draw, parameters=parameters)
                    meta = dict(axis=axis, width=width, seed=seed)
                    scores, paired = evaluate_revision(model, mode, blocks, val, prototypes, sym, donor, readout, meta)
                    rows.extend(dict(**meta, parameters=parameters, **r) for r in scores)
                    details.extend(paired)
                    learning.extend(dict(**meta, model=mode, **r) for r in trace)
                    print("Fit", key, flush=True)
    write_rows(run / "tables/revision_metrics.csv", rows)
    write_rows(run / "tables/revision_learning.csv", learning)
    write_rows(run / "tables/revision_per_pair.csv", details)
    save_json(run / "results/revision.json", dict(weights=weights, protocol=file_ref(PROTOCOL),
              audit=file_ref(run / "results/audit.json"), fits=len(weights), final_test_loaded=False))
    select_width(run, rows, spec, csv_rows(run / "tables/audit_metrics.csv"))


def record(run, commit):
    _, _, inputs, earlier = verify_inputs()
    audit = load_json(run / "results/audit.json")
    outcome = load_json(run / "results/revision.json")
    if audit["inputs"] != inputs:
        raise ValueError("Previous audit inputs changed")
    for source in (outcome["protocol"], outcome["audit"]):
        check(Path(source["path"]), source["sha256"])
    old_commit = load_json(EARLIER / "manifest.json")["code"]["commit"]
    models = [dict(id="earlier-" + m["id"], revision=old_commit,
                   path=m["relative_path"], weights_sha256=m["weights_sha256"]) for m in earlier]
    for name, m in outcome["weights"].items():
        check(Path(m["path"]), m["sha256"])
        models.append(dict(id=name, revision=commit, path=m["path"], weights_sha256=m["sha256"]))
    inputs.append(file_ref(PROTOCOL))
    save_json(run / "manifest.json", dict(
        schema_version=1, run_id=run.name, kind="model_evaluation", status="completed", created_utc=utc_now(),
        code=dict(repository="https://github.com/Cogniscy/AWM_test", commit=commit, dirty=False, source_files={}),
        environment=environment(), data=[dict(id=r["path"], sha256=r["sha256"]) for r in inputs], models=models,
        randomness=dict(seeds=[17, 42, 2026, 291126], note="Shared acoustic draw stream; grouped bootstrap by text family."),
        commands=["commands.ps1 -Phase audit", "commands.ps1 -Phase revision", "commands.ps1 -Phase figures",
                  f"commands.ps1 -Phase record -Commit {commit}"],
        artifacts=artifact_inventory(run), reproducibility=dict(level="completed_stage_with_sources_and_exact_commands",
            limitations=["Single validation speaker; observational recordings.", "Final acoustic fold remained sealed.",
                         "CUDA repeatability depends on the recorded environment."])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, choices=("audit", "revision", "record"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--cache", type=Path, default=Path("local-data/corpres-b1-prototype-residual"))
    cli.add_argument("--commit")
    args = cli.parse_args()
    if args.phase == "record":
        if args.commit is None or len(args.commit) != 40:
            cli.error("record requires the full source commit")
        record(args.run, args.commit)
        return
    torch.set_num_threads(4)
    device = torch.device("cuda")
    if args.phase == "revision":
        torch.cuda.set_stream(torch.cuda.Stream(device=device))
    cfg, design, inputs, models = verify_inputs()
    data = load_development(cfg, design, device)
    if args.phase == "audit":
        diagnostics(args.run, cfg, design, data, device, inputs, models)
    else:
        audit = load_json(args.run / "results/audit.json")
        if audit["inputs"] != inputs or audit["final_test_loaded"]:
            raise ValueError("Baseline audit inputs differ")
        revision(args.run, cfg, design, data, load_json(PROTOCOL), args.cache)


if __name__ == "__main__":
    main()
