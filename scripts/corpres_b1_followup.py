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
from train_formal_b1 import evaluate, load_json, route_groups, substitutions, validation_batches

EARLIER = Path("experiments/runs/2026-11-18_formal-b1-transfer")
RUN = Path("experiments/runs/2026-11-29_corpres-confirmatory-selection")
ARRAYS = Path("local-data/corpres-b1-individual-arrays")
OLD_WEIGHTS = Path("local-data/formal-b1-transfer-models")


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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, choices=("audit",))
    cli.add_argument("--run", type=Path, default=RUN)
    args = cli.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    cfg, design, inputs, models = verify_inputs()
    data = load_development(cfg, design, device)
    diagnostics(args.run, cfg, design, data, device, inputs, models)


if __name__ == "__main__":
    main()
