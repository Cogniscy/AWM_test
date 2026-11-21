"""Score state-only F2 readouts across matched ContentVec layers."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare_contentvec_f2_readouts import fold_predictions, pairs, torch
from h4_f2_transfer import combine, edge_indices
from research_common import ROOT, environment, save_json, sha256
from build_formal_b1_design import load_json
from sweep_vtl_tcy import write_csv


def load_panels(config, cache):
    cfg = load_json(config)
    extraction = load_json(cache / "extraction.json")
    if extraction["config_sha256"] != sha256(config):
        raise ValueError("Extraction and readout must use the same configuration")
    panels = {}
    for entry in extraction["panels"]:
        name = entry["panel"]
        path = cache / f"{name}.npz"
        if sha256(path) != entry["features"]["sha256"]:
            raise ValueError(f"Layer cache hash differs for {name}")
        with np.load(path) as archive:
            if list(archive["layers"]) != cfg["layers"]:
                raise ValueError(f"Layer indices differ for {name}")
            panels[name] = {key: archive[key] for key in archive.files if key != "layers"}
    bases, noises, ids = (np.concatenate([p[key] for p in panels.values()])
                          for key in ("base", "noise", "ids"))
    if (len(set(bases)) != cfg["expected_bases"] or len(set(ids)) != cfg["expected_states"]
            or len(ids) != cfg["expected_states"]
            or len(set(noises)) != sum(len(set(p["noise"])) for p in panels.values())):
        raise ValueError("The selected development panels must have disjoint bases, states and noises")
    return cfg, extraction, panels


def take_layer(panels, layer_index):
    return {key: dict(panel, z=panel["z"][layer_index]) for key, panel in panels.items()}


def error_metrics(error, tau):
    absolute = np.abs(error)
    return dict(n=len(error), median_hz=float(np.median(absolute)), p90_hz=float(np.quantile(absolute, .9)),
                within_tau=int((absolute <= tau).sum()), bias_hz=float(np.mean(error)))


def record_fold(panel, model, layer, test, estimate, tau, results):
    if not np.isfinite(estimate).all():
        raise ValueError(f"Nonfinite predictions for {panel}, {model}, L{layer}")
    _, (a, b) = pairs(test)
    results["states"].append(dict(model=model, layer=layer, panel=panel,
                                  state_mae_hz=float(np.mean(abs(estimate - test["y"]))),
                                  noise_p90_hz=float(np.quantile(abs(estimate[a] - estimate[b]), .9))))
    for action, (a, b) in edge_indices(test).items():
        truth = test["y"][b] - test["y"][a]
        shift = estimate[b] - estimate[a]
        base = dict(model=model, layer=layer, panel=panel, action=action)
        error = shift - truth
        results["folds"].append(dict(**base, **error_metrics(error, tau),
                                     correct_sign=int(np.count_nonzero(np.sign(shift) == np.sign(truth))),
                                     effect_median_hz=float(np.median(abs(truth)))))
        for cat in sorted(set(test["cat"][a])):
            use = test["cat"][a] == cat
            results["vowels"].append(dict(**base, vowel=cat, **error_metrics(error[use], tau)))
        for i, j, y, s in zip(a, b, truth, shift, strict=True):
            results["pairs"].append(dict(**base, source=test["ids"][i], target=test["ids"][j],
                                         truth_hz=y, estimate_hz=s))


def score_layer(layer, by_panel, readout_cfg, parameters, tau, results, model_ids):
    for panel, test in by_panel.items():
        train = combine([p for key, p in by_panel.items() if key != panel])
        for model, estimate in fold_predictions(train, test, parameters, readout_cfg):
            if model in model_ids:
                record_fold(panel, model, layer, test, estimate, tau, results)


def ranking(rows, tau):
    groups = defaultdict(list)
    for row in rows:
        groups[row["layer"], row["model"]].append(row)
    scores = []
    for (layer, model), cells in groups.items():
        by_action = {a: max(r["p90_hz"] for r in cells if r["action"] == a)
                     for a in ("TCY", "LP+TCY")}
        scores.append(dict(layer=layer, model=model, worst_p90_hz=max(by_action.values()),
                           mean_p90_hz=float(np.mean([r["p90_hz"] for r in cells])),
                           tcy_worst_hz=by_action["TCY"], lp_tcy_worst_hz=by_action["LP+TCY"],
                           cells_within_tau=sum(r["p90_hz"] <= tau for r in cells)))
    return sorted(scores, key=lambda row: (row["worst_p90_hz"], row["mean_p90_hz"],
                                           row["layer"], row["model"]))


def compare(config, cache, run):
    cfg, extraction, panels = load_panels(config, cache)
    cfg_path = ROOT / cfg["readout_config"]
    parent = load_json(cfg_path)
    base_fit = ROOT / parent["baseline_fit"] / "results/fit.json"
    krr = load_json(base_fit)["parameters"]
    ridge = next(row for row in parent["ridge"] if row["id"] == cfg["ridge_id"])
    mlp = next(row for row in parent["mlp"] if row["id"] == cfg["mlp_id"])
    tau = cfg["comparison_tolerance_hz"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    results = defaultdict(list)
    for i, layer in enumerate(cfg["layers"]):
        score_layer(layer, take_layer(panels, i), dict(parent, ridge=[ridge], mlp=[]),
                    krr, tau, results, {"KRR", ridge["id"]})
        print(f"L{layer} KRR and ridge complete", flush=True)
    stage1 = ranking(results["folds"], tau)
    top = list(dict.fromkeys(row["layer"] for row in stage1))[:cfg["mlp_top_layers"]]
    finalists = sorted({cfg["layers"][-1], *top})
    for layer in finalists:
        # A KRR fit is needed only for the first-stage screen.
        score_layer(layer, take_layer(panels, cfg["layers"].index(layer)),
                    dict(parent, ridge=[], mlp=[mlp]), None, tau, results, {mlp["id"]})
        print(f"L{layer} MLP complete", flush=True)
    (run / "tables").mkdir(parents=True, exist_ok=False)
    for key, rows in results.items():
        write_csv(run / "tables" / f"{key}.csv", rows)
    ranked = ranking(results["folds"], tau)
    write_csv(run / "tables" / "ranking.csv", ranked)
    save_json(run / "results/comparison.json", dict(mlp_layers=finalists, ranking=ranked,
                                                   config_sha256=sha256(config)))
    save_json(run / "results/extraction.json", extraction)
    files = list(dict.fromkeys((config.resolve(), cfg_path, base_fit)))
    data = [dict(id=path.relative_to(ROOT).as_posix(), sha256=sha256(path)) for path in files]
    data += [item for p in extraction["panels"] for item in [*p["inputs"], p["features"]]]
    save_json(run / "data.json", data)
    save_json(run / "environment.json", dict(**environment(), gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    compare(args.config, args.cache, args.run)
