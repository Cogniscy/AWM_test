"""Calibrate acoustic contrasts on fit bases and qualify them on a fresh VTL panel."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analyze_b1_saved_predictions import write_rows
from build_formal_b1_design import load_json
from calibrate_vtl_observer import encode
from research_common import ROOT, save_json, sha256


ACTIONS = {(1, 0, 0): "LP", (0, 1, 0): "TCY", (0, 0, 1): "JA", (0, 0, 2): "JA_double"}
RIDGES = (.0001, .001, .01, .1, 1.)


def ridge(x, y, penalty):
    if x.shape[0] < x.shape[1]:
        return x.T @ np.linalg.solve(x @ x.T + np.eye(x.shape[0]) * penalty, y)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[-1]) * penalty, x.T @ y)


def select_ridge(x, y, groups):
    scores = []
    for penalty in RIDGES:
        absolute_errors = []
        for base in np.unique(groups):
            held = groups == base
            residuals = x[held] @ ridge(x[~held], y[~held], penalty) - y[held]
            absolute_errors.append(np.abs(residuals).mean(axis=0))
        scores.append(np.mean(absolute_errors, axis=0))
    penalties = np.asarray(RIDGES)[np.argmin(scores, axis=0)]
    coefficients = np.column_stack([ridge(x, label, penalty) for label, penalty in zip(y.T, penalties)])
    return coefficients, penalties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "run", "audio", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    protocol = load_json(args.protocol)
    cfg = load_json(args.run / "config.json")
    assert cfg["protocol_sha256"] == sha256(args.protocol)
    states_path = args.run / "results/states.json"
    states = load_json(states_path)
    fields = tuple(protocol["tau"])
    state_ids = {r["id"]: i for i, r in enumerate(states)}
    assert len(states) == len(state_ids)
    with (args.run / "tables/paired_effects.csv").open(encoding="utf-8") as stream:
        pairs = [row for row in csv.DictReader(stream) if row["source"] != row["target"]]
    train_mask = np.array([r["base_fold"] == "fit" and r["noise_fold"] == "fit" for r in pairs])
    bases = np.array([r["base"] for r in pairs])
    assert not set(bases[train_mask]) & {r["base"] for r in pairs if r["base_fold"] == "held_base"}
    source, target = (np.array([state_ids[r[key]] for r in pairs]) for key in ("source", "target"))
    assert all(states[i]["noise_seed"] == states[j]["noise_seed"] and states[i]["base"] == states[j]["base"]
               for i, j in zip(source, target))
    assert not set(cfg["noise_train"]) & set(cfg["noise_held"])
    assert all(states[i]["flags"] == [0, 0, 0] for i in source)
    for i, j in zip(source, target):
        expected = np.zeros(len(states[i]["q"]))
        for action, flag in zip(("LP", "TCY", "JA"), states[j]["flags"], strict=True):
            expected[cfg["parameter_indices"][action]] = flag * cfg["base_step"][action]
        np.testing.assert_allclose(np.subtract(states[j]["q"], states[i]["q"]), expected, atol=1e-12)
    checkpoint = ROOT / "local-models/hubert-soft/hubert-soft-0d54a1f4.pt"
    z = encode(states, args.audio, checkpoint, args.device).astype(np.float64)
    x = z[target] - z[source]
    truth = np.array([[float(r[key]) for key in fields] for r in pairs])
    matrix, penalties = select_ridge(x[train_mask], truth[train_mask], bases[train_mask])
    projected = x @ matrix
    contrasts, summary = [], []
    for k, row in enumerate(pairs):
        flags = tuple(int(row[key]) for key in ("lp", "tcy", "ja"))
        if flags not in ACTIONS:
            continue
        scope = ("held_base" if row["base_fold"] == "held_base" else "seen_base") + "+" + (
            "held_noise" if row["noise_fold"] == "held_noise" else "seen_noise")
        for idx, field in enumerate(fields):
            contrasts.append(dict(scope=scope, action=ACTIONS[flags], measure=field, base=row["base"],
                                  category=row["category"], seed=row["noise_seed"], effect=truth[k, idx],
                                  estimate=projected[k, idx], error=projected[k, idx] - truth[k, idx]))
    for scope in sorted({r["scope"] for r in contrasts}):
        per_category = (cfg["bases_per_category"] - cfg["calibration_per_category"]
                        if scope.startswith("held_base") else cfg["calibration_per_category"])
        expected = per_category * len(cfg["shape_categories"]) * 2
        for action in ACTIONS.values():
            for field in fields:
                rows = [r for r in contrasts if (r["scope"], r["action"], r["measure"]) == (scope, action, field)]
                error = np.abs([r["error"] for r in rows])
                effect = np.abs([r["effect"] for r in rows])
                tau = protocol["tau"][field].get(action)
                p90 = float(np.quantile(error, .9)) if len(rows) else None
                median = float(np.median(effect)) if len(rows) else None
                counts = {category: sum(r["category"] == category for r in rows) for category in cfg["shape_categories"]}
                medians = [float(np.median([abs(r["effect"]) for r in rows if r["category"] == category]))
                           for category in cfg["shape_categories"] if counts[category]]
                summary.append(dict(scope=scope, action=action, measure=field, bases=len({r["base"] for r in rows}),
                                    pairs=len(rows), expected=expected, coverage=len(rows) / expected,
                                    pairs_a=counts["a"], pairs_i=counts["i"], pairs_u=counts["u"],
                                    tau=tau, median_effect=median,
                                    weakest_category_median=min(medians, default=None), p90_error=p90,
                                    hit_rate=float(np.mean(error <= tau)) if tau and len(rows) else None,
                                    zero_hit_rate=float(np.mean(effect <= tau)) if tau and len(rows) else None,
                                    cleared_screen=bool(tau and len(rows) == expected and p90 <= tau
                                                        and min(medians) >= 4 * tau)))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "observer.npz", fields=fields, weight=matrix)
    np.savez(args.output / "embeddings.npz", state_ids=np.array(list(state_ids)), embeddings=z.astype(np.float32))
    write_rows(args.run / "tables/observer_contrasts.csv", contrasts)
    write_rows(args.run / "tables/observer_summary.csv", summary)
    cleared = [r for r in summary if r["scope"] == "held_base+held_noise" and r["cleared_screen"]]
    save_json(args.run / "results/observer.json",
              {"fit_pairs": int(train_mask.sum()), "fit_bases": len(set(bases[train_mask])),
               "fit_state_ids": sorted(set(states[j]["id"] for j in np.r_[source[train_mask], target[train_mask]])),
               "protocol_sha256": sha256(args.protocol), "states_sha256": sha256(states_path),
               "checkpoint_sha256": sha256(checkpoint), "observer_sha256": sha256(args.output / "observer.npz"),
               "external_embeddings_sha256": sha256(args.output / "embeddings.npz"),
               "ridge": dict(zip(fields, penalties.tolist())), "joint_scope_qualified": cleared,
               "output": args.output.as_posix(), "final_test_loaded": False})
    print("Joint validation passed", [(r["action"], r["measure"]) for r in cleared], flush=True)


if __name__ == "__main__":
    main()
