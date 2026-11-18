"""Probe the extra acoustic contrast information in a real source embedding."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analyze_b1_saved_predictions import write_rows
from build_formal_b1_design import load_json
from qualify_vtl_observer_v2 import ACTIONS, RIDGES, ridge
from research_common import save_json, sha256


def residualize(train, x, y, categories):
    centroids = {label: np.mean(x[train & (categories == label)], axis=0) for label in sorted(set(categories))}
    offsets = {label: np.mean(y[train & (categories == label)], axis=0) for label in centroids}
    residuals = x - np.stack([centroids[label] for label in categories])
    category_pred = np.stack([offsets[label] for label in categories])
    return residuals, centroids, category_pred


def fit_and_predict(train, held, x, y, categories, bases):
    """Use category intercepts and fit within-category residuals of the source."""
    losses = []
    for base in np.unique(bases[train]):
        calibration, evaluation = train & (bases != base), train & (bases == base)
        residuals, _, offsets = residualize(calibration, x, y, categories)
        predicted = [offsets[evaluation] + residuals[evaluation] @ ridge(
            residuals[calibration], (y - offsets)[calibration], penalty) for penalty in RIDGES]
        losses.append(np.abs(np.asarray(predicted) - y[evaluation]).mean(axis=1))
    penalties = np.asarray(RIDGES)[np.argmin(np.mean(losses, axis=0), axis=0)]
    residuals, centroids, category_pred = residualize(train, x, y, categories)
    labels = (y - category_pred)[train]
    weights = np.column_stack([ridge(residuals[train], label, penalty)
                               for label, penalty in zip(labels.T, penalties)])
    return weights, penalties, centroids, category_pred, category_pred[held] + residuals[held] @ weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "run", "embeddings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_json(args.protocol)
    states = load_json(args.run / "results/states.json")
    manifest = load_json(args.run / "results/observer.json")
    assert sha256(args.embeddings) == manifest["external_embeddings_sha256"]
    assert sha256(args.protocol) == manifest["protocol_sha256"]
    with np.load(args.embeddings, allow_pickle=False) as archive:
        z = dict(zip(archive["state_ids"].tolist(), archive["embeddings"].astype(np.float64)))
    with (args.run / "tables/paired_effects.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    fields = tuple(protocol["tau"])
    donors = {}
    for state in states:
        if state["flags"] == [0, 0, 0] and state["base_fold"] == "held_base":
            donors.setdefault((state["category"], str(state["noise_seed"])), {})[state["base"]] = state["id"]
    predictions, summary, weights_archive = [], [], {}
    for flags, action in ACTIONS.items():
        selected = [r for r in rows if tuple(int(r[key]) for key in ("lp", "tcy", "ja")) == flags]
        train = np.array([r["base_fold"] == r["noise_fold"] == "fit" for r in selected])
        held = np.array([r["base_fold"] == "held_base" and r["noise_fold"] == "held_noise" for r in selected])
        categories = np.array([r["category"] for r in selected])
        bases = np.array([r["base"] for r in selected])
        if not held.any() or any(len(set(bases[train & (categories == category)])) < 2 for category in "aiu"):
            continue
        x = np.stack([z[r["source"]] for r in selected])
        y = np.array([[float(r[k]) for k in fields] for r in selected])
        weights, penalties, centroids, category, native = fit_and_predict(train, held, x, y, categories, bases)
        records = [r for r, selected_held in zip(selected, held) if selected_held]
        donor_z = []
        for r in records:
            group = donors[r["category"], r["noise_seed"]]
            order = sorted(group)
            assert len(order) >= 2
            donor = order[(order.index(r["base"]) + 1) % len(order)]
            donor_z.append(z[group[donor]] - centroids[r["category"]])
        substitution = category[held] + np.stack(donor_z) @ weights
        action_only = np.broadcast_to(y[train].mean(axis=0), native.shape)
        values = {"native": native, "substitution": substitution, "category": category[held],
                  "action_only": action_only}
        weights_archive[action + "_weights"] = weights
        weights_archive[action + "_ridge"] = penalties
        weights_archive[action + "_centroids"] = np.stack([centroids[k] for k in "aiu"])
        weights_archive[action + "_offsets"] = np.stack(
            [category[np.flatnonzero(categories == k)[0]] for k in "aiu"])
        for field_idx, field in enumerate(fields):
            tau = protocol["tau"][field][action]
            truth = y[held, field_idx]
            fits = {key: np.abs(p[:, field_idx] - truth) for key, p in values.items()}
            for name, errors in fits.items():
                hits = errors <= tau
                native_hits = fits["native"] <= tau
                summary.append(dict(action=action, measure=field, model=name, pairs=len(records),
                                    bases=len(set(bases[held])), tau=tau,
                                    p90=float(np.quantile(errors, .9)), mae=float(np.mean(errors)),
                                    hit_rate=float(np.mean(hits)),
                                    native_hit_gain_pp=100 * float(np.mean(native_hits.astype(int) - hits))))
            for j, record in enumerate(records):
                predictions.append(dict(action=action, measure=field, base=record["base"],
                                        source_category=record["category"], seed=record["noise_seed"], effect=truth[j],
                                        **{key: value[j, field_idx] for key, value in values.items()}))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "source_probe.npz", fields=fields, **weights_archive)
    write_rows(args.run / "tables/source_probe_summary.csv", summary)
    write_rows(args.run / "tables/source_probe_predictions.csv", predictions)
    save_json(args.run / "results/source_probe.json",
              {"weights_sha256": sha256(args.output / "source_probe.npz"), "external_path": args.output.as_posix(),
               "embedding_sha256": sha256(args.embeddings), "uses_encoder_measurement_observer": False,
               "scope": "direct PCM contrast from source; no latent rollout", "final_test_loaded": False})


if __name__ == "__main__":
    main()
