"""Fit and independently qualify the ContentVec state-only F2 instrument."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from h4_f2_transfer import EDGES, NAMES, combine, edge_indices, exact_models, eval_fold, project
from h4_resonance import physical_panel
from research_common import ROOT, save_json, sha256
from build_formal_b1_design import load_json
from extract_contentvec_h4 import PANELS
from sweep_vtl_tcy import write_csv

OPEN = ROOT / "local-data/contentvec-h4-open"
REFERENCE = ROOT / "local-data/h4-f2-transfer-data"


def load_panel(name):
    with np.load(REFERENCE / f"{name}.npz") as ref, np.load(OPEN / f"{name}.npz") as embeddings:
        if not np.array_equal(ref["ids"], embeddings["ids"]):
            raise ValueError(f"Reference IDs differ for {name}")
        return {**dict(ref), "z": embeddings["z"]}


def fit(config, run, output):
    panels = {name: load_panel(name) for name in NAMES}
    for key in ("base", "noise", "ids"):
        if any(set(a[key]).intersection(b[key]) for a, b in itertools.combinations(panels.values(), 2)):
            raise ValueError(f"Open panels overlap in {key}")
    options = config["options"]
    rows = []
    for held in NAMES:
        train = combine([panel for name, panel in panels.items() if name != held])
        test = panels[held]
        for i, model in enumerate(exact_models(train, options)):
            rows.append(dict(option=i, held=held, **eval_fold(test, project(test["z"], model))))
        print("Held panel complete", held, flush=True)

    def rank(i):
        errors = [row[action] for row in rows if row["option"] == i for action in EDGES]
        return max(errors), float(np.mean(errors)), i

    best = min(range(len(options)), key=rank)
    train = combine(list(panels.values()))
    model = next(exact_models(train, [options[best]]))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **model)
    (run / "tables").mkdir(parents=True, exist_ok=True)
    write_csv(run / "tables/cross_panel.csv", rows)
    save_json(run / "results/fit.json", dict(
        option=best, parameters=options[best], states=len(train["y"]), max_p90=rank(best)[0],
        mean_p90=rank(best)[1], weights_sha256=sha256(output),
        training_inputs={name: dict(embeddings=sha256(OPEN / f"{name}.npz"),
                                    reference=sha256(REFERENCE / f"{name}.npz")) for name in NAMES}))


def qualify(config, protocol, run):
    weights = ROOT / protocol["weights"]
    if sha256(weights) != protocol["weights_sha256"]:
        raise ValueError("Frozen weights hash mismatch")
    states = load_json(run / "results/states.json")
    summary = load_json(run / "results/summary.json")
    panel_config = load_json(run / "config.json")
    if panel_config["protocol_sha256"] != sha256(ROOT / protocol["panel"]):
        raise ValueError("Panel does not match registered protocol")
    ids = [s["id"] for s in states]
    noises = {s["noise_seed"] for s in states}
    bases = {s["base"] for s in states}
    geometries = {tuple(s["q"]) for s in states}
    for name in NAMES:
        opened = load_panel(name)
        opened_states = load_json(ROOT / PANELS[name][0] / "results/states.json")
        if (noises.intersection(opened["noise"]) or bases.intersection(opened["base"])
                or geometries.intersection(tuple(s["q"]) for s in opened_states)):
            raise ValueError(f"Qualification overlaps with {name}")
    panel_spec = load_json(ROOT / protocol["panel"])
    if noises != set(panel_spec["noise_seeds"]) or len(bases) != 3 * panel_spec["bases_per_category"]:
        raise ValueError("Unexpected calibration noises or basis count")
    embedding_file = ROOT / protocol["embeddings"]
    with np.load(embedding_file) as archive, np.load(weights) as model:
        if list(archive["ids"]) != ids or archive["z"].shape != (len(ids), 768):
            raise ValueError("Qualification embedding IDs or dimensions mismatch")
        estimate = project(archive["z"], model)
    if not np.isfinite(estimate).all():
        raise ValueError("Nonfinite F2 estimates")
    truth = physical_panel(states, summary)
    panel = dict(z=estimate, base=np.array([s["base"] for s in states]),
                 noise=np.array([s["noise_seed"] for s in states]),
                 flags=np.array([s["flags"] for s in states]))
    rows, pairs, instrument = [], [], []
    for action, (source, target) in edge_indices(panel).items():
        cats = np.array([states[i]["category"] for i in source])
        effects = truth[target] - truth[source]
        predicted = estimate[target] - estimate[source]
        errors = np.abs(predicted - effects)
        expected = panel_spec["bases_per_category"] * len(noises)
        observed = {(states[i]["base"], states[i]["noise_seed"]) for i in source}
        complete = (observed == set(itertools.product(bases, noises))
                    and all(np.count_nonzero(cats == c) == expected for c in "aiu"))
        medians = {c: float(np.median(abs(effects[cats == c]))) for c in "aiu" if c in cats}
        p90 = float(np.quantile(errors, .9))
        min_effect = min(medians.values())
        passed = complete and min_effect >= config["min_effect_hz"] and p90 <= config["tau_hz"]
        rows.append(dict(action=action, n=len(source), complete=complete, p90_hz=p90, qualified=passed,
                         within_tolerance=int(np.count_nonzero(errors <= config["tau_hz"])),
                         **{f"median_hz_{c}": medians.get(c) for c in "aiu"}))
        instrument.append(dict(metric="resonance_hz", edge=action, stratum="all", n=len(source), p90=p90,
                               tau=config["tau_hz"], min_effect=min_effect,
                               min_required=config["min_effect_hz"], qualified=passed))
        pairs.extend(dict(action=action, source=ids[i], target=ids[j], category=c,
                          measured_hz=y, estimated_hz=z, absolute_error_hz=e)
                     for i, j, c, y, z, e in zip(source, target, cats, effects, predicted, errors))
    write_csv(run / "tables/f2_qualification.csv", rows)
    write_csv(run / "tables/f2_errors.csv", pairs)
    write_csv(run / "tables/instrument.csv", instrument)
    save_json(run / "results/qualification.json", dict(
        passed=all(row["qualified"] for row in rows), contrasts=rows, states=len(ids),
        weights_sha256=sha256(weights), embeddings_sha256=sha256(embedding_file)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "qualify"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    config = load_json(args.config)
    if args.phase == "fit":
        fit(config, args.run, args.weights)
    else:
        qualify(config, load_json(args.frozen), args.run)
