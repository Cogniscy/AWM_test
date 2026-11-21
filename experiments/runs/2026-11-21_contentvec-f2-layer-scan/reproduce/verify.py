"""Verify the matched physical targets and scores against the reference panels."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parents[1])
run = parser.parse_args().run


def load(path):
    return json.loads(path.read_bytes())


def rows(name):
    with (run / "tables" / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


inputs = load(run / "data.json")
assert all(sha256(ROOT / entry["id"]) == entry["sha256"] for entry in inputs)
cfg = load(ROOT / inputs[0]["id"])
extraction = load(run / "results/extraction.json")
references = {}
expected = defaultdict(set)
geometries = {}
flags = {(0, 1, 0): "TCY", (1, 1, 0): "LP+TCY"}
for panel in extraction["panels"]:
    name = panel["panel"]
    state_path, ref_path, _ = [ROOT / item["id"] for item in panel["inputs"]]
    states = {row["id"]: row for row in load(state_path)}
    with np.load(ref_path) as ref, np.load(ROOT / panel["features"]["id"]) as features:
        idx = {state: i for i, state in enumerate(ref["ids"])}
        selected = [idx[state] for state in features["ids"]]
        assert len(selected) == len(set(selected)) == panel["states"]
        geometries[name] = set()
        repeat_counts = Counter()
        for i in selected:
            state = ref["ids"][i]
            f = tuple(ref["flags"][i])
            base, noise, cat = (ref[k][i] for k in ("base", "noise", "cat"))
            references[state] = (name, base, noise, f, ref["y"][i], cat)
            geometries[name].add(tuple(states[state]["q"]))
            repeat_counts[base, f] += 1
            if f in flags:
                expected[name, flags[f]].add(state)
        assert set(repeat_counts.values()) == {cfg["noises_per_base"]}
        assert len(repeat_counts) == panel["bases"] * len(cfg["flags"])
assert len(references) == cfg["expected_states"]
assert len(set.union(*geometries.values())) == sum(map(len, geometries.values()))

truth, estimate, targets = defaultdict(list), defaultdict(list), defaultdict(set)
for row in rows("pairs.csv"):
    a, b = (references[row[key]] for key in ("source", "target"))
    key = row["model"], row["layer"], row["panel"], row["action"]
    assert a[:3] == b[:3] and a[0] == row["panel"]
    assert a[3] == (0, 0, 0) and flags[b[3]] == row["action"]
    y = b[4] - a[4]
    np.testing.assert_allclose(float(row["truth_hz"]), y, atol=1e-9, rtol=0)
    assert row["target"] not in targets[key]
    targets[key].add(row["target"])
    truth[key].append(y)
    estimate[key].append(float(row["estimate_hz"]))
assert all(t == expected[key[-2:]] for key, t in targets.items())

folds = {}
for row in rows("folds.csv"):
    key = tuple(row[k] for k in ("model", "layer", "panel", "action"))
    assert key not in folds
    y, z = np.array(truth[key]), np.array(estimate[key])
    error = abs(z - y)
    assert len(error) == int(row["n"])
    assert (error <= cfg["comparison_tolerance_hz"]).sum() == int(row["within_tau"])
    assert (np.sign(y) == np.sign(z)).sum() == int(row["correct_sign"])
    p90 = np.quantile(error, .9)
    np.testing.assert_allclose(p90, float(row["p90_hz"]), atol=1e-9, rtol=0)
    folds[key] = p90
assert folds.keys() == targets.keys()
ranking = rows("ranking.csv")
order = []
for row in ranking:
    key = row["model"], row["layer"]
    values = [p90 for cell, p90 in folds.items() if cell[:2] == key]
    assert len(values) == 10
    worst, mean = max(values), np.mean(values)
    np.testing.assert_allclose([worst, mean],
                               [float(row["worst_p90_hz"]), float(row["mean_p90_hz"])], atol=1e-9, rtol=0)
    order.append((worst, mean, int(row["layer"]), row["model"]))
assert order == sorted(order)
assert len(folds) == len(ranking) * 10

source_f2 = {(panel, base, noise): y for panel, base, noise, f, y, _ in references.values()
             if f == (0, 0, 0)}
contrasts = [(panel, flags[f], cat, y - source_f2[panel, base, noise])
             for panel, base, noise, f, y, cat in references.values() if f in flags]
baseline = []
for panel in geometries:
    for action in flags.values():
        centers = {cat: np.median([y for p, a, c, y in contrasts if p != panel and a == action and c == cat])
                   for cat in "aiu"}
        values = [(y, centers[cat]) for p, a, cat, y in contrasts if p == panel and a == action]
        y, z = np.array(values).T
        error = abs(z - y)
        baseline.append(dict(panel=panel, action=action, n=len(y), p90_hz=float(np.quantile(error, .9)),
                             within_tau=int((error <= cfg["comparison_tolerance_hz"]).sum()),
                             correct_sign=int((np.sign(y) == np.sign(z)).sum())))
write_csv(run / "tables/vowel_action_baseline.csv", baseline)
save_json(run / "results/audit.json", dict(states=len(references), fold_cells=len(folds),
                                          verified_predictions=sum(map(len, truth.values())),
                                          geometry_overlap=False))
print("Verified", sum(map(len, truth.values())), "contrasts and", len(folds), "fold cells")
