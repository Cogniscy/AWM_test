"""Verify the physical pairs and aggregate held-panel readout errors."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parents[1])
run = parser.parse_args().run


def records(name):
    with (run / "tables" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


data = json.loads((run / "data.json").read_bytes())
for entry in data:
    assert sha256(ROOT / entry["id"]) == entry["sha256"], entry["id"]
spec = json.loads((run / "config.json").read_bytes())
summary = json.loads((run / "results/comparison.json").read_bytes())
assert sha256(run / "config.json") == summary["config_sha256"]
models = ["KRR"] + [model["id"] for family in ("ridge", "mlp") for model in spec[family]]
references = {}
expected = defaultdict(set)
flags = {"TCY": (0, 1, 0), "LP+TCY": (1, 1, 0)}
for meta in data:
    path = Path(meta["id"])
    if path.parent.name != "h4-f2-transfer-data":
        continue
    with np.load(ROOT / path) as ref:
        for state, base, noise, cat, y, f in zip(
                ref["ids"], ref["base"], ref["noise"], ref["cat"], ref["y"], ref["flags"], strict=True):
            assert state not in references
            references[state] = (path.stem, base, noise, cat, y, tuple(f))
            for action, target_flags in flags.items():
                if tuple(f) == target_flags:
                    expected[path.stem, action].add(state)

assert len(references) == spec["development_states"]
errors = defaultdict(list)
by_vowel = defaultdict(list)
seen = defaultdict(set)
for row in records("contrasts.csv"):
    a, b = (references[row[key]] for key in ("source", "target"))
    key = row["model"], row["held"], row["action"]
    assert a[:4] == b[:4] and a[0] == row["held"]
    assert a[-1] == (0, 0, 0) and b[-1] == flags[row["action"]]
    truth = b[4] - a[4]
    np.testing.assert_allclose(float(row["true_hz"]), truth, atol=1e-9, rtol=0)
    error = abs(float(row["estimated_hz"]) - truth)
    assert np.isfinite(error) and row["target"] not in seen[key]
    seen[key].add(row["target"])
    errors[key].append(error)
    by_vowel[key + (a[3],)].append(error)

assert set(seen) == {(model, *cell) for model in models for cell in expected}
for (_, held, action), targets in seen.items():
    assert targets == expected[held, action]

recomputed = []
metric_keys = set()
for row in records("cross_panel.csv"):
    key = row["model"], row["held"], row["action"]
    assert key not in metric_keys
    metric_keys.add(key)
    values = np.array(errors[key])
    assert len(values) == int(row["n"])
    assert (values <= spec["tau_hz"]).sum() == int(row["within_tolerance"])
    p90 = np.quantile(values, .9)
    np.testing.assert_allclose([np.median(values), p90],
                               [float(row["median_hz"]), float(row["p90_hz"])], atol=1e-9, rtol=0)
    recomputed.append((key[0], p90))
assert metric_keys == set(errors)

ranked = []
for model in models:
    p90s = [p90 for name, p90 in recomputed if name == model]
    assert len(p90s) == 10
    ranked.append((max(p90s), np.mean(p90s), model))
ranked.sort()
for (worst, mean, model), row in zip(ranked, records("ranking.csv"), strict=True):
    assert row["model"] == model
    np.testing.assert_allclose([worst, mean],
                               [float(row["worst_p90_hz"]), float(row["mean_p90_hz"])], atol=1e-9, rtol=0)

write_csv(run / "tables/by_vowel.csv", [
    dict(model=model, held=held, action=action, vowel=vowel, n=len(values),
         median_hz=float(np.median(values)), p90_hz=float(np.quantile(values, .9)),
         within_tolerance=int(np.count_nonzero(np.array(values) <= spec["tau_hz"])))
    for (model, held, action, vowel), values in sorted(by_vowel.items())
])
save_json(run / "results/audit.json", dict(
    hashed_inputs=len(data), references=len(references), models=len(ranked),
    contrast_predictions=sum(map(len, errors.values())), checked_fold_cells=len(metric_keys)))
print("Verified", sum(map(len, errors.values())), "paired contrasts and", len(metric_keys), "fold cells")
