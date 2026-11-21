"""Audit paired CORPRES observations and the replayed JD2 tolerance table."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_common import ROOT, save_json, sha256


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def verify(run, cache):
    cfg = json.loads((ROOT / "configs/h4_f2_corpus_audit.json").read_bytes())
    source = json.loads((cache / "inputs.json").read_bytes())
    assert len(source["selected_stems"]) == len(set(source["selected_stems"])) == 5600
    assert sha256(ROOT / cfg["selection"]) == source["selection_sha256"]
    for item in source["files"]:
        stem = ROOT / cfg["audio_root"] / item["stem"]
        assert sha256(stem.with_suffix(".wav")) == item["wav_sha256"]
        assert sha256(stem.with_suffix(".seg_B1")) == item["b1_sha256"]
    records = rows(cache / "measurements.csv")
    tokens = {(r["stem"], r["index"]): r for r in records}
    assert len(tokens) == len(records)
    paired = defaultdict(list)
    seen = defaultdict(set)
    for row in rows(run / "tables/token_pairs.csv"):
        keys = [(row[f"utterance_{k}"], row[f"index_{k}"]) for k in ("first", "second")]
        a, b = [tokens[key] for key in keys]
        assert keys[0][0] != keys[1][0]
        for name in ("speaker", "label"):
            assert a[name] == b[name] == row[name]
        if row["scope"] == "matched_context":
            assert (a["left"], a["right"]) == (b["left"], b["right"])
        assert all(key not in seen[row["scope"]] for key in keys)
        seen[row["scope"]].update(keys)
        delta = [abs(float(b[f"f{i}"]) - float(a[f"f{i}"])) for i in range(3)]
        assert np.allclose(delta, [abs(float(row[f"delta_f{i}"])) for i in range(3)])
        paired[row["scope"], row["speaker"], row["label"]].append(delta)
    for row in rows(run / "tables/within_speaker.csv"):
        values = np.array(paired.pop((row["scope"], row["speaker"], row["label"])))
        assert len(values) == int(row["n"])
        np.testing.assert_allclose(np.quantile(values, [.5, .9], axis=0),
                                   [[float(row[f"delta_f{i}_{q}"]) for i in range(3)]
                                    for q in ("p50", "p90")], atol=1e-9, rtol=0)
    assert not paired

    original = ROOT / cfg["vtl_run"] / "tables"
    registered = rows(original / "requirements.csv")
    model_routes = defaultdict(list)
    for row in registered:
        if not row["model"].startswith("no_action"):
            model_routes[row["model"]].append(float(row["hit_rate"]))
    replay = next(r for r in rows(run / "tables/h4_tolerance_sweep.csv") if r["tau_hz"] == "15")
    assert all(len(routes) == 3 for routes in model_routes.values())
    assert np.isclose(float(replay["best_worst_route"]), max(map(min, model_routes.values())))
    physical = rows(run / "tables/vtl_physical_covariation.csv")
    measured = {(r["edge"], r["base"], r["noise"]): float(r["delta_f2"]) for r in physical}
    assert len(measured) == len(physical)
    for row in rows(original / "true_contrasts.csv"):
        assert abs(measured.pop((row["edge"], row["base"], row["noise"])) - float(row["truth"])) < 1e-8
    assert not measured
    audit = dict(corpus_tokens=len(tokens), hashed_corpus_pairs=len(source["files"]),
                 corpus_token_pairs={k: len(v)//2 for k, v in seen.items()},
                 vtl_physical_pairs=len(physical), registered_conditional_models=len(model_routes))
    save_json(run / "results/audit.json", audit)
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    verify(args.run, args.cache)
