"""Verify the diagnostic pairing, output coverage and invariants."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from research_common import save_json, sha256

run = Path(__file__).resolve().parents[1]
states = json.loads((run / "results/states.json").read_bytes())
by_id = {state["id"]: state for state in states}
assert len(by_id) == 432
assert all(sha256(Path("local-data/contentvec-h4-diagnostic") / (state["id"] + ".wav")) == state["wav_sha256"]
           for state in states)
with (run / "tables/predictions.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
routes = {"TCY": [0, 1, 0], "LP-TCY": [1, 1, 0], "TCY-LP": [1, 1, 0]}
groups = defaultdict(dict)
truths = {}
for row in rows:
    source_id = row["source_id"]
    source, target = by_id[source_id], by_id[row["target_id"]]
    route = row["route"]
    key = row["encoder"], row["mode"], route
    assert source_id not in groups[key]
    assert source["flags"] == [0, 0, 0] and target["flags"] == routes[route]
    assert source["base"] == target["base"] == row["base"]
    assert source["noise_seed"] == target["noise_seed"] == int(row["noise"])
    assert source["category"] == target["category"] == row["category"]
    observed = float(row["true_hz"])
    assert observed == truths.setdefault((source_id, row["target_id"]), observed)
    error = abs(float(row["predicted_hz"]) - observed)
    assert abs(error - float(row["absolute_error_hz"])) < 1e-10
    assert int(row["hit"]) == (error <= 15)
    groups[key][source_id] = row
assert len(groups) == 24
for rows_by_source in groups.values():
    assert set(rows_by_source) == {s["id"] for s in states if s["flags"] == [0, 0, 0]}
    assert set(Counter(row["base"] for row in rows_by_source.values()).values()) == {2}
for encoder in ("ContentVec", "HuBERT-Soft"):
    for mode in ("actual_end", "identity", "no_action"):
        first = groups[encoder, mode, "LP-TCY"]
        second = groups[encoder, mode, "TCY-LP"]
        assert all(first[key]["predicted_hz"] == second[key]["predicted_hz"] for key in first)
save_json(run / "results/audit.json", dict(wav_files_verified=len(by_id), predictions=len(rows),
                                        groups=len(groups), checked_matching_and_order_invariants=True))
print("Verified", len(rows), "diagnostic rows")
