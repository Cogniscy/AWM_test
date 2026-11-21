"""Verify coverage, single-group edits and exact shared route targets."""

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

from research_common import ROOT, save_json, sha256


def frozen_json(path):
    return json.loads(path.read_bytes())


def verify(run):
    targets = frozen_json(run / "results/targets.json")
    routes = frozen_json(run / "results/route_orders.json")
    summary = frozen_json(run / "results/coverage.json")
    data = frozen_json(run / "data.json")
    assert all(sha256(ROOT / x["id"]) == x["sha256"] for x in data)
    assert len(targets) == 42
    expected = set(itertools.permutations(targets, 2))
    assert len(routes) == len(expected) == summary["directed_pairs"]
    assert {(r["source"], r["target"]) for r in routes} == expected
    inventory = frozen_json(ROOT / "configs/corpres_b1_features_v1.json")["labels"]
    assert all(target["ipa"] == inventory[k]["ipa"] for k, target in targets.items())

    def controls(label):
        target = targets[label]
        return target["geometry"] | {k: target[k] for k in ("glottis", "oral_timing", "hold")}

    lengths = Counter()
    expected_types = Counter()
    for row in routes:
        start, end = (controls(row[k]) for k in ("source", "target"))
        changed = {k for k, v in start.items() if v != end[k]}
        a, b = row["route_a"], row["route_b"]
        assert a == b[::-1] and len(a) == len(set(a)) and set(a) == changed
        lengths[len(a)] += 1
        expected_types[f'{targets[row["source"]]["type"]}->{targets[row["target"]]["type"]}'] += 1
        for path in (a, b):
            state = start.copy()
            for action in path:
                prior = state.copy()
                state[action] = end[action]
                assert [k for k in state if state[k] != prior[k]] == [action]
            assert state == end
    assert {int(k): v for k, v in summary["step_histogram"].items()} == lengths
    assert expected_types == summary["pair_types"]
    assert summary["two_distinct_orders"] == len(routes) - lengths[1]
    assert all({k: t["glottis"][k] for k in summary["fixed_glottal"]} == summary["fixed_glottal"]
               for t in targets.values())
    trace = frozen_json(run / "results/v_to_z_controls.json")
    ends = [r for r in trace if r["step"] == max(x["step"] for x in trace)]
    assert all(r["controls"] == controls("z") for r in ends)
    assert ends[0]["tube"] == ends[1]["tube"] == targets["z"]["tube"]
    with (run / "tables/routes.csv").open(encoding="utf-8", newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == len(expected)
    assert {(r["source_b1"], r["target_b1"]) for r in table} == expected
    assert sum(int(r[f"near_closure_intermediates_{k}"]) > 0 for r in table for k in ("a", "b")) == (
        summary["routes_with_floor_intermediate"])
    for a, b, changes in (("b", "m", {"velum"}), ("d", "n", {"velum"}),
                          ("t", "n", {"glottis", "velum"}), ("t", "c", {"oral_timing"})):
        assert {k for k in controls(a) if controls(a)[k] != controls(b)[k]} == changes
    save_json(run / "results/audit.json", dict(pairs=len(routes), replayed_orders=2*len(routes),
                                              endpoint_matches=True, v_to_z_tube_equal=True))
    print(f"Verified {len(routes)} ordered label pairs and both route replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    verify(parser.parse_args().run)
