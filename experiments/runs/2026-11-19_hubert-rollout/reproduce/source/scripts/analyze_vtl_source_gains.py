"""Compute paired gain intervals by VTL base, conditional on the validation noise seeds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from research_common import save_json
from sweep_vtl_tcy import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    protocol = load_json(args.protocol)
    source = args.run / "tables/source_probe_predictions.csv"
    groups = defaultdict(list)
    with source.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["action"], row["measure"]].append(row)
    rng = np.random.default_rng(7352)
    comparisons = []
    for (action, measure), examples in sorted(groups.items()):
        tau = protocol["tau"][measure][action]
        base_rows = defaultdict(list)
        categories = {}
        for row in examples:
            base_rows[row["base"]].append(row)
            categories[row["base"]] = row["source_category"]
        bases = sorted(base_rows)
        sampled = []
        for category in sorted(set(categories.values())):
            ids = [i for i, base in enumerate(bases) if categories[base] == category]
            sampled.append(rng.choice(ids, size=(5000, len(ids)), replace=True))
        draw = np.concatenate(sampled, axis=1)
        for control in ("substitution", "category", "action_only"):
            hit_gains, mae_gains = [], []
            for base in bases:
                def errors(model):
                    return np.array([abs(float(row[model]) - float(row["effect"])) for row in base_rows[base]])

                own, other = errors("native"), errors(control)
                hit_gains.append(100 * np.mean((own <= tau).astype(int) - (other <= tau)))
                mae_gains.append(np.mean(other - own))
            for metric, values in (("hit_pp", hit_gains), ("mae", mae_gains)):
                values = np.asarray(values)
                lo, hi = np.quantile(values[draw].mean(axis=1), (.025, .975))
                comparisons.append(dict(action=action, measure=measure, control=control, metric=metric,
                                        gain=float(values.mean()), p025=float(lo), p975=float(hi),
                                        bases=len(bases), pairs=len(examples)))
    write_csv(args.run / "tables/source_probe_gain_intervals.csv", comparisons)
    save_json(args.run / "results/source_probe_bootstrap.json",
              {"seed": 7352, "replicates": 5000, "group": "base stratified by source category",
               "noise": "conditional on the fixed held seeds", "simultaneous_intervals": False})


if __name__ == "__main__":
    main()
