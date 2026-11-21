"""Compare the matched route tests and apply the joint ContentVec decision rule."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from research_common import save_json
from score_h4_hubert_routes import binomial_upper, read_json, write_rows


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired_hits(tables):
    result = defaultdict(lambda: defaultdict(list))
    for filename, metric, key, cutoff in (("held_predictions.csv", "endpoint", "endpoint", .5),
                                          ("timing_matched_margins.csv", "effect", "margin", 1e-10)):
        for r in rows(tables / filename):
            result[r["family"], metric, r["input"], r["model"]][r["basis"]].append(float(r[key]) > cutoff)
    return {key: {basis: len(v) == 2 and all(v) for basis, v in records.items()} for key, records in result.items()}


def compare(run, hubert):
    references, best, joint, controls, suffix = [], [], [], [], []
    decisions = {}
    for tag, directory in (("HuBERT-Soft", hubert), ("ContentVec L12", run / "l12"), ("ContentVec L0", run / "l0")):
        tables = directory / "tables"
        for row in rows(tables / "held_reference.csv"):
            references.append(dict(encoder=tag, **row))
        repeated = defaultdict(list)
        for row in rows(tables / "matched_suffix.csv"):
            repeated[row["family"]].append(row)
        suffix.extend(dict(encoder=tag, family=family, n=len(cases),
                           exceeds=sum(int(r["exceeds"]) for r in cases),
                           crop_max=max(float(r["crop"]) for r in cases)) for family, cases in repeated.items())
        stats = [dict(r, metric="endpoint") for r in rows(tables / "held_decisions.csv") if r["metric"] == "endpoint"]
        stats.extend(dict(r, metric="effect") for r in rows(tables / "timing_matched_effects.csv"))
        subsets = defaultdict(list)
        for r in stats:
            subsets[r["family"], r["metric"], r["input"]].append(r)
        best.extend(dict(encoder=tag, **max(candidates, key=lambda r: int(r["hits"]))) for candidates in subsets.values())
        if directory == hubert:
            continue

        observed_cal = [r for r in rows(tables / "timing_matched_reference.csv") if r.pop("split") == "cal"]
        frozen_cal = read_json(directory / "results/timing_calibration.json")["families"]
        if observed_cal != [{k: str(v) for k, v in r.items()} for r in frozen_cal]:
            raise ValueError("Timing-matched calibration differs from the freeze")
        alpha = read_json(directory / "results/decision.json")["alpha_per_bound"] / 2
        actual = paired_hits(tables)
        constraints = defaultdict(list)
        for r in stats:
            if r["input"] != "command":
                continue
            family, metric, model = r["family"], r["metric"], r["model"]
            k, n, threshold = int(r["hits"]), int(r["n"]), float(r["threshold"])
            hi, lo = binomial_upper(k, n, alpha), 1 - binomial_upper(n - k, n, alpha)
            eligible = r["qualified"] == "True"
            verdict = ("reject" if hi < threshold else "support" if lo > threshold else "open") if eligible else "unqualified"
            joint.append(dict(encoder=tag, **dict(r, upper=hi, lower=lo, decision=verdict)))
            if not eligible:
                continue
            command = actual[family, metric, "command", model]
            assert len(command) == n and sum(command.values()) == k
            superior = []
            for control in ("no_action", "family", "donor"):
                name = model if control == "donor" else model.replace("command", control, 1)
                baseline = actual[family, metric, control, name]
                assert baseline.keys() == command.keys()
                wins = sum(v and not baseline[b] for b, v in command.items())
                losses = sum(baseline[b] and not v for b, v in command.items())
                discordant = wins + losses
                p = sum(math.comb(discordant, j) for j in range(wins, discordant + 1)) / 2**discordant
                p_adj = min(1.0, p * 2 * 9 * 4 * 2 * 3)
                superior.append(p_adj < .05)
                controls.append(dict(encoder=tag, family=family, metric=metric, model=model,
                                     control=control, control_model=name, wins=wins, losses=losses, p_adjusted=p_adj))
            constraints[model].append((metric, verdict, all(superior)))
        failed = sorted(m for m, checks in constraints.items() if any(v == "reject" for _, v, _ in checks))
        supported = sorted(m for m, checks in constraints.items()
                           if {k for k, _, _ in checks} == {"endpoint", "effect"}
                           and all(v == "support" and better for _, v, better in checks))
        decisions[tag] = dict(alpha_per_bound=alpha, conditional_models=len(constraints), rejected=failed,
                              supported=supported, all_rejected=len(failed) == len(constraints) == 9)
    write_rows(run / "tables/reference_comparison.csv", references)
    write_rows(run / "tables/score_comparison.csv", best)
    write_rows(run / "tables/joint_bounds.csv", joint)
    write_rows(run / "tables/paired_controls.csv", controls)
    write_rows(run / "tables/suffix_comparison.csv", suffix)
    save_json(run / "decision.json", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "hubert"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.run, args.hubert)
