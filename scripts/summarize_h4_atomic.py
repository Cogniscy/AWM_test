"""Record the registered decisions and continuous error summaries separately."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from h4_atomic_panel import read_json
from research_common import save_json, sha256
from score_h4_atomic import table


def read(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def combined(rows):
    if any(row["decision"]=="fails" for row in rows):
        return "fails"
    if any(row["decision"]=="insufficient_coverage" for row in rows):
        return "insufficient_coverage"
    if rows and all(row["decision"]=="passes" for row in rows):
        return "passes"
    return "inconclusive"


def summarize(run, qualification):
    bounds = run/"tables/intervals.csv"
    score = read(bounds)
    no_comparison = [r for r in score if not r["control"]]
    route_models = sorted({r["model"] for r in no_comparison})
    model_results = {}
    for name in route_models:
        selected = [r for r in no_comparison if r["model"]==name]
        endpoints = [r for r in selected if r["metric"]=="composition"]
        steps = [r for r in selected if r["metric"]=="both_steps"]
        order = [r for r in selected if r["metric"]=="rank_tcy"]
        interaction = [r for r in selected if r["metric"]=="interaction"]
        model_results[name] = dict(endpoint_requirement=combined(endpoints),
                                   endpoint_and_step_requirements=combined(endpoints+steps),
                                   pair_order=combined(order), physical_interaction=combined(interaction),
                                   by_route={r["route"]:r for r in endpoints})
    gate = read_json(qualification/"results/gate.json")
    save_json(run/"results/decision.json",dict(
        qualification=gate["closed_scope"], qualification_sha256=sha256(qualification/"results/gate.json"),
        intervals_sha256=sha256(bounds), models=model_results,
        interpretation="Only the registered physical F2 routes are included. Pair-order and interaction "
                       "coverage remain separate; no decision on the encoder's mechanism is made."))
    groups = defaultdict(list)
    for row in read(run/"tables/errors_hz.csv"):
        groups[row["route"],row["model"]].append(row)
    summary = []
    for (route,method),rows in sorted(groups.items()):
        ends = np.array([float(r["endpoint_mae"]) for r in rows])
        args = [(float(r["step2_mae"]),float(r["true_mid_step2_mae"])) for r in rows if r["true_mid_step2_mae"]]
        paired = np.asarray([r for r in args if np.isfinite(r).all()])
        observed = np.array([float(r["truth_interaction"]) for r in rows])
        expected = np.array([float(r["pred_interaction"]) for r in rows])
        summary.append(dict(route=route,model=method,n=len(rows),endpoint_mae_hz=float(ends.mean()),
                            endpoint_median_hz=float(np.median(ends)),endpoint_p90_hz=float(np.quantile(ends,.9)),
                            step2_paired_n=len(paired),
                            free_step2_mae_hz=float(paired[:,0].mean()) if paired.size else "",
                            observed_step2_mae_hz=float(paired[:,1].mean()) if paired.size else "",
                            interaction_mae_hz=float(abs(observed-expected).mean())))
    table(run/"tables/continuous_summary.csv",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("--qualification",type=Path,required=True)
    args=cli.parse_args()
    summarize(args.run,args.qualification)
