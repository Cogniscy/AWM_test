"""Classify positive-control qualification before the closed outcomes are available."""

import argparse
import csv
from pathlib import Path

from h4_atomic_panel import CONFIG, read_protocol
from research_common import save_json, sha256

CONTROL_FAMILIES = {
    "acoustic": ("acoustic","acoustic_residual"),
    "articulatory_state": ("articulation",),
    "explicit": ("local_linear","local_quadratic","local_full","directed_linear","directed_quadratic",
                 "directed_full","acoustic_local","acoustic_logic","acoustic_logic_residual"),
}


def qualification(config, run):
    if (run/"results/gate.json").exists():
        raise FileExistsError("Qualification decision already recorded")
    table = run/"tables/intervals.csv"
    with table.open(encoding="utf-8",newline="") as stream:
        rows = {(r["route"],r["model"],r["metric"],r["control"]):r for r in csv.DictReader(stream)}
    result = {}
    for family, controls in CONTROL_FAMILIES.items():
        considered = {}
        for ctrl in controls:
            eligible = {r["name"]:rows[r["name"],ctrl,"composition",""] for r in config["routes"]
                        if (r["name"],ctrl,"composition","") in rows}
            if eligible:
                considered[ctrl] = eligible
        result[family] = dict(controls=considered, both_doses=[
            ctrl for ctrl,outcomes in considered.items() if len(outcomes)==len(config["routes"])
            and all(r["decision"]=="passes" for r in outcomes.values())])
    covered = any(outcome["both_doses"] for outcome in result.values())
    save_json(run/"results/gate.json",dict(qualified_closed_composition=covered,
              closed_scope="qualified_control" if covered else "diagnostic_until_independent_positive_control",
              rule="A fixed control must pass absolute free composition at both downward doses.",
              comparison_input_sha256=sha256(table), controls=result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    arg=parser.parse_args()
    qualification(read_protocol(arg.protocol),arg.run)
