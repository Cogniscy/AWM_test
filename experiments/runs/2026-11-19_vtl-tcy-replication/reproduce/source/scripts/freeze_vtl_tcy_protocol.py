"""Freeze signed TCY and acoustic tolerances using the completed dose sweep."""
import argparse
import csv
import json
from pathlib import Path

from build_formal_b1_design import load_json
from research_common import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.sweep / "results/selection.json"
    selection = load_json(source)
    dose = selection["selected_tcy_pct"]
    if dose is None:
        raise SystemExit("No common TCY dose cleared selection")
    with (args.sweep / "tables/dose_summary.csv").open(encoding="utf-8") as stream:
        chosen = [{**row, "action": "TCY"} for row in csv.DictReader(stream) if int(row["dose_pct"]) == dose]
    with (args.sweep / "tables/lp_ja_prior_effects.csv").open(encoding="utf-8") as stream:
        chosen += list(csv.DictReader(stream))
    tau = {}
    for measure, floor in selection["practical_floors"].items():
        tau[measure] = {}
        for action in ("LP", "TCY", "JA", "JA_double"):
            effects = [float(row["median_abs_effect"]) for row in chosen
                       if row["measure"] == measure and row["action"] == action and row["median_abs_effect"]]
            assert len(effects) == 3
            tau[measure][action] = round(max(floor, min(effects)) / 4, 4)
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = {"version": "signed-tcy-v2", "dose_sweep_sha256": sha256(source),
                "tcy_pct": dose, "sampling_seed": 7351, "noise_seeds": [137, 173, 8101, 8107],
                "bases_per_category": 10, "fit_per_category": 6, "tau": tau, "final_test_generated": False}
    args.output.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
