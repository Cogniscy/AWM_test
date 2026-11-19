"""Compare signed TCY doses on the old panel before generating fresh validation bases."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from build_vtl_calibration import VocalTractLab, simulate_base
from research_common import ROOT, environment, save_json, sha256


DOSES = (-8, -4, -2, 0, 1, 2, 4, 8)
SEEDS = (17, 42)
FLOORS = {"centroid_100_5000_hz": 8., "low_high_db": .5, "rms_dbfs": .2}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(parents=True, exist_ok=False)
    tables = args.run / "tables"
    tables.mkdir()
    api = ROOT / "local-models/vtl/API"
    previous = args.previous / "results/bases.json"
    bases = load_json(previous)
    vtl = VocalTractLab(api)
    jobs, geometry_rows = [], []
    try:
        coord = vtl.names.index("TCY")
        for base in bases:
            geometry = {}
            for dose in DOSES:
                q = np.array(base["q"])
                q[coord] += (vtl.maximum[coord] - vtl.minimum[coord]) * dose / 100
                area = float(min(vtl.tube(q)["areas_cm2"]))
                valid = vtl.minimum[coord] <= q[coord] <= vtl.maximum[coord] and area >= .01
                geometry_rows.append(dict(base=base["base"], category=base["category"],
                                          dose_pct=dose, tube_min_cm2=area, allowed=valid))
                if valid:
                    geometry[0, dose, 0] = q, area
            jobs.append((api, args.output, SEEDS, base, geometry))
    finally:
        vtl.close()
    states, effects, exclusions = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for base, base_states, base_pairs, excluded in pool.map(simulate_base, jobs):
            states.extend(base_states)
            effects.extend(base_pairs)
            exclusions.extend(excluded)
            print(base, len(base_states), "verified states", flush=True)
    by_dose = defaultdict(list)
    for row in effects:
        by_dose[row["tcy"], row["category"]].append(row)
    categories = sorted({r["category"] for r in bases})
    expected = {category: len(SEEDS) * sum(r["category"] == category for r in bases) for category in categories}
    summary, candidates = [], []
    for dose in DOSES:
        for measure, floor in FLOORS.items():
            spectral_scores = []
            for category in categories:
                rows = by_dose[dose, category]
                by_base = defaultdict(list)
                for row in rows:
                    by_base[row["base"]].append(row[measure])
                median = float(np.median([abs(np.mean(values)) for values in by_base.values()])) if rows else None
                p90_noise = float(np.quantile([abs(v[0] - v[1]) for v in by_base.values() if len(v) == 2], .9)) if len(rows) == expected[category] else None
                summary.append(dict(dose_pct=dose, category=category, measure=measure, pairs=len(rows),
                                    expected=expected[category], median_abs_effect=median, noise_p90=p90_noise))
                score = median / max(floor, 4 * p90_noise) if p90_noise is not None else 0.
                spectral_scores.append(score)
            if dose and measure != "rms_dbfs":
                candidates.append((min(spectral_scores), -abs(dose), dose, measure))
    score, _, dose, selected_measure = max(candidates)
    prior_file = args.previous / "tables/paired_effects.csv"
    with prior_file.open(encoding="utf-8") as stream:
        old = list(csv.DictReader(stream))
    actions = {"LP": (1, 0, 0), "JA": (0, 0, 1), "JA_double": (0, 0, 2)}
    prior_summary = []
    for action, flags in actions.items():
        for category in categories:
            same = [r for r in old if r["category"] == category and tuple(int(r[k]) for k in ("lp", "tcy", "ja")) == flags]
            for measure in FLOORS:
                vals = [abs(float(r[measure])) for r in same]
                prior_summary.append(dict(action=action, category=category, measure=measure, pairs=len(vals),
                                          median_abs_effect=float(np.median(vals)) if vals else None))
    params = {"selection_score": score, "selected_tcy_pct": dose if score >= 1 else None,
              "selected_measure": selected_measure, "old_bases_sha256": sha256(previous),
              "old_paired_effects_sha256": sha256(prior_file), "noise_seeds": SEEDS,
              "doses_pct": DOSES, "practical_floors": FLOORS, "final_test_loaded": False,
              "dll_sha256": sha256(api / "VocalTractLabApi.dll"), "speaker_sha256": sha256(api / "JD2.speaker"),
              "runtime_sha256": sha256(Path("C:/Windows/System32/ucrtbase.dll")), "states_verified": len(states)}
    save_json(args.run / "results/selection.json", params)
    save_json(args.run / "results/states.json", states)
    save_json(args.run / "results/exclusions.json", exclusions)
    save_json(args.run / "environment.json", environment())
    write_csv(tables / "geometry.csv", geometry_rows)
    write_csv(tables / "paired_effects.csv", effects)
    write_csv(tables / "dose_summary.csv", summary)
    write_csv(tables / "lp_ja_prior_effects.csv", prior_summary)
    print(params)


if __name__ == "__main__":
    main()
