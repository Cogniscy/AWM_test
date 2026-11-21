"""Summarize threshold sensitivity and paired donor controls without refitting."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from score_h4_hubert_routes import write_rows


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(tables):
    references = {r["family"]: r for r in rows(tables / "held_reference.csv")
                  if r["mode"] == "crop" and r["endpoint_qualified"] == "True"}
    limits = {k: float(r["repeat_p90"]) for k, r in references.items()}
    endpoints = defaultdict(lambda: defaultdict(list))
    for r in rows(tables / "held_predictions.csv"):
        if r["input"] == "command" and r["family"] in limits:
            value = max(float(r[k]) for k in ("end_ab", "end_ba", "order"))
            endpoints[r["family"], r["model"]][r["basis"]].append(value)
    write_rows(tables / "held_tau_sensitivity.csv", [
        dict(family=family, model=model, n=len(bases), held_p90=limits[family],
             hits=sum(max(v) <= limits[family] for v in bases.values()))
        for (family, model), bases in endpoints.items()])

    by_basis = defaultdict(lambda: defaultdict(list))
    for r in rows(tables / "timing_matched_margins.csv"):
        if r["input"] in ("command", "donor"):
            by_basis[r["family"], r["model"], r["basis"]][r["input"]].append(float(r["margin"]) > 1e-10)
    by_model = defaultdict(list)
    for (family, model, _), pair in by_basis.items():
        by_model[family, model].append((all(pair["command"]), all(pair["donor"])))
    write_rows(tables / "timing_matched_donor_pairs.csv", [
        dict(family=family, model=model, n=len(comparisons), real_only=comparisons.count((True, False)),
             donor_only=comparisons.count((False, True)), both=comparisons.count((True, True)),
             neither=comparisons.count((False, False)))
        for (family, model), comparisons in by_model.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    summarize(parser.parse_args().run / "tables")
