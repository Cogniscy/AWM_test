"""Analyze real CSV responses from the Russian vowel identification pilot."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_h4_family import csv_rows
from build_h4_identification_pilot import RUN
from research_common import save_json, sha256
from score_h4_hubert_routes import read_json, write_rows


def analyze(folder, destination):
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise ValueError("No listener response CSV files")
    stimuli = {r["stimulus"]:r for r in csv_rows(RUN/"tables/acoustic_qa.csv")}
    lists = read_json(RUN/"results/trial_lists.json")
    blocks = Counter()
    observations = []
    listeners = set()
    for path in paths:
        rows = list(csv_rows(path))
        ids = {r["listener"] for r in rows}
        block = {int(r["block"]) for r in rows}
        if len(ids)!=1 or len(block)!=1:
            raise ValueError(f"Each response file must contain one listener and one block: {path}")
        listener, b = next(iter(ids)), next(iter(block))
        rows.sort(key=lambda r:int(r["trial"]))
        if (not listener or listener in listeners or not 1 <= b <= len(lists)
                or [int(r["trial"]) for r in rows] != list(range(1,len(lists[b-1])+1))
                or [r["stimulus"] for r in rows] != lists[b-1]):
            raise ValueError(f"Duplicate listener, wrong trials or incomplete block: {path}")
        listeners.add(listener)
        blocks[b]+=1
        for row in rows:
            r = stimuli[row["stimulus"]]
            if row["response"] not in {"a","e","i","o","u","y","unsure"}:
                raise ValueError(f"Invalid response: {path}")
            observations.append(dict(listener=listener, base=r["base"], label=r["label"],
                                     condition=r["condition"], correct=int(row["response"]==r["label"][0])))
    if len(blocks) != len(lists) or min(blocks.values()) < 2:
        raise ValueError("Pilot summaries require at least two complete listener blocks per block ID")
    listeners, basis = sorted(listeners), sorted({r["base"] for r in observations})
    l_index, b_index = map(lambda ary:{v:i for i,v in enumerate(ary)},(listeners,basis))
    rng = np.random.default_rng(291927)
    l_weight = rng.multinomial(len(listeners),np.full(len(listeners),1/len(listeners)),size=5000)
    b_weight = rng.multinomial(len(basis),np.full(len(basis),1/len(basis)),size=5000)

    def estimate(label, condition):
        sub = [r for r in observations if r["label"]==label and r["condition"]==condition]
        correct = np.array([r["correct"] for r in sub])
        weight = l_weight[:,[l_index[r["listener"]] for r in sub]] * b_weight[:,[b_index[r["base"]] for r in sub]]
        total = weight.sum(axis=1)
        dist = np.divide(weight @ correct, total, out=np.full(len(total),np.nan), where=total>0)
        return float(correct.mean()), dist, len(sub)

    series = []
    for label in sorted({r["label"] for r in observations}):
        reference, ref_draws, ref_n = estimate(label,"sham")
        for condition in sorted({r["condition"] for r in observations}):
            accuracy, draws, count = estimate(label,condition)
            lo,hi = np.nanquantile(draws-ref_draws,[.025,.975])
            series.append(dict(label=label,condition=condition,n=count,sham_n=ref_n,accuracy=accuracy,
                               sham_accuracy=reference,difference=accuracy-reference,lower=float(lo),upper=float(hi)))
    write_rows(destination/"tables/identification.csv",series)
    save_json(destination/"results/pilot.json",dict(listeners=len(listeners),bases=len(basis),
              goal="descriptive pilot; stimulus quality and uncertainty planning",
              inputs=[dict(path=p.as_posix(),sha256=sha256(p)) for p in paths]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--responses",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    analyze(args.responses,args.output)
