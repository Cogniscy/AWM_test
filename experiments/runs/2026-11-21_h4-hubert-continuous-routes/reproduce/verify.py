"""Recheck paired references and held statistical decisions from the saved inputs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_common import save_json, sha256
from score_h4_hubert_routes import binomial_upper, observe, open_split, read_json, verify_independence, write_rows


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audit(config, cache, run):
    freeze = read_json(run / "results/frozen.json")
    cfg = read_json(config)
    assert sha256(config) == freeze["config_sha256"]
    assert len(freeze["models"]) == 27
    assert all(sha256(Path(m["path"])) == m["weights_sha256"] for m in freeze["models"])
    verify_independence(cache, ("train","cal","test"))
    cal = {(r["family"],r["mode"]):r for r in observe(open_split(config,cache/"cal"),cfg["threshold"])}
    assert list(cal.values()) == freeze["calibration"]
    results = observe(open_split(config,cache/"test"),cfg["threshold"],cal)
    assert [{k:str(v) for k,v in r.items()} for r in results] == rows(run/"tables/held_reference.csv")
    sources = {r["family"]:r for r in results if r["mode"]=="crop"}
    metrics = defaultdict(dict)
    for r in rows(run/"tables/held_predictions.csv"):
        key = r["model"],r["input"],r["family"]
        pair = r["basis"],r["noise"]
        assert pair not in metrics[key]
        assert int(r["endpoint"]) == (max(float(r[k]) for k in ("end_ab","end_ba","order")) <= sources[r["family"]]["tau"])
        assert int(r["branch"]) == (float(r["branch_margin"]) > 1e-10)
        metrics[key][pair] = r
    family = read_json(run/"results/decision.json")
    decisions = rows(run/"tables/held_decisions.csv")
    decomposed = []
    for r in decisions:
        key = r["model"],r["input"],r["family"]
        paired = defaultdict(list)
        for (basis,_), row in metrics[key].items():
            paired[basis].append(int(row[r["metric"]]))
        assert len(paired)==int(r["n"]) and all(len(p)==2 for p in paired.values())
        hits = sum(all(p) for p in paired.values())
        assert hits == int(r["hits"])
        n = len(paired)
        bound = binomial_upper(hits,n,family["alpha_per_bound"])
        np.testing.assert_allclose(bound,float(r["upper"]),atol=1e-12,rtol=0)
        if r["qualified"]=="True":
            assert (r["decision"]=="reject") == (bound<float(r["threshold"]))
        if r["metric"] == "endpoint":
            triples = defaultdict(list)
            tau = sources[r["family"]]["tau"]
            for (basis, _), row in metrics[key].items():
                triples[basis].append([max(float(row[k]) for k in ("end_ab","end_ba")) <= tau,
                                       float(row["order"]) <= tau,
                                       max(float(row[k]) for k in ("intermediate_a","intermediate_b")) <= tau])
            end, order, mid = np.asarray(list(triples.values())).all(1).sum(axis=0)
            decomposed.append(dict(model=r["model"], input=r["input"], family=r["family"], n=n,
                                   both_ends=int(end), converges=int(order), both_midpoints=int(mid),
                                   joint=hits))
    write_rows(run/"tables/endpoint_breakdown.csv",decomposed)
    count = []
    for split in ("train","cal","test"):
        directory=cache/split
        states=read_json(directory/"states.json")
        count.append(len(states))
        assert all(sha256(directory/(r["id"]+".wav"))==r["wav_sha256"] for r in states)
    save_json(run/"results/audit.json",dict(verified_waveforms=sum(count), decisions=len(decisions),
                                           verified_predictions=sum(map(len,metrics.values())),
                                           geometry_and_noise_disjoint=True))
    print("Verified WAV, frozen inputs, endpoint distances and simultaneous decisions")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("config","cache","run"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    audit(args.config,args.cache,args.run)
