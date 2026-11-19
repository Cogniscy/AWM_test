"""Freeze state-level spectral readouts on old VTL panels and validate on fresh bases."""
import argparse
from itertools import combinations
from pathlib import Path
import wave

import numpy as np

from build_formal_b1_design import load_json
from calibrate_vtl_observer import encode
from replicate_vtl_tcy import distances
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv

RUNS = ROOT / "experiments/runs"
LOCAL = ROOT / "local-data"
OLD = RUNS / "2026-11-19_vtl-signed-tcy-validation"
REP = RUNS / "2026-11-19_vtl-tcy-replication"
PROTOCOL = ROOT / "configs/vtl_hidden_steps_v1.json"
EXTERNAL = LOCAL / "hubert-hidden-measurement"
OBS = RUNS / "2026-11-19_hubert-observer"
FLAGS = {"LP": (1,0,0), "TCY": (0,1,0), "LP+TCY": (1,1,0)}


def cached(run):
    states = load_json(run / "results/states.json")
    if run == OLD:
        file = LOCAL / "vtl-signed-tcy-observer/embeddings.npz"
        expected = load_json(run / "results/observer.json")["external_embeddings_sha256"]
        ids, vectors = "state_ids", "embeddings"
    elif run == REP:
        file = LOCAL / "vtl-tcy-replication-models/embeddings.npz"
        expected = load_json(run / "results/replication.json")["embedding_sha256"]
        ids, vectors = "ids", "z"
    else:
        file = EXTERNAL / "validation.npz"
        expected = load_json(run / "results/observer_gate.json")["embedding_sha256"]
        ids, vectors = "ids", "z"
    assert sha256(file) == expected
    with np.load(file) as data:
        assert list(data[ids]) == [s["id"] for s in states]
        return states, data[vectors].copy()


def band_powers(states, folder, edges):
    out = []
    for s in states:
        path = folder / (s["id"]+".wav")
        assert sha256(path) == s["wav_sha256"]
        with wave.open(str(path)) as f:
            assert f.getsampwidth() == 2 and f.getnchannels() == 1
            pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2")
            signal = pcm[len(pcm)//2:].astype(float)/32767
            freq = np.fft.rfftfreq(len(signal), 1/f.getframerate())
        power = abs(np.fft.rfft(signal*np.hanning(len(signal))))**2
        bands = [power[(freq>=a)&(freq<b)].sum() for a,b in zip(edges,edges[1:])]
        assert min(bands)>0
        out.append(10*np.log10(bands))
    return np.array(out)


def edges_for(states, flags):
    idx = {(s["base"],s["noise_seed"],tuple(s["flags"])):i for i,s in enumerate(states)}
    assert len(idx) == len(states)
    return np.array([(idx[b,n,(0,0,0)],j) for (b,n,f),j in idx.items() if f==flags]).T


def assess(states, measured, predicted, flags, pair, cfg):
    src, dst = edges_for(states, flags)
    a,b = pair
    actual = np.diff((measured[:,a]-measured[:,b])[np.stack([src,dst])],axis=0)[0]
    estimate = np.diff((predicted[:,a]-predicted[:,b])[np.stack([src,dst])],axis=0)[0]
    cats = np.array([states[i]["category"] for i in src])
    medians = {c:float(np.median(abs(actual[cats==c]))) for c in "aiu"}
    p90 = float(np.quantile(abs(estimate-actual),.9))
    margin = min(min(medians.values())/cfg["min_effect_db"], cfg["tau_db"]/max(p90,1e-12))
    return dict(p90=p90, **medians, margin=margin, n=len(src)), [
        dict(source=states[i]["id"],target=states[j]["id"],category=c,actual=d,estimate=e)
        for i,j,c,d,e in zip(src,dst,cats,actual,estimate)]


def readout(z):
    with np.load(EXTERNAL/"observer.npz") as p:
        return p["origin"]+np.exp(-distances(z.astype(float),p["z"])/p["scale"]) @ p["weights"]


def fit(cfg):
    s,z = cached(OLD)
    y = band_powers(s, LOCAL/"vtl-signed-tcy-validation", cfg["edges_hz"])
    z = z.astype(float)
    d = distances(z,z)
    scale = np.median(d[d>0])
    kernel = np.exp(-d/scale)
    weights = np.linalg.solve(kernel+.001*np.eye(len(z)),y-y.mean(0))
    EXTERNAL.mkdir(parents=True,exist_ok=False)
    np.savez(EXTERNAL/"observer.npz",z=z,scale=scale,origin=y.mean(0),weights=weights)
    s,z = cached(REP)
    measured = band_powers(s, LOCAL/"vtl-tcy-replication", cfg["edges_hz"])
    predicted = readout(z)
    candidates, selected = [], {}
    for action in ("LP","TCY"):
        choices = []
        for pair in combinations(range(measured.shape[1]),2):
            result,_ = assess(s,measured,predicted,FLAGS[action],pair,cfg)
            choices.append(dict(action=action, band_a=pair[0],band_b=pair[1],**result))
        best = max(choices,key=lambda x:x["margin"])
        selected[action] = [best["band_a"],best["band_b"]]
        candidates.extend(choices)
    write_csv(EXTERNAL/"development.csv",candidates)
    save_json(EXTERNAL/"selection.json",dict(selected=selected, protocol_sha256=sha256(PROTOCOL),
              weights_sha256=sha256(EXTERNAL/"observer.npz")))


def validate(cfg):
    selection = load_json(EXTERNAL/"selection.json")
    assert load_json(OBS/"config.json")["protocol_sha256"] == selection["protocol_sha256"] == sha256(PROTOCOL)
    assert sha256(EXTERNAL/"observer.npz") == selection["weights_sha256"]
    states = load_json(OBS/"results/states.json")
    q = {tuple(s["q"]) for s in states if s["flags"]==[0,0,0]}
    assert len(q)==54 and len(states)==432
    for run in (OLD, REP, RUNS/"2026-11-19_vtl-source-spectrum"):
        prior = load_json(run/"results/states.json")
        assert q.isdisjoint(tuple(s["q"]) for s in prior if s["flags"]==[0,0,0])
        assert set(cfg["noise_seeds"]).isdisjoint(s["noise_seed"] for s in prior)
    folder = LOCAL/"hubert-observer"
    models = [load_json(OLD/"models.json")[0]]
    checkpoint = ROOT/models[0]["relative_path"]
    assert sha256(checkpoint)==models[0]["weights_sha256"]
    z = encode(states,folder,checkpoint,"cuda")
    np.savez(EXTERNAL/"validation.npz",ids=[s["id"] for s in states],z=z)
    measured = band_powers(states,folder,cfg["edges_hz"])
    predicted = readout(z)
    audit,rows = {},[]
    for action,pair in selection["selected"].items():
        for edge in (action,"LP+TCY"):
            summary,records = assess(states,measured,predicted,FLAGS[edge],pair,cfg)
            key = action+"@"+edge
            audit[key] = dict(**summary,qualified=summary["n"]==108 and summary["margin"]>=1)
            rows.extend(dict(metric=action,edge=edge,**r) for r in records)
    write_csv(OBS/"tables/contrasts.csv",rows)
    save_json(OBS/"results/observer_gate.json",dict(edges=audit,all_qualified=all(v["qualified"] for v in audit.values()),
              embedding_sha256=sha256(EXTERNAL/"validation.npz")))
    models.append(dict(id="seven-band-power-rbf",revision="hidden steps v1",relative_path="local-data/hubert-hidden-measurement/observer.npz",
                       weights_sha256=selection["weights_sha256"]))
    save_json(OBS/"models.json",models)
    save_json(OBS/"data.json",[dict(id=r.name,sha256=sha256(r/"results/states.json"),
              state_manifest=(r.relative_to(ROOT)/"results/states.json").as_posix()) for r in (OLD,REP,OBS)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["fit","validate"])
    phase=parser.parse_args().phase
    (fit if phase=="fit" else validate)(load_json(PROTOCOL))
