"""Independently reconstruct gates, family bounds and artifact identity without model inference."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def obj(path):
    return json.loads(path.read_bytes())


def verify(run, audio, embeddings, protocol_path, calibration, panel_path):
    cfg = obj(protocol_path)
    family = cfg["family_audit"]
    panel = obj(panel_path)
    design = obj(run/"config.json")
    assert design["protocol_sha256"] == digest(panel_path)
    summary = obj(run/"results/summary.json")
    states = obj(run/"results/states.json")
    bases = {r["base"]:r for r in obj(run/"results/bases.json")}
    assert Counter(r["category"] for r in bases.values()) == {c:48 for c in "aiu"}
    current_q = {tuple(r["q"]) for r in bases.values()}
    assert len(current_q) == 144
    for previous in cfg["excluded_panels"]:
        old_states = obj(Path(previous)/"results/states.json")
        assert current_q.isdisjoint(tuple(s["q"]) for s in old_states if s["flags"] == [0,0,0])
        assert set(panel["noise_seeds"]).isdisjoint(s["noise_seed"] for s in old_states)
    assert summary["states_expected"] == summary["states_retained"] == summary["shuffled_pcm_exact"] == len(states) == 864
    assert summary["exclusions"] == 0 and panel["noise_seeds"] == family["noise_seeds"]
    allowed = {(0,0,0), (0,1,0), (1,1,0)}
    seen = set()
    for state in states:
        b, n, f = state["base"], state["noise_seed"], tuple(state["flags"])
        assert (b,n,f) not in seen and f in allowed and n in panel["noise_seeds"]
        seen.add((b,n,f))
        assert state["category"] == bases[b]["category"]
        q = np.array(bases[b]["q"], dtype=float)
        for key, bit in zip(("LP","TCY","JA"),f):
            q[design["parameter_indices"][key]] += bit*design["base_step"][key]
        np.testing.assert_allclose(q, state["q"], atol=1e-12, rtol=0)
        path = audio/(state["id"]+".wav")
        assert digest(path) == state["wav_sha256"]
        with wave.open(str(path), "rb") as stream:
            assert hashlib.sha256(stream.readframes(stream.getnframes())).hexdigest() == state["pcm_sha256"]
    assert obj(run/"results/encoded.json")["sha256"] == digest(embeddings)
    with np.load(embeddings,allow_pickle=False) as z:
        assert len(set(z["ids"])) == len(states) and set(z["ids"]) == {s["id"] for s in states}
        assert z["z"].shape == (864,256) and np.isfinite(z["z"]).all()
    for m in obj(run/"models.json"):
        assert digest(Path(m["relative_path"])) == m["weights_sha256"]
    for d in obj(run/"data.json"):
        assert digest(Path(d["id"])) == d["sha256"]
    for m in (*cfg["instruments"].values(), cfg["support_reference"]):
        assert digest(Path(m["path"])) == m["sha256"]
    before = obj(calibration)["qualifications"]
    repeat = obj(run/"results/instrument.json")["qualifications"]
    joint = obj(run/"results/joint_qualification.json")["qualifications"]
    contrast = rows(run/"tables/true_contrasts.csv")
    true_delta = {}
    instruments = rows(run/"tables/instrument.csv")
    for test in cfg["qualifications"]:
        matches = [r for r in contrast if (r["edge"],r["metric"]) == (test["edge"],test["metric"])]
        assert len(matches) == 288
        for r in matches:
            key = r["edge"],r["base"],int(r["noise"])
            assert key not in true_delta
            true_delta[key] = float(r["truth"])
        error = [abs(float(r["truth"])-float(r["estimate"])) for r in matches]
        p90 = np.quantile(error,.9)
        weakest = min(np.median([abs(float(r["truth"])) for r in matches if r["category"] == c]) for c in "aiu")
        table_row = next(r for r in instruments if r["edge"] == test["edge"])
        np.testing.assert_allclose([p90,weakest], [float(table_row["p90"]), float(table_row["min_effect"])])
        assert repeat[test["id"]] == bool(p90<=test["tau"] and weakest>=test["min_effect"])
        assert joint[test["id"]] == (repeat[test["id"]] and before[test["id"]])
    family_table = rows(run/"tables/requirements.csv")
    extra = {(r["model"],r["requirement"]):r for r in rows(run/"tables/alpha_025.csv")}
    norms = {(r["model"],r["requirement"]):r for r in rows(run/"tables/normalization_sensitivity.csv")}
    assert len(family_table) == len(extra) == len(norms) == len(family["models"])*len(family["requirements"]) == 81
    predictions = rows(run/"tables/acoustic_predictions.csv")
    evidence = {}
    for v in predictions:
        route,b,noise = v["route"],v["base"],int(v["noise"])
        assert v["model"] in family["models"] and v["category"] == bases[b]["category"]
        assert v["metric"] == "resonance_hz" and noise in family["noise_seeds"]
        key = v["model"],route,b,noise
        assert key not in evidence
        y = true_delta[("TCY" if route=="TCY" else "LP+TCY", b,noise)]
        assert y == float(v["truth"])
        evidence[key] = abs(float(v["pred"])-y),abs(float(v["unit_norm_pred"])-y)
    reqs = {r["id"]:r for r in family["requirements"]}
    observed = set()
    rejected = defaultdict(list)
    additional = defaultdict(list)
    hits = defaultdict(list)
    for a in family_table:
        m,rid = a["model"],a["requirement"]
        r = reqs[rid]
        assert (m,rid) not in observed
        observed.add((m,rid))
        if not joint[r["qualification_id"]]:
            assert a["status"] == "unqualified" and a["upper"] == "" and a["observed_rows"] == "0"
            assert not any((model,route)==(m,r["route"]) for model,route,b,noise in evidence)
            continue
        base_hits,base_norm = [],[]
        for b in bases:
            es = [evidence[m,r["route"],b,n] for n in family["noise_seeds"]]
            base_hits.append(sum(e[0]<=r["tau"] for e in es)/2)
            base_norm.append(sum(e[1]<=r["tau"] for e in es)/2)
        n = len(base_hits)
        assert n == int(a["complete_bases"]) == 144 and int(a["observed_rows"]) == 2*n
        p = sum(base_hits)/n
        normalized = sum(base_norm)/n
        hits[r["route"]].append((m,int(sum(base_hits)*2),int(sum(base_norm)*2)))
        norm = norms[m,rid]
        assert math.isclose(p,float(a["hit_rate"]),abs_tol=1e-12)
        assert math.isclose(normalized,float(norm["unit_normalized_hit_rate"]),abs_tol=1e-12)
        for alpha,dest,rec in ((.05,rejected,a),(.025,additional,extra[m,rid])):
            upper = min(1., p+math.sqrt(math.log(81/alpha)/(2*n)))
            assert math.isclose(upper, float(rec["upper"]), abs_tol=1e-12)
            assert (rec["rejected"]=="True") == (upper<.75)
            if upper<.75:
                dest[m].append(rid)
    assert len(evidence)==288*sum(len(v) for v in hits.values())
    domain = obj(run/"tables/decision.json")["domains"]["extended_F2"]
    assert len(rejected) == domain["models_rejected"]
    return dict(sha256_protocol=digest(protocol_path),states=len(states),bases=len(bases),
                complete_vowel_groups=dict(Counter(b["category"] for b in bases.values())),
                repeat_qualification=repeat,joint_qualification=joint,prediction_rows=len(evidence),
                audited_cells=len(observed),rejected_models_at_05=len(rejected),rejected_models_at_025=len(additional),
                primary_rejections_by_route=dict(Counter(k for rs in rejected.values() for k in rs)),
                best_by_route={route:dict(max_hits=max(x[1] for x in v),
                    tied=[x[0] for x in v if x[1]==max(y[1] for y in v)],unit_normalized_max_hits=max(x[2] for x in v))
                    for route,v in hits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","audio","embeddings","protocol","calibration","panel"):
        parser.add_argument("--"+name,type=Path,required=True)
    arg = parser.parse_args()
    result = verify(arg.run,arg.audio,arg.embeddings,arg.protocol,arg.calibration,arg.panel)
    (arg.run/"results/independent_checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))
