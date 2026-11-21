"""Recompute error summaries and audit the held panel's state IDs and checksums."""
import csv
import json
from pathlib import Path

import numpy as np

from research_common import save_json, sha256


run = Path(__file__).resolve().parents[1]
states=json.loads((run/"results/states.json").read_bytes())
audio=Path("local-data/contentvec-h4-qualification")
assert all(sha256(audio/(s["id"]+".wav"))==s["wav_sha256"] for s in states)
assert len(states)==432 and len({s["id"] for s in states})==432
known={s["id"]:s for s in states}
with np.load(audio/"embeddings.npz") as archive:
 assert list(archive["ids"])==list(known)
 assert np.isfinite(archive["z"]).all()
 assert np.max(abs(np.linalg.norm(archive["z"],axis=1)-1))<1e-5
for name in ("h4-f2-v2-calibration","h4-f2-v2-test","h4-frozen-family-test"):
 old=json.loads((Path("experiments/runs")/("2026-11-19_"+name)/"results/states.json").read_bytes())
 assert {tuple(s["q"]) for s in states}.isdisjoint(tuple(s["q"]) for s in old)
 assert {s["noise_seed"] for s in states}.isdisjoint(s["noise_seed"] for s in old)
with (run/"tables/f2_errors.csv").open() as f: rows=list(csv.DictReader(f))
out={}
for action,flags in (("TCY",[0,1,0]),("LP+TCY",[1,1,0])):
 pairs=[r for r in rows if r["action"]==action]
 assert len(pairs)==len({r["source"] for r in pairs})==144
 error=[]
 for r in pairs:
  a,b=map(known.__getitem__,(r["source"],r["target"]))
  assert a["flags"]==[0,0,0] and b["flags"]==flags and a["category"]==b["category"]==r["category"]
  assert (a["base"],a["noise_seed"])==(b["base"],b["noise_seed"])
  error.append(abs(float(r["measured_hz"])-float(r["estimated_hz"])))
  assert abs(error[-1]-float(r["absolute_error_hz"]))<1e-9
 out[action]={"median_hz":float(np.median(error)),"p90_hz":float(np.quantile(error,.9)),
              "within_15_hz":sum(x<=15 for x in error)}
qualification=json.loads((run/"results/qualification.json").read_bytes())
for r in qualification["contrasts"]:
 assert abs(out[r["action"]]["p90_hz"]-r["p90_hz"])<1e-9
save_json(run/"results/audit.json", dict(wav_files_verified=len(states), contrasts=out))
print(json.dumps(out,indent=2))
