"""Retrospective repeat agreement. Run from repository root with PYTHONPATH=scripts;src."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import numpy as np
from research_common import ROOT, sha256, utc_now, environment, artifact_inventory, save_json, validate_record

out = Path(__file__).resolve().parents[1]
file = out / "repeat_ratios.npz"
build = "--extract" in sys.argv
data, ratios, results = [], {}, []
for name, cache in [("path-ambiguity","path-ambiguity-context"), ("mechanical-moves","mechanical-signed")]:
    run = out.parent / ("2026-12-21_"+name)
    manifest = run/"manifest.json"
    old = json.loads(manifest.read_bytes())
    hashes = {a["id"]:a["sha256"] for a in old["data"]}
    artifacts = {a["path"]:a["sha256"] for a in old["artifacts"]}
    data.append(dict(id=manifest.relative_to(ROOT).as_posix(),sha256=sha256(manifest)))
    for k in ("contentvec","speech_jepa","wavjepa"):
        if sha256(run/"tables/qualification.csv")!=artifacts["tables/qualification.csv"]:
            raise ValueError(name)
        with (run/"tables/qualification.csv").open() as f:
            q, = [r for r in csv.DictReader(f) if r["encoder"]==k]
        if q["eligible"]!="True":
            continue
        key = name+"_"+k
        if build:
            p = ROOT/f"local-data/jd2-{cache}/test-{k}.npy"
            rel = p.relative_to(ROOT).as_posix()
            assert sha256(p)==hashes[rel]
            data.append(dict(id=rel,sha256=hashes[rel]))
            src = run/f"distances/{k}.npz"
            assert sha256(src)==artifacts[f"distances/{k}.npz"]
            mask = np.load(src)["mask"]
            z = np.load(p)[mask,:,:,1:7].astype(float)
            ratios[key] = np.linalg.norm(z[:,0]-z[:,1],axis=-1)/float(q["tau"])
        else:
            ratios[key] = np.load(file)[key]
        hit = ratios[key]<=1
        assert hit.shape==(int(q["complete"]),2,6)
        count = (hit[:,:,2:] & hit[:,:,:2].repeat(2,axis=2)).sum((1,2))
        results.append([name,k,len(hit),8*len(hit),count.sum(),(count>=6).sum()])
        print(results[-1])
if build:
    np.savez_compressed(file,**ratios)
with (out/"repeat.csv").open("w",newline="") as f:
    csv.writer(f).writerows([["run","encoder","blocks","paths","matching_paths","blocks_ge6"],*results])
if build:
    source = {"reproduce/repeats.py":sha256(Path(__file__))}
    save_json(out/"manifest.json",dict(schema_version=1,run_id=out.name,status="completed",kind="audit",
        created_utc=utc_now(),code=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        dirty=True,source_files=source,source_tree_sha256=__import__("hashlib").sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()),
        environment=environment(),models=[],randomness=dict(seeds=[],note="Fixed archived repeat distances."),
        data=data,commands=(out/"commands.txt").read_text().splitlines(),artifacts=artifact_inventory(out),
        reproducibility=dict(level="per-node repeat distances")))
assert not validate_record(out),validate_record(out)
