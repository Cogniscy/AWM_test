"""Generate independent inputs. Delegate lock checks and references to 1b."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import rules_b_panel as rb
from rules_b_panel import ROOT, base, save_json, sha256

WORK = base.CACHE/"peft"
RUN = ROOT/"experiments/runs/2026-12-21_peft-transfer"
BLIND = WORK/"blind"
CFG = base.read_json(base.CONFIG)
CFG["splits"]["blind"] = dict(seed=292123,candidates=1,blocks=144)


def generate():
    BLIND.mkdir(parents=True,exist_ok=True)
    assert not (BLIND/"sources.json").exists()
    rows,blocks,audio = [],[],[]
    with ProcessPoolExecutor(6,initializer=base.open_worker,initargs=(CFG,)) as pool:
        for i in range(3):
            count = 0
            jobs = ((CFG,"blind",i,b) for b in range(144))
            for b in pool.map(base.make_sources,jobs):
                if not b["rows"] or count>=96:
                    continue
                r = b["rows"][0]
                blocks.append(dict(first=len(rows),n=1,category=b["category"],seeds=b["seeds"]))
                rows.append(dict(category=b["category"],q=r["q"].tolist(),seeds=b["seeds"],block=b["block"]))
                audio.append(r["audio"])
                count += 1
            print("source",i,count,flush=True)
            assert count==96
    poses = {tuple(r["q"]) for r in rows}
    noises = {s for r in rows for s in r["seeds"]}
    assert len(poses)==288 and len(noises)==576
    for file in [*base.CACHE.glob("*/sources.json"),rb.BLIND/"sources.json"]:
        prior = base.read_json(file)
        assert not poses.intersection(tuple(r["q"]) for r in prior["records"])
        assert not noises.intersection(s for b in prior["blocks"] for s in b["seeds"])
    np.savez_compressed(BLIND/"sources.npz",audio=audio)
    save_json(BLIND/"sources.json",dict(records=rows,blocks=blocks,arrays=sha256(BLIND/"sources.npz")))


if __name__=="__main__":
    if sys.argv[1]=="sources":
        generate()
    elif sys.argv[1]=="outcomes":
        rb.BLIND,rb.RUN = BLIND,RUN
        rb.outcomes()
    else:
        raise ValueError(sys.argv[1])
