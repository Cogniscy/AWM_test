"""Source-only generation and lock-gated physical measurements."""
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, accumulate
import sys
import subprocess
import numpy as np
import h4_atomic_panel as base
from research_common import ROOT, sha256, save_json

WORK = base.CACHE/"rules-b"
BLIND = WORK/"blind"
RUN = ROOT/"experiments/runs/2026-12-21_rules-transfer"
ROUTES = dict(seen=(-4,6),held=(-6,9),outside=(-10,14),three=(-3,-3,9),four=(-3,-3,4.5,4.5))
PATHS = {k:sorted(set(permutations(a))) for k,a in ROUTES.items()}
CFG = base.read_json(base.CONFIG)
CFG["splits"]["blind"] = dict(seed=292087,candidates=3,blocks=120)


def coords(path):
    return (sum(x for x in path if x<0),sum(x for x in path if x>0))


def points(paths):
    return [[coords(path[:j]) for j in range(1,len(path)+1)] for path in paths]


def sources():
    BLIND.mkdir(exist_ok=True,parents=True)
    assert not (BLIND/"sources.json").exists()
    rows,blocks,audio,x = [],[],[],[]
    with ProcessPoolExecutor(6,initializer=base.open_worker,initargs=(CFG,)) as pool:
        for c in range(3):
            jobs = [(CFG,"blind",c,b) for b in range(120)]
            keep = 0
            for b in pool.map(base.make_sources,jobs):
                if not b["rows"] or keep>=96:
                    continue
                r = b["rows"][0]
                blocks.append(dict(first=len(rows),n=1,category=b["category"],seeds=b["seeds"]))
                rows.append(dict(category=b["category"],q=r["q"].tolist(),seeds=b["seeds"],block=b["block"],pos=r["pos"]))
                audio.append(r["audio"])
                x.append(r["x"])
                keep += 1
            print(c,keep,flush=True)
            assert keep==96
    poses = {tuple(r["q"]) for r in rows}
    noises = {s for r in rows for s in r["seeds"]}
    assert len(poses)==288 and len(noises)==576
    for path in base.CACHE.glob("*/sources.json"):
        prior = base.read_json(path)
        assert not poses.intersection(tuple(r["q"]) for r in prior["records"])
        assert not noises.intersection(s for b in prior["blocks"] for s in b["seeds"])
    np.savez_compressed(BLIND/"sources.npz",audio=audio,acoustic=x)
    save_json(BLIND/"sources.json",dict(records=rows,blocks=blocks,arrays=sha256(BLIND/"sources.npz")))


def measure(q):
    result = []
    for pos in GRID:
        try:
            vtl = base.WORKER_VTL
            pose = base.perturb(vtl,CFG,np.asarray(q),pos)
            result.append(base.tube_reference(vtl,CFG,pose)[0])
        except ValueError:
            result.append(np.nan)
    return result


GRID = sorted({(0,0)}|{p for paths in PATHS.values() for line in points(paths) for p in line})


def outcomes():
    lock = RUN/"freeze.json"
    frozen = subprocess.check_output(["git","show","HEAD:"+lock.relative_to(ROOT).as_posix()])
    assert frozen==lock.read_bytes()
    for path,h in base.read_json(lock)["hashes"].items():
        assert sha256(ROOT/path)==h,path
    assert not (RUN/"truth.npz").exists()
    rows = base.read_json(BLIND/"sources.json")["records"]
    with ProcessPoolExecutor(6,initializer=base.open_worker,initargs=(CFG,)) as pool:
        f2 = np.array(list(pool.map(measure,[r["q"] for r in rows])))
    np.savez_compressed(RUN/"truth.npz",grid=GRID,f2=f2)
    print("Physical references",f2.shape)


if __name__=="__main__":
    {"sources":sources,"outcomes":outcomes}[sys.argv[1]]()
