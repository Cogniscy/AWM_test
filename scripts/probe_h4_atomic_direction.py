"""Measure directional small-dose signatures without opening evaluation targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import h4_atomic_panel as panel
from h4_atomic_panel import CACHE, CONFIG, aperture, perturb, read_json, read_protocol
from research_common import save_json, sha256

# Every point is strictly within the downward domain. No evaluated endpoint or
# actual intermediate dose is present, even on the familiar-dose route.
POINTS = ((0,0), (-1,0), (-2,0), (-3,0), (0,1), (0,2), (0,4), (-1,2), (-2,2), (-3,4))


def signature(vtl, cfg, q):
    y = []
    for d in POINTS:
        pose = perturb(vtl,cfg,q,d)
        aperture(vtl,pose,cfg)
        y.append(vtl.resonance(pose,2,8192))
    t,l = np.array(POINTS,dtype=float).T
    effects = np.array(y)-y[0]
    x = np.column_stack((t,l,.5*t**2,.5*l**2,t*l))
    # Penalize narrow-radius curvature to keep sub-Hz measurement artifacts
    # from dominating extrapolation. Units are Hz per dose-coordinate power.
    penalty = np.diag([.0001,.0001,.15,.15,.10])
    quadratic = np.linalg.solve(x.T@x+penalty,x.T@effects)
    linear = np.r_[np.linalg.lstsq(x[:,:2],effects,rcond=None)[0],np.zeros(3)]
    return linear,quadratic


def job(value):
    cfg, row = value
    try:
        return signature(panel.WORKER_VTL,cfg,np.asarray(row["q"])), None
    except ValueError as e:
        return np.full((2,5),np.nan), dict(id=row["id"],reason=str(e))


def run(cfg, folder, workers):
    if folder.name=="test" and (folder/"targets.npz").exists():
        raise ValueError("Directional inputs must be fixed before evaluation targets exist")
    index = folder/"sources.json"
    sources = read_json(index)
    output = folder/"directional.json"
    if output.exists():
        existing = read_json(output)
        if existing["source"] != sha256(index) or existing["sha256"] != sha256(folder/"directional.npz"):
            raise ValueError("Cached directional signatures come from other inputs")
        return
    planned = {(r["tcy"],r["lp"]) for r in cfg["routes"]}
    planned |= {(t,0) for t,_ in planned} | {(0,l) for _,l in planned}
    if planned.intersection(POINTS):
        raise ValueError("Explicit probes overlap a target dose")
    models, errors = [], []
    queue = ((cfg,row) for row in sources["records"])
    with ProcessPoolExecutor(workers,initializer=panel.open_worker,initargs=(cfg,)) as pool:
        for i,(value,failure) in enumerate(pool.map(job,queue,chunksize=3)):
            models.append(value)
            if failure:
                errors.append(failure)
            if (i+1)%100==0:
                print(folder.name,"directional source signatures",i+1,flush=True)
    path = folder/"directional.npz"
    np.savez_compressed(path,reaction=np.asarray(models))
    save_json(output,dict(source=sha256(index), probes=POINTS, failures=errors,
              sha256=sha256(path)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split")
    cli.add_argument("--protocol",type=Path,default=CONFIG)
    cli.add_argument("--cache",type=Path,default=CACHE)
    cli.add_argument("--workers",type=int,default=6)
    a=cli.parse_args()
    run(read_protocol(a.protocol),a.cache/a.split,a.workers)
