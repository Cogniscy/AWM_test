"""Recreate missing development audio only. Keep original physical labels."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from peft_panel import base, WORK, CFG, sha256, save_json


def render(job):
    row,doses,valid = job
    vtl = base.WORKER_VTL
    audio = np.zeros((len(doses),2,2240),np.int16)
    for k in np.flatnonzero(valid):
        q = base.perturb(vtl,CFG,np.array(row["q"]),doses[k])
        try:
            audio[k] = np.stack([base.sound(vtl,CFG,q,s) for s in row["seeds"]])
        except ValueError:
            continue
    return audio


if __name__=="__main__":
    folder = base.CACHE/"dev"
    meta = base.read_json(folder/"sources.json")
    idx = [b["first"] for b in meta["blocks"]]
    file = folder/"targets.npz"
    assert sha256(file)==base.read_json(file.with_suffix(".json"))["arrays"]
    with np.load(file) as data:
        doses = data["dose"]
        origin = doses.tolist().index([0,0])
        assert not (doses[:,0]*doses[:,1]).any()
        jobs = [(meta["records"][i],doses,np.isfinite(data["f2"][i])) for i in idx]
        original = data["audio"][idx,origin]
    out = []
    with ProcessPoolExecutor(8,initializer=base.open_worker,initargs=(CFG,)) as pool:
        for i,audio in enumerate(pool.map(render,jobs)):
            np.testing.assert_array_equal(audio[origin],original[i])
            out.append(audio)
            if (i+1)%15==0:
                print(i+1,flush=True)
    dest = WORK/"dev/replay.npz"
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest,audio=out)
    save_json(dest.with_suffix(".json"),dict(arrays=sha256(dest),source=sha256(file),verified=len(out)))
