"""Choose ridge strengths on the open panel and seal every blind prefix."""
import numpy as np
from h4_atomic_panel import read_json,CACHE
from research_common import ROOT,sha256,save_json,utc_now
from rules_b_fit import GRID,KEYS,K,extra,source
from rules_b_panel import RUN,BLIND,WORK,PATHS,CFG
from transition_rules import SEEDS

DEV = CACHE/"qualification"


def observations(split):
    path,ix = source(split)
    meta = read_json(path.parent/"sources.json")
    cats = np.array(["aiu".index(meta["records"][i]["category"]) for i in ix])
    assert (np.bincount(cats)==len(ix)//3).all()
    ssl = path.parent/"sources_ssl.npz"
    info = read_json(ssl.with_suffix(".json"))
    original = read_json(CACHE/"train/targets_ssl.json")
    for key in ["hubert","contentvec","export_sha256"]:
        assert info[key]==original[key]
    assert info["sha256"]==sha256(ssl) and info["source"]==sha256(path)
    with np.load(ssl) as enc:
        data = [np.load(path)["acoustic"][ix],enc["contentvec"][ix],enc["hubert"][ix],*extra(split)]
    assert all(np.isfinite(a).all() for a in data)
    return data,np.eye(3)[cats].repeat(2,axis=0)


def predict(x,c,p,paths):
    z = (x.reshape(len(c),-1)-p["mu"])@p["w"]
    w,b,r,t = [p[f"p{i}"].astype(float) for i in range(4)]
    n = len(w)
    start = np.broadcast_to(z,(n,*z.shape))
    values = {(): (start,np.zeros(start.shape[:2]))}
    outputs = []
    for path in paths:
        prefix = ()
        parts = []
        for a in path:
            prev,acc = values[prefix]
            prefix = prefix+(a,)
            if prefix not in values:
                axis = int(a>0)
                d = a/[8,12][axis]
                u = np.zeros((len(c),2))
                u[:,axis] = d
                side = np.broadcast_to(np.c_[c,u,abs(u)],(n,len(c),7))
                h = np.tanh(np.concatenate([prev,side],-1)@w+b)
                y = (h@r+t)[...,axis*33:axis*33+33]*d
                values[prefix] = prev+y[...,:32],acc+y[...,32]*100
            parts.append(values[prefix][1])
        outputs.append(np.stack(parts,-1))
    return np.stack(outputs,axis=-2).reshape(len(SEEDS),-1,len(c)//2,2,len(paths),len(path))


def select(pred):
    target = DEV/"targets.npz"
    assert sha256(target)==read_json(target.with_suffix(".json"))["arrays"]
    with np.load(target) as raw:
        doses = raw["dose"].tolist()
        i = source("qualification")[1]
        y = raw["f2"][i,doses.index([-6,9])]-raw["f2"][i,doses.index([0,0])]
    assert np.isfinite(y).all()
    error = abs(pred[..., -1]-y[:,None,None])
    good = (error.max(-1)<=15)&(np.ptp(pred[..., -1],axis=-1)<=15)
    score = good.mean((0,2,3))
    mae = error.mean((0,2,3,4))
    best = min(range(6,K),key=lambda i:(-score[i],mae[i],i))
    return best,dict(chosen=GRID[best-6],joint=score.tolist(),mae=mae.tolist())


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    assert not (RUN/"freeze.json").exists() and not (RUN/"truth.npz").exists()
    dev,c = observations("qualification")
    blind,v = observations("blind")
    fit = read_json(WORK/"fit.json")
    forecasts = {k:[] for k in PATHS}
    inputs = []
    for split,stage in [("train","targets"),("qualification","sources"),("blind","sources")]:
        folder = BLIND if split=="blind" else CACHE/split
        inputs.extend(folder/f for f in set(["sources.json",stage+".npz",stage+".json",stage+"_ssl.npz",stage+"_ssl.json"]))
        inputs.extend((WORK/split).glob("*.npy"))
    inputs.extend([DEV/"targets.npz",WORK/"fit.json",base_config(),ROOT/CFG["api"]/CFG["speaker"],
                   ROOT/CFG["api"]/"VocalTractLabApi.dll"])
    inputs.extend((ROOT/"scripts").glob("rules_b_*.py"))
    selected = {}
    for key,x,q in zip(KEYS,dev,blind,strict=True):
        file = WORK/f"{key}_params.npz"
        inputs.append(file)
        assert sha256(file)==fit["weights"][key]
        p = dict(np.load(file))
        best,selected[key] = select(predict(x,c,p,PATHS["held"]))
        for i in range(4):
            p[f"p{i}"] = p[f"p{i}"].reshape(5,K,-1,p[f"p{i}"].shape[-1])[:,[0,1,2,3,4,5,best]].reshape(35,*p[f"p{i}"].shape[1:])
        for name,paths in PATHS.items():
            forecasts[name].append(predict(q,v,p,paths))
        print(key,selected[key]["chosen"],flush=True)
    assert all(np.isfinite(a).all() for a in forecasts.values())
    file = RUN/"forecasts.npz"
    np.savez_compressed(file,**forecasts,category=v[::2].argmax(1))
    inputs.append(file)
    save_json(RUN/"freeze.json",dict(utc=utc_now(),inputs=KEYS,seeds=SEEDS,paths=PATHS,
        modes="ABCDEFG",regularization=GRID,validation=selected,
        hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in sorted(inputs)}))


def base_config():
    return ROOT/"configs/h4_atomic_intervention_v1.json"


if __name__=="__main__":
    main()
