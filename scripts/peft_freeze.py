"""Seal CPU double-precision rollouts before generating evaluation goals."""
import numpy as np
import torch
from peft_fit import read, representation, NAMES, SEEDS, M, S, step
from peft_panel import ROOT, WORK, RUN, base, CFG, sha256, save_json, BLIND
from rules_b_panel import PATHS
from research_common import utc_now


def verify_splits():
    sets = []
    for folder in (base.CACHE/"train",base.CACHE/"dev",BLIND):
        src = base.read_json(folder/"sources.json")
        sets.append(({tuple(r["q"]) for r in src["records"]},{s for b in src["blocks"] for s in b["seeds"]}))
    for i,(poses,seeds) in enumerate(sets):
        for other,noise in sets[:i]:
            assert not poses.intersection(other) and not seeds.intersection(noise)
    for split in ("train","dev","blind"):
        ref = np.load(WORK/split/(NAMES[0]+".npz"))["ids"]
        for name in NAMES[1:]:
            np.testing.assert_array_equal(ref,np.load(WORK/split/f"{name}.npz")["ids"])


def predict(p,z,c,paths):
    states = {():(z,np.zeros(z.shape[:2]))}
    outputs = []
    for path in paths:
        prefix = ()
        parts = []
        for a in path:
            prev,acc = states[prefix]
            prefix += (a,)
            if prefix not in states:
                u = np.zeros((*prev.shape[:2],2))
                u[...,int(a>0)] = a/(12 if a>0 else 8)
                w,b,r,t = p
                h = np.tanh(np.concatenate([prev,c,u,abs(u)],axis=-1)@w+b)
                change = h@r+t
                delta = change[...,:33]*u[...,0:1]+change[...,33:]*u[...,1:2]
                if len(prefix)==1:
                    test = step([torch.from_numpy(a) for a in p],torch.from_numpy(prev),
                                torch.tensor(c),torch.from_numpy(u))
                    np.testing.assert_allclose(delta,test.numpy(),atol=1e-8)
                states[prefix] = prev+delta[...,:32],acc+100*delta[...,32]
            parts.append(states[prefix][1])
        outputs.append(np.stack(parts,-1))
    return np.stack(outputs,-2).reshape(S,M,-1,2,len(paths),len(path))


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    verify_splits()
    RUN.mkdir(parents=True,exist_ok=True)
    assert not (RUN/"freeze.json").exists() and not (RUN/"truth.npz").exists()
    files = [ROOT/CFG["api"]/n for n in ("VocalTractLabApi.dll",CFG["speaker"])]
    files.extend([base.CONFIG,ROOT/"scripts/rules_b_panel.py",ROOT/"scripts/transition_rules.py"])
    files.extend((ROOT/"scripts").glob("peft_*.py"))
    for split in ["train","dev"]:
        files.extend(base.CACHE/split/f for f in ["sources.json","targets.npz","targets.json"])
    files.extend(p for p in WORK.rglob("*") if p.is_file())
    diagnostics = {}
    for phase in ["joint","fresh"]:
        forecasts = {k:[] for k in PATHS}
        for key in NAMES:
            data,loc,cats = read("blind",key)
            z = representation(data,key)[:,:,loc.flatten()].cpu().numpy().reshape(S*M,-1,32).astype(float)
            del data
            c = np.broadcast_to(np.eye(3)[cats].repeat(2,axis=0),(*z.shape[:2],3))
            with np.load(WORK/f"{key}_{phase}.npz") as pack:
                p = [pack[f"p{k}"].astype(float) for k in range(4)]
                if phase=="joint":
                    diagnostics[key] = dict(variance=pack["variance"].mean(0).tolist(),
                        drift=pack["drift"].mean(0).tolist(),train_rows=int(pack["rows"]))
                else:
                    diagnostics[key]["replacement_rows"] = int(pack["rows"])
            for name,paths in PATHS.items():
                out = predict(p,z,c,paths)
                assert np.isfinite(out).all()
                if phase=="fresh":
                    np.testing.assert_array_equal(out[:,0],out[:,1])
                forecasts[name].append(out)
            print(phase,key,flush=True)
        dest = RUN/f"{phase}.npz"
        np.savez_compressed(dest,**forecasts,category=cats)
        files.append(dest)
    save_json(RUN/"freeze.json",dict(utc=utc_now(),inputs=NAMES,seeds=SEEDS,paths=PATHS,
        diagnostics=diagnostics,hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in sorted(files)}))


if __name__=="__main__":
    main()
