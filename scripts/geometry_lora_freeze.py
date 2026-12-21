"""Seal all fresh predictions before measuring any new composition."""
import numpy as np
import torch
import peft_fit as pf
import peft_panel as old
from geometry_lora_panel import ROOT, WORK, RUN, BLIND, base, sha256, save_json
from geometry_lora_fit import freeze, tensor, M, S, NAMES
import peft_freeze
SIZES = [90]
from peft_freeze import predict, PATHS, utc_now


def main():
    assert not (RUN/"freeze.json").exists() and not (RUN/"truth.npz").exists()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    peft_freeze.M = M
    pf.WORK,pf.BLIND = WORK,BLIND
    files = [ROOT/old.CFG["api"]/n for n in ("VocalTractLabApi.dll",old.CFG["speaker"])]
    files.append(base.CONFIG)
    files.extend(ROOT/"scripts"/f"{name}.py" for name in (
        "h4_atomic_panel","h4_atomic_forecast","rules_b_panel","transition_rules","peft_panel",
        "peft_fit","peft_freeze","peft_extract","geometry_fit","geometry_panel","geometry_lora_freeze","geometry_lora_fit","geometry_lora_panel"))
    for split in ("train","dev","blind"):
        folder = (WORK if split=="blind" else old.WORK)/split
        ref = None
        for key in NAMES:
            ids = np.load(folder/f"{key}.npz")["ids"]
            if ref is not None:
                np.testing.assert_array_equal(ids,ref)
            ref = ids
        if split!="blind":
            files.extend(base.CACHE/split/f for f in ["sources.json","targets.npz","targets.json"])
            files.extend(f for f in folder.iterdir() if f.is_file())
    files.extend(p for p in WORK.rglob("*") if p.is_file())
    for name in ("selection",*[f"{key}_diagnostics" for key in NAMES]):
        (RUN/f"{name}.json").write_bytes((WORK/f"{name}.json").read_bytes())
        files.append(RUN/f"{name}.json")
    forecasts = {n:{k:[] for k in PATHS} for n in SIZES}
    for key in NAMES:
        data,loc,cats = pf.read("blind",key)
        with np.load(WORK/f"{key}_adapt.npz") as pack:
            z = freeze(data,[tensor(pack[k]) for k in ("a0","a1")],tensor(pack["mu"]),tensor(pack["w"]))
            z = z[:,:,loc.flatten()].cpu().numpy().reshape(S*M,-1,32).astype(float)
        del data
        c = np.broadcast_to(np.eye(3)[cats].repeat(2,axis=0),(*z.shape[:2],3))
        for n in SIZES:
            with np.load(WORK/f"{key}_{n}.npz") as pack:
                p = [pack[f"p{k}"].astype(float) for k in range(4)]
            for name,paths in PATHS.items():
                out = predict(p,z,c,paths)
                assert np.isfinite(out).all()
                forecasts[n][name].append(out)
        print(key,flush=True)
    for n in SIZES:
        dest = RUN/f"fresh{n}.npz"
        np.savez_compressed(dest,**forecasts[n],category=cats)
        files.append(dest)
    save_json(RUN/"freeze.json",dict(utc=utc_now(),inputs=NAMES,seeds=pf.SEEDS,paths=PATHS,
        hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in sorted(files)}))


if __name__=="__main__":
    main()
