"""Forecast every path with no access to the test targets."""
import numpy as np
import torch
from path5_panel import (WORK, RUN, ROOT, CONFIG, CFG, ENCODERS, FIRST, LAST, TREE, design, arrays,
                         read, save_json, sha256)
from path5_fit import TRAINED, SEEDS, MODES, N, D, S, ACTIONS, gates, step, tensor
from research_common import utc_now


def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def parameters(key):
    with np.load(WORK/f"weights-{key}.npz") as r:
        return [tensor(r[k]) for k in ("w","b","v")]


@torch.no_grad()
def learned(key,x,teacher=None):
    p,m = parameters(key),gates()
    root = tensor(x).reshape(1,-1,D).expand(N,-1,-1)
    eye = torch.eye(4,device="cuda")
    def apply(z,j):
        return step(p,m,z,eye[j].expand(N,root.shape[1],-1))
    first = [apply(root,j) for j in (0,1)]
    middle = first if teacher is None else [
        tensor(teacher[...,j,:]).reshape(1,-1,D).expand(N,-1,-1) for j in (0,1)]
    pred = torch.stack(first+[apply(z,k) for z in middle for k in (2,3)],-2)
    return pred.cpu().numpy().reshape(len(TRAINED),S,*x.shape[:-1],6,D)


def controls(key,x,teacher=None):
    train = arrays("train",key).astype(float)[:,0]
    idx = design("train").index
    shifts = [(train[:,:,idx(a)]-train[:,:,0]).mean((0,1)) for a in ACTIONS]
    first = [norm(x+v) for v in shifts[:2]]
    middle = first if teacher is None else [teacher[...,i,:] for i in range(2)]
    shift = np.stack(first+[norm(z+v) for z in middle for v in shifts[2:]],-2)
    copy = np.stack([x,x]+[z for z in ([x,x] if teacher is None else middle) for _ in LAST],-2)
    pair = norm(train[:,:,1:7].mean(0))
    path = norm(train[:,:,1:7].mean((0,1)))
    state = norm(train[:,:,3:7].mean((0,2)))[:,None,:]
    templates = [np.broadcast_to(z,shift.shape) for z in (path,state,pair)]
    return np.stack([copy,shift,*templates])


def forecast(key):
    x = arrays("source",key)[...,0,:]
    trained = learned(key,x)
    fixed = controls(key,x)
    z = np.concatenate([trained,np.repeat(fixed[:,None],S,1)],0).astype("f")
    assert z.shape==(len(MODES),S,48,2,2,6,D)
    np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1.,atol=2e-5)
    assert np.array_equal(z[MODES.index("path"),:,:,:,:1],z[MODES.index("path"),:,:,:,1:])
    assert np.array_equal(z[MODES.index("state"),:,:,:,:,0],z[MODES.index("state"),:,:,:,:,5])
    np.save(WORK/f"forecast-{key}.npy",z)
    print(key,z.shape,flush=True)


def main():
    assert not (RUN/"freeze.json").exists() and not (WORK/"test.npy").exists()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for key in ENCODERS:
        forecast(key)
    files = [CONFIG,ROOT/CFG["tract_recipes"],ROOT/CFG["vtl_directory"]/"JD2.speaker",
             ROOT/CFG["vtl_directory"]/"VocalTractLabApi.dll",ROOT/"local-data/h4-contentvec-route-export-v2/crop.pt",
             RUN/"thresholds.json",RUN/"tables/calibration.csv",ROOT/"src/phoneme_embeddings/vtl.py"]
    for k in ENCODERS:
        path = ROOT/f"configs/h4_{k}_routes_v1.json"
        files.extend([path,ROOT/read(path)["checkpoint"]])
    files.extend(ROOT/"scripts"/(s+".py") for s in ["state4_panel","peft_extract","synthesize_h4_hubert_routes",
                 "jd2_mfcc_voicing","encode_h4_wavjepa_routes","encode_h4_speech_jepa_routes",
                 "build_articulatory_routes","research_common"])
    files.extend((ROOT/"scripts").glob("path5_*.py"))
    files.extend(WORK.iterdir())
    save_json(RUN/"freeze.json",dict(utc=utc_now(),seeds=SEEDS,modes=MODES,tree=TREE,
                  hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in sorted(files) if f.is_file()}))


if __name__=="__main__":
    main()
