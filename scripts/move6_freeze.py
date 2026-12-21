"""Source-only path and amplitude predictions. Inputs do not include a destination or context label."""
import numpy as np
import torch
from move6_panel import (WORK, RUN, ROOT, CONFIG, CFG, ENCODERS, AXES, PERCENT, arrays, read, save_json,
                         sha256)
from move6_cal import commands
from move6_fit import TRAINED, SEEDS, MODES, N, D, S, gates, step, tensor
from research_common import utc_now


def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def parameters(key):
    with np.load(WORK/f"weights-{key}.npz") as r:
        return [tensor(r[k]) for k in ("w","b","v")]


def inputs():
    # Flatten in block, noise, start order. Moves shared by both roots and noise repetitions.
    c = commands("source")
    return c.repeat(4,axis=0).transpose(1,0,2)


@torch.no_grad()
def learned(key,x,teacher=None):
    p,g = parameters(key),gates()
    root = tensor(x).reshape(1,-1,D).expand(N,-1,-1)
    a,b = [tensor(u).expand(N,-1,-1) for u in inputs()]
    first = [step(p,g,root,u) for u in (-a,a)]
    mids = first if teacher is None else [
        tensor(teacher[...,j,:]).reshape(1,-1,D).expand(N,-1,-1) for j in (0,1)]
    last = [step(p,g,z,u) for z in mids for u in (-b,b)]
    half = [step(p,g,root,u/2) for u in (-a,a)]
    y = torch.stack(first+last+half,-2)
    return y.cpu().numpy().reshape(len(TRAINED),S,*x.shape[:-1],8,D)


def control_fit(key):
    train = arrays("train",key).astype(float)[:,0]
    z = train[:,:,0].reshape(-1,D)
    a,b = commands("train").repeat(2,axis=0).transpose(1,0,2)
    u = np.concatenate([-a,a,-b,b])
    y = np.concatenate([train[:,:,j].reshape(-1,D) for j in (1,2,7,8)])
    # Fit one slope per axis and direction, common to all acoustic starts.
    w = np.concatenate([np.maximum(-u,0),np.maximum(u,0)],axis=-1)
    shift = np.linalg.lstsq(w,y-np.tile(z,(4,1)),rcond=None)[0]
    return z.mean(0),shift


def controls(key,x,teacher=None):
    mean,shift = control_fit(key)
    root = x.reshape(-1,D).astype(float)
    a,b = inputs()
    def apply(z,u):
        w = np.concatenate([np.maximum(-u,0),np.maximum(u,0)],axis=-1)
        change = w@shift
        return np.stack([z[0],norm(z[1]+change),norm(mean+change)])
    z = np.broadcast_to(root,(3,*root.shape))
    first = [apply(z,u) for u in (-a,a)]
    mids = first if teacher is None else [
        np.broadcast_to(teacher[...,j,:].reshape(-1,D),z.shape) for j in (0,1)]
    last = [apply(h,u) for h in mids for u in (-b,b)]
    half = [apply(z,u/2) for u in (-a,a)]
    return np.stack(first+last+half,-2).reshape(3,*x.shape[:-1],8,D)


def forecast(key):
    x = arrays("source",key)[...,0,:]
    fitted = learned(key,x)
    fixed = controls(key,x)
    z = np.concatenate([fitted,np.repeat(fixed[:,None],S,1)],0).astype("f")
    assert z.shape==(len(MODES),S,48,2,2,8,D)
    np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1.,atol=2e-5)
    np.testing.assert_array_equal(z[-1,:,:,:,0],z[-1,:,:,:,1])
    np.testing.assert_array_equal(z[-3,0,...,1,:],x)
    np.save(WORK/f"forecast-{key}.npy",z)
    print(key,z.shape,flush=True)


def main():
    assert not (RUN/"freeze.json").exists() and not (WORK/"test.npy").exists()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for key in ENCODERS:
        forecast(key)
    files = [CONFIG,ROOT/CFG["vtl_directory"]/"JD2.speaker",ROOT/CFG["vtl_directory"]/"VocalTractLabApi.dll",
          ROOT/"local-data/h4-contentvec-route-export-v2/crop.pt",RUN/"thresholds.json",
          RUN/"tables/calibration.csv",ROOT/"src/phoneme_embeddings/vtl.py"]
    for k in ENCODERS:
        path = ROOT/f"configs/h4_{k}_routes_v1.json"
        files.extend([path,ROOT/read(path)["checkpoint"]])
    files.extend(ROOT/"scripts"/(s+".py") for s in ["state4_panel","peft_extract","path5_cal","path5_encode",
                 "encode_h4_wavjepa_routes","encode_h4_speech_jepa_routes","research_common",
                 "move6_panel","move6_cal","move6_encode","move6_fit","move6_freeze"])
    files.extend(WORK.iterdir())
    save_json(RUN/"freeze.json",dict(utc=utc_now(),seeds=SEEDS,modes=MODES,axes=AXES,
        nominal_percent=PERCENT.tolist(),forecast_order=["-a","+a","-a-b","-a+b","+a-b","+a+b","-a/2","+a/2"],
        hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in sorted(files) if f.is_file()}))


if __name__=="__main__":
    main()
