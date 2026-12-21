"""Shared release frontends from path5, fixed 300 ms isolated windows."""
import sys
import gc
import numpy as np
import torch
from torchaudio.functional import resample
from path5_encode import frontend
from move6_panel import WORK, WIDTH, ENCODERS, arrays, sha256, save_json, check_lock


@torch.inference_mode()
def encode(stages):
    if "test" in stages:
        check_lock()
    for key in ENCODERS:
        infer,digest = frontend(key)
        for stage in stages:
            dest = WORK/f"{stage}-{key}.npy"
            x = arrays(stage)
            if dest.exists():
                arrays(stage,key)
                continue
            batch = torch.from_numpy(x.reshape(-1,WIDTH))
            out = []
            for t in batch.split(24):
                wave = resample(t.float()/32768,48000,16000)
                y = infer(wave)
                out.append(torch.nn.functional.normalize(y.mean(1),dim=-1).cpu().numpy())
            z = np.concatenate(out).reshape(*x.shape[:-1],768)
            np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1,atol=2e-5)
            if stage=="test":
                np.testing.assert_allclose(z[:,:,:,:1],arrays("source",key),atol=1e-5)
            np.save(dest,z)
            save_json(dest.with_suffix(".json"),dict(sha256=sha256(dest),checkpoint=digest,
                 source=sha256(WORK/f"{stage}.npy"),shape=z.shape))
            print(key,stage,z.shape,flush=True)
        del infer
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.manual_seed(796705)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.jit.optimized_execution(False):
        encode(sys.argv[1:])
