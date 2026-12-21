"""Isolated H4 windows, encoder parity against archived training vectors."""
import gc
import sys
import numpy as np
import torch
from torchaudio.functional import resample
from state4_panel import (CELLS, ENCODERS, WORK, ROOT, ARCHIVES, check_lock, location,
                          sha256, read, save_json)
from peft_extract import load


def crops(stage,f,n):
    panels = []
    for i in range(n):
        path = location(stage,f,i)
        assert sha256(path)==path.with_suffix(".sha").read_text()
        panels.append(dict(np.load(path)))
    return {k:np.stack([v[k] for v in panels]) for k in panels[0]}


def parity(key,f,values,n):
    folder = ROOT/"local-data"/ARCHIVES[key]/"train"
    data = folder/"vectors.npz"
    assert sha256(data)==read(folder/"encoding.json")["vectors_sha256"]
    with np.load(data) as raw:
        idx = {name:i for i,name in enumerate(raw["ids"])}
        z = raw["z"]
    worst = 0.
    for tag in ("AH","BH","HH","AB","BA"):
        ids = [idx[f"train-{f}-{i:03d}-272107-{tag}"] for i in range(n)]
        actual = np.stack([values[k][:,0] for k in ("start",tag+"1",tag+"2")],axis=1)
        error = np.max(np.linalg.norm(actual-z[ids,0],axis=2))
        worst = max(worst,float(error))
        assert error<1e-4,(key,f,tag,error)
    return worst


@torch.inference_mode()
def encode(stage,smoke=False):
    if stage=="target":
        check_lock()
    if not smoke:
        (WORK/"vectors").mkdir(exist_ok=True)
    for key in ENCODERS:
        torch.backends.mha.set_fastpath_enabled(True)
        if key=="contentvec":
            folder = ROOT/"local-data/h4-contentvec-route-export-v2"
            meta = read(folder/"export.json")
            digest = meta["checkpoint_sha256"]
            assert sha256(folder/"crop.pt")==meta["models"]["crop"]["sha256"]
            net = torch.jit.load(str(folder/"crop.pt"),map_location="cpu").eval().model
            def infer(wave):
                h = net.feature_extractor(wave).transpose(1,2)
                return net.post_extract_proj(net.layer_norm(h)),None
        else:
            infer,layer,norms,digest = load(key)
        for k,f in CELLS:
            if k!=key:
                continue
            n = 1 if smoke else 36 if stage=="train" else 48
            x = crops(stage,f,n)
            if stage=="target":
                source = crops("source",f,n)
                for tag in ("start","HH1"):
                    np.testing.assert_array_equal(x[tag],source[tag])
            if stage=="train":
                np.testing.assert_array_equal(x["AH1"],x["AB1"])
                np.testing.assert_array_equal(x["BH1"],x["BA1"])
                np.testing.assert_array_equal(x["HH1"],x["HA1"])
                np.testing.assert_array_equal(x["HH1"],x["HB1"])
            pcm = np.stack(list(x.values()))
            # Deduplicate identical windows only, independently of labels.
            unique,idx = np.unique(pcm.reshape(-1,6720),axis=0,return_inverse=True)
            out = []
            for j,part in enumerate(torch.from_numpy(unique).split(24)):
                if j%15==0:
                    print(key,f,"batch",j,flush=True)
                wave = resample(part.float()/32768,48000,16000)
                y,_ = infer(wave)
                out.append(torch.nn.functional.normalize(y.mean(1),dim=-1).cpu().numpy())
            joined = np.concatenate(out)[idx.flatten()].reshape(*pcm.shape[:-1],768)
            np.testing.assert_allclose(np.linalg.norm(joined,axis=-1),1,atol=2e-5)
            values = dict(zip(x,joined,strict=True))
            error = parity(key,f,values,n) if stage=="train" else None
            if not smoke:
                file = WORK/"vectors"/f"{stage}-{key}-{f}.npz"
                np.savez(file,**values)
                save_json(file.with_suffix(".json"),dict(sha256=sha256(file),checkpoint=digest,
                          max_h4_l2=error,windows=len(idx.flatten()),unique=len(unique)))
            print(stage,key,f,n,len(unique),error,flush=True)
        del infer
        if key=="contentvec":
            del net
        if key!='contentvec':
            del layer,norms
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.manual_seed(692124)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    for stage in sys.argv[1:]:
        with torch.jit.optimized_execution(False):
            encode("train" if stage=="smoke" else stage,stage=="smoke")
