"""Extract only pre-command crops on the independent panel."""
import gc
import sys
import numpy as np
import torch
from h4_atomic_panel import CACHE, read_json
from research_common import ROOT, sha256, save_json

WORK = CACHE/"rules-b"
EXTRA = ["mfcc","cpc","wavlm","mms","speech_jepa","wavjepa"]


def encoder(key):
    if key=="mfcc":
        import torchaudio
        model = torchaudio.transforms.MFCC(sample_rate=16000,n_mfcc=13,log_mels=True,
            melkwargs=dict(n_fft=512,win_length=400,hop_length=160,n_mels=40,center=False))
        return lambda x: model(x)[:,1:].transpose(1,2)
    if key=="cpc":
        from jd2_ssl_voicing import load_encoder
        cfg = read_json(ROOT/"configs/jd2_ssl_voicing_v1.json")["models"]["cpc"]
        extract,_,_ = load_encoder(key,cfg,16000,"cuda")
        return lambda x: extract(x.numpy())["conv"][0]
    cfg = read_json(ROOT/f"configs/h4_{key}_routes_v1.json")
    if key in ("wavlm","mms"):
        from encode_h4_wavlm_routes import SpeechEncoder
        model = SpeechEncoder(cfg,[0])
        return lambda x: model.frames(x)[0]
    if key=="speech_jepa":
        from encode_h4_speech_jepa_routes import SpeechJEPA
        model = SpeechJEPA(cfg)
        return lambda x: model.frames(x,all_layers=True).hidden_states[3]
    from encode_h4_wavjepa_routes import WavJEPA
    return WavJEPA(cfg).frames


def source(split):
    folder = WORK/split if split=="blind" else CACHE/split
    stage = "targets" if split=="train" else "sources"
    src = read_json(folder/"sources.json")
    idx = np.array([b["first"] for b in src["blocks"]])
    assert all(b["n"] for b in src["blocks"])
    path = folder/f"{stage}.npz"
    assert sha256(path)==read_json(path.with_suffix(".json"))["arrays"]
    return path,idx


@torch.inference_mode()
def encode(key,splits):
    fn = encoder(key)
    for split in splits:
        folder = WORK/split
        folder.mkdir(exist_ok=True,parents=True)
        path,ix = source(split)
        raw = np.load(path)["audio"][ix]
        flat = raw.reshape(-1,2240)
        ids = np.flatnonzero(flat.any(1))
        parts = []
        for batch in np.array_split(ids,(len(ids)+15)//16):
            z = fn(torch.from_numpy(flat[batch].astype(np.float32)/32768)).mean(1)
            if key!="mfcc":
                z = torch.nn.functional.normalize(z,dim=1)
            assert torch.isfinite(z).all()
            parts.append(z.cpu().numpy())
        result = np.full((len(flat),parts[0].shape[-1]),np.nan,np.float32)
        result[ids] = np.concatenate(parts)
        out = folder/f"{key}.npy"
        np.save(out,result.reshape(raw.shape[:-1]+(-1,)))
        save_json(out.with_suffix(".json"),dict(source=sha256(path),sha256=sha256(out)))
        print(key,split,len(ids),result.shape,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1].split(","):
        encode(name,sys.argv[2:])
        gc.collect()
        torch.cuda.empty_cache()
