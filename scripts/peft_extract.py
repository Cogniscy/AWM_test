"""Cache the exact trainable suffix of each encoder and test a merged LoRA update."""
import sys
import gc
import numpy as np
import torch
from torch.nn.functional import normalize
from peft_panel import ROOT, WORK, BLIND, base, save_json, sha256

NAMES = ["contentvec","hubert","wavlm","speech_jepa","wavjepa"]


def load(key):
    if key=="contentvec":
        from encode_h4_atomic import EXPORT, CONTENTVEC
        info = base.read_json(EXPORT/"export.json")
        assert sha256(EXPORT/"crop_l0.pt")==info["sha256"]
        assert sha256(CONTENTVEC)==info["checkpoint"]
        net = torch.jit.load(str(EXPORT/"crop_l0.pt"),map_location="cpu").eval().cuda()
        def run(x):
            z = net(x.cuda())
            u = net.norm(net.convolutions(x.cuda()).transpose(1,2))
            return z,u
        return run,net.projection,[],info["checkpoint"]
    if key=="hubert":
        from encode_h4_atomic import HUBERT, HubertSoftEncoder
        digest = sha256(HUBERT)
        assert digest==base.read_json(ROOT/"configs/h4_hubert_routes_v1.json")["encoder_sha256"]
        net = HubertSoftEncoder(str(HUBERT),"cuda").model.eval()
        return lambda x:(net.units(x[:,None].cuda()),None),net.proj,[],digest
    cfg = base.read_json(ROOT/f"configs/h4_{key}_routes_v1.json")
    if key=="wavlm":
        from encode_h4_wavlm_routes import SpeechEncoder
        net = SpeechEncoder(cfg,[1])
        layer = net.model.encoder.layers[0]
        return lambda x:(net.frames(x)[0],None),layer.feed_forward.output_dense,[],cfg["checkpoint_sha256"]
    if key=="speech_jepa":
        from encode_h4_speech_jepa_routes import SpeechJEPA
        net = SpeechJEPA(cfg)
        layer = net.model.encoder.layers[2]
        return (lambda x:(net.frames(x,all_layers=True).hidden_states[3],None),
                layer.feed_forward.output_dense,[layer.final_layer_norm],cfg["checkpoint_sha256"])
    from encode_h4_wavjepa_routes import WavJEPA
    net = WavJEPA(cfg)
    layer = net.encoder.layers[-1]
    assert not layer.norm_first
    return (lambda x:(net.frames(x),None),layer.linear2,[layer.norm2,net.encoder.norm],cfg["checkpoint_sha256"])


def waves(split):
    folder = BLIND if split=="blind" else base.CACHE/split
    meta = base.read_json(folder/"sources.json")
    stage = "sources" if split=="blind" else "targets"
    file = folder/f"{stage}.npz"
    assert sha256(file)==base.read_json(file.with_suffix(".json"))["arrays"]
    ids = [row["first"] for row in meta["blocks"]]
    if split=="dev":
        replay = WORK/"dev/replay.npz"
        info = base.read_json(replay.with_suffix(".json"))
        assert info["source"]==sha256(file) and info["arrays"]==sha256(replay)
        return np.load(replay)["audio"],info["arrays"]
    return np.load(file)["audio"][ids],sha256(file)


@torch.inference_mode()
def extract(name,splits):
    run,linear,norms,digest = load(name)
    taps = {}
    if name!="contentvec":
        linear.register_forward_pre_hook(lambda module,args:taps.update(u=args[0]))
    if norms:
        norms[0].register_forward_pre_hook(lambda module,args:taps.update(h=args[0]))
    constants = {}
    for j,norm in enumerate(norms):
        constants[f"weight{j}"] = norm.weight.cpu().numpy()
        constants[f"bias{j}"] = norm.bias.cpu().numpy()
        constants[f"eps{j}"] = norm.eps
    for split in splits:
        folder = WORK/split
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/f"{name}.npz"
        audio,source = waves(split)
        flat = audio.reshape(-1,2240)
        ids = np.flatnonzero(flat.any(1))
        us,hs,zs = [],[],[]
        for start in range(0,len(ids),16):
            x = torch.tensor(flat[ids[start:start+16]],dtype=torch.float32)/32768
            z,explicit = run(x)
            h = taps["h"] if norms else z
            u = taps["u"] if explicit is None else explicit
            if not norms:
                u,h = [v.mean(1,keepdim=True) for v in (u,h)]
            if start==0:
                orig = linear.weight.detach().clone()
                du = torch.randn(8,orig.shape[1],device="cuda")*.01
                dv = torch.randn(orig.shape[0],8,device="cuda")*.01
                linear.weight.add_(dv@du)
                try:
                    direct = run(x)[0]
                finally:
                    linear.weight.copy_(orig)
                cached = h+(u@du.T)@dv.T
                for norm in norms:
                    cached = norm(cached)
                expected,actual = [normalize(v.mean(1),dim=-1) for v in (direct,cached)]
                torch.testing.assert_close(actual,expected,rtol=1e-4,atol=2e-5)
                error = (actual-expected).abs().max().item()
            if start%512==0:
                print(name,split,start,len(ids),torch.cuda.memory_allocated()//1000000,flush=True)
            us.append(u.cpu().numpy())
            hs.append(h.cpu().numpy())
            zs.append(normalize(z.mean(1),dim=-1).cpu().numpy())
        np.savez(path,ids=ids,u=np.concatenate(us),h=np.concatenate(hs),z=np.concatenate(zs),
                 shape=audio.shape[:-1],**constants)
        save_json(path.with_suffix(".json"),dict(sha256=sha256(path),source=source,checkpoint=digest,
                  merge_error=error,n=len(ids),suffix_norms=len(norms)))
        print(name,split,len(ids),error,flush=True)


if __name__=="__main__":
    torch.manual_seed(292125)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(True)
    torch.backends.cudnn.allow_tf32=False
    for key in sys.argv[1].split(","):
        torch.backends.mha.set_fastpath_enabled(key!="wavjepa")
        extract(key,sys.argv[2:])
        gc.collect()
        torch.cuda.empty_cache()
