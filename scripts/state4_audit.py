"""Replay each learned operator on CPU in float64 without batched mode masks."""
import numpy as np
import torch
from state4_panel import CELLS, WORK, RUN, read, save_json, check_lock
from state4_fit import MODES, SEEDS, vectors, TRAINED


def unit(x):
    return torch.nn.functional.normalize(x,dim=-1)


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64)


def single(key,f):
    data = vectors("source",key,f)
    packed = dict(np.load(WORK/f"model-{key}-{f}.npz"))
    saved = np.load(WORK/f"pred-{key}-{f}.npz")["pred"]
    q = np.stack([read(WORK/"poses"/f"held-{f}-{i}.json")["q"] for i in range(48)])
    move = read(WORK/"poses"/f"{f}.json")
    z = tensor(data["start"]).reshape(96,-1)
    probe = torch.cat([tensor(data[name])-tensor(data["HH1"]) for name in ("pA1","pB1")],-1)
    r = (probe.reshape(96,-1)*10-tensor(packed["probe_mu"]))@tensor(packed["projection"])
    errors = []
    for mode in TRAINED:
        for j,seed in enumerate(SEEDS):
            i = MODES.index(mode)*len(SEEDS)+j
            w,b,u = [tensor(packed[tag][i]) for tag in ("w","b","u")]
            def predict(state,cmd,prior=None):
                pos = q if prior is None else q+np.asarray(move[prior])
                phys = tensor((pos-packed["center"])/packed["scale"]).repeat_interleave(2,dim=0)
                residual = state if mode not in ("D4","D6Q") else torch.zeros_like(state)
                extra = r if mode=="D3" else torch.zeros_like(r)
                if mode not in ("D4","D5","D6Q"):
                    phys = torch.zeros_like(phys)
                code = torch.eye(2,dtype=torch.float64)[int(cmd=="b")].expand(96,2)
                x = torch.cat([residual,phys,extra,code],-1)
                sl = slice(None)
                if mode in ("J0","J","JR","D6J"):
                    sl = slice(64) if cmd=="a" else slice(64,None)
                out = torch.nn.functional.gelu(x@w[:,sl]+b[:,sl])@u[sl]
                return unit(residual+out)
            a,b1 = predict(z,"a"),predict(z,"b")
            answers = torch.stack([a,b1,predict(a,"b","a"),predict(b1,"a","b")],1)
            ref = tensor(saved[MODES.index(mode),j]).reshape(96,4,-1)
            errors.append(float(torch.linalg.norm(answers-ref,dim=-1).max()))
    # Verify the three non-learned controls independently.
    train = vectors("train",key,f)
    for i,tag in enumerate(("AH","BH","AB","BA")):
        cmd = tag[0] if i<2 else tag[1]
        y = tensor(np.stack((train[cmd+"H1"],train["H"+cmd+"2"])))
        x = tensor(np.stack((train["start"],train["HH1"])))
        avg = unit(y.mean((0,1,2)))
        prior = z if i<2 else tensor(saved[MODES.index("C"),0,:,:,i-2]).reshape(96,-1)
        expected = [avg,unit(prior+(y-x).mean((0,1,2))),avg if i<2 else unit(tensor(train[tag+"2"]).mean((0,1)))]
        for label,target in zip(("D0","C","M6"),expected):
            ref = tensor(saved[MODES.index(label),:,:,:,i]).reshape(3,96,-1)
            errors.append(float(torch.linalg.norm(ref-target,dim=-1).max()))
    return dict(max_l2=max(errors),vectors=int(np.prod(saved.shape[:-1])))


if __name__=="__main__":
    torch.set_num_threads(2)
    check_lock()
    result = {}
    for key,f in CELLS:
        result[key+"-"+f] = single(key,f)
        print(key,f,result[key+"-"+f],flush=True)
    assert max(r["max_l2"] for r in result.values())<1e-4
    save_json(RUN/"audit.json",result)
