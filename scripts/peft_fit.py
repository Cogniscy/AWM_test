"""Adapt representations, then train independent operators using only frozen features."""
import sys
import numpy as np
import torch
from torch.nn import Parameter
import torch.nn.functional as F
from transition_rules import step, loss, tensor, SEEDS, transform
from peft_extract import NAMES
from peft_panel import base, WORK, BLIND, sha256, save_json
from research_common import environment

S = len(SEEDS)
M = 7
DEVICE = "cuda"


def matrix(n,m,salt,count=1,zeros=False):
    arr = []
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed+salt)
        arr.append(torch.zeros(n,m) if zeros else torch.empty(n,m).uniform_(-n**-.5,n**-.5,generator=g))
    return Parameter(torch.stack(arr).repeat_interleave(count,0).cuda())


def operator(offset):
    return [matrix(39,64,offset+39,M),matrix(1,64,0,M,True),
            matrix(64,66,offset+64,M),matrix(1,66,0,M,True)]


def read(split,key):
    file = WORK/split/f"{key}.npz"
    meta = base.read_json(file.with_suffix(".json"))
    assert sha256(file)==meta["sha256"]
    folder = BLIND if split=="blind" else base.CACHE/split
    src = base.read_json(folder/"sources.json")
    idx = np.array([b["first"] for b in src["blocks"]])
    cats = np.array(["aiu".index(b["category"]) for b in src["blocks"]])
    assert len(idx)=={"train":216,"dev":90,"blind":288}[split]
    raw = folder/("sources.npz" if split=="blind" else "targets.npz")
    assert meta["source"]==sha256(WORK/"dev/replay.npz" if split=="dev" else raw)
    with np.load(file) as h:
        loc = np.full(np.prod(h["shape"]),-1)
        loc[h["ids"]] = np.arange(len(h["ids"]))
        data = dict(u=tensor(h["u"]),h=tensor(h["h"]),z=tensor(h["z"]),
                    norms=[(tensor(h[f"weight{i}"]),tensor(h[f"bias{i}"]),float(h[f"eps{i}"]))
                           for i in range(meta["suffix_norms"])])
        loc = loc.reshape(h["shape"])
    assert np.isfinite(data["z"].cpu().numpy()).all()
    if split=="blind":
        assert (loc>=0).all()
        return data,loc,cats
    with np.load(raw) as ref:
        doses = ref["dose"]
        y = ref["f2"][idx]
        assert not (doses[:,0]*doses[:,1]).any()
        o = doses.tolist().index([0,0])
        ok = np.isfinite(y)&(loc>=0).all(-1)
        assert ok[:,o].all()
        ok[:,o] = False
        assert ok.any(1).all()
        i,j = np.where(ok)
        tr = dict(x=loc[i,o].flatten(),target=loc[i,j].flatten(),source=loc[:,o].flatten(),
                  c=np.eye(3)[cats[i]].repeat(2,0),u=(doses[j]/[8,12]).repeat(2,0),
                  y=((y[i,j]-y[i,o])/100).repeat(2)[:,None])
        if split=="train":
            r = ref["reaction"][idx,o]
            good = np.isfinite(r).all(1)
            norm = (r-r[good].mean(0))/r[good].std(0)
            tr["resp"] = np.where(good[:,None],norm,0)[i].repeat(2,0)
            tr["has"] = good[i].repeat(2)[:,None]
            print(key,"response",good.sum(),flush=True)
    return data,{k:torch.as_tensor(v,device=DEVICE,dtype=torch.long if k in ["x","target","source"]
                 else torch.float32) for k,v in tr.items()}


def flatten_lr(data,ix,params,mu,w):
    # The cache contains pre-normalization residuals and inputs to the updated linear layer.
    a,b = params
    u,h = data["u"][ix],data["h"][ix]
    z = h.unsqueeze(1)+((u.unsqueeze(1)@a[:,:,None])@b[:,:,None])
    for gain,bias,eps in data["norms"]:
        z = F.layer_norm(z,(z.shape[-1],),gain,bias,eps)
    return (F.normalize(z.mean(-2),dim=-1)-mu)@w


def views(data,ix,adapter,lora,mu,w):
    z = data["base"][ix]
    a,b = adapter
    adapt = z[:,None]+torch.tanh(z[:,None]@a)@b
    lowrank = flatten_lr(data,ix,lora,mu,w)
    return torch.cat([z[:,None].expand(-1,2,-1,-1),adapt[:,:2],lowrank,adapt[:,2:]],1)


@torch.no_grad()
def freeze(data,adapter,lora,mu,w):
    data["base"] = (data["z"]-mu)@w
    seq = []
    for ids in torch.arange(len(data["z"]),device=DEVICE).split(64):
        seq.append(views(data,ids.expand(S,-1),adapter,lora,mu,w))
    result = torch.cat(seq,2)
    assert torch.isfinite(result).all() and torch.equal(result[:,0],result[:,1])
    return result


def repeat(t):
    return t.repeat_interleave(M,0)


def rules(p,z,c,a):
    def chain(u,v):
        one = step(p,z,c,u)
        return one+step(p,z+one[...,:32],c,v)
    b = a.flip(-1)
    return (loss(chain(a,-a))+loss(chain(a,a)-step(p,z,c,2*a))+loss(chain(a,b)-chain(b,a)))/3


def batches(n,offset):
    indices,cmds = [],[]
    for seed in SEEDS:
        rng = np.random.default_rng(seed+100000+offset)
        indices.append(rng.integers(n,size=(600,64)))
        cmds.append(rng.integers(4,size=(600,64)))
    cmds = tensor(np.array([[.5,0],[-.5,0],[0,.5],[0,-.5]])[np.stack(cmds,1)])
    return torch.as_tensor(np.stack(indices,1),device=DEVICE),cmds


def save_params(path,groups,**extra):
    arrays = {f"{k}{i}":v.detach().cpu().numpy() for k,g in groups.items() for i,v in enumerate(g)}
    np.savez(path,**arrays,**extra)


def phase1(key):
    data,t = read("train",key)
    mu,w = map(tensor,transform(data["z"][t["source"]].cpu().numpy().astype(float),32))
    data["base"] = (data["z"]-mu)@w
    p = operator(0)
    adapter = [matrix(32,32,331,3).reshape(S,3,32,32),matrix(32,32,0,3,True).reshape(S,3,32,32)]
    adapter = [Parameter(v) for v in adapter]
    d,h = data["u"].shape[-1],data["h"].shape[-1]
    lora = [Parameter(matrix(d,8,812,2).reshape(S,2,d,8)),Parameter(torch.zeros(S,2,8,h,device=DEVICE))]
    aux = [matrix(32,5,111),matrix(1,5,0,zeros=True)]
    opt = torch.optim.Adam([dict(params=p+aux,lr=.003),dict(params=adapter,lr=.001),dict(params=lora,lr=.0001)])
    ids,cmd = batches(len(t["x"]),0)
    mask = tensor([0,1,0,1,0,1,0]).repeat(S)
    trace = []
    for k,i in enumerate(ids):
        x,j = t["x"][i],t["target"][i]
        with torch.no_grad():
            end = views(data,j,adapter,lora,mu,w).flatten(0,1)
        z = views(data,x,adapter,lora,mu,w).flatten(0,1)
        c = repeat(t["c"][i])
        out = step(p,z,c,repeat(t["u"][i]))
        base_err = loss(out-torch.cat([end-z.detach(),repeat(t["y"][i])],-1))
        penalty = rules(p,z,c,repeat(cmd[k]))*mask
        preserve = (z-repeat(data["base"][x])).square().mean((1,2))
        pred = z[6::M]@aux[0]+aux[1]
        valid = t["has"][i]
        err = ((pred-t["resp"][i]).square().mean(-1,keepdim=True)*valid).sum(1)/valid.sum(1).clamp(min=1)
        opt.zero_grad(set_to_none=True)
        ((base_err+penalty+.1*preserve).sum()+err.sum()).backward()
        opt.step()
        if k%50==0 or k==599:
            trace.append(torch.stack([base_err,penalty,preserve],-1).detach())
    seq = freeze(data,adapter,lora,mu,w)
    states = seq[:,:,t["source"]]
    variance = states.var(2).mean(-1)
    drift = (states-states[:,:1]).square().mean((2,3))
    assert variance.min()>1e-6
    file = WORK/f"{key}_joint.npz"
    save_params(file,dict(p=p,a=adapter,l=lora,r=aux),mu=mu.cpu().numpy(),w=w.cpu().numpy(),
                variance=variance.cpu().numpy(),drift=drift.cpu().numpy(),trace=torch.stack(trace).cpu().numpy(),
                rows=len(t["x"]))
    print("joint",key,len(t["x"]),variance.mean(0).tolist(),flush=True)


def representation(data,key):
    with np.load(WORK/f"{key}_joint.npz") as params:
        a,l = [[tensor(params[f"{prefix}{i}"]) for i in range(2)] for prefix in ("a","l")]
        return freeze(data,a,l,tensor(params["mu"]),tensor(params["w"]))


def phase2(key):
    data,t = read("dev",key)
    seq = representation(data,key)
    assert not seq.requires_grad
    del data
    p = operator(50000)
    opt = torch.optim.Adam(p,lr=.003)
    ids,_ = batches(len(t["x"]),50000)
    model = torch.arange(S,device=DEVICE)[:,None]
    history = []
    for k,i in enumerate(ids):
        def fetch(tag):
            return seq[model,:,t[tag][i]].transpose(1,2).flatten(0,1)
        z,end = fetch("x"),fetch("target")
        out = step(p,z,repeat(t["c"][i]),repeat(t["u"][i]))
        err = loss(out-torch.cat([end-z,repeat(t["y"][i])],-1))
        opt.zero_grad(set_to_none=True)
        err.sum().backward()
        opt.step()
        if k%50==0 or k==599:
            history.append(err.detach())
    for param in p:
        assert torch.isfinite(param).all() and torch.equal(param[::M],param[1::M])
    save_params(WORK/f"{key}_fresh.npz",dict(p=p),trace=torch.stack(history).cpu().numpy(),rows=len(t["x"]))
    print("fresh",key,len(t["x"]),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in sys.argv[2:] or NAMES:
        {"joint":phase1,"fresh":phase2}[sys.argv[1]](name)
        torch.cuda.empty_cache()
    save_json(WORK/"environment.json",dict(environment=environment(),gpu=torch.cuda.get_device_name()))
