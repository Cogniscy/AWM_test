"""Adapt encoder weights with LoRA. L2/L3 share initialization but have no F2 regression."""
import sys
import numpy as np
import torch
from torch.nn import Parameter
import torch.nn.functional as F
import geometry_fit as gf
import peft_fit as pf
from geometry_fit import S, NAMES, tensor, matrix, pairs, order, subset, batches, diagnostics
from geometry_lora_panel import WORK, RUN, BLIND, save_json
from research_common import environment

M = 4


def view(data,ids,ab,mu,w):
    raw = data["base"][ids]
    return torch.cat([raw[:,None],pf.flatten_lr(data,ids,ab,mu,w)],1)


@torch.no_grad()
def freeze(data,ab,mu,w):
    data["base"] = (data["z"]-mu)@w
    seq = [view(data,i.expand(S,-1),ab,mu,w) for i in torch.arange(
           len(data["z"]),device="cuda").split(64)]
    return torch.cat(seq,2)


def train(key):
    data,t = pf.read("train",key)
    mu,w = map(tensor,pf.transform(data["z"][t["source"]].cpu().numpy().astype(float),32))
    data["base"] = (data["z"]-mu)@w
    d,h = data["u"].shape[-1],data["h"].shape[-1]
    ab = [Parameter(matrix(d,8,812,3).reshape(S,3,d,8)),Parameter(torch.zeros(S,3,8,h,device="cuda"))]
    pf.M = 1
    p = pf.operator(0)
    opt = torch.optim.Adam([dict(params=p,lr=.003),dict(params=ab,lr=.0001)])
    real,fake = [pairs(t,flag) for flag in (False,True)]
    ids,_ = batches(len(t["x"]),0)
    draws,_ = batches(len(real[0]),20000)
    for k,i in enumerate(ids):
        j = draws[k]
        a,b,d1,d2 = [v[j] for v in real]
        aa,bb,e1,e2 = [v[j] for v in fake]
        # Three disjoint batches of embeddings, no regression gradient on L2/L3.
        def apply(rows,sl):
            return pf.flatten_lr(data,rows,[v[:,sl] for v in ab],mu,w)[:,0]
        u = t["x"][i]
        with torch.no_grad():
            end = apply(t["target"][i],slice(0,1))
        z = view(data,u,ab,mu,w)
        out = pf.step(p,z[:,1],t["c"][i],t["u"][i])
        err = pf.loss(out-torch.cat([end-z[:,1].detach(),t["y"][i]],-1))
        sd = z.std(2)
        preserve = (z[:,1:]-z[:,:1]).square().mean((2,3))
        guard = F.relu(.9*sd[:,:1]-sd[:,1:]).square().mean(-1)
        penalties = []
        for m,(x,y,dx,dy) in enumerate([(a,b,d1,d2),(a,b,d1,d2),(aa,bb,e1,e2)]):
            rows = torch.cat([t["x"][x],t["target"][x],t["target"][y]],1)
            raw = data["base"][rows]
            changed = apply(rows,slice(m,m+1))
            def diffs(seq):
                src,left,right = seq.chunk(3,dim=1)
                return left-src,right-src
            def rms(seq):
                return (sum(v.square().mean((1,2)) for v in diffs(seq))*.5+1e-10).sqrt()
            penalty = F.relu(.9*rms(raw)-rms(changed)).square()
            if m:
                left,right = diffs(changed)
                penalty = penalty+.01*(left/dx[...,None]-right/dy[...,None]).square().mean((1,2))
            penalties.append(penalty)
        total = err.sum()+(.1*preserve+guard).sum()+sum(penalties).sum()
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    pf.save_params(WORK/f"{key}_adapt.npz",dict(a=ab,p=p),mu=mu.cpu().numpy(),w=w.cpu().numpy())
    del data
    data,t = pf.read("dev",key)
    z = freeze(data,ab,mu,w)
    assert torch.isfinite(z).all()
    save_json(WORK/f"{key}_diagnostics.json",diagnostics(z,t))
    print("adapted",key,flush=True)
    pf.M = gf.M = M
    gf.WORK = WORK
    gf.fresh(key,z,subset(t,order("dev")),90)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in sys.argv[1:] or NAMES:
        train(name)
        torch.cuda.empty_cache()
    save_json(WORK/"environment.json",dict(environment=environment(),gpu=torch.cuda.get_device_name()))
