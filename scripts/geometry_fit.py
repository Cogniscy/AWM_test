"""Experiment 3a. Each seed/mode has its own weights and Adam moments."""
import sys
import itertools
import numpy as np
import torch
import torch.nn.functional as F
import peft_fit as pf
from peft_fit import S, M, NAMES, matrix, operator, batches, rules, step, loss, tensor, transform, repeat
from geometry_panel import WORK, RUN, BLIND, base, save_json
from transition_rules import blocks
from research_common import environment

GRID = [.01,.1,1.]
SIZES = [9,23,45,90]


def ix(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.long)


def load(split,key):
    data,t = pf.read(split,key)
    return data["z"],t


def order(split):
    cats = blocks(split)[1]
    rng = np.random.default_rng(392126)
    groups = [rng.permutation(np.flatnonzero(cats==i)) for i in range(3)]
    return np.stack(groups,1).flatten()


def subset(t,ids):
    src = t["source"].reshape(-1,2)[ix(ids)].flatten()
    keep = torch.isin(t["x"],src)
    return dict(source=src,**{k:t[k][keep] for k in ("x","target","u","c","y")})


def pairs(t,shuffled):
    x,u = [t[k].cpu().numpy() for k in ("x","u")]
    rng = np.random.default_rng(392127)
    rows = []
    for src in t["source"].cpu().numpy()[::2]:
        idx = np.flatnonzero(x==src)
        assert np.array_equal(x[idx+1],np.full(len(idx),src+1))
        actions = u[rng.permutation(idx) if shuffled else idx]
        for j,k in itertools.combinations(range(len(idx)),2):
            if actions[j]@actions[k]!=0:
                for r in range(2):
                    rows.append((idx[j]+r,idx[k]+r,actions[j].sum(),actions[k].sum()))
    a,b,d,e = np.array(rows).T
    return ix(a),ix(b),tensor(d),tensor(e)


def adapt(z,params):
    a,b = params
    updated = z[:,None]+torch.tanh(z[:,None]@a)@b
    return torch.cat([z[:,None],updated],1)


def fit(raw,t,tune):
    mu,w = map(tensor,transform(raw[t["source"]].cpu().numpy().astype(float),32))
    data = (raw-mu)@w
    params = [torch.nn.Parameter(matrix(32,32,331,M-1,zero).reshape(S,M-1,32,32))
              for zero in (False,True)]
    p = operator(0)
    opt = torch.optim.Adam([dict(params=p,lr=.003),dict(params=params,lr=.001)])
    ids,cmd = batches(len(t["x"]),0)
    if tune:
        weights = [0,*GRID,*GRID]
    else:
        weight = base.read_json(WORK/"selection.json")["weight"]
        weights = [0,0,0,weight,weight,weight,weight]
    geo = tensor(weights)
    rule = tensor([0,0,1,0,0,1,0] if not tune else [0]*M).repeat(S)
    supervised = tensor([1]*6+[int(tune)]).repeat(S)
    real,fake = [pairs(t,flag) for flag in (False,True)]
    assert len(real[0])==len(fake[0])
    draws,_ = batches(len(real[0]),20000)
    def gather(j):
        items = []
        for v,f in zip(real,fake):
            r = v[j][:,None].expand(-1,M,-1)
            if not tune:
                r = r.clone()
                r[:,4] = f[j]
            items.append(r)
        return items
    for k,i in enumerate(ids):
        a,b,d,e = gather(draws[k])
        # Each pair shares the same starting point, including in the placebo.
        def encode(v):
            h = data[v]
            A,B = params
            return torch.cat([h[:,:1],h[:,1:]+torch.tanh(h[:,1:]@A)@B],1)
        origin = encode(t["x"][a])
        dx = encode(t["target"][a])-origin
        dy = encode(t["target"][b])-origin
        g = (dx/d[...,None]-dy/e[...,None]).square().mean((2,3))
        z = adapt(data[t["x"][i]],params)
        with torch.no_grad():
            end = adapt(data[t["target"][i]],params)
        sd = z.std(2)
        rms = ((dx.square()+dy.square()).mean((2,3))*.5+1e-10).sqrt()
        guard = F.relu(.9*sd[:,:1]-sd).square().mean(-1)+F.relu(.9*rms[:,:1]-rms).square()
        preserve = (z-z[:,:1]).square().mean((2,3))
        flat = z.flatten(0,1)
        c = repeat(t["c"][i])
        out = step(p,flat,c,repeat(t["u"][i]))
        err = loss(out-torch.cat([(end-z.detach()).flatten(0,1),repeat(t["y"][i])],-1))
        penalty = rules(p,flat,c,repeat(cmd[k]))*rule
        total = (err*supervised+penalty).sum()+(geo*g+.1*preserve+guard).sum()
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    if not tune:
        for v,v0 in zip(p,operator(0)):
            assert torch.equal(v[6::M],v0[6::M])
    return [v.detach() for v in params],mu,w,p


@torch.no_grad()
def diagnostics(z,t):
    a,b,d,e = pairs(t,False)
    delta = z[:,:,t["target"]]-z[:,:,t["x"]]
    da,db = delta[:,:,a]/d[:,None],delta[:,:,b]/e[:,None]
    src = z[:,:,t["source"]]
    eig = torch.linalg.svdvals(src-src.mean(2,keepdim=True)).square()
    prob = eig/eig.sum(-1,keepdim=True)
    along = delta*t["u"].sum(1).sign()[:,None]
    axes = [along[:,:,t["u"][:,j]!=0].mean(2) for j in range(2)]
    def cos(x,y):
        return F.cosine_similarity(x,y,dim=-1)
    values = dict(mse=(da-db).square().mean((2,3)),cosine=cos(da,db).mean(2),
                  noise=cos(delta[:,:,::2],delta[:,:,1::2]).mean(2),
                  axis_cos=cos(*axes).abs(),rms=delta.square().mean((2,3)).sqrt(),
                  rank=(-torch.special.xlogy(prob,prob).sum(-1)).exp())
    return {k:v.mean(0).tolist() for k,v in values.items()}


def tune():
    scores,ratios,report = [],[],{}
    ids = order("train")
    for key in NAMES:
        raw,t = load("train",key)
        params,mu,w,_ = fit(raw,subset(t,ids[36:]),True)
        val = diagnostics(adapt(((raw-mu)@w).expand(S,-1,-1),params),subset(t,ids[:36]))
        for metric,arr in val.items():
            np.testing.assert_allclose(arr[1:4],arr[4:],rtol=1e-4,atol=1e-5)
        scores.append(np.array(val["mse"][1:4])/val["mse"][0])
        ratios.append(np.array(val["rms"][1:4])/val["rms"][0])
        report[key] = val
        print("val",key,scores[-1],ratios[-1],flush=True)
    valid = np.min(ratios,0)>=.8
    best = np.where(valid,np.mean(scores,0),np.inf).argmin()
    save_json(WORK/"selection.json",dict(weight=GRID[best],grid=GRID,values=report,
              validation=ids[:36].tolist(),eligible=valid.tolist(),dev_order=order("dev").tolist()))
    print("weight",GRID[best],flush=True)


def train(key):
    raw,t = load("train",key)
    params,mu,w,p = fit(raw,t,False)
    pf.save_params(WORK/f"{key}_adapt.npz",dict(a=params,p=p),mu=mu.cpu().numpy(),w=w.cpu().numpy())
    raw,t = load("dev",key)
    z = adapt(((raw-mu)@w).expand(S,-1,-1),params)
    assert not z.requires_grad and torch.isfinite(z).all()
    save_json(WORK/f"{key}_diagnostics.json",diagnostics(z,t))
    print("adapted",key,flush=True)
    for n in SIZES:
        fresh(key,z,subset(t,order("dev")[:n]),n)


def fresh(key,z,t,n):
    p = operator(50000)
    opt = torch.optim.Adam(p,lr=.003)
    ids,_ = batches(len(t["x"]),50000)
    row = torch.arange(S,device="cuda")[:,None]
    for i in ids:
        def get(tag):
            return z[row,:,t[tag][i]].transpose(1,2).flatten(0,1)
        start = get("x")
        pred = step(p,start,repeat(t["c"][i]),repeat(t["u"][i]))
        err = loss(pred-torch.cat([get("target")-start,repeat(t["y"][i])],-1))
        opt.zero_grad(set_to_none=True)
        err.sum().backward()
        opt.step()
    assert all(torch.isfinite(v).all() for v in p)
    pf.save_params(WORK/f"{key}_{n}.npz",dict(p=p),rows=len(t["x"]))
    print("fresh",key,n,len(t["x"]),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if sys.argv[1]=="tune":
        tune()
    elif sys.argv[1]=="train":
        for key in sys.argv[2:] or NAMES:
            train(key)
        save_json(WORK/"environment.json",dict(environment=environment(),gpu=torch.cuda.get_device_name()))
