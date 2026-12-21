"""State 4. Independent seed/mode axes, one model per route and acoustic layer."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from state4_panel import CELLS, WORK, read, save_json, sha256
from research_common import environment

SEEDS = (17,42,2026)
TRAINED = ("D1","D2","D3","D4","D5","D6","D6Q","V","VR","J0","J","JR","D6J")
MODES = TRAINED+("D0","C","M6")
S = len(SEEDS)
M = len(TRAINED)
DIM = 768
Q = 28
EXTRA = 32
RULES = ("D2","VR","JR")
VARIED = ("V","VR","J","JR")
FULL = ("D6","D6Q","D6J")
PHYSICAL = ("D4","D5","D6Q")
NO_AUDIO = ("D4","D6Q")


def vectors(stage,key,f):
    path = WORK/"vectors"/f"{stage}-{key}-{f}.npz"
    assert sha256(path)==read(path.with_suffix(".json"))["sha256"]
    return dict(np.load(path))


def pose(f,train=True):
    stage,n = ("train",36) if train else ("held",48)
    base = np.array([read(WORK/"poses"/f"{stage}-{f}-{i}.json")["q"] for i in range(n)])
    moves = read(WORK/"poses"/f"{f}.json")
    return base,np.array([moves[k] for k in "ab"])


def probes(v):
    return 10*np.concatenate([v[k]-v["HH1"] for k in ("pA1","pB1")],axis=-1).astype(float)


def transform(q,moves,r):
    # Physical positions centered on train, scaled using training variability and command sizes.
    scale = np.maximum(3*q.std(0),abs(moves).max(0))
    scale[scale<1e-8] = 1.
    mean = r.mean(0)
    _,_,vt = np.linalg.svd(r-mean,full_matrices=False)
    return dict(center=q.mean(0),scale=scale*4,probe_mu=mean,projection=vt[:EXTRA].T/10)


def inputs(v,f,t,train):
    q,moves = pose(f,train)
    r = (probes(v)-t["probe_mu"])@t["projection"]
    q = (q-t["center"])/t["scale"]
    delta = moves/t["scale"]
    return q,delta,r


def arr(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device="cuda")


def training_pairs(v,f):
    q0,moves = pose(f)
    t = transform(q0,moves,probes(v)[:,0])
    q,delta,r = inputs(v,f,t,True)
    xs,ys = [],[]
    for name in TRAINED:
        rows,targets = [],[]
        for late in (False,True):
            for cmd,letter in enumerate("AB"):
                prefix = "V" if name in VARIED else "BA"[cmd] if name in FULL else "H"
                tag = prefix+letter
                fraction = np.where(np.arange(36)%2,.9,.5) if name in VARIED else float(name in FULL)
                z = v[tag+"1" if late else "start"][:,0]
                y = v[tag+"2" if late else letter+"H1"][:,0]
                current = q+np.asarray(fraction).reshape(-1,1)*delta[1-cmd]*late
                rows.append(np.column_stack([z*(name not in NO_AUDIO),current*(name in PHYSICAL),
                                             r[:,0]*(name=="D3"),np.tile(np.eye(2)[cmd],(36,1))]))
                targets.append(y)
        xs.append(np.concatenate(rows))
        ys.append(np.concatenate(targets))
    return t,arr(xs).repeat_interleave(S,0),arr(ys).repeat_interleave(S,0)


def initialize():
    d = DIM+Q+EXTRA+2
    params = []
    for a,b in [(d,128),(1,128),(128,DIM)]:
        initial = [torch.empty(a,b).uniform_(-a**-.5,a**-.5,generator=torch.Generator().manual_seed(seed+a))
                   for seed in SEEDS]
        w = torch.stack(initial).repeat(M,1,1)
        if a==1:
            w.zero_()
        params.append(torch.nn.Parameter(w.cuda()))
    return params


def step(p,x,gates):
    # The two complementary masks implement distinct width-64 residual operators.
    w,b,u = p
    h = F.gelu(x@w+b)
    y = (h*(x[...,-2:]@gates))@u
    return F.normalize(y+x[...,:DIM],dim=-1)


def gates():
    masks = np.ones((M,2,128))
    for j,k in enumerate(TRAINED):
        if k.startswith("J") or k=="D6J":
            masks[j,0,64:] = masks[j,1,:64] = 0
    return arr(masks).repeat_interleave(S,0)


def train(key,f):
    v = vectors("train",key,f)
    t,x,y = training_pairs(v,f)
    p = initialize()
    opt = torch.optim.Adam(p,lr=.001)
    g = gates()
    idx = torch.tensor(np.stack([np.random.default_rng(s).integers(144,size=(1000,128))
                                  for s in SEEDS],axis=1),device="cuda").repeat(1,M,1)
    model = torch.arange(S*M,device="cuda")[:,None]
    rules = [TRAINED.index(k)*S+j for k in RULES for j in range(S)]
    rx = x[rules,:72]
    rg = g[rules]
    history = []
    for k,i in enumerate(idx):
        batch = x[model,i]
        pred = step(p,batch,g)
        error = (pred-y[model,i]).square().mean((1,2))
        rp = [w[rules] for w in p]
        first = step(rp,rx,rg)
        both = step(rp,torch.cat([first,rx[...,DIM:-2],rx[...,-2:].flip(-1)],dim=-1),rg)
        penalty = (both[:,:36]-both[:,36:]).square().mean((1,2))
        opt.zero_grad(set_to_none=True)
        (error.sum()+penalty.sum()).backward()
        opt.step()
        if k%100==0 or k==999:
            history.append(torch.cat([error,penalty]).detach())
    assert all(torch.isfinite(w).all() for w in p)
    np.savez(WORK/f"model-{key}-{f}.npz",**t,w=p[0].detach().cpu().numpy(),
             b=p[1].detach().cpu().numpy(),u=p[2].detach().cpu().numpy(),trace=torch.stack(history).cpu().numpy())
    print(key,f,"final train loss",error.reshape(M,S).mean(1).detach().cpu().numpy().round(6),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for key,f in CELLS:
        if len(sys.argv)==1 or f"{key}-{f}" in sys.argv[1:]:
            train(key,f)
    save_json(WORK/"environment.json",dict(environment=environment(),gpu=torch.cuda.get_device_name()))
