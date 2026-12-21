"""Matched single-step fits. No route, phone, block or previous action in the network input."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from path5_panel import FIRST, LAST, LEAVES, WORK, ENCODERS, design, arrays, save_json, sha256
from research_common import environment

SEEDS = (17,42,2026)
TRAINED = ("D1","D2","V","VR","J0","J","JR","D6","D6J")
MODES = TRAINED+("copy","shift","path","state","pair")
PARTIAL = ("V","VR","J","JR")
FULL = ("D6","D6J")
RULE = ("D2","VR","JR")
ACTIONS = FIRST+LAST
N = len(TRAINED)*len(SEEDS)
D = 768
S = len(SEEDS)


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device="cuda")


def pairs(x):
    # Rows (block, starting consonant) repeated in four command groups.
    bank = {s:x[:,0,:,j,:].reshape(-1,D) for j,s in enumerate(design("train"))}
    group = np.repeat(np.arange(len(x))//2%4,2)
    result = []
    for mode in TRAINED:
        rows = []
        for j,command in enumerate(ACTIONS):
            z,y = bank["R"].copy(),bank[command].copy()
            if command in LAST and mode in PARTIAL+FULL:
                for i,previous in enumerate(FIRST):
                    src,dst = previous,previous+command
                    if mode in PARTIAL:
                        src,dst = src.lower(),dst.lower()
                    keep = group==i+2
                    z[keep],y[keep] = bank[src][keep],bank[dst][keep]
            labels = np.tile(np.eye(4,dtype=np.float32)[j],(len(z),1))
            rows.append(np.column_stack([z,labels,y]))
        result.append(np.concatenate(rows))
    return np.stack(result)


def gates():
    mask = np.ones((len(TRAINED),4,128))
    for i,k in enumerate(TRAINED):
        if k.startswith("J") or k=="D6J":
            mask[i] = np.repeat(np.eye(4),32,axis=1)
    return tensor(mask).repeat_interleave(S,0)


def initialize():
    def matrix(a,b):
        values = [torch.empty(a,b).uniform_(-a**-.5,a**-.5,
                  generator=torch.Generator().manual_seed(seed+a)) for seed in SEEDS]
        return torch.nn.Parameter(torch.stack(values).repeat(len(TRAINED),1,1).cuda())
    return matrix(D+4,128),torch.nn.Parameter(torch.zeros(N,1,128,device="cuda")),matrix(128,D)


def step(p,mask,z,u):
    w,b,v = p
    h = F.gelu(torch.cat([z,u],-1)@w+b)*(u@mask)
    return F.normalize(z+h@v,dim=-1)


def fit(key):
    x = arrays("train",key)
    batch = tensor(pairs(x)).repeat_interleave(S,0)
    assert batch.shape==(N,384,2*D+4)
    indices = torch.as_tensor(np.stack([np.random.default_rng(s).integers(384,size=(1000,128))
                               for s in SEEDS],axis=1),device="cuda").repeat(1,len(TRAINED),1)
    p = initialize()
    opt = torch.optim.Adam(p,lr=.001)
    mask = gates()
    active = [i for i in range(N) if TRAINED[i//S] in RULE]
    m = mask[active]
    ids = torch.arange(N,device="cuda")[:,None]
    inputs = batch[active,:96,:D]
    commands = torch.eye(4,device="cuda")
    trace = []
    # All four direct/reversed order comparisons use only model forecasts from train roots.
    u = commands[[0,0,1,1]].repeat_interleave(96,0).expand(len(active),-1,-1)
    v = commands[[2,3,2,3]].repeat_interleave(96,0).expand(len(active),-1,-1)
    z = inputs.repeat(1,4,1)
    for i,index in enumerate(indices):
        a,b,y = batch[ids,index].split([D,4,D],-1)
        error = (step(p,mask,a,b)-y).square().mean((1,2))
        q = [w[active] for w in p]
        def chain(first,last):
            return step(q,m,step(q,m,z,first),last)
        penalty = (chain(u,v)-chain(v,u)).square().mean((1,2))
        opt.zero_grad(set_to_none=True)
        (error.sum()+penalty.sum()).backward()
        opt.step()
        if i%100==0 or i==999:
            trace.append(torch.cat([error,penalty]).detach().cpu().numpy())
    assert all(torch.isfinite(w).all() for w in p)
    dest = WORK/f"weights-{key}.npz"
    assert not dest.exists()
    np.savez(dest,w=p[0].detach().cpu().numpy(),b=p[1].detach().cpu().numpy(),
             v=p[2].detach().cpu().numpy(),trace=trace)
    print(key,"train loss",np.round(trace[-1][:N].reshape(-1,S).mean(1),6),flush=True)


def check():
    x = np.random.default_rng(42).standard_normal((48,1,2,15,D)).astype("f")
    p = pairs(x)
    assert p.shape==(9,384,1540)
    np.testing.assert_array_equal(p[0],p[1])
    np.testing.assert_array_equal(p[0],p[4])
    np.testing.assert_array_equal(p[2],p[3])
    np.testing.assert_array_equal(p[2],p[5])
    assert np.array_equal(p[2,:192],p[0,:192])
    # Mask all training compositions. The seven transfer conditions are invariant.
    x[:,:,:,3:7] = np.nan
    altered = pairs(x)
    np.testing.assert_array_equal(p[:7],altered[:7])
    assert np.isnan(altered[7:]).any()
    assert not np.isnan(altered[7:,:,:D+4]).any()
    mask = gates()
    j = TRAINED.index("J")*S
    assert (mask[j].sum(0)==1).all() and (mask[j].sum(1)==32).all()
    assert (mask[0]==1).all()
    print("OK: graph training pairs, terminal isolation and action masks")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    check()
    if "--check" not in sys.argv:
        for key in ENCODERS:
            fit(key)
        save_json(WORK/"environment.json",dict(environment=environment(),gpu=torch.cuda.get_device_name()))
