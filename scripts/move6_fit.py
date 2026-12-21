"""State-conditioned operators with a signed, continuous displacement in three coordinates."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from move6_panel import ENCODERS, WORK, arrays, save_json
from move6_cal import commands, audit
from research_common import environment

SEEDS = (17,42,2026)
TRAINED = ("D1","D2","V","VR","J0","J0R","J","JR","F","FJ")
MODES = TRAINED+("copy","shift","blind")
VARIED = ("V","VR","J","JR")
FULL = ("F","FJ")
RULE = ("D2","VR","J0R","JR")
S = len(SEEDS)
N = len(TRAINED)*S
D = 768


def pairs(v,cmd):
    # Return 4 transitions for every starting pose. Labels are continuous signed vectors.
    x = v[:,0].reshape(-1,12,D)
    a,b = cmd.repeat(2,axis=0).transpose(1,0,2)
    assert (a*b==0).all() and (np.abs(a[:,2])+np.abs(b[:,2])>0).all()
    result = []
    for mode in TRAINED:
        rows = [np.column_stack([x[:,0],-a,x[:,1]]),np.column_stack([x[:,0],a,x[:,2]])]
        for j,delta in enumerate((-b,b)):
            if mode in FULL:
                side = np.arange(len(x))%2
                ix = np.arange(len(x))
                z,y = x[ix,1+side],x[ix,3+2*side+j]
            elif mode in VARIED:
                z,y = x[:,9],x[:,10+j]
            else:
                z,y = x[:,0],x[:,7+j]
            rows.append(np.column_stack([z,delta,y]))
        result.append(np.concatenate(rows))
    return np.stack(result).astype("f")


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device="cuda")


def initialize():
    def matrix(a,b):
        values = [torch.empty(a,b).uniform_(-a**-.5,a**-.5,
                  generator=torch.Generator().manual_seed(seed+a)) for seed in SEEDS]
        return torch.nn.Parameter(torch.stack(values).repeat(len(TRAINED),1,1).cuda())
    return matrix(D+3,144),torch.nn.Parameter(torch.zeros(N,1,144,device="cuda")),matrix(144,D)


def gates():
    # A single width-144 network or the product of a signed dose with one width-48 block.
    split = tensor([k.startswith("J") or k=="FJ" for k in TRAINED]).repeat_interleave(S)
    base = (1-split)[:,None,None]
    weights = torch.eye(3,device="cuda").repeat_interleave(48,1)[None]*split[:,None,None]
    return base,weights


def step(p,g,z,u):
    w,b,v = p
    bias,mask = g
    h = F.gelu(torch.cat([z,u],-1)@w+b)
    return F.normalize(z+(h*(bias+u@mask))@v,dim=-1)


def fit(key):
    cmd = commands("train")
    bank = pairs(arrays("train",key),cmd)
    batch = tensor(bank).repeat_interleave(S,0)
    assert batch.shape==(N,512,2*D+3)
    ix = torch.as_tensor(np.stack([np.random.default_rng(s).integers(512,size=(1000,128))
                           for s in SEEDS],axis=1),device="cuda").repeat(1,len(TRAINED),1)
    rng = np.random.default_rng(796706)
    pick = rng.integers(128,size=(1000,128))
    signed = cmd.repeat(2,axis=0)[pick]*rng.choice([-1,1],(1000,128,2,1))
    # No TCX/TCY regularization pair. Always apply one lip movement and one tongue movement.
    assert (abs(signed[:,:,:,2]).sum(-1)>0).all()
    a0,b0 = tensor(signed).unbind(2)
    roots = tensor(bank[0,:128,:D])[torch.as_tensor(pick,device="cuda")]
    p = initialize()
    opt = torch.optim.Adam(p,lr=.001)
    g = gates()
    active = [i for i in range(N) if TRAINED[i//S] in RULE]
    m = tuple(k[active] for k in g)
    ids = torch.arange(N,device="cuda")[:,None]
    trace = []
    for i,index in enumerate(ix):
        z,u,y = batch[ids,index].split([D,3,D],dim=-1)
        error = (step(p,g,z,u)-y).square().mean((1,2))
        q = tuple(w[active] for w in p)
        def expand(x):
            return x.expand(len(active),-1,-1)
        root = expand(roots[i])
        a,b = expand(a0[i]),expand(b0[i])
        if i%2:
            a,b = b,a
        first = step(q,m,root,a)
        inv = step(q,m,first,-a)-root
        add = step(q,m,step(q,m,root,a/2),a/2)-first
        comm = step(q,m,first,b)-step(q,m,step(q,m,root,b),a)
        penalty = (inv.square()+add.square()+comm.square()).mean((1,2))/3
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
    print(key,"train MSE × 1e6",np.round(trace[-1][:N].reshape(-1,S).mean(1)*1e6,2),flush=True)


def check():
    x = np.random.default_rng(2).normal(size=(64,1,2,12,D))
    u = np.eye(3)[np.arange(64)%2]
    cmd = np.stack([u,np.tile([0,0,.79],(64,1))],axis=1)
    p = pairs(x,cmd)
    assert (p[:,:,D:D+3]==p[:1,:,D:D+3]).all()
    assert (p[:,:256]==p[:1,:256]).all()
    assert (p[0]==p[1]).all() and (p[2]==p[6]).all()
    x[:,:,:,3:7] = np.nan
    altered = pairs(x,cmd)
    np.testing.assert_array_equal(p[:-2],altered[:-2])
    assert np.isnan(altered[-2:]).any()
    assert not np.isnan(altered[-2:,:,:D+3]).any()
    g = gates()
    j = TRAINED.index("J")*S
    assert (g[1][j].sum(0)==1).all() and (g[1][j].sum(1)==48).all()
    assert g[0][j]==0 and g[0][0]==1
    print("OK: signed action alignment, hidden composition targets, axis masks")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    check()
    if "--check" not in sys.argv:
        audit()
        for key in ENCODERS:
            fit(key)
        save_json(WORK/"environment.json",dict(environment=environment(),gpu=torch.cuda.get_device_name()))
