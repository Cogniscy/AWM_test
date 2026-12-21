"""Independent fits over fixed train blocks. No blind measurements needed."""
import numpy as np
import torch
from transition_rules import prepare, SEEDS, NAMES, tensor, step, transform
from rules_b_encode import EXTRA, source
from rules_b_panel import WORK
from research_common import sha256, save_json, environment
from h4_atomic_panel import read_json

KEYS = NAMES+EXTRA
GRID = [.01,.1,1.,10.,100.]
K = 6+len(GRID)


def extra(split):
    path,_ = source(split)
    digest = sha256(path)
    for name in EXTRA:
        file = WORK/split/f"{name}.npy"
        meta = read_json(file.with_suffix(".json"))
        assert digest==meta["source"] and sha256(file)==meta["sha256"]
        yield np.load(file)


def loss(x,d):
    return x[...,:d].square().mean((1,2))+x[...,32].square().mean(1)


def objectives(p,z,c,a,d):
    b = a.flip(-1)
    def chain(u,v):
        first = step(p,z,c,u)
        return first+step(p,z+first[...,:32],c,v)
    inv = loss(chain(a,-a),d)
    add = loss(chain(a,a)-step(p,z,c,2*a),d)
    comm = loss(chain(a,b)-chain(b,a),d)
    wrong = loss(chain(a,-b),d)
    decay = p[0].square().mean((1,2))+p[2].square().mean((1,2))
    return torch.stack([0*inv,inv,add,comm,(inv+add+comm)/3,wrong]+[x*decay for x in GRID],1)


def train_set(x,dose,y,c,valid,o,seed,mu,w):
    rng = np.random.default_rng(seed)
    ids = np.concatenate([rng.permutation(np.flatnonzero(c==k)) for k in range(3)])
    ii,j = np.where(valid[ids])
    i = ids[ii]
    def twice(t):
        return np.repeat(t[:,None,:],2,axis=1)
    return np.concatenate([(x[i,o]-mu)@w,twice(np.eye(3)[c[i]]),twice(dose[j]/[8,12]),
                           (x[i,j]-x[i,o])@w,twice(((y[i,j]-y[i,o])/100)[:,None])],-1).reshape(-1,70)


def fit(name,x,dose,y,c,valid,o):
    dest = WORK/f"{name}_params.npz"
    mu,w = transform(x[:,o].astype(float),32)
    d = w.shape[1]
    w = np.pad(w,((0,0),(0,32-d)))
    batches,indices,rules = [],[],[]
    for seed in SEEDS:
        batch = train_set(x,dose,y,c,valid,o,seed,mu,w)
        assert np.isfinite(batch).all()
        batches.append(batch)
        rng = np.random.default_rng(seed+100000)
        indices.append(rng.integers(len(batch),size=(600,64)))
        rules.append(rng.integers(4,size=(600,64)))
    data = tensor(batches)
    samples = torch.as_tensor(np.stack(indices,1),device="cuda")
    cmds = tensor(np.array([[.5,0],[-.5,0],[0,.5],[0,-.5]])[np.stack(rules,1)])
    n = len(SEEDS)*K
    def init(a,b):
        mats = [torch.empty(a,b).uniform_(-a**-.5,a**-.5,generator=torch.Generator().manual_seed(s+a))
                for s in SEEDS]
        return torch.nn.Parameter(torch.stack(mats).repeat_interleave(K,0).cuda())
    def bias(b):
        return torch.nn.Parameter(torch.zeros(n,1,b,device="cuda"))
    p = [init(39,64),bias(64),init(64,66),bias(66)]
    mask = torch.ones(66,device="cuda")
    mask[d:32] = 0
    mask[33+d:65] = 0
    with torch.no_grad():
        p[2].mul_(mask)
    opt = torch.optim.Adam(p,lr=.003)
    modes = torch.arange(n,device="cuda")%K
    seeds = torch.arange(len(SEEDS),device="cuda")[:,None]
    history = []
    for k in range(600):
        z,cat,u,target = data[seeds,samples[k]].repeat_interleave(K,0).split([32,3,2,33],-1)
        err = loss(step(p,z,cat,u)-target,d)
        reg = objectives(p,z,cat,cmds[k].repeat_interleave(K,0),d).gather(1,modes[:,None]).flatten()
        opt.zero_grad(set_to_none=True)
        (err+reg).sum().backward()
        opt.step()
        if d<32:
            with torch.no_grad():
                p[2].mul_(mask)
                p[3].mul_(mask)
        if k%50==0 or k==599:
            history.append(torch.stack([err.detach(),reg.detach()],1))
    trace = torch.stack(history).cpu().numpy()
    assert np.isfinite(trace).all()
    np.savez(dest,mu=mu,w=w,trace=trace,**{f"p{i}":a.detach().cpu().numpy() for i,a in enumerate(p)})
    print(name,n,"fits",len(batch),"examples",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    train,dose,y,_,c,_,valid,o = prepare()
    train.extend(extra("train"))
    valid &= np.logical_and.reduce([np.isfinite(x).all((-2,-1)) for x in train])
    assert valid.any(1).all()
    print("Common rows",valid.sum(),flush=True)
    for name,x in zip(KEYS,train,strict=True):
        fit(name,x,dose,y,c,valid,o)
    save_json(WORK/"fit.json",dict(environment=environment(),gpu=torch.cuda.get_device_name(),
        atomic_rows=int(valid.sum()),weights={k:sha256(WORK/f"{k}_params.npz") for k in KEYS}))
