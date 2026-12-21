"""Open JD2 pilot. Batch axis indexes independent models, never shared parameters."""
import itertools
import subprocess
import numpy as np
import torch
from research_common import ROOT, sha256, save_json, environment
from h4_atomic_panel import CACHE, read_json
from h4_atomic_forecast import transform

OUT = CACHE / "rule-pilot"
RUN = ROOT / "experiments/runs/2026-12-21_transition-rules"
SEEDS = [17, 42, 123, 2026, 31415]
NAMES = ["acoustic", "contentvec", "hubert"]
SIZES = [7, 18, 36, 72]
MODES = "ABCDEFG"
PAIRS = [(-4, 6), (-6, 9)]
DEVICE = "cuda"


def blocks(split):
    meta = read_json(CACHE/split/"sources.json")
    rows = [meta["records"][b["first"]] for b in meta["blocks"]]
    assert all(r["category"] == b["category"] and b["n"] for r,b in zip(rows,meta["blocks"]))
    return (np.array([b["first"] for b in meta["blocks"]]),
            np.array(["aiu".index(r["category"]) for r in rows]),
            {tuple(r["q"]) for r in meta["records"]},
            {s for b in meta["blocks"] for s in b["seeds"]})


def inputs(split, stage, ix):
    path = CACHE/split
    ssl = read_json(path/f"{stage}_ssl.json")
    assert ssl["source"] == read_json(path/f"{stage}.json")["arrays"] == sha256(path/f"{stage}.npz")
    assert sha256(path/f"{stage}_ssl.npz") == ssl["sha256"]
    with np.load(path/f"{stage}.npz") as audio, np.load(path/f"{stage}_ssl.npz") as enc:
        data = [audio["acoustic"][ix], enc["contentvec"][ix], enc["hubert"][ix]]
        if split == "train":
            return data, audio["dose"], audio["f2"][ix]
        return data


def prepare():
    i, c, poses, noise = blocks("train")
    j, v, other, repeats = blocks("qualification")
    assert not poses & other and not noise & repeats
    assert (np.bincount(c)==72).all() and (np.bincount(v)==48).all()
    train, dose, y = inputs("train","targets",i)
    val = inputs("qualification","sources",j)
    for k in ("contentvec","hubert","export_sha256"):
        assert read_json(CACHE/"train/targets_ssl.json")[k] == read_json(CACHE/"qualification/sources_ssl.json")[k]
    assert not (dose[:,0]*dose[:,1]).any()
    assert all(np.isfinite(x).all() for x in val)
    origin = dose.tolist().index([0,0])
    valid = np.isfinite(y) & np.logical_and.reduce([np.isfinite(x).all((-2,-1)) for x in train])
    assert valid[:,origin].all()
    valid[:,origin] = False
    return train,dose,y,val,c,v,valid,origin


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=DEVICE)


def dataset(panel, size, seed):
    train,dose,y,val,c,v,valid,o = panel
    rng = np.random.default_rng(seed)
    ids = np.concatenate([rng.permutation(np.flatnonzero(c==k))[:size] for k in range(3)])
    ii, jj = np.where(valid[ids])
    i = ids[ii]
    assert len(set(i)) == 3*size
    axis = (dose[jj,1]!=0).astype(int)
    d = dose[jj]/[8,12]
    rows = []
    for x, q in zip(train,val):
        mu, w = transform(x[ids,o].astype(float),32)
        z = (x[i,o]-mu)@w
        diff = (x[i,jj]-x[i,o])@w
        def twice(a):
            return np.repeat(a[:,None,:],2,axis=1)
        batch = np.concatenate([z,twice(np.eye(3)[c[i]]),twice(d),diff,
                                twice(((y[i,jj]-y[i,o])/100)[:,None])],-1)
        test = np.concatenate([(q-mu)@w,twice(np.eye(3)[v])],-1)
        rows.append((batch.reshape(-1,70),test.reshape(-1,35),mu,w))
    return ids, rows


def step(weights,z,c,u):
    w,b,r,t = weights
    h = torch.tanh(torch.bmm(torch.cat([z,c,u,u.abs()],-1),w)+b)
    delta = torch.bmm(h,r)+t
    return delta[...,:33]*u[...,0:1]+delta[...,33:]*u[...,1:2]


def loss(x):
    return x[...,:32].square().mean((1,2))+x[...,32].square().mean(1)


def penalties(p,z,c,a,b):
    def chain(u,v):
        first = step(p,z,c,u)
        return first + step(p,z+first[...,:32],c,v)
    inv = loss(chain(a,-a))
    add = loss(chain(a,a)-step(p,z,c,2*a))
    commute = loss(chain(a,b)-chain(b,a))
    wrong = loss(chain(a,-b))
    decay = .01*(p[0].square().mean((1,2))+p[2].square().mean((1,2)))
    return torch.stack([0*inv,inv,add,commute,(inv+add+commute)/3,wrong,decay],1)


@torch.no_grad()
def forecast(p, test):
    z,c = test.split([32,3],-1)
    pairs = []
    for t,l in PAIRS:
        a = tensor([t/8,0]).expand(*z.shape[:2],2)
        b = tensor([0,l/12]).expand_as(a)
        sa,sb = step(p,z,c,a),step(p,z,c,b)
        ab = sa+step(p,z+sa[...,:32],c,b)
        ba = sb+step(p,z+sb[...,:32],c,a)
        pairs.append(torch.stack([x[...,32] for x in (sa,sb,ab,ba)],-1))
    return torch.stack(pairs,1).cpu().numpy()*100


def fit(panel,size):
    data, test, archive, samples, rules = [], [], {}, [], []
    for seed in SEEDS:
        ids,rows = dataset(panel,size,seed)
        archive[f"ids_{seed}"] = ids
        rng = np.random.default_rng(seed+100000)
        samples.append(rng.integers(len(rows[0][0]),size=(600,64)))
        rules.append(rng.integers(4,size=(600,64)))
        for name,(batch,q,mu,w) in zip(NAMES,rows):
            archive[f"{seed}_{name}_center"] = mu
            archive[f"{seed}_{name}_project"] = w
            data.append(tensor(batch))
            test.append(tensor(q))
    # Each seed uses identical row indices across the three input types and all modes.
    base = torch.cat(data)
    offsets = np.cumsum([0]+[len(x) for x in data[:-1]])
    ix = np.repeat(samples,3,axis=0)+offsets[:,None,None]
    ix = torch.as_tensor(ix.transpose(1,0,2).copy(),device=DEVICE)
    codes = np.repeat(rules,3,axis=0).transpose(1,0,2)
    cmd = tensor(np.array([[.5,0],[-.5,0],[0,.5],[0,-.5]])[codes])
    def init(n,m):
        mats = []
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed+n)
            mats.append(torch.empty(n,m).uniform_(-n**-.5,n**-.5,generator=g))
        return torch.nn.Parameter(torch.stack(mats).repeat_interleave(21,0).to(DEVICE))
    p = [init(39,64),torch.nn.Parameter(torch.zeros(105,1,64,device=DEVICE)),
         init(64,66),torch.nn.Parameter(torch.zeros(105,1,66,device=DEVICE))]
    optimizer = torch.optim.Adam(p,lr=.003)
    modes = torch.arange(105,device=DEVICE)%7
    history = []
    for k in range(600):
        z,c,u,y = base[ix[k]].repeat_interleave(7,0).split([32,3,2,33],-1)
        a = cmd[k].repeat_interleave(7,0)
        err = loss(step(p,z,c,u)-y)
        reg = penalties(p,z,c,a,a.flip(-1)).gather(1,modes[:,None]).flatten()
        optimizer.zero_grad(set_to_none=True)
        (err+reg).sum().backward()
        optimizer.step()
        if k%50==0 or k==599:
            history.append(torch.stack([err.detach(),reg.detach()],1))
    forecasts = forecast(p,torch.stack(test).repeat_interleave(7,0)).reshape(5,3,7,2,144,2,4)
    assert np.isfinite(forecasts).all()
    np.savez(OUT/f"weights_{size}.npz",**archive,**{f"p{i}":x.detach().cpu().numpy() for i,x in enumerate(p)})
    np.savez(OUT/f"pred_{size}.npz",pred=forecasts,loss=torch.stack(history).cpu().numpy(),
             counts=[len(x) for x in data[::3]])
    print(size*3, "blocks, 105 fits completed",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    panel = prepare()
    print("Paired atomic rows",panel[6].sum(),flush=True)
    OUT.mkdir(exist_ok=True)
    for size in SIZES:
        fit(panel,size)
    save_json(OUT/"execution.json",dict(environment=environment(),gpu=torch.cuda.get_device_name(),
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code_sha256=sha256(ROOT/"scripts/transition_rules.py"),
        files={p.name:sha256(p) for p in OUT.glob("*.npz")}))
