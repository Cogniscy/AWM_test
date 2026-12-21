"""Cross two initial tracts, two signs per command, two sequential anatomical axes."""
import csv
import subprocess
import sys
import atexit
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, sha256, save_json
from state4_panel import ENCODERS, read

RUN = ROOT/"experiments/runs/2026-12-21_mechanical-moves"
WORK = ROOT/"local-data/jd2-mechanical-signed"
CONFIG = ROOT/"configs/jd2_mfcc_voicing_v1.json"
CFG = read(CONFIG)
AXES = ("TCX","TCY","LP")
PERCENT = np.array([10.,12.,22.])
PAIRS = [(0,2),(1,2),(0,1)]
SEEDS = dict(dev=796701,cal=796702,train=796703,test=796704)
SIZES = dict(dev=8,cal=24,train=64,test=48)
WIDTH = 14400
EYE = np.eye(len(AXES))
BRANCH = np.array([[0,0],[-1,0],[1,0],[-1,-1],[-1,1],[1,-1],[1,1]])


def table(name,rows):
    root = RUN/"tables"
    root.mkdir(exist_ok=True,parents=True)
    with (root/f"{name}.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_lock():
    path = RUN/"freeze.json"
    assert path.read_bytes()==subprocess.check_output(["git","show","HEAD:"+path.relative_to(ROOT).as_posix()],cwd=ROOT)
    for k,h in read(path)["hashes"].items():
        assert sha256(ROOT/k)==h,k


def initialize():
    global vtl,idx,span,lo,hi,bases
    root = ROOT/CFG["vtl_directory"]
    assert sha256(root/"VocalTractLabApi.dll")==CFG["dll_sha256"]
    assert sha256(root/"JD2.speaker")==CFG["speaker_sha256"]
    vtl = VocalTractLab(root)
    atexit.register(vtl.close)
    idx = np.array([vtl.names.index(k) for k in AXES])
    lo,hi = np.array(vtl.minimum),np.array(vtl.maximum)
    span = hi-lo
    bases = np.stack([vtl.shape(c) for c in ("a","e","u")])
    assert vtl.sr==48000


def move(q,d):
    result = q.copy()
    result[idx] += d*span[idx]/100.
    return result


def ok(q):
    if (q<lo-1e-10).any() or (q>hi+1e-10).any():
        return False
    return min(vtl.tube(q)["areas_cm2"])>.04


def draw(split,i):
    rng = np.random.default_rng([SEEDS[split],i])
    pairs = PAIRS[:2] if split=="train" else PAIRS if split!="dev" else PAIRS+[PAIRS[-1]]
    pair = pairs[i%len(pairs)]
    if (i//len(pairs))%2:
        pair = pair[::-1]
    units = PERCENT[:,None]*EYE
    scale = rng.uniform(.94,1.06,2)
    if split=="train":
        scale = np.array([.60,.79,1.10,1.20])[[i//4%4,(i//16+i//4)%4]]
    a,b = units[list(pair)]*scale[:,None]
    noises = rng.integers(1,2**31-1,size=2).tolist()
    # Independent random offsets around two mixtures, shared across every vertex of a tree.
    roots = []
    attempts = []
    for center in ([.62,.15,.23],[.12,.70,.18]):
        for attempt in range(100):
            q = rng.dirichlet(np.array(center)*130)@bases
            for name in ("TCX","TCY","TBX","TBY","LP","JA","LD"):
                j = vtl.names.index(name)
                q[j] += rng.uniform(-.015,.015)*span[j]
            q[vtl.names.index("VO")] = -.1
            q[idx[1]] -= .64
            q[idx[2]] = rng.uniform(.425,.465)
            if all(ok(move(move(q,s*a),t*b)) for s in (-1,0,1) for t in (-1,0,1)):
                roots.append(q.tolist())
                attempts.append(attempt)
                break
        else:
            raise RuntimeError((split,i,center,pair))
    if rng.integers(2):
        roots.reverse()
        attempts.reverse()
    return dict(roots=roots,moves=[a.tolist(),b.tolist()],noises=noises,attempts=attempts)


def states(meta,stage):
    a,b = np.asarray(meta["moves"])
    coeff = BRANCH
    if stage=="source":
        coeff = BRANCH[:1]
    if stage=="train":
        coeff = np.vstack([BRANCH,[[0,-1],[0,1]]])
    if stage in ("test","cal"):
        coeff = np.vstack([BRANCH,[[-.5,0],[.5,0]]])
    poses = []
    for r,q in enumerate(np.asarray(meta["roots"])):
        rows = coeff
        if stage=="train":
            s = (r-.5)
            rows = np.vstack([coeff,[[s,0],[s,-1],[s,1]]])
        start = []
        for s,t in rows:
            z = move(move(q,s*a),t*b)
            np.testing.assert_allclose(z,move(q,s*a+t*b),atol=1e-12,rtol=0)
            assert ok(z)
            start.append(z)
        poses.append(start)
    return np.array(poses)


def audio(q,seed):
    wave = vtl.synthesize(q,duration=.41,c_seed=seed)[-WIDTH:]
    assert len(wave)==WIDTH and max(abs(wave))<1 and np.linalg.norm(wave)>1e-3
    return np.rint(wave*32767).astype("<i2")


def block(job):
    stage,i = job
    meta = draw("test" if stage=="source" else stage,i)
    qs = states(meta,stage)
    noises = meta["noises"][:1 if stage=="train" else 2]
    pcm = np.stack([[[audio(q,seed) for q in row] for row in qs] for seed in noises])
    return meta,pcm


def arrays(stage,key=None):
    f = WORK/(stage+("-"+key if key else "")+".npy")
    assert sha256(f)==read(f.with_suffix(".json"))["sha256"]
    return np.load(f)


def generate(stage):
    if stage=="test":
        check_lock()
    WORK.mkdir(exist_ok=True,parents=True)
    dest = WORK/f"{stage}.npy"
    assert not dest.exists()
    jobs = [(stage,i) for i in range(SIZES["test" if stage=="source" else stage])]
    data,meta = [],[]
    with ProcessPoolExecutor(8,initializer=initialize) as pool:
        for j,(row,x) in enumerate(pool.map(block,jobs)):
            data.append(x)
            meta.append(row)
            if j%8==7:
                print(stage,j+1,flush=True)
    x = np.stack(data)
    if stage=="test":
        assert meta==read(WORK/"source.json")["blocks"]
        np.testing.assert_array_equal(x[:,:,:,:1],arrays("source"))
    np.save(dest,x)
    save_json(dest.with_suffix(".json"),dict(blocks=meta,shape=x.shape,sha256=sha256(dest)))


if __name__=="__main__":
    for stage in sys.argv[1:]:
        generate(stage)
