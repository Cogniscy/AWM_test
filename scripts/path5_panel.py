"""Cross the same action tree with JD2 consonants. Only root waveforms before the test lock."""
import sys
import csv
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from jd2_mfcc_voicing import verify_vtl, larynx_profiles, VocalTractLab, render
from state4_panel import ROOT, ENCODERS, read, sha256, save_json

RUN = ROOT/"experiments/runs/2026-12-21_path-ambiguity"
WORK = ROOT/"local-data/jd2-path-ambiguity-context"
CONFIG = ROOT/"configs/jd2_mfcc_voicing_v1.json"
CFG = read(CONFIG)
PLACES = "ts"
FIRST = ("V","E")
LAST = ("I","U")
LEAVES = tuple(a+b for a in FIRST for b in LAST)
TREE = ("R",)+FIRST+LEAVES
SEEDS = dict(dev=732401,cal=732402,train=732403,test=732404)
SIZES = dict(dev=6,cal=24,train=48,test=48)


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


def design(stage):
    if stage=="source":
        return ("R",)
    if stage!="train":
        return TREE
    return TREE+LAST+tuple(s.lower() for s in FIRST+LEAVES)


def params(stage,i):
    split = "test" if stage=="source" else stage
    rng = np.random.default_rng([SEEDS[split],i])
    return dict(pitch=rng.uniform(*CFG["pitch_hz"]),pressure=rng.uniform(*CFG["pressure_dpa"]),
                closure=rng.uniform(*CFG["closure_ms"]),noises=rng.integers(1,2**31-1,size=2).tolist())


def initialize():
    global vtl,tract,glottis,samples,dur
    root = verify_vtl(CFG)
    recipes = read(ROOT/CFG["tract_recipes"])
    names,_,profiles = larynx_profiles(ET.parse(root/"JD2.speaker"),{"fixed_glottal":recipes["fixed_glottal"],
                                         "larynx":CFG["larynx"]})
    vtl = VocalTractLab(root)
    assert list(vtl.glottis_names)==names
    tract = {}
    for symbol in ["a0","i0","u0",*PLACES]:
        q = vtl.shape(recipes["targets"][symbol]["pose"])
        q[vtl.names.index("VO")] = recipes["oral_velum"]
        tract[symbol] = q
        if symbol in PLACES:
            assert (min(vtl.tube(q)["areas_cm2"])<=.00010001)==(symbol=="t")
    glottis = {k:np.array([profile[n] for n in names]) for k,profile in profiles.items()}
    samples = lambda t:round(t*vtl.sr/1000)
    dur = {k:samples(v) for k,v in CFG["timing_ms"].items()}


def stimulus(p,seed,place,node,fraction):
    a,q = tract["a0"],tract[place]
    v = glottis["vowel"].copy()
    cmd = node.upper()
    h = fraction if node.islower() else 1.
    intensity = h if "V" in cmd else 0.
    g = (1-intensity)*glottis["voiceless"]+intensity*glottis["voiced"]
    end = tract[cmd[-1].lower()+"0"] if cmd[-1] in LAST else a
    lead = (1-h)*a+h*tract["i0"] if "E" in cmd else a
    for z in v,g:
        z[vtl.glottis_names.index("pressure")] = p["pressure"]
        z[vtl.glottis_names.index("f0")] = p["pitch"]
    mute = v.copy()
    mute[vtl.glottis_names.index("pressure")] = 0.
    closure = samples(p["closure"])
    stages = [(0,lead,mute),(dur["ramp"],lead,v),(dur["lead_a"],lead,v),(dur["close"],q,g),
              (closure,q,g),(dur["open"],end,g),(dur["return_larynx"],end,v),(samples(119),end,v)]
    signal = render(vtl,seed,stages)
    t = sum(s[0] for s in stages[:5])+dur["open"]//2
    assert len(signal)>=t+samples(140)
    return signal[t-samples(160):t+samples(140)]


def block(job):
    stage,i = job
    p = params(stage,i)
    return np.stack([[[stimulus(p,noise,place,node,.5 if i%2==0 else .9) for node in design(stage)]
                      for place in PLACES] for noise in p["noises"][:1 if stage=="train" else 2]])


def generate(stage):
    if stage=="test":
        check_lock()
    WORK.mkdir(exist_ok=True,parents=True)
    file = WORK/f"{stage}.npy"
    assert not file.exists()
    all_params = [params(s,i) for s,n in SIZES.items() for i in range(n)]
    assert len({a["pitch"] for a in all_params})==len(all_params)
    assert len({n for a in all_params for n in a["noises"]})==2*len(all_params)
    n = SIZES["test" if stage=="source" else stage]
    with ProcessPoolExecutor(8,initializer=initialize) as pool:
        x = []
        for j,item in enumerate(pool.map(block,[(stage,i) for i in range(n)])):
            x.append(item)
            if j%8==7:
                print(stage,j+1,n,flush=True)
    x = np.stack(x)
    assert x.shape==(n,1 if stage=="train" else 2,len(PLACES),len(design(stage)),14400)
    if stage=="test":
        np.testing.assert_array_equal(x[:,:,:,:1],np.load(WORK/"source.npy"))
    np.save(file,x)
    save_json(file.with_suffix(".json"),dict(nodes=design(stage),params=[params(stage,i) for i in range(n)],
              sha256=sha256(file),shape=x.shape))


def arrays(stage,key=None):
    f = WORK/(stage+("-"+key if key else "")+".npy")
    assert sha256(f)==read(f.with_suffix(".json"))["sha256"]
    return np.load(f)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        generate(arg)
