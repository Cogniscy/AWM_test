"""Protocol 4. Render partial backgrounds and probes separately from held outcomes."""
import json
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from synthesize_h4_hubert_routes import render, reference_poses, stages_for, VocalTractLab
from phoneme_embeddings.audio import read_wav
from research_common import ROOT, sha256, save_json

WORK = ROOT/"local-data/h4-state-dynamics"
RUN = ROOT/"experiments/runs/2026-12-21_state-dynamics"
OLD = ROOT/"local-data/h4-hubert-routes"
CONFIG = ROOT/"configs/h4_hubert_routes_v1.json"
CFG = json.loads(CONFIG.read_bytes())
TARGETS = json.loads((ROOT/CFG["targets"]).read_bytes())
FAMILIES = ("iu","vz","tn")
ENCODERS = ("contentvec","speech_jepa","wavjepa")
CELLS = [(k,f) for k in ENCODERS for f in FAMILIES if k!="wavjepa" or f=="tn"]
ARCHIVES = dict(contentvec="h4-contentvec-routes-cuda/l0",
                speech_jepa="h4-speech-jepa-layers/speechjepa/l3",wavjepa="h4-wavjepa-routes/l12")
CAL = dict(contentvec="2026-11-21_h4-contentvec-continuous-routes/l0",
           speech_jepa="2026-11-29_h4-speech-jepa-layer-audit/speechjepa/l3",
           wavjepa="2026-11-21_h4-wavjepa-continuous-routes/l12")
SEED = 692123


def read(p):
    return json.loads(p.read_bytes())


def check_lock():
    p = RUN/"freeze.json"
    assert subprocess.check_output(["git","show","HEAD:"+p.relative_to(ROOT).as_posix()],cwd=ROOT)==p.read_bytes()
    for path,digest in read(p)["hashes"].items():
        assert sha256(ROOT/path)==digest,path


def poses(row):
    return [np.array(x["tract"]+x["glottis"]) for x in row["geom"]]


def init():
    global vtl, carrier
    vtl = VocalTractLab(ROOT/CFG["audio_model"])
    carrier = tuple(np.array([TARGETS["a0"][field][k] for k in names])
                    for names,field in [(vtl.names,"pose"),(vtl.glottis_names,"glottis")])


def setup():
    init()
    overlap, noises = set(),set()
    for split in ("train","cal","test"):
        rows = read(OLD/split/"states.json")
        overlap.update(tuple(v) for row in rows for v in poses(row))
        noises.update(r["noise"] for r in rows)
    held = set()
    for fi,f in enumerate(FAMILIES):
        rows = [r for r in read(OLD/"train/states.json") if r["family"]==f]
        assert len(rows)==36*5
        for i in range(36):
            r = {x["route"]:x for x in rows if x["basis"]==f"train-{f}-{i:03d}"}
            base,a,end = poses(r["AB"])
            b = poses(r["BA"])[1]
            np.testing.assert_allclose(a+b-base,end,atol=1e-10)
            if not i:
                da,db = a-base,b-base
                assert not np.any(da*db)
            np.testing.assert_allclose(a-base,da,atol=1e-10)
            np.testing.assert_allclose(b-base,db,atol=1e-10)
            save_json(WORK/"poses"/f"train-{f}-{i}.json",dict(q=base.tolist(),noises=[r["AB"]["noise"]]))
        save_json(WORK/"poses"/f"{f}.json",dict(a=da.tolist(),b=db.tolist()))
        spec = CFG["families"][f]
        rng = np.random.default_rng(SEED+fi*1000)
        for i in range(48):
            states,_ = reference_poses(vtl,TARGETS[spec["source"]],TARGETS[spec["target"]],
                                        spec,rng,CFG["perturbation_fraction"],f=="tn")
            q = np.concatenate(states["0"])
            for state,delta in zip(["0","A","B","AB"],[0,da,db,da+db]):
                actual = np.concatenate(states[state])
                np.testing.assert_allclose(q+delta,actual,atol=1e-10)
                assert tuple(actual) not in overlap|held
                held.add(tuple(actual))
            ids = [SEED+5000+fi*100+2*i+j for j in range(2)]
            assert noises.isdisjoint(ids)
            noises.update(ids)
            save_json(WORK/"poses"/f"held-{f}-{i}.json",dict(q=q.tolist(),noises=ids))
    vtl.close()


def location(stage,f,i):
    return WORK/stage/f"{f}-{i:03d}.npz"


def sample(job):
    stage,f,i = job
    path = location(*job)
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.with_suffix(".sha").exists():
        assert sha256(path)==path.with_suffix(".sha").read_text()
        return
    split = "train" if stage=="train" else "held"
    p = read(WORK/"poses"/f"{split}-{f}-{i}.json")
    q = np.array(p["q"])
    moves = read(WORK/"poses"/f"{f}.json")
    a,b = (np.array(moves[k]) for k in "ab")
    h = .5 if i%2==0 else .9
    rates = vtl.sr
    width = round(.14*rates)
    channels = {}
    def crop(w,center):
        start = round(center*rates)-width//2
        out = w[start:start+width]
        assert len(out)==width
        return out
    def add(key,signal):
        channels.setdefault(key,[]).append(signal)
    for noise in p["noises"]:
        initial = None
        def put(tag,first,second,short=False):
            nonlocal initial
            states = {str(k):(x[:vtl.tract_size],x[vtl.tract_size:])
                      for k,x in enumerate((q,q+first,q+first+second))}
            stages,starts = stages_for(vtl,states,carrier,'012',CFG["durations_s"])
            w = render(vtl,noise,stages[:-2] if short else stages)
            readout(tag,w,starts,short)
        def readout(tag,w,starts,short=False):
            nonlocal initial
            t0,t1,t2 = starts
            z = crop(w,t0+(-.012 if f=="tn" else .145))
            if initial is None:
                initial = z
                add("start",z)
            else:
                np.testing.assert_array_equal(initial,z)
            add(tag+"1",crop(w,t1+.145))
            if not short:
                add(tag+"2",crop(w,t2+.30))
        if stage=="train":
            for tag in ("AH","BH","HH","AB","BA"):
                name = f"train-{f}-{i:03d}-{noise}-{tag}"
                wav = OLD/"train"/(name+".wav")
                meta = TRAIN[name]
                assert sha256(wav)==meta["wav_sha256"]
                x = read_wav(wav)
                assert rates==x.sample_rate
                readout(tag,(x.samples[:,0]*32768).astype("<i2"),meta["starts"])
            put("VA",h*b,a)
            put("VB",h*a,b)
            put("HA",0,a)
            put("HB",0,b)
        if stage in ("train","source"):
            put("pA",.1*a,0,True)
            put("pB",.1*b,0,True)
            if stage=="source":
                put("HH",0,0,True)
        if stage=="target":
            for tag,u,v in [("AB",a,b),("BA",b,a),("AH",a,0),("BH",b,0),("HH",0,0),("HA",0,a)]:
                put(tag,u,v)
    np.savez(path,**channels)
    path.with_suffix(".sha").write_text(sha256(path))


def worker(stage):
    global TRAIN
    init()
    if stage=="train":
        TRAIN = {r["id"]:r for r in read(OLD/"train/states.json")}


def generate(stage):
    if stage=="target":
        check_lock()
    if stage=="train":
        setup()
    assert stage in ("train","source","target")
    (WORK/stage).mkdir(exist_ok=True,parents=True)
    jobs = [(stage,f,i) for i in range(36 if stage=="train" else 48) for f in FAMILIES]
    with ProcessPoolExecutor(7,initializer=worker,initargs=(stage,)) as pool:
        for i,_ in enumerate(pool.map(sample,jobs),1):
            if i%12==0:
                print(stage,i,len(jobs),flush=True)


if __name__=="__main__":
    for part in sys.argv[1:]:
        generate(part)
