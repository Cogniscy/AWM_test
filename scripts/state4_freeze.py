"""Prospective paired forecasts. No test endpoint data are consumed here."""
import csv
import numpy as np
import torch
from state4_panel import (CELLS, WORK, ROOT, RUN, ARCHIVES, CAL, CONFIG, CFG, OLD, read, save_json, sha256)
from state4_fit import (M,S,DIM,MODES,TRAINED,SEEDS,PHYSICAL,NO_AUDIO,arr,step,
                        gates,vectors,inputs)
from research_common import utc_now


def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


class Forecast:
    def __init__(self,key,f):
        t = dict(np.load(WORK/f"model-{key}-{f}.npz"))
        self.p = [arr(t[k]) for k in ("w","b","u")]
        self.g = gates()
        src = vectors("source",key,f)
        train = vectors("train",key,f)
        q,moves,r = inputs(src,f,t,False)
        self.q,self.moves,self.r = q.repeat(2,axis=0),moves,r.reshape(96,-1)
        self.initial = src["start"].reshape(96,-1)
        self.avg,self.add,self.terminal = [],[],[]
        for i,k in enumerate("AB"):
            to = np.concatenate([train[k+"H1"],train["H"+k+"2"]])
            start = np.concatenate([train["start"],train["HH1"]])
            self.avg.append(norm(to.mean((0,1))))
            self.add.append((to-start).mean((0,1)))
            self.terminal.append(norm(train["BA"[i]+k+"2"].mean((0,1))))

    @torch.no_grad()
    def apply(self,z,cmd,prior=None,donor=False):
        # z includes an axis for every independent predictor. Control means carry no test information.
        n = len(self.initial)
        x = z[:M].copy()
        q = self.q if prior is None else self.q+self.moves[prior]
        if donor:
            q = np.roll(q,2,axis=0)
        extra = np.zeros((M,S,n,60),dtype=np.float32)
        for k in PHYSICAL:
            extra[TRAINED.index(k),:,:,:28] = q
        for k in NO_AUDIO:
            x[TRAINED.index(k)] = 0
        extra[TRAINED.index("D3"),:,:,28:] = np.roll(self.r,2,axis=0) if donor else self.r
        action = np.broadcast_to(np.eye(2,dtype=np.float32)[cmd],(*x.shape[:-1],2))
        features = arr(np.concatenate([x,extra,action],-1)).flatten(0,1)
        answer = step(self.p,features,self.g).cpu().numpy().reshape(x.shape)
        full = np.empty_like(z)
        full[:M] = answer
        full[M] = self.avg[cmd]
        full[M+1] = norm(z[M+1]+self.add[cmd])
        full[M+2] = self.avg[cmd] if prior is None else self.terminal[cmd]
        return full

    def broadcast(self,z):
        return np.broadcast_to(z.reshape(96,DIM),(len(MODES),S,96,DIM))

    def predict(self,donor=False):
        x = self.broadcast(np.roll(self.initial,2,axis=0) if donor else self.initial)
        a,b = [self.apply(x,i,donor=donor) for i in range(2)]
        out = np.stack([a,b,self.apply(a,1,0,donor),self.apply(b,0,1,donor)],3)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(np.linalg.norm(out,axis=-1),1,atol=2e-5)
        return out.reshape(len(MODES),S,48,2,4,DIM)


def calibration(key,f):
    file = RUN.parent/CAL[key]/"tables/calibration.csv"
    with file.open(encoding="utf-8") as stream:
        row, = [r for r in csv.DictReader(stream) if r["family"]==f and r["mode"]=="crop"]
    assert row["endpoint_qualified"]=="True"
    return file,float(row["tau"])


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    assert not (RUN/"freeze.json").exists() and not (WORK/"target").exists()
    files = [CONFIG,ROOT/CFG["targets"],ROOT/CFG["audio_model"]/"JD2.speaker",
             ROOT/CFG["audio_model"]/"VocalTractLabApi.dll",OLD/"train/states.json"]
    files += [ROOT/"scripts"/(s+".py") for s in ("state4_panel","state4_encode","state4_fit",
             "state4_freeze","peft_extract","synthesize_h4_hubert_routes","encode_h4_wavjepa_routes",
             "encode_h4_speech_jepa_routes")]
    files += [ROOT/"src/phoneme_embeddings/vtl.py",ROOT/"local-data/h4-contentvec-route-export-v2/crop.pt"]
    thresholds = {}
    for key,f in CELLS:
        config = ROOT/f"configs/h4_{key}_routes_v1.json"
        files += [config,ROOT/read(config)["checkpoint"],ROOT/"local-data"/ARCHIVES[key]/"train/vectors.npz"]
        cal,tau = calibration(key,f)
        files.append(cal)
        thresholds[key+"-"+f] = tau
        model = Forecast(key,f)
        result = model.predict()
        donor = model.predict(True)
        np.testing.assert_allclose(donor,np.roll(result,1,axis=2),atol=1e-5)
        np.savez(WORK/f"pred-{key}-{f}.npz",pred=result,donor=donor)
        print(key,f,tau,flush=True)
    files.extend(f for f in WORK.rglob("*") if f.is_file() and f.suffix!=".sha")
    save_json(RUN/"freeze.json",dict(utc=utc_now(),cells=CELLS,seeds=SEEDS,modes=MODES,
        thresholds=thresholds,hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in sorted(set(files))}))


if __name__=="__main__":
    main()
