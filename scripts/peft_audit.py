"""Independently replay new heads using NumPy and explicitly merged low-rank matrices."""
import numpy as np
from peft_panel import RUN, WORK, base, BLIND, sha256, save_json


def audit():
    lock = base.read_json(RUN/"freeze.json")
    archive = dict(np.load(RUN/"fresh.npz"))
    labels = np.eye(3)[["aiu".index(r["category"]) for r in
                        base.read_json(BLIND/"sources.json")["records"]]].repeat(2,axis=0)
    assert np.array_equal(labels[::2].argmax(1),archive["category"])
    results = {}
    for model,key in enumerate(lock["inputs"]):
        a = dict(np.load(WORK/f"{key}_joint.npz"))
        b = dict(np.load(WORK/f"{key}_fresh.npz"))
        cache = dict(np.load(BLIND/f"{key}.npz"))
        origin = (cache["z"]-a["mu"])@a["w"]
        count = 0
        largest = 0.
        for seed in range(5):
            for mode in range(7):
                if mode in [0,1]:
                    z = origin
                elif mode in [2,3,6]:
                    j = [2,3,6].index(mode)
                    z = origin+np.tanh(origin@a["a0"][seed,j])@a["a1"][seed,j]
                else:
                    matrix = a["l0"][seed,mode-4]@a["l1"][seed,mode-4]
                    h = cache["h"]+cache["u"]@matrix
                    for j in range(2):
                        if f"eps{j}" in cache:
                            y = h-h.mean(-1,keepdims=True)
                            h = y/np.sqrt((y*y).mean(-1,keepdims=True)+cache[f"eps{j}"])
                            h = h*cache[f"weight{j}"]+cache[f"bias{j}"]
                    z = h.mean(1)
                    z = (z/np.linalg.norm(z,axis=1,keepdims=True)-a["mu"])@a["w"]
                w,bias,v,t = [b[f"p{j}"][seed*7+mode].astype(float) for j in range(4)]
                for order in range(2):
                    state = z.copy()
                    shift = 0
                    for step,amount in enumerate(lock["paths"]["held"][order]):
                        axis = int(amount>0)
                        q = amount/(12 if axis else 8)
                        u = np.zeros((len(z),2))
                        u[:,axis] = q
                        pred = np.tanh(np.c_[state,labels,u,abs(u)]@w+bias)@v+t
                        effect = pred[:,axis*33:axis*33+33]*q
                        state = state+effect[:,:32]
                        shift = shift+100*effect[:,32]
                        saved = archive["held"][model,seed,mode,:,:,order,step].flatten()
                        largest = max(largest,float(abs(saved-shift).max()))
                        count += len(saved)
        assert largest<.02,(key,largest)
        print(key,largest,count,flush=True)
        results[key] = dict(max_delta_hz=largest,values=count)
    save_json(RUN/"audit.json",results)


if __name__=="__main__":
    audit()
