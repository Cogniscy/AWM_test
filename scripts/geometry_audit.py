"""Check all archived prefixes using CPU Torch, starting from cached SSL embeddings."""
import sys
import numpy as np
import torch
from geometry_panel import RUN, WORK, BLIND, base, save_json
from transition_rules import step
from geometry_fit import SIZES, NAMES, M, S, order


LORA = sys.argv[1:]==["lora"]
if LORA:
    from geometry_lora_panel import WORK, RUN, BLIND
    M,SIZES = 4,[90]


def merged(key,a):
    import torch.nn.functional as F
    meta = base.read_json(BLIND/f"{key}.json")
    with np.load(BLIND/f"{key}.npz") as pack:
        u,h = [torch.tensor(pack[k],dtype=torch.float64) for k in ("u","h")]
        result = []
        for i in range(S):
            modes = []
            for j in range(3):
                # Apply the two factors to one example batch at a time in double precision.
                change = (u@torch.tensor(a["a0"][i,j]).double())@torch.tensor(a["a1"][i,j]).double()
                y = h+change
                for m in range(meta["suffix_norms"]):
                    y = F.layer_norm(y,(y.shape[-1],),torch.tensor(pack[f"weight{m}"]).double(),
                                     torch.tensor(pack[f"bias{m}"]).double(),float(pack[f"eps{m}"]))
                modes.append(F.normalize(y.mean(1),dim=-1))
            result.append(torch.stack(modes))
        return torch.stack(result)


def main():
    torch.set_num_threads(2)
    lock = base.read_json(RUN/"freeze.json")
    cats = np.array(["aiu".index(b["category"]) for b in base.read_json(BLIND/"sources.json")["blocks"]])
    assert np.bincount(cats).tolist()==[96]*3
    assert len(set(order("dev")))==90
    n_values,max_diff = 0,0.
    for n in SIZES:
        archive = dict(np.load(RUN/f"fresh{n}.npz"))
        np.testing.assert_array_equal(cats,archive["category"])
        for j,key in enumerate(NAMES):
            def get(pack,k):
                return torch.tensor(pack[k],dtype=torch.float64)
            with np.load(BLIND/f"{key}.npz") as pack:
                np.testing.assert_array_equal(pack["ids"],np.arange(576))
                raw = get(pack,"z")
            with np.load(WORK/f"{key}_adapt.npz") as a:
                x = (raw-get(a,"mu"))@get(a,"w")
                if LORA:
                    features = (merged(key,a)-get(a,"mu"))@get(a,"w")
                else:
                    features = x+torch.tanh(x@get(a,"a0"))@get(a,"a1")
                z = torch.cat([x.expand(S,1,-1,-1),features],1).flatten(0,1)
            with np.load(WORK/f"{key}_{n}.npz") as f:
                p = [get(f,f"p{i}") for i in range(4)]
            c = torch.tensor(np.eye(3)[cats].repeat(2,axis=0)).expand(S*M,-1,-1)
            for name,paths in lock["paths"].items():
                for r,path in enumerate(paths):
                    current,total = z,0
                    for k,a in enumerate(path):
                        u = torch.tensor([min(a,0)/8,max(a,0)/12],dtype=torch.float64).expand(S*M,576,2)
                        update = step(p,current,c,u)
                        current = current+update[:,:,:32]
                        total = total+update[:,:,32]*100
                        recorded = archive[name][j,...,r,k].reshape(S*M,576)
                        n_values += recorded.size
                        max_diff = max(max_diff,float(np.max(np.abs(recorded-total.numpy()))))
    assert max_diff<.01
    print(n_values,max_diff)
    save_json(RUN/"audit.json",dict(prefix_predictions=n_values,max_abs_error_hz=max_diff))


if __name__=="__main__":
    main()
