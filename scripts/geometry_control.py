"""Perturb step labels and re-fit one model to check G6 isolation."""
import numpy as np
import torch
from geometry_fit import fit,load,WORK,RUN,save_json


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    raw,t = load("train","contentvec")
    t["y"] = -t["y"]
    params,*_ = fit(raw,t,False)
    with np.load(WORK/"contentvec_adapt.npz") as original:
        drift = np.max([np.abs(v.cpu().numpy()-original[f"a{i}"]).max((0,2,3))
                        for i,v in enumerate(params)],axis=0)
    print(drift)
    assert drift[-1]<1e-6 and np.min(drift[:-1])>.001
    save_json(RUN/"label_control.json",dict(input="contentvec",change="reverse F2 shift sign",
              max_parameter_difference_G1_to_G6=drift.tolist()))


if __name__=="__main__":
    main()
