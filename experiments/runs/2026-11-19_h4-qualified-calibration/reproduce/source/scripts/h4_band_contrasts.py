"""Freeze state-only readouts for two previously specified acoustic observables."""
import argparse
import json
from pathlib import Path

import numpy as np

from hubert_hidden_observer import OLD, OBS, REP, band_powers, cached, edges_for
from research_common import ROOT, save_json, sha256

EDGES = [100, 300, 600, 1000, 1600, 2400, 3400, 5000]
DEVELOPMENT = ((OLD, "vtl-signed-tcy-validation"), (REP, "vtl-tcy-replication"))


def squared_distance(x, y):
    return np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1) - 2*x@y.T, 0)


def predict(z, weights_path):
    """Predict an acoustic observable from states without source/target/action labels."""
    with np.load(weights_path) as state:
        x = np.asarray(z, dtype=np.float64)
        distance = squared_distance(x, state["train"])
        if "projection" in state:
            projected = squared_distance(x@state["projection"], state["train"]@state["projection"])
            distance = state["mix"]*distance/state["raw_scale"] + (1-state["mix"])*projected/state["projected_scale"]
        return state["origin"] + np.exp(-distance / state["bandwidth"]) @ state["weight"]


def freeze_tcy(output):
    training, values, training_ids = [], [], []
    for run, audio in DEVELOPMENT:
        states, z = cached(run)
        y = band_powers(states, ROOT/"local-data"/audio, EDGES)
        training.append(z.astype(np.float64))
        values.append(y[:, 0] - y[:, 1])
        training_ids.extend(s["id"] for s in states)
    x, y = np.concatenate(training), np.concatenate(values)
    distance = squared_distance(x, x)
    bandwidth = .6 * np.median(distance)
    penalty = .0001
    kernel = np.exp(-distance/bandwidth)
    weight = np.linalg.solve(kernel+penalty*np.eye(len(x)), y-y.mean())
    output.mkdir(parents=True, exist_ok=True)
    path = output/"tcy_u.npz"
    np.savez(path, train=x, weight=weight, bandwidth=bandwidth, origin=y.mean())
    states, z = cached(OBS)
    power = band_powers(states, ROOT/"local-data/hubert-observer", EDGES)
    truth = power[:, 0] - power[:, 1]
    estimate = predict(z, path)
    src, dst = edges_for(states,(0,1,0))
    actual = truth[dst]-truth[src]
    error = abs(estimate[dst]-estimate[src]-actual)
    mask = np.array([states[i]["category"]=="u" for i in src])
    save_json(output/"tcy_u.json", dict(weights_sha256=sha256(path), bandwidth=float(bandwidth),
              penalty=penalty, base_panels=[r.name for r,_ in DEVELOPMENT], state_count=len(training_ids),
              development_panel=OBS.name, development_pairs_all=len(src), development_pairs_u=int(mask.sum()),
              development_p90_all=float(np.quantile(error,.9)), development_p90_u=float(np.quantile(error[mask],.9)),
              development_hits_u=int(sum(error[mask]<=.5)), development_median_effect_u=float(np.median(abs(actual[mask]))),
              observable="10 log10(P_100_300/P_300_600)", threshold_db=.5))


def lc_panel(states, z, audio):
    powers = band_powers(states, audio, EDGES)
    y = powers[:, 2]-powers[:, 4]
    return states, z.astype(np.float64), y


def combine(panels):
    joined = [s for states,_,_ in panels for s in states]
    assert len(joined) == len({s["id"] for s in joined})
    return joined, np.concatenate([z for _,z,_ in panels]), np.concatenate([v for _,_,v in panels])


def lc_kernel(train_panel, query, config):
    """A kernel on z and a 1-D train-only estimate of the physical band ratio."""
    states, x, y = train_panel
    xn = x-x.mean(0)
    projected_y = ((y-y.mean())/y.std())[:,None]
    projection=np.linalg.solve(xn.T@xn+config["projection_ridge"]*np.eye(x.shape[1]),xn.T@projected_y)
    lo,hi=edges_for(states,(1,1,0))
    train_idx=np.r_[lo,hi]
    train=x[train_idx]
    raw_scale=float(np.median(squared_distance(x,x)))
    projected_scale=float(np.median(squared_distance(x@projection,x@projection)))
    mix=config["mix"]
    a=train@projection
    d=mix*squared_distance(train,train)/raw_scale+(1-mix)*squared_distance(a,a)/projected_scale
    k=np.exp(-d/config["bandwidth"])
    n=len(lo)
    gram=k[:n,:n]+k[n:,n:]-k[n:,:n]-k[:n,n:]
    penalty=config["penalty"]
    weights=np.linalg.solve(gram+penalty*np.eye(n),y[hi]-y[lo])
    params=dict(train=train, weight=np.r_[-weights,weights], bandwidth=config["bandwidth"],
                projection=projection,raw_scale=raw_scale,projected_scale=projected_scale,
                mix=mix,origin=0.)
    test_d=mix*squared_distance(query,train)/raw_scale+(1-mix)*squared_distance(query@projection,a)/projected_scale
    pred=np.exp(-test_d/config["bandwidth"]) @ params["weight"]
    return params,pred


def freeze_lc(output):
    panels=[]
    for run,audio in DEVELOPMENT:
        states,z=cached(run)
        panels.append(lc_panel(states,z,ROOT/"local-data"/audio))
    folder=ROOT/"local-data/h4-atlas-development"
    states=json.loads((folder/"run/results/states.json").read_bytes())
    arrays=folder/"features/embeddings.npz"
    with np.load(arrays) as data:
        assert data["ids"].tolist()==[s["id"] for s in states]
        panels.append(lc_panel(states,data["z"],folder/"wav"))
    states,z=cached(OBS)
    dev=lc_panel(states,z,ROOT/"local-data/hubert-observer")
    lo,hi=edges_for(states,(1,1,0))
    y=dev[2]
    actual=y[hi]-y[lo]
    categories=np.array([states[i]["category"] for i in lo])
    train=combine(panels)
    grid=[]
    for projection_ridge in (.001,.1):
        for mix in (.1,.3,.6):
            for bandwidth,penalty in ((.15,.001),(.6,.0001)):
                config=dict(projection_ridge=projection_ridge,mix=mix,bandwidth=bandwidth,penalty=penalty)
                _,est=lc_kernel(train,dev[1],config)
                err=abs(est[hi]-est[lo]-actual)
                grid.append(dict(config=config,p90_all=float(np.quantile(err,.9)),hits_all=int(sum(err<=.5)),
                                 p90_by_vowel={c:float(np.quantile(err[categories==c],.9)) for c in "aiu"}))
    best=min(grid,key=lambda r:r["p90_all"])
    full=combine([*panels,dev])
    params,_=lc_kernel(full,dev[1][:1],best["config"])
    output.mkdir(parents=True,exist_ok=True)
    path=output/"lc_all.npz"
    np.savez(path,**params)
    save_json(output/"lc_all.json",dict(weights_sha256=sha256(path),best=best,selection_grid=grid,
              atlas_embeddings_sha256=sha256(arrays),development_bases=54,development_pairs_all=len(hi),
              development_median_effect={c:float(np.median(abs(actual[categories==c]))) for c in "aiu"},
              fit_panels=[r.name for r,_ in DEVELOPMENT]+["h4-atlas-development",OBS.name],fitted_states=len(full[0]),
              refit_on_development=True,observable="10 log10(P_600_1000/P_1600_2400)",threshold_db=.5))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["tcy","lc"])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    (freeze_tcy if args.stage=="tcy" else freeze_lc)(args.output)
