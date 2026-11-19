"""Recalculate development contrasts including the pre-atlas projected kernel."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from h4_band_contrasts import DEVELOPMENT, EDGES, OBS, band_powers, cached, combine, edges_for, lc_kernel, lc_panel, predict


def build_tables():
    panels=[]
    for run,folder in DEVELOPMENT:
        s,z=cached(run)
        panels.append(lc_panel(s,z,ROOT/"local-data"/folder))
    atlas=ROOT/"local-data/h4-atlas-development"
    s=json.loads((atlas/"run/results/states.json").read_bytes())
    with np.load(atlas/"features/embeddings.npz") as data:
        assert data["ids"].tolist()==[r["id"] for r in s]
        atlas_panel=lc_panel(s,data["z"],atlas/"wav")
    s,z=cached(OBS)
    b=band_powers(s,ROOT/"local-data/hubert-observer",EDGES)
    selected=json.loads((RUN/"results/lc_all.json").read_bytes())["best"]["config"]
    pre=dict(projection_ridge=.001, bandwidth=.15, mix=.3,penalty=.001)
    estimators=[
        ("tcy_u","TCY",(0,1,0),b[:,0]-b[:,1],predict(z,ROOT/"local-data/h4-band-contrasts/tcy_u.npz")),
        ("lc_projected_pre_atlas","LP+TCY",(1,1,0),b[:,2]-b[:,4],lc_kernel(combine(panels),z.astype(float),pre)[1]),
        ("lc_projected_atlas","LP+TCY",(1,1,0),b[:,2]-b[:,4],lc_kernel(combine([*panels,atlas_panel]),z.astype(float),selected)[1])]
    records,summary=[],[]
    for model,action,flags,y,p in estimators:
        src,dst=edges_for(s,flags)
        truth=y[dst]-y[src]
        estimated=p[dst]-p[src]
        cat=np.array([s[i]["category"] for i in src])
        for c in ("all","a","i","u"):
            mask=np.ones(len(cat),bool) if c=="all" else cat==c
            err=abs(estimated[mask]-truth[mask])
            summary.append(dict(model=model,action=action,category=c,n=mask.sum(),hits=(err<=.5).sum(),
                                p90=float(np.quantile(err,.9)),median_physical_db=float(np.median(abs(truth[mask])))))
        records.extend(dict(model=model,action=action,source=s[i]["id"],target=s[j]["id"],category=c,
                            physical_db=t,predicted_db=e,absolute_error_db=abs(t-e))
                       for i,j,c,t,e in zip(src,dst,cat,truth,estimated,strict=True))
    for filename,table in [("development_pairs.csv",records),("development_summary.csv",summary)]:
        with (RUN/"tables"/filename).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


if __name__=="__main__":
    build_tables()
