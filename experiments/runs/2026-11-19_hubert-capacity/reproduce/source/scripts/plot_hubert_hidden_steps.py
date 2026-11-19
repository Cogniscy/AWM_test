"""Visualize latent rollout errors and capacity on the same validation pairs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure


ROUTES = ("LP","TCY","LP-TCY","TCY-LP")


def pilot(run):
    rows = read_rows(run/"tables/errors.csv")
    fig, axes = plt.subplots(1,2,figsize=(9,3.4),sharey=True)
    for ax,route in zip(axes,("TCY","LP-TCY")):
        for key,label in (("native","Правильные действия"),("identity","Исходное состояние"),
                          ("wrong_action","Замена команды"),("substitution","Подмена основы")):
            e = sorted(1e4*float(r["mse"]) for r in rows if r["route"]==route and r["input"]==key)
            ax.step(e,np.arange(1,len(e)+1)/len(e),where="post",label=label)
        ax.set(title=route.replace("-"," → "),xlabel="MSE × 10⁴",xlim=(0,None))
    axes[0].set_ylabel("Доля контрастов")
    axes[1].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    save_figure(fig,run/"figures/rollout_errors")


def heatmap(run):
    rows=[r for r in read_rows(run/"tables/metrics.csv") if r["input"]=="native"]
    modes=("no_action","fixed","variable")
    widths=sorted({int(r["width"]) for r in rows})
    counts={int(r["width"]):int(r["parameters"]) for r in rows}
    fig,axes=plt.subplots(2,2,figsize=(9.5,6.5),layout="constrained")
    panels,table=[],[]
    for route in ROUTES:
        means=np.empty((len(modes),len(widths)))
        std=np.empty_like(means)
        for i,mode in enumerate(modes):
            for j,width in enumerate(widths):
                cell=[float(r["mse"]) for r in rows if (r["route"],r["mode"],int(r["width"]))==(route,mode,width)]
                assert len(cell)==3
                m,s=np.mean(cell),np.std(cell,ddof=1)
                means[i,j],std[i,j]=m*1e4,s*1e4
                table.append(dict(route=route,mode=mode,width=width,parameters=counts[width],seeds=len(cell),
                                  mean_mse=m,sd_mse=s))
        panels.append((means,std))
    low=min(m.min() for m,s in panels)
    high=max(m.max() for m,s in panels)
    for ax,route,(means,std) in zip(axes.flat,ROUTES,panels):
        im=ax.imshow(means,cmap="viridis_r",vmin=low,vmax=high,aspect="auto")
        ax.set_title(route.replace("-"," → "))
        ax.set_xticks(range(len(widths)),[f"{w} / {counts[w]:,}".replace(","," ") for w in widths],fontsize=8)
        ax.set_yticks(range(3),["Без действий","Один порядок","Разные порядки"],fontsize=8)
        for (i,j),v in np.ndenumerate(means):
            ax.text(j,i,f"{v:.2f}\n±{std[i,j]:.2f}",ha="center",va="center",fontsize=9,
                    color="white" if v>(low+.52*(high-low)) else "black")
    for ax in axes[1]:
        ax.set_xlabel("Ширина / число параметров")
    fig.colorbar(im,ax=axes,label="MSE × 10⁴")
    save_figure(fig,run/"figures/capacity_heatmap")
    with (run/"tables/heatmap.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    # Compare the same physical bases after averaging their two paired noises.
    pilot_rows=read_rows(run.parent/"2026-11-19_hubert-rollout/tables/errors.csv")
    identity={(r["route"],r["source"],r["target"]):float(r["mse"]) for r in pilot_rows if r["input"]=="identity"}
    grouped=defaultdict(lambda:defaultdict(list))
    for r in read_rows(run/"tables/errors.csv"):
        key=(r["width"],r["mode"],r["seed"],r["route"])
        base=r["source"].rsplit("-",2)[0]
        grouped[key][base].append(float(r["mse"])-identity[r["route"],r["source"],r["target"]])
    with (run/"tables/bases_vs_identity.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["width","mode","seed","route","improved_bases","base_count","mean_delta_mse"])
        for key,base_errors in grouped.items():
            assert len(base_errors)==54 and all(len(v)==2 for v in base_errors.values())
            mean_errors=np.array([np.mean(v) for v in base_errors.values()])
            writer.writerow([*key,int(sum(mean_errors<0)),len(mean_errors),float(mean_errors.mean())])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["rollout","capacity"])
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    (pilot if args.stage=="rollout" else heatmap)(args.run)
