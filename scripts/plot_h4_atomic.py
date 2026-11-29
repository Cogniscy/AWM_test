"""Render the registered composition benchmark as reproducible vector graphics."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans"})
from matplotlib import pyplot as plt

METHODS = {
    "label": ("Гласная и команда","#82888a"),
    "acoustic": ("Акустика","#198283"),
    "acoustic_residual": ("Акустика + MLP","#06575d"),
    "articulation": ("Истинная исходная поза","#477154"),
    "acoustic_logic": ("Акустика + отклики","#bb794d"),
    "acoustic_logic_fallback": ("Отклик, если доступен","#824633"),
    "local_linear": ("Локальные наклоны","#c0a63b"),
    "local_quadratic": ("Наклоны и кривизна","#946b30"),
    "local_full": ("Со смешанной производной","#85361e"),
    "directed_linear": ("Направленные наклоны","#9d7555"),
    "directed_full": ("Направленные пробы с кривизной","#784323"),
    "contentvec": ("ContentVec L0","#7862ac"),
    "hubert": ("HuBERT-Soft","#4d68a3"),
    "acoustic_contentvec": ("Акустика + ContentVec","#523779"),
    "acoustic_hubert": ("Акустика + HuBERT","#35477e"),
}
ROUTES = {"seen_lower":"Знакомые дозы · TCY −4, LP +6",
          "held_lower":"Новые дозы · TCY −6, LP +9"}


def read(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, folder, name):
    folder.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({"svg.hashsalt":name}):
        fig.savefig(folder/f"{name}.svg",metadata={"Date":None})
    fig.savefig(folder/f"{name}.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def interval_plot(run, intervals):
    fig, axes = plt.subplots(1,2,figsize=(10.2,5.35),sharey=True)
    for ax,(route,title) in zip(axes,ROUTES.items(),strict=True):
        rows = {r["model"]:r for r in intervals if r["route"]==route and r["metric"]=="composition" and not r["control"]}
        available = max(int(r["n"]) for r in rows.values())
        for y,(model,(_,color)) in enumerate(METHODS.items()):
            r = rows.get(model)
            if not r or not r["value"]:
                ax.text(3,y,"н/д",ha="left",va="center",color="#627274",fontsize=9)
                continue
            p,lo,hi = (100*float(r[k]) for k in ("value","lower","upper"))
            ax.hlines(y,lo,hi,color=color,lw=2)
            ax.plot(p,y,marker="o",color=color,ms=5)
            suffix = "*" if int(r["n"])<available else ""
            ax.text(111,y,f"{p:.0f}%{suffix}",va="center",ha="right",fontsize=8,color=color)
        ax.axvline(75,color="#bd8c53",ls="--",lw=1)
        ax.set(xlim=(-3,114),xticks=[0,25,50,75,100],xlabel="Доля совместных попаданий, %",
               title=title,yticks=range(len(METHODS)),yticklabels=[m[0] for m in METHODS.values()])
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="y",color="#e7eeed")
        ax.tick_params(axis="y",length=0)
    axes[0].set_ylim(len(METHODS)-.5,-.5)
    fig.suptitle("Композиция в двух порядках на новых артикуляциях",fontsize=15,fontweight="bold",color="#173737",x=.29,ha="left")
    fig.text(.29,.05,"Оба конца в допуске и сходятся · интервалы одновременные · * подмножество доступных проб",
             fontsize=8.8,color="#536565")
    fig.subplots_adjust(left=.29,right=.99,top=.83,bottom=.18,wspace=.10)
    save(fig,run/"figures","h4_atomic_composition")


def error_plot(run, errors):
    chosen = ("acoustic","acoustic_logic","contentvec","hubert","directed_linear","local_full")
    fig, axes = plt.subplots(1,2,figsize=(8.9,3.6),sharey=True,layout="constrained")
    for ax,metric,title in zip(axes,("endpoint_mae","step2_mae"),
                              ("Средняя ошибка двух концов","Ошибка второго шага"),strict=True):
        for name in chosen:
            label,color = METHODS[name]
            rows = [r for r in errors if r["route"]=="held_lower" and r["model"]==name]
            if not rows:
                continue
            keys = [metric]
            if metric=="step2_mae" and name in ("acoustic","acoustic_logic","contentvec","hubert"):
                keys.append("true_mid_step2_mae")
            for k in keys:
                ary = np.sort([float(r[k]) for r in rows if r[k]])
                rates = 100*np.arange(1,len(ary)+1)/len(ary)
                ax.step(ary,rates,where="post",color=color,lw=1.4,
                        ls="-" if k==metric else "--",label=label if k==metric else None)
        ax.axvline(15,color="#a89271",lw=1,alpha=.9)
        ax.grid(alpha=.18)
        ax.set(title=title,xlabel="Абсолютная ошибка, Гц",xlim=(0,125),ylim=(0,102))
    axes[0].set_ylabel("Накопленная доля основ, %")
    axes[0].legend(fontsize=7.2,frameon=False,loc="lower right")
    axes[1].text(.96,.08,"Штрих · истинное\nпромежуточное состояние",transform=axes[1].transAxes,
                 ha="right",fontsize=8,color="#536565")
    save(fig,run/"figures","h4_atomic_rollout_errors")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    root=cli.parse_args().run
    interval_plot(root,read(root/"tables/intervals.csv"))
    error_plot(root,read(root/"tables/errors_hz.csv"))
