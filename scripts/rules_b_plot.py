"""Plot fixed comparisons from public tables without any model installations."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUN = Path(__file__).resolve().parents[1]/"experiments/runs/2026-12-21_rules-transfer"
NAMES = dict(acoustic="Акустика",contentvec="ContentVec L0",hubert="HuBERT-Soft",
             mfcc="MFCC",cpc="CPC conv",wavlm="WavLM L0",mms="MMS L0",
             speech_jepa="Speech-JEPA L3",wavjepa="WavJEPA L12")
PALETTE = dict(A="#50677d",D="#bc611e",E="#007465",G="#935584")
LABELS = dict(A="A   Без правил",D="D   Перестановка",E="E   Три правила",G="G   Подбор L2")


def values(data,route,mode,field):
    return np.array([float(data[route,k,mode][field]) for k in NAMES])


def export(fig,name):
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ["pdf","svg"]:
        fig.savefig(RUN/"figures"/f"{name}.{ext}",bbox_inches="tight")
    plt.close(fig)


def plot():
    plt.rcParams.update({"svg.hashsalt":"rules-b","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False})
    with (RUN/"tables/summary.csv").open(encoding="utf-8") as file:
        data = {(r["route"],r["input"],r["mode"]):r for r in csv.DictReader(file)}
    fig,axes = plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    y = np.arange(len(NAMES))
    for ax,field,title in zip(axes,["joint","mae"],["Точность композиции, %","Ошибка конечного сдвига, Гц"]):
        a,e,g = [values(data,"held",m,field) for m in "AEG"]
        ax.hlines(y,np.minimum(a,e),np.maximum(a,e),lw=2,color="#b8c5cb",zorder=1)
        for m,x,mark in zip("AGE",[a,g,e],["o","|","D"]):
            ax.scatter(x,y,label=LABELS[m],marker=mark,color=PALETTE[m],s=155 if m=="G" else 45,zorder=3)
        ax.set_yticks(y,list(NAMES.values()))
        ax.tick_params(axis="y",length=0,pad=8)
        ax.set_title(title,pad=10,weight="bold",fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e2eceb")
        ax.margins(x=.1)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.08,1,1))
    export(fig,"rules_b_inputs")
    fig,axes = plt.subplots(1,3,figsize=(11,3.8))
    for ax,routes,ticks,field,title in zip(axes,[["seen","held","outside"]]+[["two_common","three","four"]]*2,
             [["−4, +6","−6, +9","−10, +14"]]+[["2 шага","3 шага","4 шага"]]*2,
             ["joint","joint","mae"],["Два шага, %","Общая цель, %","Ошибка конца, Гц"]):
        for m,marker,sty in zip("ADEG","osD^",["-","--","-",":"]):
            ys = [values(data,r,m,field).mean() for r in routes]
            ax.plot(ticks,ys,label=LABELS[m],color=PALETTE[m],marker=marker,ls=sty,lw=2)
        ax.set_title(title,weight="bold",fontsize=12)
        ax.grid(axis="y",color="#dce6e6")
        ax.margins(x=.13,y=.12)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    export(fig,"rules_b_transfer")


if __name__=="__main__":
    plot()
