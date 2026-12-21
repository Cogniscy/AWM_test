"""Plot transfer contrasts from the archived tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN = Path(__file__).resolve().parents[1]/"experiments/runs/2026-12-21_peft-transfer"
COLORS = ["#18736c","#475f90","#ba5628"]
LABELS = ["Правила, адаптер","Правила, LoRA","Отклик, адаптер"]
INPUTS = dict(contentvec="ContentVec L0",hubert="HuBERT-Soft",wavlm="WavLM L1",
              speech_jepa="Speech-JEPA L3",wavjepa="WavJEPA L12")
PAIRS = [(3,2),(5,4),(6,2)]


def load(name):
    with (RUN/"tables"/f"{name}.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def export(fig,name):
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ["pdf","svg"]:
        fig.savefig(RUN/"figures"/f"{name}.{ext}",bbox_inches="tight")
    plt.close(fig)


def plot():
    plt.rcParams.update({"svg.hashsalt":"peft-jd2","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False})
    bounds = {(r["contrast"],r["metric"]):r for r in load("primary")}
    agg = {(r["phase"],r["mode"]):r for r in load("aggregate") if r["route"]=="held"}
    fig,axes = plt.subplots(1,2,figsize=(10,3.8),sharey=True)
    for ax,key,title,sign in zip(axes,["joint","mae"],["Прирост точности, п. п.","Снижение ошибки, Гц"],[1,-1]):
        ax.axvline(0,color="#7a8691",lw=1,ls="--")
        for i,(l,r) in enumerate(PAIRS):
            row = bounds[f"P{l}-P{r}",key]
            lo,hi,x = [float(row[k]) for k in ("lower","upper","gain")]
            before = sign*(float(agg["joint",f"P{l}"][key])-float(agg["joint",f"P{r}"][key]))
            ax.scatter(before,i-.15,marker="o",s=50,edgecolor="#546679",facecolor="white",lw=1.6,
                       label="Первый оператор" if i==0 else None,zorder=3)
            ax.errorbar(x,i+.15,xerr=[[x-lo],[hi-x]],fmt="D",lw=2,capsize=4,color="#007366",
                        label="Новый оператор без правил" if i==0 else None,zorder=3)
        ax.set_title(title,fontsize=12,weight="bold",pad=10)
        ax.set_yticks(range(3),[f"{a}   P{l}−P{r}" for a,(l,r) in zip(LABELS,PAIRS)])
        ax.tick_params(axis="y",length=0,pad=8)
        ax.grid(axis="x",color="#e2eceb")
        ax.margins(x=.12,y=.15)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.10,1,1))
    export(fig,"peft_transfer")
    by_input = {(r["input"],r["mode"]):r for r in load("by_input")
                if r["route"]=="held" and r["phase"]=="fresh"}
    fig,axes = plt.subplots(1,2,figsize=(10,4.7),sharey=True)
    for ax,key,title,sign in zip(axes,["joint","mae"],["Прирост точности, п. п.","Снижение ошибки, Гц"],[1,-1]):
        ax.axvline(0,color="#697d8b",lw=1)
        for i,(l,r) in enumerate(PAIRS):
            x = [sign*(float(by_input[k,f"P{l}"][key])-float(by_input[k,f"P{r}"][key])) for k in INPUTS]
            ax.barh(np.arange(len(INPUTS))+(i-1)*.23,x,height=.19,color=COLORS[i],label=LABELS[i])
        ax.set_title(title,fontsize=12,weight="bold")
        ax.set_yticks(np.arange(len(INPUTS)),list(INPUTS.values()))
        ax.tick_params(axis="y",length=0,pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e2eceb")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.08,1,1))
    export(fig,"peft_inputs")


if __name__=="__main__":
    plot()
