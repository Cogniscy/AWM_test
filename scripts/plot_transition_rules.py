"""Plot T4 from the saved aggregate tables, no checkpoint dependency."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
run = root/"experiments/runs/2026-12-21_transition-rules"
def records(name):
    with (run/"tables"/name).open(encoding="utf-8") as file:
        return [r for r in csv.DictReader(file) if r["route"]=="held"]

rows = records("summary.csv")
gains = records("comparisons.csv")
fig, axes = plt.subplots(1,3,figsize=(10,3.55),sharey=True)
colors = ["#4c6375","#c36628","#007564"]
plt.rcParams["svg.hashsalt"] = "rulepilot"
for ax,name,title in zip(axes,["acoustic","contentvec","hubert"],["Акустика","ContentVec L0","HuBERT-Soft"]):
    for mode,c,marker,style in zip("ADE",colors,"os^",["-","--","-"]):
        xy = [(int(r["blocks"]),float(r["joint"])) for r in rows if r["mode"]==mode and r["input"]==name]
        ax.plot(*zip(*xy),color=c,marker=marker,ls=style,lw=1.9,ms=5)
    gain = next(r for r in gains if r["input"]==name and r["blocks"]=="216" and r["contrast"]=="E-A")
    caption = "+{:.1f} п. п.  [{:.1f}–{:.1f}]".format(*(float(gain[k]) for k in ("gain","lower","upper")))
    ax.text(.04,.94,caption.replace(".",",").replace("п,","п."),transform=ax.transAxes,
            va="top",color=colors[-1],weight="bold",fontsize=10)
    ax.set(ylim=(0,80),xticks=[21,54,108,216],xlabel="Обучающие блоки")
    ax.set_title(title,weight="bold",fontsize=12)
    ax.grid(axis="y",color="#dce6e6")
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Точность композиции, %")
fig.legend(axes[0].lines,["A   Без правил","D   Перестановка","E   Три правила"],loc="lower center",ncol=3,frameon=False)
fig.tight_layout(rect=(0,.085,1,1))
(run/"figures").mkdir(exist_ok=True)
for ext in ["pdf","svg"]:
    fig.savefig(run/"figures"/("transition_rules."+ext),bbox_inches="tight")

