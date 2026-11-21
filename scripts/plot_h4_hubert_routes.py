"""Display reference convergence and simultaneous operator bounds."""

import argparse
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure

LABELS = {"iu": "и → у", "vz": "в → з", "tn": "т → н", "pk": "п → к"}
COLORS = {"command":"#00776e", "no_action":"#a64d32", "family":"#785795", "donor":"#676d78"}


def plot(run):
    path = run / "tables"
    refs = read_rows(path / "held_reference.csv")
    decisions = read_rows(path / "held_decisions.csv")
    x = np.arange(len(LABELS))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for mode, offset, label, color in (("crop", -.16, "Изолированное окно", "#00776e"),
                                      ("context", .16, "Вся траектория", "#785795")):
        rows = {r["family"]:r for r in refs if r["mode"] == mode}
        height = [float(rows[key]["converges"])/float(rows[key]["n"]) for key in LABELS]
        axes[0].bar(x+offset, height, .30, label=label, color=color)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set(title="Сходимость эталонов", ylabel="Доля независимых основ")
    for ax, (metric, title, threshold) in zip(
            axes[1:], (("endpoint","Точность и сходимость", .75),("branch","Различение эффектов", .50)), strict=True):
        for j, key in enumerate(LABELS):
            subset = [r for r in decisions if r["metric"]==metric and r["family"]==key]
            if not any(r["qualified"]=="True" for r in subset):
                ax.axvspan(j-.47,j+.47,color=".91",zorder=0)
            for shift, (mode,color) in zip((-.26,-.08,.08,.26), COLORS.items(), strict=True):
                best = max((r for r in subset if r["input"]==mode),key=lambda r:float(r["rate"]))
                ax.vlines(j+shift,float(best["lower"]),float(best["upper"]), color=color, linewidth=1.3)
                ax.scatter(j+shift,float(best["rate"]),color=color,s=21,label=mode if j==0 else None,zorder=3)
        ax.axhline(threshold, color=".3", ls="--", lw=1)
        ax.set(title=title)
    axes[2].legend(frameon=False,fontsize=7,loc="upper left")
    for ax in axes:
        ax.set(xticks=x,xticklabels=list(LABELS.values()),ylim=(0,1.06))
        ax.grid(axis="y",alpha=.2)
    save_figure(fig, run / "figures/results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    plot(parser.parse_args().run)
