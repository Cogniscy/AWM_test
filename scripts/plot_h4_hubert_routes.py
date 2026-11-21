"""Display reference convergence and simultaneous operator bounds."""

import argparse
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure

LABELS = {"iu": "и → у", "vz": "в → з", "tn": "т → н", "pk": "п → к"}
COLORS = {"command":"#00776e", "no_action":"#a64d32", "family":"#785795", "donor":"#676d78"}
CONTROL_LABELS = {"command": "Команда и основа", "no_action": "Без команды",
                  "family": "Среднее семьи", "donor": "Подмена основы"}


def plot(run, unobservable=(), results_output=None, additive=None):
    path = run / "tables"
    refs = read_rows(path / "held_reference.csv")
    endpoints = [r for r in read_rows(path / "held_decisions.csv") if r["metric"] == "endpoint"]
    effects = read_rows(path / "timing_matched_effects.csv")
    control = {(r["family"],r["metric"]):r for r in read_rows(additive)} if additive else {}
    x = np.arange(len(LABELS))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.05), layout="constrained")
    for mode, offset, label, color in (("crop", -.16, "Изолированное окно", "#00776e"),
                                      ("context", .16, "Вся траектория", "#785795")):
        rows = {r["family"]:r for r in refs if r["mode"] == mode}
        height = [float(rows[key]["converges"])/float(rows[key]["n"]) for key in LABELS]
        axes[0].bar(x+offset, height, .30, label=label, color=color)
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12))
    axes[0].set(title="Сходимость эталонов", ylabel="Доля независимых основ")
    axes[0].axhline(.75, color=".3", ls="--", lw=1)
    for ax, (data, title, threshold, metric) in zip(
            axes[1:], ((endpoints,"Точность и сходимость", .75,"endpoint"),
                       (effects,"Реакция на A", .50,"effect")), strict=True):
        for j, key in enumerate(LABELS):
            if ax is axes[2] and key in unobservable:
                ax.axvspan(j-.47, j+.47, color=".91", zorder=0)
                continue
            subset = [r for r in data if r["family"]==key]
            if not any(r["qualified"]=="True" for r in subset):
                ax.axvspan(j-.47,j+.47,color=".91",zorder=0)
            shifts = (-.30,-.15,0.,.15) if control else (-.26,-.08,.08,.26)
            for shift, (mode,color) in zip(shifts, COLORS.items(), strict=True):
                best = max((r for r in subset if r["input"]==mode),key=lambda r:float(r["rate"]))
                ax.vlines(j+shift,float(best["lower"]),float(best["upper"]), color=color, linewidth=1.3)
                ax.scatter(j+shift,float(best["rate"]),color=color,s=21,
                           label=CONTROL_LABELS[mode] if j==0 else None,zorder=3)
            if control:
                item = control[key,metric]
                ax.vlines(j+.30,float(item["lower"]),float(item["upper"]),color=".15",linewidth=1.3)
                ax.scatter(j+.30,int(item["hits"])/int(item["n"]),color=".15",marker="D",s=20,
                           label="Сумма сдвигов" if j==0 else None,zorder=3)
        ax.axhline(threshold, color=".3", ls="--", lw=1)
        ax.set(title=title)
    axes[2].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=2)
    for ax in axes:
        ax.set(xticks=x,xticklabels=list(LABELS.values()),ylim=(0,1.06))
        ax.grid(axis="y",alpha=.2)
    save_figure(fig, results_output or run / "figures/results")
    if results_output is not None:
        return

    profiles = read_rows(path / "waveform_profiles.csv")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), layout="constrained")
    quantities = (("f2_hz","F2, Гц"),("high_db","3–8 кГц, дБ FS"),
                  ("low_db","80–800 Гц, дБ FS"),("rms_db","Общая энергия, дБ FS"))
    for ax, (key, title), (metric, unit) in zip(axes, LABELS.items(), quantities, strict=True):
        for route, color in (("AB","#00776e"),("BA","#785795"),("HH","#676d78")):
            series = sorted((r for r in profiles if r["family"]==key and r["route"]==route),
                            key=lambda r:int(r["stage"]))
            ax.plot((0,1,2),[float(r[metric]) for r in series],marker="o",ms=4, color=color, label=route)
        ax.set(title=title,ylabel=unit,xticks=(0,1,2),xticklabels=("Исх.","Шаг 1","Конец"))
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False,fontsize=8,loc="best")
    save_figure(fig, run / "figures/acoustic_paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--unobservable", choices=LABELS, nargs="*", default=())
    parser.add_argument("--results-output", type=Path, help="Write only the summary figure to this stem.")
    parser.add_argument("--additive", type=Path, help="Show the frozen additive control.")
    args = parser.parse_args()
    plot(args.run, args.unobservable, args.results_output, args.additive)
