"""Plot matched reference qualification and operator scores across encoders."""

import argparse
from pathlib import Path

import numpy as np

from plot_h4_hubert_routes import LABELS
from render_formal_b1_report import plt, read_rows, save_figure


def plot(run):
    reference = read_rows(run / "tables/reference_comparison.csv")
    stats = read_rows(run / "tables/score_comparison.csv")
    joint = read_rows(run / "tables/joint_bounds.csv")
    adjusted = {(r["encoder"], r["family"], r["metric"], r["model"]): r for r in joint}
    colors = {"HuBERT-Soft": "#475675", "ContentVec L12": "#13786c", "ContentVec L0": "#ad593a"}
    x = np.arange(len(LABELS))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.75), layout="constrained")
    for shift, (name, color) in zip((-.23, 0., .23), colors.items(), strict=True):
        crop = {r["family"]: r for r in reference if r["encoder"] == name and r["mode"] == "crop"}
        axes[0].bar(x+shift, [int(crop[k]["joint"]) / int(crop[k]["n"]) for k in LABELS], .21,
                    color=color, label=name)
        for axis, metric in zip(axes[1:], ("endpoint", "effect"), strict=True):
            selected = {r["family"]: r for r in stats if r["encoder"] == name and r["metric"] == metric
                        and r["input"] == "command"}
            for index, (family, r) in enumerate((k, selected[k]) for k in LABELS):
                bound = adjusted.get((name, family, metric, r["model"]), r)
                if r["qualified"] == "True":
                    axis.vlines(index+shift, float(bound["lower"]), float(bound["upper"]), color=color, lw=1.3)
                    axis.scatter(index+shift, float(r["rate"]), color=color, s=23, zorder=3)
                else:
                    axis.scatter(index+shift, float(r["rate"]), marker="x", color=color, s=23, zorder=3)
    titles = ("Пригодность настоящих концов", "Точность двух шагов", "Сопоставление эффектов A")
    for axis, title, threshold in zip(axes, titles, (.75, .75, .50), strict=True):
        axis.set(title=title, xticks=x, xticklabels=list(LABELS.values()), ylim=(-.025, 1.045))
        axis.axhline(threshold, color=".35", ls="--", lw=1)
        axis.grid(axis="y", alpha=.20)
    axes[0].set_ylabel("Доля независимых основ")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, -.12),
                   frameon=False, fontsize=8, ncols=3)
    save_figure(fig, run / "figures/route_comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    plot(p.parse_args().run)
