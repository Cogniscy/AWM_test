"""Plot held-panel F2 shift errors for the ContentVec readout comparison."""

import argparse
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure


def plot(run):
    ranking = read_rows(run / "tables/ranking.csv")
    fold_rows = read_rows(run / "tables/cross_panel.csv")
    models = [row["model"] for row in ranking]
    panels = list(dict.fromkeys(row["held"] for row in fold_rows))
    values = {(r["model"], r["held"], r["action"]): float(r["p90_hz"]) for r in fold_rows}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True, layout="constrained")
    upper = max(values.values())
    for ax, action in zip(axes, ("TCY", "LP+TCY"), strict=True):
        matrix = np.array([[values[m, p, action] for p in panels] for m in models])
        heat = ax.pcolormesh(np.arange(len(panels) + 1) - .5,
                             np.arange(len(models) + 1) - .5,
                             matrix, vmin=0, vmax=upper, cmap="GnBu")
        ax.set_ylim(len(models) - .5, -.5)
        for (i, j), val in np.ndenumerate(matrix):
            color = "white" if val > .68 * upper else "#17242b"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=color)
        ax.set(xticks=range(len(panels)), xticklabels=panels, yticks=range(len(models)),
               yticklabels=models, title=action)
    fig.supxlabel("Панель, оставленная для оценки")
    colorbar = fig.colorbar(heat, ax=axes, label="P90 абсолютной ошибки сдвига F2, Гц")
    colorbar.solids.set_rasterized(False)
    save_figure(fig, run / "figures/readout_p90")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    plot(parser.parse_args().run)
