"""Plot worst held-panel F2 errors by ContentVec layer."""

import argparse
from collections import defaultdict
from pathlib import Path

from render_formal_b1_report import plt, read_rows, save_figure


def plot(run):
    ranking = read_rows(run / "tables/ranking.csv")
    states = read_rows(run / "tables/states.csv")
    noise_by_layer = defaultdict(list)
    for row in states:
        noise_by_layer[row["model"], row["layer"]].append(float(row["noise_p90_hz"]))
    upper = max(max(float(row["worst_p90_hz"]) for row in ranking),
                max(float(row["noise_p90_hz"]) for row in states))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained", sharey=True)
    styles = [("KRR", "KRR", "#12766d", "o", "-"),
              ("ridge-1e-2", "Ridge", "#685190", "s", "-"),
              ("mlp-128-64", "MLP", "#a54926", "D", "none")]
    for ax, (metric, title) in zip(axes, (
            ("tcy_worst_hz", "TCY"), ("lp_tcy_worst_hz", "LP+TCY"),
            ("noise", "Повтор одной геометрии")), strict=True):
        for model, label, color, marker, line in styles:
            rows = sorted((r for r in ranking if r["model"] == model), key=lambda r: int(r["layer"]))
            values = [max(noise_by_layer[model, r["layer"]]) if metric == "noise"
                      else float(r[metric]) for r in rows]
            ax.plot([int(r["layer"]) for r in rows], values, label=label,
                    color=color, marker=marker, linestyle=line, markersize=4)
        if metric != "noise":
            ax.axhline(15, ls="--", lw=1, color=".30", label="Допуск 15 Гц")
        ax.set(title=title, xticks=range(0, 13, 2), ylim=(0, 1.05 * upper))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Слой ContentVec (0 — вход в трансформер)")
    fig.supylabel("Наибольшая по панелям P90 ошибки, Гц")
    save_figure(fig, run / "figures/layer_p90")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    plot(parser.parse_args().run)
