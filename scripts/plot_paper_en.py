"""Render the two English manuscript figures from archived observations."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "experiments/runs/2026-12-21_mechanical-moves/tables"
INK, TEAL, RUST = "#203449", "#006963", "#AD421F"
plt.rcParams.update({
    "font.size": 10, "pdf.fonttype": 42, "svg.hashsalt": "awm",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold",
    "axes.titlesize": 10.5, "axes.titlepad": 10, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 9,
})


def rows(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def panels(left, right):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
    for ax, title in zip(axes, (left, right)):
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e9", lw=.75)
    return fig, axes


def save(fig, name):
    for ext in ["pdf", "svg"]:
        fig.savefig(ROOT / f"paper/figures/{name}.{ext}", metadata={"Date": None} if ext == "svg"
                    else {"CreationDate": None})
    plt.close(fig)


def physical():
    data = rows("physical")
    fig, (a, b) = panels("A   One program, two starts", "B   All matched programs")
    for i, color, marker in [(0, TEAL, "o"), (1, RUST, "^")]:
        y = [float(data[0][k + str(i)]) for k in ("start", "mid", "end")]
        a.plot(range(3), y, marker=marker, lw=1.6, color=color, label=f"Start {i+1}")
        a.annotate(f"−{abs(y[-1]-y[0]):.0f} Hz", (2, y[-1]), xytext=(-33, 10),
                   textcoords="offset points", color=color, weight="bold")
    a.set(xticks=range(3), xticklabels=["Initial", "After TCX", "After LP"],
          ylabel="Second resonance (Hz)", ylim=(950, 1870), xlim=(-.2, 2.3))
    a.legend(frameon=True, edgecolor="none", framealpha=1, loc="center left", ncol=2, handlelength=1.4, columnspacing=1.2)
    gaps = sorted(float(r["gap"]) for r in data)
    n = len(gaps)
    count = sum(x > 30 for x in gaps)
    b.step([0] + gaps, list(range(n, -1, -1)), where="post", color=TEAL, lw=1.7)
    b.plot([30, 30], [0, count], ls="--", color=INK, lw=1)
    b.scatter(30, count, color=INK, s=24, zorder=4)
    b.annotate(f"{count} of {n} above 30 Hz", (30, count), xytext=(8, 8),
               textcoords="offset points", fontsize=9, weight="bold")
    b.set(xlabel="Absolute difference in shifts (Hz)", ylabel="Programs above threshold",
          xlim=(0, 220), ylim=(0, 200), yticks=[0, 48, 96, 144, 192])
    save(fig, "en_response")


def errors():
    data = rows("axes")
    fig, axes = panels("A   ContentVec L0", "B   Speech-JEPA L3")
    for ax, enc in zip(axes, ("contentvec", "speech_jepa")):
        ax.axvline(1, ls="--", color=INK, lw=1)
        for group, label, color, marker in [
                ("prior_pair", "Familiar pairs", TEAL, "o"),
                ("novel_pair", "Held-out pair", RUST, "^")]:
            points = {r["mode"]: (float(r["error"]), float(r["nearest"])) for r in data
                      if r["encoder"] == enc and r["axes"] == group and r["mode"].isupper()}
            assert len(points) == 10
            ax.scatter(*zip(*points.values()), color=color, marker=marker,
                       alpha=.8, s=36, edgecolors="white", linewidths=.5, label=label)
            ax.scatter(*points["J0"], facecolors="none", edgecolors=INK, s=110, lw=1.1)
        ax.set(xlabel="Mean endpoint error / τ", xlim=(.65, 5.4), xticks=range(1, 6),
               ylim=(78, 102), yticks=[80, 85, 90, 95, 100])
        ax.legend(loc="lower left", bbox_to_anchor=(.08, .01), handletextpad=.2)
    axes[0].set_ylabel("Correct first choices (%)")
    save(fig, "en_errors")


if __name__ == "__main__":
    physical()
    errors()
