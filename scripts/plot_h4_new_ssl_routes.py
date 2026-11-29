"""Summarize and plot the registered held comparisons and reference gates."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib import pyplot as plt


RUN = Path("experiments/runs/2026-11-29_h4-new-ssl-routes")
MODELS = {"cpc": "CPC", "pantagruel": "Pantagruel", "w2vbert": "w2v-BERT"}
FAMILIES = {"iu": "и → у", "vz": "в → з", "tn": "т → н", "pk": "п → к"}


def layer_folder(layer):
    return "l" + (layer[1:] if layer.startswith("L") and layer[1:].isdigit() else layer.lower())


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(run):
    summary, labels = [], []
    for model, name in MODELS.items():
        decisions = json.loads((run / model / "decision.json").read_bytes())
        for layer, decision in decisions.items():
            labels.append((model, layer, f"{name} {layer}"))
            folder = run / model / layer_folder(layer) / "tables"
            eligible = decision["status"] == "evaluated"
            for metric, filename in (("C1", "held_decisions.csv"), ("C2", "effect_decisions.csv")):
                rows = read(folder / filename) if eligible else []
                for family in FAMILIES:
                    tested = [r for r in rows if r["input"] == "command" and r["family"] == family
                              and (metric == "C2" or r["metric"] == "endpoint")]
                    qualified = [r for r in tested if r["qualified"] == "True"]
                    best = max(qualified, key=lambda r: int(r["hits"])) if qualified else None
                    summary.append(dict(model=model, layer=layer, metric=metric, family=family,
                                        status="qualified" if best else "unqualified" if eligible else "not_evaluated",
                                        n=best["n"] if best else "", best_hits=best["hits"] if best else "",
                                        max_upper=best["upper"] if best else "",
                                        rejected=sum(r["decision"] == "reject" for r in qualified),
                                        supported=sum(r["decision"] == "support" for r in qualified),
                                        operators=len(qualified)))
    path = run / "tables/summary.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return summary, labels


def plot(run, summary, labels):
    lookup = {(r["model"], r["layer"], r["metric"], r["family"]): r for r in summary}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.6), sharey=True, constrained_layout=True)
    bands = [(m, layer, family) for m, layer, _ in labels for family in FAMILIES]
    rows = list(range(len(bands)))
    colors = {"cpc": "#186778", "pantagruel": "#9f4d20", "w2vbert": "#713f87"}
    for metric, axis, threshold in zip(("C1", "C2"), axes, (75, 50), strict=True):
        for y, (model, layer, family) in zip(rows, bands, strict=True):
            r = lookup[model, layer, metric, family]
            if r["status"] != "qualified":
                axis.text(1, y, "—", va="center", color=".55", fontsize=8)
                continue
            rate = 100 * int(r["best_hits"]) / int(r["n"])
            upper = 100 * float(r["max_upper"])
            axis.hlines(y, rate, upper, color=colors[model], linewidth=1.2)
            axis.plot(rate, y, "o", color=colors[model], markersize=3.6)
        for i in range(4, len(bands), 4):
            axis.axhline(i - .5, color=".8", linewidth=.6)
        axis.axvline(threshold, color=".45", linestyle="--", linewidth=.8)
        axis.set(xlim=(-2, 102), xticks=np.arange(0, 101, 25), ylim=(-.6, len(rows)-.4))
        axis.grid(axis="x", alpha=.16)
    names = [f"{label}  {FAMILIES[family]}" for _, _, label in labels for family in FAMILIES]
    axes[0].set(yticks=rows, yticklabels=names, xlabel="C1. Совместный успех, %")
    axes[0].invert_yaxis()
    axes[1].set(xlabel="C2. Правильное назначение эффектов, %")
    for ax in axes:
        ax.tick_params(labelsize=8)
    output = run / "figures"
    output.mkdir(exist_ok=True)
    for ext in ("svg", "pdf"):
        fig.savefig(output / f"h4_new_ssl_routes.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    plot(RUN, *summarize(RUN))
