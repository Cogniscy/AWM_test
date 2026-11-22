"""Plot all registered JD2 voicing depths, with the MFCC reference."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from jd2_ssl_voicing import DIRECTIONS, MFCC_RUN

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib import pyplot as plt


def plot(run):
    ssl = json.loads((run / "results/summary.json").read_bytes())["main"]
    mfcc = json.loads((MFCC_RUN / "results/summary.json").read_bytes())
    rows = {(r["model"], r["layer"], r["direction"]): r for r in ssl}
    ordered = list(dict.fromkeys((r["model"], r["layer"]) for r in ssl))
    pretty = {"w2vbert": "w2v-BERT", "pantagruel": "Pantagruel", "cpc": "CPC", "wavlm": "WavLM"}
    labels = [f"{pretty[model]} {layer}" for model, layer in ordered] + ["MFCC C1–C12"]
    fig, (gain, ratio) = plt.subplots(1, 2, figsize=(8.6, 6.1), sharey=True, constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(labels))
    for k, (offset, label, color) in enumerate((
        (-.14, "t→d на p→b", "#186678"),
        (.14, "p→b на t→d", "#ad5427"),
    )):
        direction = DIRECTIONS[k][2]
        baseline = mfcc[("primary", "reverse")[k]]
        stats = [rows[model, layer, direction] for model, layer in ordered] + [baseline]
        mean, lo, hi = (100 * np.array([s[field] for s in stats])
                        for field in ("gain", "gain_lower_95", "gain_upper_95"))
        gain.errorbar(mean, y + offset, xerr=np.maximum(0, [mean-lo, hi-mean]),
                      fmt="o", markersize=3.5, capsize=2, color=color, label=label)
        ratios = [s["transfer_mse"] / s["target_noise_mse"] for s in stats]
        ratio.plot(ratios, y + offset, "o", markersize=3.5, color=color)
    for i in range(1, len(labels)):
        if i == len(ordered) or ordered[i-1][0] != ordered[i][0]:
            for ax in (gain, ratio):
                ax.axhline(i-.5, linewidth=.5, color="0.78")
    gain.axvline(0, color="0.5", linewidth=.8)
    ratio.axvline(1, color="0.5", linewidth=.8)
    gain.set(xlabel="Снижение MSE, %", yticks=y, yticklabels=labels)
    gain.invert_yaxis()
    gain.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=8, ncol=2)
    ratio.set(xscale="log", xlabel="MSE / MSE истинных повторов")
    for ax in (gain, ratio):
        ax.grid(axis="x", alpha=.2)
        ax.tick_params(labelsize=8)
    folder = run / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(folder / f"jd2_ssl_voicing.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    plot(cli.parse_args().run)
