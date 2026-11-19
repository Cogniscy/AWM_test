"""Plot absolute error distributions and matched outcomes by vowel."""
import argparse
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from render_formal_b1_report import plt, read_rows, save_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.run / "tables/predictions.csv")
    tau = load_json(args.protocol)["tau_hz"]
    fig, (dist, by_vowel) = plt.subplots(1, 2, figsize=(9.0, 3.5))
    labels = {"hubert":"HuBERT-Soft", "spectrum":"24 полосы + центроид",
              "centroid":"Центроид", "category_mean":"Гласная"}
    for j, (name, label) in enumerate(labels.items()):
        error = np.array([abs(float(r[name]) - float(r["effect"])) for r in rows])
        dist.step(np.sort(error), np.arange(1, len(error)+1)/len(error), where="post", label=label)
        category = np.array([r["category"] for r in rows])
        rates = [100*np.mean(error[category == c] <= tau) for c in "aiu"]
        by_vowel.bar(np.arange(3)+(j-1.5)*.20, rates, width=.19)
    dist.axvline(tau, color=".35", lw=1, linestyle="--")
    dist.set(xlabel="Абсолютная ошибка, Гц", ylabel="Доля пар", ylim=(0,1.02), xlim=(0,None))
    dist.legend(frameon=False, fontsize=8, loc="lower right")
    by_vowel.set(xlabel="Исходная гласная", ylabel="В допуске, %", ylim=(0,100), xticks=range(3))
    by_vowel.set_xticklabels(list("aiu"))
    fig.tight_layout()
    save_figure(fig, args.run / "figures/source_spectrum")


if __name__ == "__main__":
    main()
