"""Plot matched Russian vowel variation and JD2 threshold sensitivity."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure


def ceiling_check(run, cache, labels):
    data = {(r["stem"], r["index"]): r for r in read_rows(cache / "measurements.csv")}
    pairs = read_rows(run / "tables/token_pairs.csv")
    output = []
    for label in labels:
        by_speaker = defaultdict(list)
        for row in pairs:
            if row["label"] != label or row["scope"] != "matched_context":
                continue
            first, second = (data[row[f"utterance_{k}"], row[f"index_{k}"]] for k in ("first", "second"))
            if all(r["f2_alt"] and abs(float(r["f2_alt"]) - float(r["f2"])) <= 30
                   for r in (first, second)):
                by_speaker[row["speaker"]].append(abs(float(row["delta_f2"])))
        for speaker, errors in by_speaker.items():
            if len(errors) >= 5:
                output.append(dict(label=label, speaker=speaker, n=len(errors), within_15=float(np.mean(
                    np.array(errors) <= 15)), median_hz=float(np.median(errors)), p90_hz=float(np.quantile(errors, .9))))
    with (run / "tables/ceiling_stable_context.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    return pairs


def corpus_plot(run, pairs, labels):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    for label, ax in zip(labels, axes, strict=True):
        rows = [r for r in pairs if r["label"] == label and r["scope"] == "matched_context"]
        for feature, color in (("F0", "#785795"), ("F1", "#a54926"), ("F2", "#12766d")):
            speakers = defaultdict(list)
            for row in rows:
                speakers[row["speaker"]].append(abs(float(row[f"delta_{feature.lower()}"])))
            x = np.sort(np.unique([0, *(v for values in speakers.values() for v in values)]))
            y = np.mean([np.searchsorted(np.sort(v), x, side="right") / len(v)
                         for v in speakers.values()], axis=0)
            ax.step(x, y, label=feature, color=color, where="post", lw=1.5)
        ax.axvline(15, color=".3", ls="--", label="15 Гц", lw=1)
        ax.set(title=f"{label}  ({len(speakers)} дикт.)", xscale="symlog", xlim=(0, 1300),
               xticks=(0, 15, 50, 200, 800), xticklabels=("0", "15", "50", "200", "800"), ylim=(0, 1.02))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.supxlabel("Абсолютная разница между реализациями, Гц")
    fig.supylabel("Доля пар, равные веса дикторов")
    save_figure(fig, run / "figures/corpus_variation")


def sweep_plot(run):
    rows = read_rows(run / "tables/h4_tolerance_sweep.csv")
    x = [int(r["tau_hz"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    for field, name, color in (
            ("best_worst_route", "Лучший предиктор по худшему маршруту", "#00776b"),
            ("simultaneous_upper_best_worst", "Одновременная верхняя граница", "#785795")):
        ax.plot(x, [float(r[field]) for r in rows], marker="o", markersize=3, label=name, color=color)
    ax.axvline(15, ls="--", color="#9e5c39", lw=1.2, label="Зарегистрированный допуск")
    ax.axhline(.75, ls=":", color=".35", lw=1, label="Требование 75%")
    ax.set(xlabel="Допуск ошибки сдвига F2, Гц", ylabel="Доля попаданий", ylim=(0, 1.03), xlim=(0, 201))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save_figure(fig, run / "figures/tolerance_sweep")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    labels = ("a0", "i0", "u0")
    corpus_plot(args.run, ceiling_check(args.run, args.cache, labels), labels)
    sweep_plot(args.run)
