"""Summarize matched-pair effects and render vector figures for the B1 follow-up."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib import pyplot as plt

RUN = Path("experiments/runs/2026-11-29_corpres-confirmatory-selection")
NAMES = {"order": "Новый порядок", "composition": "Новый состав"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(table, axis, condition, width=None):
    groups = defaultdict(list)
    for r in table:
        if r["axis"] != axis or r["model"] != condition or (width is not None and int(r["width"]) != width):
            continue
        key = tuple(int(r[k]) for k in ("source", "target", "source_family", "target_family"))
        groups[key].append([float(r["mse"]), float(r["phoneme_error"])])
    return {key: np.mean(values, axis=0) for key, values in groups.items()}


def compare_pairs(own, control, rng):
    if own.keys() != control.keys():
        raise ValueError("The compared alternatives have different acoustic pairs")
    keys = sorted(own)
    diff = np.asarray([control[k] - own[k] for k in keys])
    families, inverse = np.unique(np.asarray([k[2:] for k in keys]), return_inverse=True)
    left, right = inverse.reshape(-1,2).T
    n = len(families)
    resampling = rng.multinomial(n, np.ones(n) / n, size=2000)
    weights = resampling[:, left] * resampling[:, right]
    totals = weights.sum(axis=1)
    bootstrap = (weights[totals > 0] @ diff) / totals[totals > 0, None]
    lower, upper = np.quantile(bootstrap, [.025, .975], axis=0)
    stats = [dict(metric=metric, pairs=len(diff), families=n, mean=float(diff[:, i].mean()),
                  p50=float(np.median(diff[:, i])), p90=float(np.quantile(diff[:, i], .90)),
                  improved=float(np.mean(diff[:, i] > 0)), lower=float(lower[i]), upper=float(upper[i]))
             for i, metric in enumerate(("mse", "phoneme_error"))]
    return stats, diff


def save(fig, run, name):
    out = run / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def audit(run):
    baseline = rows(run / "tables/audit_per_pair.csv")
    colors = {"variable_paths": "#14798a", "symbolic_prototype": "#ab572e",
              "class_input": "#786697", "action_only": "#5e6e47"}
    names = {"variable_paths": "Разные порядки", "symbolic_prototype": "Символический",
             "class_input": "Прототип источника", "action_only": "Только действия"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), sharey=True, constrained_layout=True)
    for ax,(axis,title) in zip(axes, NAMES.items(), strict=True):
        for condition,name in names.items():
            losses = 1000 * np.sort([v[0] for v in panel(baseline,axis,condition).values()])
            ax.step(losses, np.arange(1,len(losses)+1)/len(losses), where="post",
                    label=name, color=colors[condition], linewidth=1.25)
        ax.set(title=title, xlabel="MSE пары × 1000")
        ax.grid(alpha=.16)
    axes[0].set_ylabel("Накопленная доля пар")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig,run,"previous_b1_distributions")


def revision(run):
    previous = rows(run / "tables/audit_per_pair.csv")
    new = rows(run / "tables/revision_per_pair.csv")
    rng = np.random.default_rng(291126)
    widths = sorted({int(r["width"]) for r in new})
    output = []
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.2), constrained_layout=True)
    for row, (axis, title) in enumerate(NAMES.items()):
        symbols = panel(previous,axis,"symbolic_prototype")
        before = panel(previous,axis,"variable_paths")
        comparisons = [("original", 256, before, symbols, "Прежняя сеть", "#a06143")]
        for width, color in zip(widths, ("#218597", "#63438e"), strict=True):
            own = panel(new,axis,"variable_paths",width)
            fixed = panel(new,axis,"fixed_path",width)
            shuffled = panel(new,axis,"substituted_matched",width)
            matched = panel(new,axis,"native_matched",width)
            proto = panel(new,axis,"prototype_input",width)
            comparisons.extend([
                ("symbolic", width, own, symbols, f"Поправка {width}", color),
                ("fixed", width, own, fixed, None, color),
                ("donor", width, matched, shuffled, None, color),
                ("class",width,own,proto,None,color)])
        comparisons.append(("original_donor",256,panel(previous,axis,"native_clean"),
                            panel(previous,axis,"substituted_clean"),None,None))
        for comparison, width, own, control, label, color in comparisons:
            stats, gains = compare_pairs(own,control,rng)
            output.extend(dict(axis=axis,comparison=comparison,width=width,**record) for record in stats)
            if label is None:
                continue
            for column, factor in enumerate((1000,100)):
                values = np.sort(factor*gains[:,column])
                axes[row,column].step(values,np.arange(1,len(values)+1)/len(values),
                                       where="post",label=label,color=color,linewidth=1.25)
        for ax in axes[row]:
            ax.axvline(0,linewidth=.7,color=".5")
            ax.grid(alpha=.16)
        axes[row,0].set_ylabel(f"{title}\nНакопленная доля пар")
    axes[0,0].legend(frameon=False,fontsize=8,loc="lower right")
    axes[1,0].set_xlabel("Снижение MSE к символическому контролю × 1000")
    axes[1,1].set_xlabel("Снижение ошибки фонемы, п. п.")
    with (run/"tables/paired_intervals.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,list(output[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    save(fig,run,"prototype_residual_gains")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,default=RUN)
    cli.add_argument("--phase",choices=("audit","revision"),required=True)
    args = cli.parse_args()
    {"audit":audit,"revision":revision}[args.phase](args.run)
