"""Plot independent H4 instrument checks and simultaneous bounds for frozen predictors."""
import argparse
import math
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure


METRICS = {
    "resonance_hz": "F2 тракта",
    "lp_db": "Отношение полос LP",
    "tcy_db": "Отношение полос TCY",
}
MODES = {"no_action": "Без команд", "fixed": "Один порядок", "variable": "Переменный"}
SEED_COLORS = ("#006e69", "#b75b21", "#7153a3")


def is_true(value):
    value = value.strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"Invalid Boolean value {value!r}")
    return value in {"true", "1"}


def categories_label(value):
    letters = set(value.lower()).intersection("aiu")
    if value.lower() == "all" or letters == set("aiu"):
        return "a, i, u"
    return ", ".join(c for c in "aiu" if c in letters) or value


def calibration(run):
    rows = read_rows(run / "tables/instrument.csv")
    if not rows:
        raise ValueError("Empty instrument table")
    y = np.arange(len(rows))
    labels = []
    for row in rows:
        name = METRICS.get(row["metric"], row["metric"])
        scope = categories_label(row["stratum"])
        status = "" if is_true(row["qualified"]) else "  ·  вне допуска"
        labels.append(f'{name}  ·  {row["edge"]}  ·  {scope}\n{row["n"]} пар{status}')
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 1.1+.75*len(rows)), sharey=True,
                             layout="constrained")
    specifications = (
        ("p90", "tau", "P90 ошибки / допуск", "Допустимо ≤ 1", True),
        ("min_effect", "min_required", "Слабейшая медиана |Δ| / минимум", "Требуется ≥ 1", False),
    )
    for ax, (field, divisor, title, direction, smaller) in zip(axes, specifications):
        ratios = np.array([float(r[field])/float(r[divisor]) for r in rows])
        if not np.isfinite(ratios).all() or np.min(ratios) < 0:
            raise ValueError(f"Invalid instrument ratios for {field}")
        maximum = max(1.4, float(ratios.max())*1.23)
        ax.axvspan(0 if smaller else 1, 1 if smaller else maximum, color="#eef5f3", zorder=0)
        ax.axvline(1, lw=1.0, ls="--", color="#344742")
        for position, ratio in zip(y, ratios):
            passes = ratio <= 1 if smaller else ratio >= 1
            ax.scatter(ratio, position, s=28, color="#006e69" if passes else "#b75b21", zorder=3)
            ax.annotate(f"{ratio:.2f}".replace(".", ","), (ratio,position), xytext=(5,0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.set(xlim=(0,maximum), title=title, xlabel=direction)
        ax.grid(axis="y", lw=.6, alpha=.23)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y,labels,fontsize=8)
    axes[0].set_ylim(len(y)-.5,-.5)
    save_figure(fig, run / "figures/h4_instrument")


def model_parts(identifier):
    mode, width, seed, source = identifier.split("-")
    if mode not in MODES or source != "native":
        raise ValueError(f"Unknown model {identifier}")
    return mode, int(width), int(seed)


def family_bounds(run, audit):
    rows = read_rows(audit / "requirements.csv")
    if not rows:
        raise ValueError("Empty family audit")
    requirements = list(dict.fromkeys(r["requirement"] for r in rows))
    models = {model_parts(r["model"]) for r in rows}
    groups = sorted({(m,w) for m,w,_ in models}, key=lambda entry: (list(MODES).index(entry[0]),entry[1]))
    seeds = sorted({seed for _,_,seed in models})
    offsets = dict(zip(seeds,np.linspace(-.24,.24,len(seeds)) if len(seeds)>1 else [0.]))
    colors = {seed: SEED_COLORS[i % len(SEED_COLORS)] for i,seed in enumerate(seeds)}
    columns = min(3,len(requirements))
    lines = math.ceil(len(requirements)/columns)
    fig, axes = plt.subplots(lines,columns,squeeze=False,sharex=True,sharey=True,
                             figsize=(1.5+3.3*columns, .65+2.9*lines), layout="constrained")
    for ax,req in zip(axes.flat, requirements):
        subset = [r for r in rows if r["requirement"] == req]
        sample = subset[0]
        title = METRICS.get(sample["metric"],sample["metric"])
        route = sample["route"].replace("LP-TCY","LP→TCY").replace("TCY-LP","TCY→LP")
        ax.set_title(f'{title}  ·  {route}\n{categories_label(sample["categories"])}',fontsize=10)
        ax.set_xlim(-.025,1.025)
        ax.set_ylim(len(groups)-.5,-.5)
        ax.set_yticks(range(len(groups)),[f"{MODES[m]} · {w}" for m,w in groups],fontsize=8)
        ax.tick_params(axis="y",length=0)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.tick_params(axis="x",labelsize=8)
        thresholds = {float(r["threshold"]) for r in subset}
        if len(thresholds) != 1:
            raise ValueError(f"Inconsistent thresholds for {req}")
        ax.axvline(thresholds.pop(),lw=1,ls="--",color="#393b42",zorder=0)
        ax.grid(axis="y",alpha=.22,lw=.6)
        available = [r for r in subset if is_true(r["qualified"]) and r["upper"]]
        if not available:
            message = "Нет квалификации" if not any(is_true(r["qualified"]) for r in subset) else "Нет полной оценки"
            ax.text(.5,.5,message,transform=ax.transAxes,ha="center",va="center",fontsize=9,
                    bbox={"facecolor":"white","edgecolor":"none","alpha":.9})
        for row in available:
            mode,width,seed = model_parts(row["model"])
            at = groups.index((mode,width)) + offsets[seed]
            rate,upper = float(row["hit_rate"]), float(row["upper"])
            if not 0 <= rate <= upper <= 1:
                raise ValueError(f"Invalid bounds for {row['model']} / {req}")
            color = colors[seed]
            ax.plot([rate,upper],[at,at],color=color,lw=.8)
            ax.scatter(rate,at,s=10,color=color,zorder=3)
            ax.plot(upper,at,marker="|",color=color,markersize=3)
    for ax in list(axes.flat)[len(requirements):]:
        ax.set_visible(False)
    legend = [Line2D([],[],color=colors[s],marker="o",lw=1,ms=3,label=f"seed {s}") for s in seeds]
    fig.legend(handles=legend, loc="outside upper center",ncols=len(seeds),frameon=False,fontsize=8)
    fig.supxlabel("Доля попаданий и одновременная верхняя граница",fontsize=10)
    save_figure(fig, run / "figures/h4_family_bounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", choices=("calibration","test"), required=True)
    parser.add_argument("--audit", type=Path, help="Directory with requirements.csv (default: run/tables)")
    args = parser.parse_args()
    if args.phase == "calibration":
        calibration(args.run)
    else:
        family_bounds(args.run, args.audit or args.run / "tables")
