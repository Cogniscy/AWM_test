"""Plot individual base means and tabulate category-specific replication errors."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from render_formal_b1_report import plt, read_rows, save_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    args = parser.parse_args()
    tau = json.loads(args.protocol.read_text(encoding="utf-8"))["tau_hz"]
    data = read_rows(args.run/"tables/frozen_probe.csv")
    fig, (scatter, bars) = plt.subplots(1, 2, figsize=(9.2,3.8))
    colors = ("#176560","#ac602f","#704e8a")
    models = ("native","substitution","category_mean","action_only")
    grouped = []
    for k, (cat, color) in enumerate(zip("aiu",colors)):
        items = [r for r in data if r["category"]==cat]
        pairs = defaultdict(list)
        for r in items:
            pairs[r["pair"]].append(r)
        per_base = [[np.mean([float(r[key]) for r in records]) for key in ("effect","native")]
                    for records in pairs.values()]
        observed, predicted = np.array(per_base).T
        scatter.scatter(observed,predicted,s=16,alpha=.75,label=cat,color=color)
        rates = []
        for m in models:
            err = np.array([abs(float(r[m])-float(r["effect"])) for r in items])
            rates.append(100*np.mean(err<=tau))
            grouped.append(dict(category=cat,model=m,bases=len(pairs),pairs=len(items),
                                hits=int(sum(err<=tau)),mae=float(err.mean()),
                                measured_mean_hz=float(observed.mean()),measured_sd_hz=float(observed.std(ddof=1))))
        bars.bar(np.arange(4)+(k-1)*.25,rates,width=.23,label=cat,color=color)
    left,right = scatter.get_xlim()
    scatter.plot([left,right],[left,right],color=".3",ls="--",lw=1)
    scatter.set(xlabel="Измеренный сдвиг, Гц",ylabel="Прямой прогноз, Гц",aspect="equal")
    bars.set(ylabel="Попадания в допуск, %",ylim=(0,105))
    bars.set_xticks(range(4),["Родной","Подмена","Категория","Действие"],rotation=22)
    bars.legend(frameon=False,ncols=3)
    fig.tight_layout()
    save_figure(fig,args.run/"figures/tcy_replication")
    with (args.run/"tables/by_category.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)

    observer_rows = read_rows(args.run / "tables/observer_replication.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    for ax, action, tolerance in zip(axes, ("TCY", "LP"), (tau, 2.0)):
        records = [r for r in observer_rows if r["action"] == action]
        for key, label in (("linear", "Линейный"), ("kernel", "Ядровый")):
            errors = np.sort([abs(float(r[key]) - float(r["effect"])) for r in records])
            ax.step(errors, np.arange(1, len(errors) + 1) / len(errors), where="post", label=label)
        ax.axhline(.9, color=".45", linestyle=":", linewidth=1)
        ax.axvline(tolerance, color=".35", linestyle="--", linewidth=1, label="Допуск")
        ax.set(title=action, xlabel="Абсолютная ошибка, Гц", xlim=(0, None), ylim=(0, 1.02))
    axes[0].set_ylabel("Доля пар")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, args.run / "figures/observer_errors")


if __name__ == "__main__":
    main()
