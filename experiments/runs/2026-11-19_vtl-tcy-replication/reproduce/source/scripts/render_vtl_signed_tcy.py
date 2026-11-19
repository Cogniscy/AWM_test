"""Render vector figures for the signed TCY sweep and observer validation."""
import argparse
from pathlib import Path

from render_formal_b1_report import plt, read_rows, save_figure


def sweep(run):
    rows = read_rows(run / "tables/dose_summary.csv")
    fig, (cover, effect) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    for category, color in zip("aiu", ("#1c6975", "#a96534", "#645081")):
        select = [r for r in rows if r["category"] == category and r["measure"] == "centroid_100_5000_hz"]
        dose = [int(r["dose_pct"]) for r in select]
        cover.plot(dose, [100 * int(r["pairs"]) / int(r["expected"]) for r in select],
                   label=category, marker="o", color=color)
        threshold = [float(r["median_abs_effect"]) if r["median_abs_effect"] else float("nan") for r in select]
        effect.plot(dose, threshold, label=category, marker="o", color=color)
    cover.set(ylabel="Покрытие акустических пар, %", ylim=(-3, 105))
    effect.set(ylabel="Типичный эффект на центроиде, Гц")
    for axes in (cover, effect):
        axes.set_xlabel("Шаг TCY, % диапазона")
        axes.grid(alpha=.2)
    effect.legend(frameon=False)
    save_figure(fig, run / "figures" / "tcy_dose")


def observer(run):
    rows = read_rows(run / "tables/observer_summary.csv")
    predicted = [r for r in rows if r["scope"] == "held_base+held_noise"]
    fields = [("centroid_100_5000_hz", "Центроид"), ("low_high_db", "Отношение полос"), ("rms_dbfs", "RMS")]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), sharey=True)
    for ax, (field, label) in zip(axes, fields):
        selection = [r for r in predicted if r["measure"] == field]
        for j, row in enumerate(selection):
            if row["p90_error"]:
                value = float(row["p90_error"]) / float(row["tau"])
                ax.bar(j, value, color="#1c6975" if row["cleared_screen"] == "True" else "#a96534")
                ax.text(j, value * 1.1, f'{row["pairs"]}/{row["expected"]}', ha="center", fontsize=7)
        ax.set(title=label, yscale="log", ylim=(.1, 100))
        ax.set_xticks(range(len(selection)), [r["action"].replace("_double", " ×2") for r in selection],
                      rotation=25)
        ax.axhline(1, ls="--", color=".25", lw=.9)
    axes[0].set_ylabel("P90 промаха / допуск")
    save_figure(fig, run / "figures" / "signed_tcy_observer")

    source = read_rows(run / "tables/source_probe_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4), sharey=True)
    models = (("native", "Родной"), ("substitution", "Подмена"),
              ("category", "Категория"), ("action_only", "Действие"))
    for ax, (field, label) in zip(axes, fields):
        selection = {(r["action"], r["model"]): r for r in source if r["measure"] == field}
        actions = sorted({action for action, _ in selection})
        for j, (model, label_model) in enumerate(models):
            ax.bar([i + (j - 1.5) * .2 for i in range(len(actions))],
                   [100 * float(selection[action, model]["hit_rate"]) for action in actions],
                   width=.18, label=label_model)
        ax.set(title=label, ylim=(0, 100))
        ax.set_xticks(range(len(actions)), [action.replace("_double", " ×2") for action in actions],
                      rotation=25)
    axes[0].set_ylabel("Доля эффектов в допуске, %")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False)
    fig.subplots_adjust(bottom=.24)
    save_figure(fig, run / "figures" / "vtl_source_probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--kind", choices=("sweep", "observer"), required=True)
    args = parser.parse_args()
    (sweep if args.kind == "sweep" else observer)(args.run)


if __name__ == "__main__":
    main()
