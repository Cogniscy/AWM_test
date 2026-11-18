"""Render vector diagnostics from saved distributions or a formal B1 training run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research_common import save_json, sha256


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf"):
        fig.savefig(path.with_suffix(f".{extension}"), bbox_inches="tight")
    plt.close(fig)


def saved(run):
    curves = read_rows(run / "tables/quantile_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    conditions = {"no_action": "Без действия", "fixed_path": "Один порядок",
                  "variable_paths": "Разные порядки", "action_only": "Только действие"}
    for ax, task in zip(axes, ("application", "composition")):
        for condition, title in conditions.items():
            rows = [r for r in curves if r["axis"] == task and r["depth"] == "1"
                    and r["width"] == "256" and r["condition"] == condition]
            grid = sorted({float(r["fraction"]) for r in rows})
            for i, seed in enumerate(sorted({r["seed"] for r in rows})):
                values = [float(r["mse"]) for r in sorted((r for r in rows if r["seed"] == seed),
                                                         key=lambda r: float(r["fraction"]))]
                handle, = ax.plot(values, grid, alpha=.8, lw=1.1, label=title if i == 0 else None,
                                  color=handle.get_color() if i else None)
        ax.set(title={"application": "Применение", "composition": "Состав"}[task],
               xlabel="MSE пары", xscale="log")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Накопленная доля пар")
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, run / "figures/terminal_distribution")


def mean(rows, field, **filters):
    values = [float(r[field]) for r in rows if all(r[key] == value for key, value in filters.items())]
    return float(np.mean(values)) if values else None


def bootstrap_gain(path, widths, n_bootstrap=1000):
    blocks = {"fixed_path": {}, "variable_paths": {}}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (row["axis"], row["scope"], row["suite"], row["length"], row["depth"]) != ("order", "all", "held", "3", "1"):
                continue
            model = row["model"]
            if model not in blocks:
                continue
            key = (row["width"], row["source"], row["target"], row["source_family"], row["target_family"])
            acc = blocks[model].setdefault(key, [])
            acc.append([float(row["mse"]), float(row["error"]), float(row["symbolic_mse_gain"]),
                        float(row["symbolic_error_gain"])])
    assert blocks["fixed_path"].keys() == blocks["variable_paths"].keys()
    rng = np.random.default_rng(3126)
    records = []
    for width in widths:
        keys = sorted(key for key in blocks["fixed_path"] if key[0] == width)
        fixed = np.array([np.mean(blocks["fixed_path"][key], axis=0) for key in keys])
        variable = np.array([np.mean(blocks["variable_paths"][key], axis=0) for key in keys])
        gains = np.concatenate((fixed[:, :2] - variable[:, :2], variable[:, 2:]), axis=1)
        families, fam = np.unique(np.array([key[3:] for key in keys]), return_inverse=True)
        left, right = fam.reshape(-1, 2).T
        weights = rng.multinomial(len(families), np.full(len(families), 1 / len(families)), size=n_bootstrap)
        pair_weights = weights[:, left] * weights[:, right]
        distribution = pair_weights @ gains / pair_weights.sum(axis=1)[:, None]
        for column, label in enumerate(("fixed_mse", "fixed_error", "symbolic_mse", "symbolic_error")):
            lower, upper = np.quantile(distribution[:, column], [.025, .975])
            records.append(dict(width=int(width), comparison=label, mean=float(gains[:, column].mean()),
                                lower=float(lower), upper=float(upper), pairs=len(keys), families=len(families)))
    return records


def formal(run, paired):
    from json import loads
    external = loads((run / "results/external.json").read_text(encoding="utf-8"))
    assert sha256(paired) == external["paired_metrics_sha256"]
    metrics = read_rows(run / "tables/metrics.csv")
    rows = [r for r in metrics if r["stratum"] == "all" and r["scope"] == "all" and r["suite"] == "held"]
    matched = [r for r in metrics if r["stratum"] == "all" and r["scope"] == "matched" and r["suite"] == "held"]
    fit_keys = ("axis", "model", "width", "depth", "seed")
    budget_keys = ("operator_calls", "terminal_draws", "draw_sha256")
    budgets = {tuple(r[key] for key in fit_keys): tuple(r[key] for key in budget_keys)
               for r in rows + matched if r["parameters"] != "0"}
    for (axis, model, width, depth, seed), budget in budgets.items():
        if model == "variable_paths":
            assert budgets[axis, "fixed_path", width, depth, seed] == budget
            if depth == "1":
                assert budgets[axis, "no_action", width, depth, seed] == budget
                for control in ("action_only", "class_input"):
                    assert budgets.get((axis, control, width, depth, seed), budget) == budget
        if model == "formal_training":
            assert budgets[axis, "real_training", width, depth, seed] == budget
    actual_fits = sum(r["id"] != "frozen-development-readout" for r in loads(
        (run / "models.json").read_text(encoding="utf-8")))
    assert len(budgets) - sum(key[1] in ("substituted", "native_matched") for key in budgets) == actual_fits
    widths = sorted({r["width"] for r in rows if r["model"] == "variable_paths"}, key=int)
    selection = []
    for width in widths:
        out = {}
        for axis in ("order", "composition"):
            selected = [r for r in rows if r["axis"] == axis and r["length"] == "3"]
            for model in ("variable_paths", "fixed_path", "symbolic_prototype", "real_target"):
                filters = {"model": model, "width": width, "depth": "1"} if model.endswith("path") or model.endswith("paths") else {"model": model}
                out[axis, model] = [mean(selected, field, **filters) for field in ("mean", "phoneme_error")]
        var, fixed, sym, real = (out["order", model] for model in ("variable_paths", "fixed_path", "symbolic_prototype", "real_target"))
        cv, cs = (out["composition", model] for model in ("variable_paths", "symbolic_prototype"))
        checks = {"order_gain_mse": var[0] <= .99 * min(fixed[0], sym[0]),
                  "order_phoneme_error": var[1] <= min(fixed[1], sym[1], real[1] + .05),
                  "composition_mse": cv[0] <= cs[0],
                  "composition_phoneme_error": cv[1] <= cs[1]}
        selection.append(dict(width=int(width), passed=all(checks.values()), checks=checks,
                              order_variable=var, order_fixed=fixed, order_symbolic=sym, order_real=real,
                              composition_variable=cv, composition_symbolic=cs))
    intervals = bootstrap_gain(paired, widths)
    save_json(run / "results" / "selection.json",
              {"tested": selection, "selected_width": next((r["width"] for r in selection if r["passed"]), None),
               "descriptive_intervals": intervals, "final_test_loaded": False})
    save_json(run / "results" / "budget_audit.json",
              {"fits": actual_fits, "matched_budgets": True,
               "updates_checked_in_trainer": True, "draw_signature_fields": list(budget_keys)})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    tasks = [("order", "3"), ("order", "4"), ("composition", "3"), ("composition", "4"),
             ("length2", "3"), ("length3", "4")]
    names = ["Порядок 3", "Порядок 4", "Состав 3", "Состав 4", "Длина 2→3", "Длина 3→4"]
    for ax, field, title, scale in zip(axes, ("mean", "phoneme_error"), ("MSE × 1000", "Ошибка фонемы, %"), (1000, 100)):
        for model, label in (("fixed_path", "Один порядок"), ("variable_paths", "Разные порядки"),
                             ("symbolic_prototype", "Символический контроль"), ("no_action", "Без действия")):
            filters = {"width": widths[-1], "depth": "1"} if model != "symbolic_prototype" else {}
            values = [mean(rows, field, model=model, axis=axis, length=length, **filters) * scale
                      for axis, length in tasks]
            ax.plot(names, values, marker="o", label=label)
        ax.tick_params(axis="x", rotation=37)
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, run / "figures/held_transfer")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, field, scale, label in zip(axes, ("mse", "error"), (1000, 100),
                                      ("Выигрыш MSE × 1000", "Выигрыш, п. п.")):
        positions = np.arange(len(widths))
        for offset, control, title in ((-.12, "fixed", "Один порядок"),
                                       (.12, "symbolic", "Символический контроль")):
            selected = [r for r in intervals if r["comparison"] == f"{control}_{field}"]
            values = np.array([[r["lower"], r["mean"], r["upper"]] for r in selected]) * scale
            ax.errorbar(values[:, 1], positions + offset,
                        xerr=[values[:, 1] - values[:, 0], values[:, 2] - values[:, 1]],
                        fmt="o", capsize=3, label=title)
        ax.axvline(0, color="0.4", lw=.8)
        ax.set(xlabel=label, yticks=positions, yticklabels=widths)
        ax.grid(alpha=.18, axis="x")
    axes[0].set_ylabel("Ширина сети")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    save_figure(fig, run / "figures/order_gain")


def vtl_observer(run):
    rows = read_rows(run / "tables/observer_summary.csv")
    ordered_actions = ("LP", "TCY", "JA", "JA_double")
    figures = ("rms_dbfs", "centroid_100_5000_hz", "low_high_db")
    titles = ("RMS, dBFS", "Центроид, Гц", "Отношение полос, дБ")
    observed = {(r["scope"], r["action"], r["measure"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, measure, title in zip(axes, figures, titles):
        for j, action in enumerate(ordered_actions):
            def value(scope):
                row = observed.get((scope, action, measure))
                return float(row["relative_p90"]) if row else np.nan
            bars = (("held_base+seen_noise", "Новая основа"), ("seen_base+held_noise", "Новый шум"),
                    ("held_base+held_noise", "Оба фактора"))
            for i, (scope, label) in enumerate(bars):
                ax.bar(j + (i - 1) * .25, value(scope), width=.22, label=label if j == 0 else None)
        ax.axhline(.25, lw=.8, color="black", ls="--")
        ax.set(title=title, xticks=range(len(ordered_actions)), xticklabels=("LP", "TCY", "JA", "JA × 2"),
               yscale="log")
        ax.grid(alpha=.18, axis="y")
    axes[0].set_ylabel("P90 промаха / медиана эффекта")
    axes[2].legend(frameon=False, fontsize=8)
    save_figure(fig, run / "figures/observer_qualification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--vtl-observer", action="store_true")
    args = parser.parse_args()
    if args.paired:
        formal(args.run, args.paired)
    elif args.vtl_observer:
        vtl_observer(args.run)
    else:
        saved(args.run)


if __name__ == "__main__":
    main()
