"""Plot F2 error distributions and estimate paired diagnostic differences."""
import argparse
import json
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure
from audit_h4_family import write_csv

ROUTES = {"TCY": "TCY", "LP-TCY": "LP → TCY", "TCY-LP": "TCY → LP"}
ENCODERS = ("ContentVec", "HuBERT-Soft")
MODES = {
    "actual_end": ("Настоящий конец", "#007b70"),
    "variable": ("С командой", "#b5542b"),
    "no_action": ("Без команды", "#624c92"),
}


def estimates(rows, config):
    outputs = []
    rng = np.random.default_rng(config["bootstrap_seed"])
    for route in ROUTES:
        groups = {}
        for row in rows:
            if row["route"] != route:
                continue
            key = row["category"], row["base"], int(row["noise"]), row["source_id"]
            condition = row["encoder"], row["mode"]
            group = groups.setdefault(condition, {})
            if key in group:
                raise ValueError(f"Repeated diagnostic pair: {condition}, {key}")
            group[key] = row
        keys = sorted(groups["ContentVec", "variable"])
        if any(set(candidate) != set(keys) for candidate in groups.values()):
            raise ValueError(f"Unmatched source observations for {route}")
        n = config["bases_per_category"]
        resample = rng.integers(n, size=(3, config["bootstrap_replicates"], n))
        for label, lhs, rhs, metric, scale in (
            ("contentvec_command_hit_gain_pp", ("ContentVec", "variable"), ("ContentVec", "no_action"), "hit", 100),
            ("contentvec_minus_hubert_hit_pp", ("ContentVec", "variable"), ("HuBERT-Soft", "variable"), "hit", 100),
            ("contentvec_command_mse_gain", ("ContentVec", "no_action"), ("ContentVec", "variable"), "mse", 1),
        ):
            diff = scale * np.array([float(groups[lhs][k][metric]) - float(groups[rhs][k][metric]) for k in keys])
            observed = np.array([diff[[k[0] == c for k in keys]]
                                 .reshape(n, len(config["noise_seeds"])).mean(axis=1) for c in "aiu"])
            draws = observed[np.arange(3)[:, None, None], resample].mean(axis=(0, 2))
            low, high = np.quantile(draws, [.025, .975])
            outputs.append(dict(route=route, comparison=label, estimate=float(observed.mean()),
                                lower_95=float(low), upper_95=float(high), bases=3*n))
    return outputs


def figure(run, rows, tau):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.8), sharex=True, sharey=True, layout="constrained")
    for i, encoder in enumerate(ENCODERS):
        for ax, (route, title) in zip(axes[i], ROUTES.items(), strict=True):
            subset = [r for r in rows if r["encoder"] == encoder and r["route"] == route]
            for mode, (label, color) in MODES.items():
                errors = np.sort([float(r["absolute_error_hz"]) for r in subset if r["mode"] == mode])
                ax.step(np.r_[0, errors], np.arange(len(errors) + 1)/len(errors),
                        where="post", color=color, label=label, lw=1.35)
            ax.axvline(tau, color="#444444", lw=.85, ls="--")
            ax.set_title(f"{encoder} · {title}", fontsize=9)
            ax.set_xscale("symlog", linthresh=tau)
            ax.set_xticks([0, 15, 50, 150, 450], labels=["0", "15", "50", "150", "450"])
            ax.set_ylim(-.025, 1.025)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Абсолютная ошибка сдвига F2, Гц")
    fig.supylabel("Доля пар")
    (run / "figures").mkdir(exist_ok=True)
    save_figure(fig, run / "figures/f2_error_distributions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    data = read_rows(args.run / "tables/predictions.csv")
    write_csv(args.run / "tables/paired_descriptive_intervals.csv", estimates(data, cfg))
    figure(args.run, data, cfg["tau_hz"])
