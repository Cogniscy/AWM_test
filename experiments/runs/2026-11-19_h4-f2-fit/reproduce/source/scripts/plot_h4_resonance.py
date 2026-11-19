"""Plot the physical second-resonance shift and readout error by vowel."""
import argparse
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, read_rows, save_figure


def main(run, tau):
    data = read_rows(run / "tables/resonance_contrasts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained", sharex=True, sharey=True)
    values = [float(row[key]) for row in data for key in ("delta_hz", "predicted_hz")]
    low, high = min(values)-5, max(values)+5
    for ax, action in zip(axes, ("TCY", "LP+TCY")):
        x = np.array([low, high])
        ax.fill_between(x, x-tau, x+tau, color=".91", label="Допуск")
        ax.plot(x, x, color=".4", linestyle="--", linewidth=.8)
        for cat, color in zip("aiu", ("#00776b", "#a24e30", "#645b94")):
            points = [r for r in data if r["action"] == action and r["category"] == cat]
            ax.scatter([float(r["delta_hz"]) for r in points], [float(r["predicted_hz"]) for r in points],
                       s=12, alpha=.75, color=color, label=cat)
        ax.set(title=action, xlabel="Изменение физического резонанса, Гц", xlim=(low,high), ylim=(low,high))
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Изменение по эмбеддингам, Гц")
    axes[1].legend(frameon=False, fontsize=8)
    save_figure(fig, run / "figures/resonance_readout")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--tau-hz", required=True, type=float)
    args = parser.parse_args()
    main(args.run, args.tau_hz)
