"""Show panel-wise F2 readout errors for the selected transfer model."""
import argparse
import json
from pathlib import Path

import numpy as np

from render_formal_b1_report import plt, save_figure

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    run = p.parse_args().run
    rows = json.loads((run/"results/fit.json").read_text(encoding="utf-8"))["selected_folds"]
    figure, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    x = np.arange(len(rows))
    for offset, action, color in ((-.17, "TCY", "#00776b"), (.17, "LP+TCY", "#865e90")):
        bars = ax.bar(x+offset, [r[action] for r in rows], width=.32, label=action, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.axhline(15, color=".35", ls="--", label="Допуск 15 Гц")
    ax.set(xticks=x, xticklabels=[r["held"] for r in rows], xlabel="Удержанная целиком development-панель",
           ylabel="P90 ошибки сдвига F2, Гц")
    ax.set_ylim(0, 1.35*max(15, max(r[a] for r in rows for a in ("TCY", "LP+TCY"))))
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper center")
    save_figure(figure, run/"figures/panel_p90")
