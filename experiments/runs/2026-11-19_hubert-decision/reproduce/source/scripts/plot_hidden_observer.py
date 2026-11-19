"""Show both independent conditions for an acoustic readout on true targets."""
import argparse
import json
from pathlib import Path

from render_formal_b1_report import np, plt, save_figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    audit = json.loads((run / "results/observer_gate.json").read_text(encoding="utf-8"))["edges"]
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    keys = list(audit)
    names = [k.replace("@","\n") for k in keys]
    x = np.arange(len(keys))
    for ax in axes:
        ax.set_xticks(x, names)
        ax.set_xlabel("Показатель / вмешательство")
    axes[0].bar(x, [audit[k]["p90"] for k in keys], color="#176560")
    axes[0].axhline(.5, color=".3", linestyle="--")
    axes[0].set_ylabel("P90 ошибки, дБ")
    for j,(c,color) in enumerate(zip("aiu",("#176560","#ac602f","#704e8a"))):
        axes[1].bar(x+(j-1)*.24,[audit[k][c] for k in keys],.23,label=c,color=color)
    axes[1].axhline(2, color=".3", linestyle="--")
    axes[1].set_ylabel("Медиана модуля эффекта, дБ")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig,run / "figures/observer_validation")
