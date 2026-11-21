"""Show geometry across the two JD2 routes from the labial to the lingual fricative."""

import argparse
from pathlib import Path

from render_formal_b1_report import plt, read_rows, save_figure

TICKS = {
    "start": "начало",
    "jaw": "челюсть",
    "lip_aperture": "губная щель",
    "lip_protrusion": "выступание губ",
    "tongue_tip": "перед языка",
    "tongue_sides": "края языка",
    "tongue_body": "тело языка",
    "hyoid": "подъязычная\nкость",
}


def plot(run):
    rows = read_rows(run / "tables/v_to_z_geometry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True, layout="constrained")
    for route, ax, title in zip(("a", "b"), axes,
                                ("A. Сначала челюсть и губы", "B. Язык до снятия губного сужения"), strict=True):
        points = [r for r in rows if r["path"] == route]
        steps = [int(r["step"]) for r in points]
        for key, label, color in (
                ("min_cm2", "Минимальная площадь тракта", "#007870"),
                ("lip_cm2", "Площадь у губ", "#aa502c")):
            ax.plot(steps, [float(r[key]) for r in points], marker="o", label=label, color=color)
        ax.axhline(.0001, ls=":", color=".42", label="Нижний предел JD2")
        ax.set(title=title, xticks=steps, xticklabels=[TICKS[r["move"]] for r in points],
               yscale="log", ylim=(.000068, 3.2))
        ax.tick_params(axis="x", rotation=39, labelsize=8)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        ax.grid(axis="y", which="major", alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncols=3, fontsize=9)
    fig.supylabel("Площадь поперечного сечения, см²")
    save_figure(fig, run / "figures/v_to_z_routes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    plot(parser.parse_args().run)
