"""Plot the primary matched assignment and continuous contrast on identical bases."""
import csv
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
sys.path.insert(0,str(RUN.parents[2]/"scripts"))
from render_formal_b1_report import plt, save_figure


with (RUN/"specificity/summary.csv").open(encoding="utf-8",newline="") as source:
    rows = {(r["metric"],r["scope"]):r for r in csv.DictReader(source)
            if r["contrast"]=="primary" and r["model"]=="variable"}

fig, axes = plt.subplots(1,2,figsize=(9,3.1),layout="constrained",sharey=True)
metrics = (("normalized_gain","Нормированный выигрыш сопоставления"),
           ("contrast_skill","Относительный выигрыш по ошибке контраста"))
for axis,(metric,title) in zip(axes,metrics):
    for y,scope in enumerate(("u","i","a","all")):
        r = rows[metric,scope]
        mean,lo,hi = (float(r[key]) for key in ("mean","low95","high95"))
        axis.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt="o",capsize=3,
                      color="#155e61" if scope=="all" else "#3d4c62")
    axis.axvline(0,color=".45",linestyle="--",linewidth=1)
    axis.set(title=title,xlabel="Среднее по основам и 95%-й ДИ",yticks=range(4))
    axis.set_yticklabels(["u","i","a","Все"])
    axis.grid(axis="x",alpha=.15)
save_figure(fig,RUN/"figures/h4_specificity")
