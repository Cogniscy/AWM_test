"""Learning curves and simultaneous intervals from the archived CSVs."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geometry_panel import RUN


def read(name):
    with (RUN/"tables"/f"{name}.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot():
    plt.rcParams.update({"svg.hashsalt":"jd2-geometry","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    colors = ["#535758","#2356aa","#147968","#b6571b","#7337a4"]
    labels = ["G0  SSL","G1  Адаптер","G3  Геометрия","G4  Перестановка","G6  Без F2"]
    data = [r for r in read("aggregate") if r["route"]=="held"]
    fig,ax = plt.subplots(2,2,figsize=(10,6.4),gridspec_kw={"width_ratios":[1.45,1]})
    for j,(metric,title,unit) in enumerate([("joint","Совместная точность, %","Прирост, п. п."),
                                            ("mae","Средняя абсолютная ошибка, Гц","Снижение ошибки, Гц")]):
        left,right = ax[j]
        for i,label in enumerate(labels):
            series = [r for r in data if r["mode"]==label[:2]]
            left.plot([int(r["blocks"]) for r in series],[float(r[metric]) for r in series],
                      marker=["x","o","s","^","D"][i],color=colors[i],label=label,
                      linestyle=["--","-","-","--",":"][i],markersize=5,linewidth=1.5)
        left.set_xticks([9,23,45,90])
        left.set_title(title,loc="left")
        left.grid(axis="y",alpha=.22)
        right.axvline(0,color="#616868",linestyle="--",linewidth=1)
        rows = [r for r in read("primary") if r["metric"]==metric]
        for k,r in enumerate(rows):
            col = colors[4 if k==3 else 2]
            right.plot([float(r["lower"]),float(r["upper"])],[k,k],color=col)
            right.scatter(float(r["gain"]),k,color=col,zorder=3)
        right.set_yticks(range(4),[r["contrast"].replace("-"," − ") for r in rows])
        right.set_ylim(3.6,-.6)
        right.set_title(unit+" (90 блоков)",loc="left")
        right.grid(axis="x",alpha=.22)
    ax[1,0].set_xlabel("Блоки обучения нового оператора")
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.07,1,1),w_pad=3)
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ["pdf","svg"]:
        fig.savefig(RUN/"figures"/f"geometry.{ext}",bbox_inches="tight")


if __name__=="__main__":
    plot()
