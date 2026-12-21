"""Display primary LoRA contrasts with simultaneous confidence intervals."""
import geometry_plot as plot
from geometry_lora_panel import RUN


def main():
    plot.RUN = RUN
    plt = plot.plt
    plt.rcParams.update({"svg.hashsalt":"jd2-lora","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False})
    fig,axes = plt.subplots(1,2,figsize=(10,3.2),sharey=True)
    for ax,metric,title in zip(axes,["joint","mae"],["Прирост точности, п. п.","Снижение MAE, Гц"]):
        rows = [r for r in plot.read("primary") if r["metric"]==metric]
        assert [r["contrast"] for r in rows]==["L2-L0","L2-L1","L2-L3"]
        ax.axvline(0,color="#626e75",linestyle="--",lw=1)
        for k,r in enumerate(rows):
            col = ["#18736c","#475f90","#ba5628"][k]
            ax.plot([float(r["lower"]),float(r["upper"])],[k,k],color=col,lw=2)
            ax.scatter(float(r["gain"]),k,color=col,zorder=3)
        ax.set_yticks(range(3),["L2 − L0   SSL","L2 − L1   Одиночный шаг","L2 − L3   Перестановка"])
        ax.tick_params(axis="y",length=0)
        ax.set_ylim(2.55,-.55)
        ax.set_title(title,loc="left")
        ax.grid(axis="x",alpha=.22)
    fig.tight_layout(w_pad=2)
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ["pdf","svg"]:
        fig.savefig(RUN/"figures"/f"lora.{ext}",bbox_inches="tight")


if __name__=="__main__":
    main()
