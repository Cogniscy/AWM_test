"""Plot measured paired effects and transfer from archived scalar tables."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from move6_panel import RUN

INK = "#13354b"
TEAL = "#006c67"
CLAY = "#aa4b22"
MUTED = "#456275"
NAVY = "#4557a1"
LABELS = {"D1":"Одиночные движения","D2":"Одиночные + правила",
          "V":"После половины шага","VR":"После половины + правила",
          "J0":"По осям, одиночные","J0R":"По осям, одиночные + правила",
          "J":"По осям, после половины","JR":"По осям, после половины + правила",
          "F":"После полного шага","FJ":"По осям, после полного шага",
          "copy":"Копия входа","shift":"Среднее приращение","blind":"Без исходного звука"}
plt.rcParams.update({"svg.hashsalt":"jd2-mechanical","font.size":11,"text.color":INK})


def export(fig,name):
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ("svg","pdf"):
        fig.savefig(RUN/f"figures/{name}.{ext}",bbox_inches="tight",
                    metadata={"Date":None} if ext=="svg" else {"CreationDate":None})
    plt.close(fig)


def load(name):
    with (RUN/f"tables/{name}.csv").open() as file:
        return list(csv.DictReader(file))


def physical():
    data = load("physical")
    assert len(data)==192 and all(int(row["valid"]) for row in data)
    fig,ax = plt.subplots(figsize=(12,6.65))
    ax.set(xlim=(0,12.6),ylim=(-1.5,10))
    ax.axis("off")
    def label(x,y,t,col=INK):
        ax.add_patch(FancyBboxPatch((x-.48,y-.28),.96,.56,boxstyle="round,pad=.06,rounding_size=.13",
                                   fc=col,ec="none",zorder=3))
        ax.text(x,y,f"{float(t):.0f}",ha="center",va="center",color="white",weight="bold",zorder=4)
    def link(x,y,x1,y1,t):
        ax.plot([x,x1],[y,y1],color="#7395a1",lw=1.6)
        ax.text((x+x1)/2,(y+y1)/2,t,color=MUTED,ha="center",va="center",
                bbox={"facecolor":"white","edgecolor":"none","pad":1},fontsize=9)
    ax.text(.05,9.55,"Как исходная поза меняет отклик на одно и то же движение",fontsize=17,weight="bold")
    ax.text(.05,8.85,"Слева первый тестовый блок. В каждой вершине указан второй резонанс тракта в герцах.",color=MUTED)
    for x,title in zip([.7,3.05,5.4],["Старт","Язык по X","Губы"]):
        ax.text(x,8.02,title,ha="center",weight="bold")
    for h,(y,col) in enumerate([(5.95,TEAL),(2.05,CLAY)]):
        label(.7,y,data[0]["start"+str(h)],col)
        for i in range(2):
            v = y+.96-1.92*i
            row = data[2*i]
            link(.7,y,3.05,v,format(float(row["TCX"]),"+.2f").replace(".",","))
            label(3.05,v,row["mid"+str(h)],col)
            for k in range(2):
                r = data[2*i+k]
                u = v+.47-.94*k
                link(3.05,v,5.4,u,format(float(r["LP"]),"+.2f").replace(".",","))
                label(5.4,u,r["end"+str(h)],col)
    ax.text(6.91,8.02,"Все 192 пары изменений резонанса",weight="bold")
    b = ax.inset_axes([.593,.207,.40,.577])
    values = np.array([[float(r["shift0"]),float(r["shift1"])] for r in data])
    values[[float(r["start0"])>float(r["start1"]) for r in data]] = values[
        [float(r["start0"])>float(r["start1"]) for r in data],::-1]
    limit = np.ceil(abs(values).max()/100)*100
    grid = np.array([-limit,limit])
    b.fill_between(grid,grid-30,grid+30,color="#dde6ea")
    b.plot(grid,grid,color=MUTED,lw=1)
    for (x,y),color in zip([("TCX","LP"),("TCY","LP"),("TCX","TCY")],[TEAL,CLAY,NAVY]):
        keep = [{r["first"],r["second"]}=={x,y} for r in data]
        b.scatter(*values[keep].T,label=x+" + "+y,s=17,alpha=.8,color=color,edgecolor="none")
    b.set(xlim=grid,ylim=grid)
    b.axhline(0,color="#ccd7de",lw=.7,zorder=0)
    b.axvline(0,color="#ccd7de",lw=.7,zorder=0)
    b.tick_params(labelsize=8,colors=MUTED)
    b.set_xlabel("Сдвиг из позы с меньшим начальным F2, Гц",fontsize=9,color=INK)
    b.set_ylabel("Сдвиг из позы с большим F2, Гц",fontsize=9,color=INK)
    b.legend(fontsize=8,frameon=False,loc="upper left")
    for spine in b.spines.values():
        spine.set_edgecolor("#bdcbd3")
    ax.text(.05,-.56,"На рёбрах указаны приращения в процентах диапазона регулятора. TCX и TCY задают центр тела языка, LP — выдвижение губ.",fontsize=9.6)
    ax.text(.05,-1.15,"Серая полоса соответствует разности сдвигов до 30 Гц. Каждая точка получена для двух поз и общей последовательности команд.",color=MUTED,fontsize=9.6)
    export(fig,"mechanics")


def results():
    summary = {(r["encoder"],r["mode"]):r for r in load("summary")}
    axes = {(r["encoder"],r["mode"],r["axes"]):r for r in load("axes")}
    fig,ax = plt.subplots(figsize=(13.25,7.6))
    ax.set(xlim=(-.2,15.4),ylim=(-1.6,16.9))
    ax.axis("off")
    ax.text(-.14,16.38,"Прогноз механических изменений позы по акустическому вектору",fontsize=16,weight="bold")
    ax.text(-.14,15.56,"Первые четыре столбца каждого слоя дают доли успехов в процентах. Для успеха нужны оба шумовых повтора.",color=MUTED)
    for i,(mode,label) in enumerate(LABELS.items()):
        y = 13.1-i
        ax.text(-.14,y,label,va="center",fontsize=10)
        if i in (3,7,9):
            ax.axhline(y-.5,color="#9fb4bd",lw=.9)
    for j,(key,name,col) in enumerate([("contentvec","ContentVec L0",TEAL),("speech_jepa","Speech-JEPA L3",NAVY)]):
        n = summary[key,"D1"]["n"]
        x = 4.65+j*5.52
        ax.text(x-.48,14.67,f"{name}   /   {n} из 48 блоков",weight="bold",color=col,fontsize=12)
        for k,(field,title) in enumerate([("first","Шаг 1"),("joint","Оба шага"),("nearest","Выбор"),
                                         ("novel","TCX+TCY"),("end_error","L2 / τ")]):
            c = x+k*1.065
            ax.text(c,13.93,title,ha="center",fontsize=9.1,weight="bold")
            for i,mode in enumerate(LABELS):
                y = 13.1-i
                row = summary[key,mode]
                v = float(axes[key,mode,"novel_pair"]["nearest"] if field=="novel" else row[field])
                ax.add_patch(plt.Rectangle((c-.511,y-.47),1.022,.94,facecolor=col if k!=4 else CLAY,alpha=.04+.91*(min(v/8,1) if k==4 else v/100)))
                ax.text(c,y,(f"{v:.1f}" if k!=4 else f"{v:.2f}").replace(".",","),ha="center",va="center",
                        weight="bold" if k==1 else "normal",color="white" if v>(5 if k==4 else 63) else INK,fontsize=10)
    ax.text(-.12,-.86,"«Выбор» — ближайшая из восьми целей. «TCX+TCY» — тот же выбор на сочетании, которого не было при обучении.",fontsize=9.7)
    ax.text(-.12,-1.43,"Столбец «L2 / τ» показывает среднюю ошибку конечного вектора в единицах допуска. «По осям» — отдельные параметры для трёх координат.",fontsize=9.7,color=MUTED)
    export(fig,"transfer")


if __name__=="__main__":
    physical()
    results()
