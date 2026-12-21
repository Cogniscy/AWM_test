"""Plot calibrated endpoint and donor diagnostics directly from protocol 4 tables."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from state4_panel import RUN, CELLS

LABELS = {
    "D0":"Среднее по команде", "C":"Средний сдвиг", "D1":"Общий оператор",
    "D2":"Общий + правило", "V":"Частичные движения", "VR":"Частичные + правило",
    "J0":"Отдельные операторы", "J":"Отдельные + частичные", "JR":"J + правило",
    "D3":"Малые пробы", "D4":"Параметры тракта", "D5":"Звук и параметры",
    "D6":"Полные композиции", "D6J":"D6, раздельно", "D6Q":"D6, параметры",
    "M6":"Средний конец композиции"}
NAMES = ["ContentVec L0","Speech-JEPA L3","WavJEPA L12"]
ROUTES = {"iu":"i → u","vz":"v → z","tn":"t → n"}


def export(fig,name):
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ("svg","pdf"):
        fig.savefig(RUN/"figures"/f"{name}.{ext}",bbox_inches="tight",
                    metadata={"Date":None} if ext=="svg" else {"CreationDate":None})
    plt.close(fig)


def figure():
    plt.rcParams.update({"svg.hashsalt":"jd2-state4","font.size":10,
                         "axes.spines.top":False,"axes.spines.left":False,
                         "axes.spines.bottom":False,"axes.spines.right":False})
    with (RUN/"tables/summary.csv").open(encoding="utf-8") as file:
        data = {(r["mode"],r["encoder"],r["route"]):r for r in csv.DictReader(file)}
    assert len(data)==112
    cmap = LinearSegmentedColormap.from_list("hits",["#f2f5f7","#93ced2","#0b625f"])
    ratio = LinearSegmentedColormap.from_list("log_ratio",["#b6deda","#fbfaf4","#f0b78a","#9b3c23"])
    for filename,pair,header,caption in [
        ("composition",[("hits","Успехи из 48"),("worst_p50","Медиана ошибки / допуск")],
         "Прогноз конечного вектора после двух действий",
         "Для каждой позы взят максимум по обоим шумам, двум ошибкам конца и расхождению порядков. Меньшая ошибка лучше."),
        ("diagnostics",[("teacher","Истинный промежуточный вектор"),("donor","Подмена исходной позы")],
         "Откуда берётся точность композиции?",
         "Число успешных поз из 48. Слева задан истинный вход второго шага. Справа исходные данные взяты у другой позы.")]:
        fig,axes = plt.subplots(1,2,figsize=(13.2,8.5))
        fig.subplots_adjust(left=.245,right=.99,top=.795,bottom=.115,wspace=.07)
        fig.text(.017,.95,header,fontsize=17,weight="bold",color="#14384c")
        for idx,(field,title) in enumerate(pair):
            ax = axes[idx]
            ax.set_title(title,pad=54,loc="left",weight="bold",fontsize=13,color="#16415b")
            for x0,name in zip([1,4,6],NAMES):
                ax.text(x0,-1.47,name,ha="center",va="bottom",fontsize=9,weight="bold")
            ax.set_xticks(range(len(CELLS)),[ROUTES[f] for _,f in CELLS])
            ax.xaxis.tick_top()
            ax.tick_params(length=0,pad=6)
            ax.set_yticks(range(16),[f"{k}    {label}" for k,label in LABELS.items()] if not idx else [])
            ax.set_ylim(15.5,-.5)
            ax.set_xlim(-.5,6.5)
            for i,k in enumerate(LABELS):
                for j,(key,f) in enumerate(CELLS):
                    row = data[k,key,f]
                    value = float(row[field])
                    bg = cmap(value/48)
                    msg = str(int(value))
                    if field=="worst_p50":
                        bg = ratio(np.clip((np.log2(max(value,1e-6))+1)/3.3,0,1))
                        msg = f"{value:.2f}".replace(".",",")
                    if row["status"]=="unrated":
                        bg,msg = (.82,.82,.82,1.),"—"
                    ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=bg,edgecolor="white",lw=1))
                    ax.text(j,i,msg,ha="center",va="center",color="white" if sum(bg[:3])<1.6 else "#112e44")
            for j in (2.5,5.5):
                ax.axvline(j,color="white",lw=4)
            for i in (1.5,5.5,8.5,11.5):
                ax.axhline(i,color="#aab9bd",lw=1)
        fig.text(.018,.058,caption,fontsize=10,color="#14384c")
        fig.text(.018,.027,"JD2   /   Для подтверждения превышения порога 75% нужно 46 из 48.   •   Прочерк означает непригодный эталон.",color="#536674")
        export(fig,filename)


def identity():
    """Summarize exploratory, non-independent substitutions separately."""
    with (RUN/"tables/identity.csv").open(encoding="utf-8") as file:
        by_mode = {(r["encoder"],r["route"],r["mode"]):r for r in csv.DictReader(file)}
    with (RUN/"tables/templates.csv").open(encoding="utf-8") as file:
        fixed = {(r["encoder"],r["route"],r["prior_percent"]):r for r in csv.DictReader(file)}
    fig,ax = plt.subplots(figsize=(11.5,5.25))
    fig.subplots_adjust(left=.04,right=.96,top=.75,bottom=.22)
    ink,sub,teal,orange = "#14384c","#526775","#05756e","#a44a24"
    fig.text(.04,.91,"Насколько важна исходная поза для прогноза?",fontsize=17,weight="bold",color=ink)
    fig.text(.04,.845,"JD2   /   Обучение на частичных движениях. В каждой строке один слой и одно направление.",color=sub,fontsize=11)
    labels = ["Свой звук","Чужой звук","Свой звук","Чужой звук","50%","50% и 90%","90%"]
    centers = [2.4,3.8,5.6,7.0,8.75,10,11.25]
    for a,b,group in [(0,1,"Общий + правило"),(2,3,"Раздельные + правило"),(4,6,"Один вектор без звука")]:
        ax.text((centers[a]+centers[b])/2,-1.62,group,ha="center",weight="bold",color=ink,fontsize=11)
    for c,label in zip(centers,labels):
        ax.text(c,-.86,label,ha="center",color=sub)
    for i,(enc,f) in enumerate(CELLS):
        names = {"contentvec":NAMES[0],"speech_jepa":NAMES[1],"wavjepa":NAMES[2]}
        if i in (0,3,6):
            ax.text(-.92,i,names[enc],va="center",weight="bold",color=ink)
        ax.text(1.11,i,ROUTES[f],ha="center",va="center",color=ink)
        values = []
        for m in ("VR","JR"):
            r = by_mode[enc,f,m]
            values.extend([(int(r["hits"]),48),(int(r["other_hits"]),int(r["other_total"]))])
        values.extend((int(fixed[enc,f,k]["hits"]),48) for k in ("50","both","90"))
        for j,(c,(a,b)) in enumerate(zip(centers,values)):
            w = 1.36 if j<4 else 1.21
            tint = teal if j<4 else orange
            ax.add_patch(plt.Rectangle((c-w/2,i-.46),w,.92,facecolor=tint,alpha=.045+.83*a/b))
            ax.text(c,i,f"{a} / {b}",ha="center",va="center",color="white" if a/b>=.73 else ink,
                    fontsize=9.7,weight="bold" if a==b else "normal")
    for i in [2.5,5.5]:
        ax.axhline(i,color="#aab9bd",lw=1)
    ax.set(xlim=(-.95,11.93),ylim=(6.55,-1.89))
    ax.axis("off")
    fig.text(.04,.13,"Для каждой из 48 целей взяты прогнозы по 47 чужим позам. Эти 2 256 подмен зависимы.",color=ink)
    fig.text(.04,.078,"Справа усреднены обучающие цели обоих порядков при указанной доле первого движения.",color=ink)
    fig.text(.04,.026,"Дополнительный анализ после проверки основного критерия. Чем темнее ячейка, тем выше доля успехов.",color=sub)
    export(fig,"identity")


if __name__=="__main__":
    figure()
    identity()
