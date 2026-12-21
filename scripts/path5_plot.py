"""Plot the actual graph and calibrated block-level results."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from path5_panel import RUN

INK = "#13354b"
TEAL = "#006c67"
CLAY = "#a44125"
MUTED = "#456275"
LABELS = {"D1":"Одиночные действия","D2":"Одиночные + правило","V":"Частичные движения",
          "VR":"Частичные + правило","J0":"Раздельные операторы","J":"Раздельные, частичные",
          "JR":"Раздельные, частичные + правило","D6":"Полное обучение","D6J":"Полное, раздельные",
          "copy":"Копия входа","shift":"Средний сдвиг","path":"Только путь",
          "state":"Только класс старта","pair":"Класс старта и путь"}
plt.rcParams.update({"svg.hashsalt":"jd2-path5","font.size":11,"text.color":INK})


def export(fig,name):
    (RUN/"figures").mkdir(exist_ok=True)
    for ext in ("svg","pdf"):
        fig.savefig(RUN/f"figures/{name}.{ext}",bbox_inches="tight",
                    metadata={"Date":None} if ext=="svg" else {"CreationDate":None})
    plt.close(fig)


def graph():
    fig,ax = plt.subplots(figsize=(11,6.6))
    ax.set(xlim=(0,12),ylim=(-1.45,9.95))
    ax.axis("off")
    def label(x,y,t,col=INK):
        ax.add_patch(FancyBboxPatch((x-.71,y-.30),1.42,.60,boxstyle="round,pad=.06,rounding_size=.13",
                                   fc=col,ec="none",zorder=3))
        ax.text(x,y,t,ha="center",va="center",color="white",weight="bold",zorder=4)
    def link(x,y,x1,y1,t):
        ax.plot([x,x1],[y,y1],color="#7395a1",lw=1.6)
        ax.text((x+x1)/2,(y+y1)/2,t,color=MUTED,ha="center",va="center",
                bbox={"facecolor":"white","edgecolor":"none","pad":1},weight="bold")
    ax.text(.05,9.6,"Одинаковые команды, восемь разных целей",fontsize=17,weight="bold")
    for x,title in zip([1,4,7],["Начало","Шаг 1","Шаг 2"]):
        ax.text(x,8.85,title,ha="center",weight="bold")
    for y,c,voiced in [(6.55,"t","d"),(2.15,"s","z")]:
        label(1,y,"a"+c+"a")
        for sign,cmd,head in [(1,"V","a"+voiced),(-1,"E","i"+c)]:
            v = y+sign
            color = TEAL if sign==1 else CLAY
            link(1,y,4,v,cmd)
            label(4,v,head+"a",color)
            for d,tag in [(.5,"I"),(-.5,"U")]:
                link(4,v,7,v+d,tag)
                label(7,v+d,head+tag.lower(),color)
    for y,t in [(8,"Первая команда"),(4.65,"Вторая команда")]:
        ax.text(8.42,y,t,weight="bold",fontsize=12)
    for y,t in [(7.30,"V   Включить голос"),(6.6,"E   Заменить гласный слева"),(6.13,"      [a] → [i]"),
                (3.95,"I    Заменить гласный справа"),(3.48,"      [a] → [i]"),
                (2.78,"U   Заменить гласный справа"),(2.31,"      [a] → [u]")]:
        ax.text(8.42,y,t,fontsize=10,color=MUTED)
    ax.text(.05,-.55,"Метки обозначают заданную артикуляцию. На входе оператора только вектор звука и текущая команда.",fontsize=10)
    ax.text(.05,-1.12,"Для всех 91 пар вершин проверяем расстояние более двух допусков при любых сочетаниях шумов.",color=MUTED,fontsize=10)
    export(fig,"graph")


def results():
    with (RUN/"tables/summary.csv").open() as file:
        data = {(r["encoder"],r["mode"]):r for r in csv.DictReader(file)}
    for key in ["speech_jepa","wavjepa","contentvec"]:
        if data[key,"D1"]["qualified"]!="True":
            continue
        fig,ax = plt.subplots(figsize=(12,7.7))
        ax.axis("off")
        ax.set(xlim=(-.4,12.95),ylim=(-1.4,17.4))
        names = {"speech_jepa":"Speech-JEPA L3","contentvec":"ContentVec L0","wavjepa":"WavJEPA L12"}
        ax.text(-.36,16.75,names[key]+"    /    Точность прогноза на различимых путях",fontsize=16,weight="bold")
        n = data[key,"D1"]["n"]
        ax.text(-.36,15.95,f"{n} блоков × 8 путей. Для успеха нужны попадания при обоих шумах. Значения в процентах.",color=MUTED)
        axes = [("first","Шаг 1"),("end","Конец"),("joint","Оба шага"),("swap_start","Чужой старт"),
                ("swap_first","Смена 1"),("swap_second","Смена 2"),("nearest","Ближайшая")]
        for j,(k,title) in enumerate(axes):
            ax.text(4.5+1.29*j,14.95,title,weight="bold",fontsize=9.4,ha="center")
        for i,(mode,label) in enumerate(LABELS.items()):
            row = data[key,mode]
            y = 14.15-i*.97
            ax.text(-.36,y,label,va="center",fontsize=10)
            for j,(k,_) in enumerate(axes):
                v = float(row[k])
                x = 4.5+1.29*j
                ax.add_patch(plt.Rectangle((x-.63,y-.46),1.26,.92,facecolor=TEAL if j<3 else CLAY if j<6 else INK,
                                            alpha=.045+.91*v/100))
                ax.text(x,y,f"{v:.1f}".replace(".",","),ha="center",va="center",
                        weight="bold" if j==2 else "normal",color="white" if v>64 else INK,fontsize=10)
            if i in (3,6,8,10):
                ax.axhline(y-.485,color="#aab9bd",lw=1)
        ax.text(-.36,.34,"В трёх столбцах с подменами указана точность обоих шагов после замены старта или одной команды.",fontsize=10)
        ax.text(-.36,-.31,"Справа показан выбор ближайшей цели из восьми по конечному вектору без требования попасть в допуск.",fontsize=10)
        ax.text(-.36,-.96,"Три нижних контроля используют полные обучающие цели. Два последних получают метку исходного согласного.",fontsize=10,color=MUTED)
        export(fig,key)


if __name__=="__main__":
    graph()
    results()
