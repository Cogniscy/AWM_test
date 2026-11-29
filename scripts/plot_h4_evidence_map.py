"""Build a cross-encoder map using explicit H4 qualifications and scoring units."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path("experiments/runs")
RUN = ROOT / "2026-11-29_h4-evidence-map"
NAMES = ("iu", "vz", "tn", "pk")
IPA = ("и→у", "в→з", "т→н", "п→к")
F2 = ("TCY", "LP-TCY", "TCY-LP")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paths():
    old = ROOT / "2026-11-21_h4-route-observability-audit/tables/corrected_effect_decisions.csv"
    for name, folder in (
        ("HuBERT-Soft", "2026-11-21_h4-hubert-continuous-routes"),
        ("ContentVec L0", "2026-11-21_h4-contentvec-continuous-routes/l0"),
        ("ContentVec L12", "2026-11-21_h4-contentvec-continuous-routes/l12"),
        ("WavJEPA L12", "2026-11-21_h4-wavjepa-continuous-routes/l12"),
        ("Speech-JEPA L12", "2026-11-21_h4-speech-jepa-continuous-routes/l12"),
    ):
        p = ROOT / folder / "tables"
        yield name, p / "held_decisions.csv", p / "timing_matched_effects.csv", old
    speech = ROOT / "2026-11-29_h4-speech-jepa-layer-audit/speechjepa"
    if (speech / "decision.json").is_file():
        import json
        for name, outcome in json.loads((speech / "decision.json").read_bytes()).items():
            if name != "L12" and outcome["status"] == "evaluated":
                p = speech / name.lower() / "tables"
                yield "Speech-JEPA " + name, p / "held_decisions.csv", p / "effect_decisions.csv", None
    for name, base, score, effect in (
        ("WavLM L0", "2026-11-22_h4-wavlm-continuous-routes", "l0", ""),
        ("WavLM L24", "2026-11-22_h4-wavlm-continuous-routes", "l24", "literature"),
        ("MMS-300M L0", "2026-11-22_h4-mms-continuous-routes", "l0", ""),
        ("CPC conv", "2026-11-29_h4-new-ssl-routes", "cpc/lconv", "cpc/lconv"),
        ("CPC LSTM", "2026-11-29_h4-new-ssl-routes", "cpc/llstm", "cpc/llstm"),
        ("Pantagruel L6", "2026-11-29_h4-new-ssl-routes", "pantagruel/l6", "pantagruel/l6"),
        ("w2v-BERT L18", "2026-11-29_h4-new-ssl-routes", "w2vbert/l18", "w2vbert/l18"),
    ):
        yield name, ROOT / base / score / "tables/held_decisions.csv", ROOT / base / effect / "tables/effect_decisions.csv", None


def qualify(record):
    return record["qualified"] == "True"


def best(name, metric, route, rows, threshold, sources, unit):
    eligible = [r for r in rows if qualify(r)]
    raw = max(rows, key=lambda r: float(r.get("rate") or -1), default=None)
    winner = max(eligible, key=lambda r: float(r["rate"]), default=None)
    return dict(encoder=name, metric=metric, route=route,
                status="rated" if winner else "unusable_reference" if rows else "untested",
                operator=winner["model"] if winner else "",
                hit_rate=winner["rate"] if winner else "", raw_best=raw["rate"] if raw else "",
                lower=winner.get("lower","") if winner else "", upper=winner["upper"] if winner else "",
                threshold=threshold, n=winner["n"] if winner else raw["n"] if raw else "", unit=unit,
                operators_tested=len(eligible), sources=" | ".join(p.as_posix() for p in sources))


def collect():
    summary, sources = [], set()
    for name, joint, effect, correction in paths():
        endpoint = [r for r in read(joint) if r["input"] == "command" and r["metric"] == "endpoint"]
        effect_rows = [r for r in read(effect) if r["input"] == "command"]
        fx_sources = [effect]
        if correction:
            fixed = {(r["family"],r["model"]):r["corrected_decision"] for r in read(correction)
                     if r["encoder"] == name}
            for r in effect_rows:
                decision = fixed[r["family"],r["model"]]
                if decision == "unidentifiable_input":
                    r["qualified"] = "False"
            fx_sources.append(correction)
        for route in NAMES:
            summary.append(best(name, "joint", route, [r for r in endpoint if r["family"]==route], .75,
                                [joint], "basis; success at both noises"))
            summary.append(best(name, "reaction", route, [r for r in effect_rows if r["family"]==route], .5,
                                fx_sources, "basis; correct pair at both noises"))
        sources.update([joint, *fx_sources])
        data, marker = [], None
        if name == "HuBERT-Soft":
            marker = ROOT / "2026-11-19_h4-f2-v2-test/tables/requirements.csv"
            data = [dict(r, rate=r["hit_rate"], n=r["expected_bases"]) for r in read(marker)
                    if not r["model"].startswith("no_action")]
        elif name == "ContentVec L0":
            path = ROOT / "2026-11-29_contentvec-l0-f2-test/tables/f2_forecast.csv"
            if path.is_file():
                marker = path
                data = [dict(r, n=r["bases"]) for r in read(path) if r["model"]=="variable"]
        elif name == "ContentVec L12":
            marker = ROOT / "2026-11-21_contentvec-f2-qualification/results/qualification.json"
            data = [dict(model="", route=k, qualified="False", rate="", n=72) for k in F2]
        if marker:
            sources.add(marker)
        for route in F2:
            summary.append(best(name,"f2",route,[r for r in data if r["route"]==route], .75,
                                [marker] if marker else [],"basis; average of two noise trials"))
    return summary,sources


def plot(rows):
    models = list(dict.fromkeys(r["encoder"] for r in rows))
    lookup = {(r["encoder"], r["metric"], r["route"]):r for r in rows}
    colormap = LinearSegmentedColormap.from_list("score", ["#fdf3dc","#badcca","#287e78","#145759"])
    fig, axes = plt.subplots(1,3,figsize=(11.3, 6.3),gridspec_kw={"width_ratios":[4,4,3]})
    variants = (
        ("joint", NAMES, IPA, "Точность композиции\nC1 и часть C4 · 75%"),
        ("reaction", NAMES, IPA, "Назначение реакции\nЧасть C2 · порог 50%"),
        ("f2", F2, ("TCY", "LP → TCY", "TCY → LP"), "Физическая точность F2\nC1 · ±15 Гц · 75%"),
    )
    for idx,(ax,(metric,routes,labels,title)) in enumerate(zip(axes, variants, strict=True)):
        for y,name in enumerate(models):
            for x,route in enumerate(routes):
                cell = lookup[name,metric,route]
                status = cell["status"]
                patch = dict(edgecolor="white", linewidth=1.3)
                if status == "rated":
                    p = float(cell["hit_rate"])
                    patch["facecolor"] = colormap(p)
                    text, color = f"{p*100:.0f}%", "white" if p >= .66 else "#163437"
                elif status == "unusable_reference":
                    patch.update(facecolor="#e2e7eb", hatch="///", edgecolor="#c0cbd2")
                    text, color = "н/д", "#51646a"
                else:
                    patch["facecolor"] = "#f7f8f9"
                    text, color = "·", "#b2bdc4"
                ax.add_patch(Rectangle((x-.49,y-.45),.98,.90,**patch))
                ax.text(x,y-.10 if status=="rated" else y,text,ha="center",va="center",color=color,fontsize=8.5,
                        fontweight="bold" if status=="rated" else "normal")
                if status == "rated":
                    ax.text(x,y+.24,f"↑ {100*float(cell['upper']):.0f}%",ha="center",va="center",
                            color=color,alpha=.85,fontsize=6)
        ax.set(xlim=(-.5,len(routes)-.5), ylim=(len(models)-.5,-.5), xticks=range(len(routes)),
               xticklabels=labels, yticks=range(len(models)), yticklabels=models if idx==0 else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=9, pad=5)
        ax.set_title(title,fontsize=11,loc="left",pad=31,fontweight="bold",color="#163437")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=.185,right=.986,bottom=.142,top=.738,wspace=.11)
    fig.text(.185,.946,"H4 на интервенционных панелях JD2",fontsize=17,fontweight="bold",color="#163437")
    fig.text(.185,.90,"Доля успешных основ у лучшего условного оператора по каждому столбцу",fontsize=10,color="#435b62")
    fig.text(.185,.085,"н/д  эталон непригоден     ·  проверка отсутствует     |     Полные C2, C3 и C4 требуют отдельных проверок",
             fontsize=9,color="#435b62")
    fig.text(.185,.044,"↑ верхняя одновременная граница   ·   Назначение реакций показано до сравнения с контролями.",
             fontsize=9,color="#435b62")
    (RUN / "figures").mkdir(parents=True,exist_ok=True)
    save_vector(fig, "h4_evidence_map")
    plt.close(fig)


def save_vector(fig, name):
    with plt.rc_context({"svg.hashsalt": name}):
        fig.savefig(RUN / "figures" / f"{name}.svg", metadata={"Date": None})
    fig.savefig(RUN / "figures" / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})


def sensitivity(path):
    rows = read(path)
    series = {
        "actual_end": ("Истинный конец", "#155f62"),
        "category_median": ("Медиана для гласной", "#9a672e"),
        "variable": ("Оператор с командой", "#6d4c86"),
        "no_action": ("Без команды", "#6f7a84"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(8.8,3.), sharex=True, sharey=True, constrained_layout=True)
    for ax,route,title in zip(axes,F2,("TCY","LP → TCY","TCY → LP"),strict=True):
        for mode,(label,color) in series.items():
            selected = [r for r in rows if r["route"]==route and r["model"]==mode]
            ax.plot([int(r["tolerance_hz"]) for r in selected],[100*float(r["rate"]) for r in selected],
                    color=color,label=label,marker=".",linewidth=1.3)
        ax.axvline(15,color=".62",linewidth=.7,linestyle="--")
        ax.axhline(75,color=".62",linewidth=.7,linestyle=":")
        ax.set(title=title, xlabel="Допуск, Гц", ylim=(-3,103))
        ax.grid(alpha=.14)
    axes[0].set_ylabel("Доля попаданий, %")
    axes[-1].legend(frameon=False,fontsize=7,loc="lower right")
    save_vector(fig, "contentvec_l0_tolerance")
    plt.close(fig)


if __name__ == "__main__":
    rows,sources = collect()
    from research_common import save_json, sha256
    (RUN/"tables").mkdir(parents=True,exist_ok=True)
    with (RUN/"tables/evidence.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
    sweep = ROOT/"2026-11-29_contentvec-l0-f2-test/tables/tolerance_sensitivity.csv"
    if sweep.is_file():
        sensitivity(sweep)
        sources.add(sweep)
    save_json(RUN/"inputs.json",[dict(path=p.as_posix(),sha256=sha256(p)) for p in sorted(sources)])
