"""Summarize the registered CORPRES/JD2 comparison and record provenance."""

import argparse
import csv
import statistics
from pathlib import Path

from research_common import artifact_inventory, save_json, sha256, utc_now


NAMES = {"hubert": "HuBERT-Soft", "contentvec-l0": "ContentVec L0",
         "contentvec-l12": "ContentVec L12", "wavjepa": "WavJEPA L12", "wavlm": "WavLM Large", "mms": "MMS-300M"}


def read(path):
    import json
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summary(run):
    natural = [r for r in rows(run/"tables/corpres.csv") if r["fold"] == "test"]
    jd2 = [r for r in rows(run/"tables/jd2.csv") if r["qualified"] == "True"]
    readouts = [r for r in rows(run/"tables/phoneme_readouts.csv") if r["fold"] == "test"]
    results = {}
    for name in dict.fromkeys(r["encoder"] for r in readouts):
        measures = [r for r in natural if r["encoder"]==name]
        head = [r for r in readouts if r["encoder"]==name]
        decoder = {field:statistics.mean(float(r[field]) for r in head) for field in ("accuracy", "macro_accuracy")}
        grouped = {}
        for steps in ("1","2","3"):
            group = [r for r in measures if r["steps"]==steps]
            mid = {mode:[r for r in group if r["mode"]==mode and r["width"]=="96"]
                   for mode in ("command","no_action","donor","source_mean")}
            fields = ("accuracy","mse","mse_p50","mse_p90")
            if steps != "1":
                fields += ("order_mse",)
            modes = {mode:{key:statistics.mean(float(r[key]) for r in items)
                           for key in fields}
                     for mode,items in mid.items()}
            for mode in ("identity","target_mean","true_target"):
                items = [r for r in group if r["mode"]==mode]
                modes[mode] = {key:statistics.mean(float(r[key]) for r in items) for key in ("accuracy","mse")}
            pair = {(r["mode"],r["width"],r["seed"]):r for r in group}
            gaps = [100*(float(r["accuracy"])-float(pair["donor",r["width"],r["seed"]]["accuracy"]))
                    for r in group if r["mode"]=="command"]
            mse_gain = [100*(1.-float(r["mse"])/float(pair["donor",r["width"],r["seed"]]["mse"]))
                        for r in group if r["mode"]=="command"]
            grouped[steps] = dict(modes=modes,pairs=int(mid["command"][0]["pairs"]),
                                  route_rows=int(mid["command"][0]["route_rows"]),
                                  donor_accuracy_gain_pp_range=[min(gaps),max(gaps)],
                                  donor_mse_improvement_pct_range=[min(mse_gain),max(mse_gain)])
        synthetic = {}
        for family in sorted({r["family"] for r in jd2 if r["encoder"]==name}):
            eligible = [r for r in jd2 if r["encoder"]==name and r["family"]==family]
            fixed = {(r["width"],r["seed"]):float(r["mse"]) for r in eligible if r["mode"]=="scratch"}
            total = {}
            for mode in ("scratch","corpres","corpres_no_action"):
                group = [r for r in eligible if r["mode"]==mode]
                errors = [100*(float(r["mse"])/fixed[r["width"],r["seed"]]-1.) for r in group]
                total[mode] = dict(max_hits=max(int(r["hits"]) for r in group),n=int(group[0]["n"]),
                                   max_upper=max(float(r["upper"]) for r in group),
                                   min_intermediate=min(int(r["intermediate_hits"]) for r in group),
                                   max_intermediate=max(int(r["intermediate_hits"]) for r in group),
                                   mean_squared_l2_range=[min(float(r["mse"]) for r in group),
                                                          max(float(r["mse"]) for r in group)],
                                   median_pct_error_change=statistics.median(errors),
                                   pct_error_changes=errors,
                                   settings_improved=sum(e<0 for e in errors))
            synthetic[family] = total
        results[name] = dict(decoder=decoder,corpres=grouped,jd2=synthetic)
    save_json(run/"summary.json",results)
    return results


def figures(run, data):
    import numpy as np
    from render_formal_b1_report import plt, save_figure

    palette = ("#147c71","#8c564b","#687388","#8064a2")
    modes = ("command","no_action","donor","true_target")
    categories = ("С командой","Без команды","Чужой вход той же метки","Настоящий целевой вектор")
    x = np.arange(3)
    labels = {name:NAMES.get(name,name) for name in data}
    fig, axes = plt.subplots(1,len(data),figsize=(11 if len(data)>1 else 7,3.4),
                             squeeze=False,sharey=True,layout="constrained")
    axes = axes[0]
    for ax,(name, label) in zip(axes,labels.items(),strict=True):
        for mode,color,category in zip(modes,palette,categories,strict=True):
            y = [100*data[name]["corpres"][str(s)]["modes"][mode]["accuracy"] for s in (1,2,3)]
            ax.plot(x,y,"o-",color=color,label=category,ms=4)
        ax.set(title=label,xticks=x,xticklabels=("1","2","3"),ylim=(0,100),xlabel="Шаги")
        ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Точность метки CORPRES, %")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False,fontsize=8)
    save_figure(fig,run/"figures/corpres_phoneme_transfer")

    family_names = {"iu":"и→у","vz":"в→з","tn":"т→н","pk":"п→к"}
    short = {"hubert":"HuBERT","contentvec-l0":"CV L0","contentvec-l12":"CV L12","wavjepa":"WavJEPA",
             "wavlm":"WavLM","mms":"MMS"}
    combinations = [(name,family,short.get(name,name)) for name,value in data.items() for family in value["jd2"]]
    if not combinations:
        return
    fig,ax = plt.subplots(figsize=(10,3.8),layout="constrained")
    for i,(name,family,_) in enumerate(combinations):
        cell = data[name]["jd2"][family]
        for mode,color,shift,title in (
                ("corpres",palette[0],-.17,"CORPRES с командами"),
                ("corpres_no_action",palette[1],.17,"CORPRES без команд")):
            errors = cell[mode]["pct_error_changes"]
            ax.scatter([i+shift]*len(errors),errors,s=17,alpha=.65,color=color,label=title if not i else None)
            ax.scatter(i+shift,cell[mode]["median_pct_error_change"],marker="_",s=155,color=color,lw=2.5)
    ax.axhline(0,color=".3",ls="--",lw=1)
    ax.set(xticks=np.arange(len(combinations)),xticklabels=[f"{label}\n{family_names[family]}" for _,family,label in combinations],
           ylabel="Изменение ошибки JD2, %")
    ax.grid(axis="y",alpha=.25)
    ax.legend(loc="best",frameon=False,ncols=2,fontsize=8)
    save_figure(fig,run/"figures/jd2_initialization")


def record(run, extract, cache, commit, kind):
    panel = read(extract/"panel.json")
    encoders = [read(extract/f"{name}-encoding.json") for name in ("hubert","contentvec","wavjepa")]
    cfg = read(Path("configs/corpres_route_transfer_v1.json"))
    data = [dict(id=(cache/item["file"]).as_posix(),sha256=item["sha256"])
            for item in (panel["tokens"],panel["waveforms"],panel["sources"])]
    data.extend(dict(id=(cache/f"{key}.npy").as_posix(),sha256=value) for model in encoders for key,value in model["vectors"].items())
    data.append(dict(id=cfg["inventory"],sha256=panel["inventory_sha256"]))
    data.append(dict(id="configs/corpres_route_transfer_v1.json",sha256=panel["config_sha256"]))
    prepared = Path(cfg["corpus"])/"prepared.json"
    data.append(dict(id=prepared.as_posix(),sha256=sha256(prepared),corpus_parts=read(prepared)["parts"]))
    revisions = {"hubert":"hubert-soft-0d54a1f4","contentvec":"innnky/contentvec@0e23fcd",
                 "wavjepa":"labhamlet/wavjepa-base@6be4a5093f6c9adbbd55e00b6e5b8f067aa03345"}
    models = [dict(name=r["model"],revision=revisions[r["model"]],weights_sha256=r["checkpoint_sha256"]) for r in encoders]
    runtime = encoders[-1]["environment"]
    if kind=="training":
        fit = read(run/"fit.json")
        runtime = fit["environment"]
        data.extend(dict(id=r["path"],sha256=r["sha256"]) for r in fit["training_inputs"]+read(run/"evaluation_inputs.json"))
        data.extend(dict(id=key,sha256=value) for key,value in fit["route_sources"].items())
        data.append(dict(id=extract.as_posix()+"/manifest.json",sha256=sha256(extract/"manifest.json")))
    save_json(run/"manifest.json",{
        "schema_version":1,"run_id":run.name,"status":"completed","kind":kind,"created_utc":utc_now(),
        "code":{"repository":"https://github.com/Cogniscy/AWM_test","commit":commit,"dirty":False,"source_files":{}},
        "environment":runtime,
        "randomness":{"seeds":[cfg["seed"],*cfg["seeds"]] if kind=="training" else [cfg["seed"]],
                      "note":"Shared tokens, pairs and paired initialization/shuffle seeds where applicable."},
        "data":data,"models":models,"commands":(run/"commands.txt").read_text(encoding="utf-8").splitlines(),
        "artifacts":artifact_inventory(run),
        "reproducibility":{"level":"completed_stage_with_sources_and_exact_commands",
                           "limitations":["CORPRES archive, encoder weights and caches are external.",
                                          "Natural pairs across utterances do not observe the physical counterfactual.",
                                          "The registered JD2 panel was previously evaluated."]},
    })


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("summary","figures","extraction-manifest","training-manifest"),required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--extraction",type=Path)
    parser.add_argument("--cache",type=Path,default=Path("local-data/corpres-route-transfer"))
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.phase=="summary":
        summary(args.run)
    elif args.phase=="figures":
        figures(args.run,read(args.run/"summary.json"))
    else:
        extraction = args.run if args.phase=="extraction-manifest" else args.extraction
        kind = "embedding_extraction" if args.phase=="extraction-manifest" else "training"
        record(args.run,extraction,args.cache,args.commit,kind)
