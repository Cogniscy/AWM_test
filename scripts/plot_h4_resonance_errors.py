"""Compare matched physical F2 errors for real and predicted HuBERT endpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from render_formal_b1_report import plt, read_rows, save_figure
from research_common import ROOT


MODEL = "variable-128-17-native"
METRIC = "resonance_hz"
ROUTES = {"TCY": "TCY", "LP-TCY": "LP+TCY", "TCY-LP": "LP+TCY"}
FLAGS = {(0, 1, 0): "TCY", (1, 1, 0): "LP+TCY"}
STYLES = {
    "true_endpoint": ("Настоящий конечный вектор", "#006e69", "-"),
    "predicted_endpoint": ("Предсказанный конечный вектор", "#ad4b1d", "--"),
}


def unique_index(rows, key):
    index = {}
    for row in rows:
        k = key(row)
        if k in index:
            raise ValueError(f"Duplicate key: {k}")
        index[k] = row
    return index


def paired_values(run):
    tables = run / "tables"
    design = json.loads((run / "config.json").read_bytes())
    bases = json.loads((run / "results/bases.json").read_bytes())
    states = unique_index(json.loads((run / "results/states.json").read_bytes()), lambda s: s["id"])
    support = {(b["base"], b["category"], int(noise)) for b in bases for noise in design["noise_held"]}
    assignments = {}
    for row in read_rows(tables / "paired_effects.csv"):
        flags = tuple(int(row[k]) for k in ("lp", "tcy", "ja"))
        if flags not in FLAGS:
            continue
        condition = (row["base"], row["category"], int(row["noise_seed"]))
        assigned = (row["source"], row["target"])
        for identifier, expected in zip(assigned, ((0,0,0),flags)):
            state = states[identifier]
            if ((state["base"],state["category"],state["noise_seed"]) != condition
                    or tuple(state["flags"]) != expected):
                raise ValueError(f"State does not match physical assignment: {identifier}")
        key = (FLAGS[flags], condition)
        if key in assignments:
            raise ValueError(f"Duplicate physical assignment: {key}")
        assignments[key] = assigned

    def index_by_states(rows, edge):
        index = unique_index(rows, lambda r:(r["base"],r["category"],int(r["noise"])))
        if set(index) != support:
            raise ValueError(f"Incomplete base/noise support for {edge}")
        return {assignments[edge,key]: row for key,row in index.items()}

    real_rows = [r for r in read_rows(tables / "true_contrasts.csv")
                 if r["metric"] == METRIC and r["stratum"] == "all"]
    predictions = [r for r in read_rows(tables / "acoustic_predictions.csv")
                   if r["model"] == MODEL and r["metric"] == METRIC]
    instrument = {r["edge"]:r for r in read_rows(tables / "instrument.csv")
                  if r["metric"] == METRIC and r["stratum"] == "all"}
    errors = {}
    for route,edge in ROUTES.items():
        real = index_by_states((r for r in real_rows if r["edge"] == edge),edge)
        pred = index_by_states((r for r in predictions if r["route"] == route),edge)
        if real.keys() != pred.keys() or len(pred) != len(support):
            raise ValueError(f"Real and predicted physical endpoint IDs differ for {route}")
        ids = sorted(real)
        truth = np.array([float(real[key]["truth"]) for key in ids])
        np.testing.assert_allclose(truth,[float(pred[key]["truth"]) for key in ids],atol=1e-10,rtol=0)
        observed = np.abs([float(real[key]["estimate"]) for key in ids] - truth)
        predicted = np.abs([float(pred[key]["pred"]) for key in ids] - truth)
        check = instrument[edge]
        np.testing.assert_allclose(np.quantile(observed,.9),float(check["p90"]),rtol=1e-10)
        if check["qualified"] != "True" or len(ids) != int(check["n"]):
            raise ValueError(f"Observer qualification or support mismatch on {edge}")
        errors[route] = {"true_endpoint":observed, "predicted_endpoint":predicted}
    taus = {float(instrument[edge]["tau"]) for edge in ROUTES.values()}
    if taus != {15.}:
        raise ValueError(f"Unexpected F2 tolerances: {taus}")
    return errors, taus.pop()


def render(run, paper):
    errors, tau = paired_values(run)
    maximum = max(np.max(values) for route in errors.values() for values in route.values())
    right = max(maximum*1.02,tau*2)
    fig, axes = plt.subplots(1,len(ROUTES),figsize=(9.9,3.3),sharex=True,sharey=True,layout="constrained")
    summaries = []
    for ax,(route,by_endpoint) in zip(axes,errors.items()):
        for source,values in by_endpoint.items():
            label,color,style = STYLES[source]
            x = np.r_[0., np.sort(values), right]
            y = np.r_[0., np.arange(1,len(values)+1)/len(values), 1.]
            ax.step(x,y,where="post",ls=style,color=color,lw=1.6,label=label)
            summaries.append(dict(route=route,endpoint=source,model=MODEL if source=="predicted_endpoint" else "",
                                  n=len(values),median_hz=np.median(values),p90_hz=np.quantile(values,.9),
                                  tau_hz=tau,hits=int((values<=tau).sum())))
        ax.axvline(tau,ls=":",lw=1.2,color="#464b51",label="Допуск 15 Гц")
        ax.set_xscale("symlog",linthresh=tau,linscale=.58)
        ax.set_xticks([0,15,50,150,500],["0","15","50","150","500"])
        ax.set(xlim=(0,right), ylim=(0,1.02), title=route.replace("-"," → "))
        ax.grid(axis="y",lw=.6,alpha=.25)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    axes[0].set_ylabel("Накопленная доля пар")
    fig.supxlabel("Абсолютная ошибка изменения F2, Гц",fontsize=10)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=3,loc="outside upper center",frameon=False,fontsize=8)
    save_figure(fig, paper / "figures/h4_resonance_errors")
    destination = paper / "tables/h4_resonance_errors.csv"
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT / "experiments/runs/2026-11-19_h4-f2-v2-test")
    p.add_argument("--paper",type=Path,default=ROOT / "paper")
    args = p.parse_args()
    render(args.run,args.paper)
