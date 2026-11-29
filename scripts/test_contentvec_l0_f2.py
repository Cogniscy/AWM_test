"""Score two frozen ContentVec L0 operators after the independent F2 gate."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from audit_h4_family import summarize_strata
from contentvec_hidden_diagnostic import PATHS, check_panel, frozen_model, read_vectors
from contentvec_l0_f2 import FREEZE, RULE, RUN as CAL
from h4_f2_transfer import project
from h4_resonance import physical_panel
from research_common import save_json, sha256
from score_h4_hubert_routes import read_json, write_rows
from train_hubert_hidden_steps import HELD, OLD, ROUTES, TRAIN, fit, panel_vectors, rollout

PANEL = Path("configs/contentvec_l0_f2_test_v1.json")
RUN = Path("experiments/runs/2026-11-29_contentvec-l0-f2-test")
CACHE = Path("local-data/contentvec-l0-f2-test")


def refs():
    qualification = CAL / "results/qualification.json"
    trained = read_json(FREEZE / "frozen.json")
    data = read_json(qualification)
    if not data["passed"] or trained["weights_sha256"] != data["weights_sha256"]:
        raise ValueError("Independent L0 qualification has not passed")
    if sha256(Path(trained["weights"])) != data["weights_sha256"]:
        raise ValueError("Frozen readout changed")
    return trained, qualification


def freeze():
    reader, qualification = refs()
    protocol = read_json(PANEL)
    states_path = OLD / "results/states.json"
    states = read_json(states_path)
    vectors = CACHE.parent / f"{CACHE.name}-train" / "embeddings.npz"
    encoded = read_json(CACHE.parent / f"{CACHE.name}-train-run" / "results/encoded.json")
    if sha256(vectors) != encoded["sha256"] or encoded["layer"] != 0:
        raise ValueError("Unexpected L0 training vectors")
    train = panel_vectors(states, read_vectors(vectors, states), TRAIN)
    train_ids = [dict(source=r["id"], target=t, flags="".join(map(str, f)))
                 for f in TRAIN for r, t in zip(train["sources"], train["target_ids"][f], strict=True)]
    from audit_h4_family import csv_rows
    baseline = OLD.parent / "2026-11-19_hubert-capacity/tables/training_targets.csv"
    if train_ids != list(csv_rows(baseline)):
        raise ValueError("The training half differs from the earlier physical protocol")
    models = {}
    for mode in ("variable", "no_action"):
        model = fit(train, protocol, protocol["width"], mode, protocol["seed"], "native")
        path = CACHE.parent / f"{CACHE.name}-{mode}.pt"
        torch.save(model.state_dict(), path)
        models[mode] = dict(relative_path=path.as_posix(), weights_sha256=sha256(path),
                            parameters=sum(x.numel() for x in model.parameters()))
    save_json(FREEZE / "operators.json", dict(models=models, qualification_sha256=sha256(qualification),
              readout_sha256=reader["weights_sha256"], protocol_sha256=sha256(PANEL),
              training_states_sha256=sha256(states_path), training_embeddings_sha256=sha256(vectors),
              training_pairs=len(train_ids)))


@torch.inference_mode()
def evaluate():
    reader, qualification = refs()
    frozen = read_json(FREEZE / "operators.json")
    if (frozen["protocol_sha256"] != sha256(PANEL) or frozen["qualification_sha256"] != sha256(qualification)
            or frozen["readout_sha256"] != reader["weights_sha256"]):
        raise ValueError("Independent test inputs changed after freeze")
    protocol = read_json(PANEL)
    states = read_json(RUN / "results/states.json")
    check_panel(PANEL, RUN, states)
    cal_states = read_json(CAL / "results/states.json")
    for key in ("base", "noise_seed", "q"):
        serialize = lambda row: tuple(row[key]) if key == "q" else row[key]
        if {serialize(r) for r in states} & {serialize(r) for r in cal_states}:
            raise ValueError(f"Test overlaps qualification in {key}")
    if sha256(CACHE / "embeddings.npz") != read_json(RUN / "results/encoded.json")["sha256"]:
        raise ValueError("Test embeddings changed")
    test = panel_vectors(states, read_vectors(CACHE / "embeddings.npz", states), [HELD[x] for x in PATHS])
    x = test["z"]
    truth = dict(zip((r["id"] for r in states), physical_panel(states, read_json(RUN / "results/summary.json")), strict=True))
    cal_truth = dict(zip((r["id"] for r in cal_states),
                        physical_panel(cal_states, read_json(CAL / "results/summary.json")), strict=True))
    medians = defaultdict(list)
    cal_index = {(r["base"], r["noise_seed"], tuple(r["flags"])):r["id"] for r in cal_states}
    for row in cal_states:
        flags = tuple(row["flags"])
        base_key = (row["base"], row["noise_seed"], (0,0,0))
        medians[row["category"],flags].append(cal_truth[row["id"]] - cal_truth[cal_index[base_key]])
    nets = {name:frozen_model(info, x.shape[1], protocol["width"], name != "no_action")
            for name,info in frozen["models"].items()}
    report, details = [], []
    rule = read_json(RULE)
    with np.load(reader["weights"]) as instrument:
        observed = project(x.numpy(), instrument)
        for route in PATHS:
            flags = HELD[route]
            endpoints = test["targets"][flags]
            delta = np.array([truth[t] - truth[r["id"]] for r,t in zip(test["sources"], test["target_ids"][flags], strict=True)])
            actual = project(endpoints.numpy(), instrument) - observed
            cat = np.array([r["category"] for r in test["sources"]])
            qualified = (float(np.quantile(abs(actual-delta), .90)) <= rule["tau_hz"] and
                         min(float(np.median(abs(delta[cat==c]))) for c in "aiu") >= rule["min_effect_hz"])
            outputs = {name: project(rollout(model,x,ROUTES[route]).numpy(),instrument)-observed
                       for name,model in nets.items()}
            outputs.update(actual_end=actual, identity=np.zeros_like(delta),
                           category_median=np.array([np.median(medians[c, flags]) for c in cat]))
            for name,estimate in outputs.items():
                err = abs(estimate-delta)
                hit = err <= rule["tau_hz"]
                by_base = defaultdict(list)
                for row, y, p, e, h in zip(test["sources"],delta,estimate,err,hit,strict=True):
                    by_base[row["category"],row["base"]].append(int(h))
                    details.append(dict(model=name,route=route,base=row["base"],category=row["category"],
                                        noise=row["noise_seed"],truth=y,estimate=p,absolute_error=e,hit=int(h)))
                count = protocol["bases_per_category"]
                assert len(by_base)==3*count and all(len(v)==2 for v in by_base.values())
                clusters = [[float(np.mean(v)) for (label,_),v in by_base.items() if label==c] for c in "aiu"]
                rate, radius, upper = summarize_strata(clusters, .05, 2*len(PATHS)*len(outputs))
                lower = max(0.,rate-radius)
                report.append(dict(model=name,route=route,qualified=qualified,bases=len(by_base),hits=int(hit.sum()),
                                   noise_trials=len(hit),rate=rate,lower=lower,upper=upper,threshold=.75,
                                   median_error=float(np.median(err)),p90_error=float(np.quantile(err,.90)),
                                   c1_rejected=qualified and upper < .75))
    write_rows(RUN / "tables/f2_forecast.csv",report)
    write_rows(RUN / "tables/f2_per_pair.csv",details)
    save_json(RUN / "results/decision.json", dict(qualified_by_route={r["route"]:r["qualified"] for r in report},
              rejected=[k for k in nets if any(r["model"]==k and r["c1_rejected"] for r in report)]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, choices=("freeze","evaluate"))
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    {"freeze":freeze,"evaluate":evaluate}[args.phase]()
