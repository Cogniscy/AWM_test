"""Train two fixed ContentVec predictors and evaluate a new diagnostic panel."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from build_formal_b1_design import load_json
from contentvec_h4_f2 import OPEN
from extract_contentvec_h4 import PANELS
from h4_f2_transfer import project
from h4_resonance import physical_panel
from phoneme_embeddings.compositional import SharedPredictor
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv
from train_hubert_hidden_steps import HELD, OLD, ROUTES, RUNS, TRAIN, fit, panel_vectors, rollout

CV_FIT = RUNS / "2026-11-21_contentvec-f2-fit"
CV_CAL = RUNS / "2026-11-21_contentvec-f2-qualification"
HUB_MODELS = RUNS / "2026-11-19_hubert-capacity/models.json"
PATHS = ("TCY", "LP-TCY", "TCY-LP")
MODES = ("variable", "no_action")


def read_vectors(path, states):
    with np.load(path) as archive:
        if list(archive["ids"]) != [s["id"] for s in states]:
            raise ValueError(f"Cached IDs differ in {path}")
        z = archive["z"]
    if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=1), 1., atol=1e-5):
        raise ValueError(f"Nonfinite or non-normalized embeddings in {path}")
    return z


def train_run(config, run, output):
    states = load_json(OLD / "results/states.json")
    vector_file = OPEN / "old.npz"
    expected = load_json(CV_FIT / "results/fit.json")["training_inputs"]["old"]["embeddings"]
    if sha256(vector_file) != expected:
        raise ValueError("Open ContentVec cache hash mismatch")
    train = panel_vectors(states, read_vectors(vector_file, states), TRAIN)
    rows = [dict(source=s["id"], target=t, flags="".join(map(str, flags)))
            for flags in TRAIN for s, t in zip(train["sources"], train["target_ids"][flags], strict=True)]
    with (RUNS / "2026-11-19_hubert-capacity/tables/training_targets.csv").open(newline="") as stream:
        if rows != list(csv.DictReader(stream)):
            raise ValueError("ContentVec training endpoints differ from HuBERT endpoints")
    output.mkdir(parents=True, exist_ok=False)
    (run / "tables").mkdir(parents=True, exist_ok=False)
    models = [load_json(CV_FIT / "models.json")[0]]
    for mode in MODES:
        net = fit(train, config, config["width"], mode, config["seed"], "native")
        path = output / f"{mode}.pt"
        torch.save(net.state_dict(), path)
        with torch.inference_mode():
            train_mse = {}
            for flags, action in zip(TRAIN, ([2], [0, 2], [1, 2]), strict=True):
                mse = (rollout(net, train["z"], action) - train["targets"][flags]).square().mean()
                train_mse["".join(map(str, flags))] = float(mse)
        models.append(dict(id=f"contentvec-{mode}", revision="hidden diagnostic v1",
                           mode=mode, relative_path=path.resolve().relative_to(ROOT).as_posix(),
                           weights_sha256=sha256(path), parameters=sum(p.numel() for p in net.parameters()),
                           train_mse=train_mse))
    write_csv(run / "tables/training_targets.csv", rows)
    save_json(run / "models.json", models)
    save_json(run / "data.json", [dict(id=p.resolve().relative_to(ROOT).as_posix(), sha256=sha256(p))
                                 for p in (vector_file, OLD / "results/states.json")])


def frozen_model(meta, dimension, width, conditional):
    path = ROOT / meta["relative_path"]
    if sha256(path) != meta["weights_sha256"]:
        raise ValueError(f"Model hash mismatch: {path}")
    net = SharedPredictor(dimension, 3, width=width, depth=1, conditional=conditional)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def check_panel(config, run, states):
    if sha256(config) != load_json(run / "config.json")["protocol_sha256"]:
        raise ValueError("New panel does not match the registered protocol")
    spec = load_json(config)
    counts = spec["bases_per_category"] * len(spec["noise_seeds"])
    if len(states) != 9 * counts or any(sum(s["category"] == c for s in states) != 3 * counts for c in "aiu"):
        raise ValueError("Incomplete diagnostic panel")
    q, noise = {tuple(s["q"]) for s in states}, {s["noise_seed"] for s in states}
    prior = [ROOT / folder for folder, _ in PANELS.values()] + [
        CV_CAL, RUNS / "2026-11-19_h4-f2-v2-test", RUNS / "2026-11-19_h4-f2-v2-calibration",
        RUNS / "2026-11-19_h4-frozen-family-test",
    ]
    for folder in prior:
        previous = load_json(folder / "results/states.json")
        if q.intersection(tuple(s["q"]) for s in previous) or noise.intersection(s["noise_seed"] for s in previous):
            raise ValueError(f"New panel overlaps with {folder}")


@torch.inference_mode()
def evaluate(config, run, train, cv_cache, hb_cache):
    states_file = run / "results/states.json"
    states = load_json(states_file)
    check_panel(config, run, states)
    spec = load_json(config)
    values = dict(zip((s["id"] for s in states), physical_panel(states, load_json(run / "results/summary.json"))))
    cv = load_json(train / "models.json")
    hub = {m["id"]: m for m in load_json(HUB_MODELS)}
    cv_obs = load_json(CV_FIT / "models.json")[1]
    hb_obs = dict(id="hubert-f2-krr", revision="cross_noise_f2_v2",
                  relative_path=spec["hubert"]["observer_path"],
                  weights_sha256=spec["hubert"]["observer_sha256"])
    matrices = [
        ("ContentVec", cv_cache, cv[1:], cv_obs, spec["width"]),
        ("HuBERT-Soft", hb_cache, [hub[spec["hubert"][m]] for m in MODES], hb_obs, spec["hubert"]["width"]),
    ]
    rows, summaries = [], []
    for encoder, cache, models, observer, width in matrices:
        test = panel_vectors(states, read_vectors(cache, states), [HELD[path] for path in PATHS])
        x = test["z"]
        net = {mode: frozen_model(meta, x.shape[1], width, mode == "variable")
               for mode, meta in zip(MODES, models, strict=True)}
        path = ROOT / observer["relative_path"]
        if sha256(path) != observer["weights_sha256"]:
            raise ValueError(f"Instrument hash mismatch: {path}")
        with np.load(path) as instrument:
            src = project(x.numpy(), instrument)
            for route in PATHS:
                flags = HELD[route]
                target = test["targets"][flags]
                target_ids = test["target_ids"][flags]
                truth = np.array([values[t] - values[s["id"]] for s, t in zip(test["sources"], target_ids, strict=True)])
                targets = {"actual_end": target, "identity": x}
                targets.update({mode: rollout(model, x, ROUTES[route]) for mode, model in net.items()})
                baseline_mse = float((x - target).square().mean())
                for mode, endpoint in targets.items():
                    change = project(endpoint.numpy(), instrument) - src
                    mse = (endpoint - target).square().mean(dim=1).numpy()
                    error = abs(change - truth)
                    hit = error <= spec["tau_hz"]
                    summaries.append(dict(encoder=encoder, route=route, mode=mode, rows=len(mse),
                                          mse=float(mse.mean()), mse_skill=1. - float(mse.mean()) / baseline_mse,
                                          f2_median_hz=float(np.median(error)), f2_p90_hz=float(np.quantile(error, .9)),
                                          hits=int(hit.sum())))
                    rows.extend(dict(encoder=encoder, route=route, mode=mode, source_id=s["id"], target_id=t,
                                     base=s["base"], category=s["category"], noise=s["noise_seed"], mse=float(m),
                                     true_hz=float(y), predicted_hz=float(z), absolute_error_hz=float(e), hit=int(h))
                                for s, t, m, y, z, e, h in zip(test["sources"], target_ids, mse, truth, change, error, hit, strict=True))
    write_csv(run / "tables/diagnostic.csv", summaries)
    write_csv(run / "tables/predictions.csv", rows)
    save_json(run / "models.json", [*cv, cv_obs, hub["hubert-soft-v0.1"],
                                   *(hub[spec["hubert"][m]] for m in MODES), hb_obs])
    save_json(run / "data.json", [dict(id=p.resolve().relative_to(ROOT).as_posix(), sha256=sha256(p))
                                 for p in (config, states_file, cv_cache, hb_cache, train / "manifest.json",
                                           CV_CAL / "results/qualification.json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    for arg in ("config", "run", "train", "output", "cv-cache", "hb-cache"):
        parser.add_argument(f"--{arg}", type=Path, required=arg in ("config", "run"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.phase == "train":
        train_run(load_json(args.config), args.run, args.output)
    else:
        evaluate(args.config, args.run, args.train, args.cv_cache, args.hb_cache)
