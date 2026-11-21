"""Compare state-only F2 readouts on five leave-one-panel-out ContentVec folds."""

import argparse
import csv
import itertools
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from build_formal_b1_design import load_json
from contentvec_h4_f2 import OPEN, REFERENCE, load_panel
from h4_f2_transfer import NAMES, combine, edge_indices, exact_models, geometry_groups, project
from research_common import ROOT, environment, save_json, sha256
from sweep_vtl_tcy import write_csv


def checked_panels(cfg):
    fit = load_json(ROOT / cfg["baseline_fit"] / "results/fit.json")
    paths = []
    panels = {}
    for name in NAMES:
        for directory, key in ((OPEN, "embeddings"), (REFERENCE, "reference")):
            path = directory / f"{name}.npz"
            digest = sha256(path)
            if digest != fit["training_inputs"][name][key]:
                raise ValueError(f"Input hash mismatch: {path}")
            paths.append(dict(id=path.relative_to(ROOT).as_posix(), sha256=digest))
        panel = load_panel(name)
        if (panel["z"].shape != (len(panel["y"]), 768)
                or not np.isfinite(panel["y"]).all() or not np.isfinite(panel["z"]).all()
                or not np.allclose(np.linalg.norm(panel["z"], axis=1), 1, atol=1e-5)):
            raise ValueError(f"Invalid development panel {name}")
        panels[name] = panel
    for first, second in itertools.combinations(panels.values(), 2):
        if any(set(first[key]).intersection(second[key]) for key in ("base", "noise", "ids")):
            raise ValueError("Development panels overlap in base, noise or state ID")
    if sum(len(panel["y"]) for panel in panels.values()) != cfg["development_states"]:
        raise ValueError("Unexpected total development states")
    return panels, paths, fit


def pairs(train):
    contrasts = np.concatenate(list(edge_indices(train).values()), axis=1)
    repeats = np.asarray([pair for group in geometry_groups(train)
                          for pair in itertools.combinations(group, 2)], dtype=int).T
    if np.any(train["y"][repeats[0]] != train["y"][repeats[1]]):
        raise ValueError("The repeat pairs must share their physical F2")
    return contrasts, repeats


def ridge_predictions(x, y, held_x, contrasts, repeats, settings):
    left, right = contrasts
    a, b = repeats
    delta = x[right] - x[left]
    noise = x[b] - x[a]
    gram = (x.T @ x + settings["contrast_weight"] * (delta.T @ delta)
            + settings["noise_weight"] * (noise.T @ noise))
    gram.flat[::len(gram) + 1] += len(x) * settings["penalty"]
    rhs = x.T @ y + settings["contrast_weight"] * (delta.T @ (y[right] - y[left]))
    return held_x @ np.linalg.solve(gram, rhs)


class Readout(nn.Module):
    def __init__(self, dimension, widths):
        super().__init__()
        self.linear = nn.Linear(dimension, 1)
        layers = []
        for width in widths:
            layers.extend((nn.Linear(dimension, width), nn.GELU()))
            dimension = width
        layers.append(nn.Linear(dimension, 1))
        self.nonlinear = nn.Sequential(*layers)

    def forward(self, x):
        return (self.linear(x) + self.nonlinear(x)).squeeze(-1)


def mlp_predictions(x, y, held_x, contrasts, repeats, settings, cfg):
    torch.manual_seed(cfg["torch_seed"])
    device = cfg["mlp_device"]
    x, y, held_x = (torch.as_tensor(array, dtype=torch.float32, device=device)
                    for array in (x, y, held_x))
    left, right = torch.as_tensor(contrasts, device=device)
    a, b = torch.as_tensor(repeats, device=device)
    model = Readout(x.shape[1], settings["widths"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["mlp_learning_rate"],
                                 weight_decay=cfg["mlp_weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["mlp_updates"])
    target_delta = y[right] - y[left]
    for _ in range(cfg["mlp_updates"]):
        estimate = model(x)
        loss = ((estimate - y).square().sum()
                + settings["contrast_weight"] * (estimate[right] - estimate[left] - target_delta).square().sum()
                + settings["noise_weight"] * (estimate[b] - estimate[a]).square().sum()) / len(x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.inference_mode():
        return model(held_x).cpu().numpy()


def fold_predictions(train, held, baseline_parameters, cfg):
    if baseline_parameters is not None:
        baseline = next(exact_models(train, [baseline_parameters]))
        yield "KRR", project(held["z"], baseline)
    z = train["z"].astype(float)
    center = z.mean(axis=0)
    scale = np.sqrt(np.mean((z - center) ** 2))
    x = (z - center) / scale
    held_x = (held["z"] - center) / scale
    y_mean, y_scale = train["y"].mean(), train["y"].std()
    y = (train["y"] - y_mean) / y_scale
    contrasts, repeats = pairs(train)
    for settings in cfg["ridge"]:
        pred = ridge_predictions(x, y, held_x, contrasts, repeats, settings)
        yield settings["id"], y_mean + y_scale * pred
    for settings in cfg["mlp"]:
        pred = mlp_predictions(x, y, held_x, contrasts, repeats, settings, cfg)
        yield settings["id"], y_mean + y_scale * pred.astype(float)


def compare(config, run):
    cfg = load_json(config)
    panels, data, baseline = checked_panels(cfg)
    baseline_parameters = baseline["parameters"]
    baseline_table = ROOT / cfg["baseline_fit"] / "tables/cross_panel.csv"
    with baseline_table.open(newline="", encoding="utf-8") as stream:
        prior = {row["held"]: row for row in csv.DictReader(stream)
                 if int(row["option"]) == baseline["option"]}
    for path in (config, baseline_table, ROOT / cfg["baseline_fit"] / "results/fit.json"):
        data.append(dict(id=path.resolve().relative_to(ROOT).as_posix(), sha256=sha256(path)))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    metrics, predictions = [], []
    for name, held in panels.items():
        train = combine([panel for key, panel in panels.items() if key != name])
        edges = edge_indices(held)
        for model, estimate in fold_predictions(train, held, baseline_parameters, cfg):
            if not np.isfinite(estimate).all():
                raise ValueError(f"Non-finite estimates for {model} on {name}")
            for action, (a, b) in edges.items():
                truth = held["y"][b] - held["y"][a]
                shift = estimate[b] - estimate[a]
                error = np.abs(truth - shift)
                p90 = float(np.quantile(error, .9))
                if model == "KRR" and not np.isclose(p90, float(prior[name][action]), rtol=0, atol=1e-7):
                    raise ValueError(f"Baseline replay mismatch on {name}, {action}")
                metrics.append(dict(model=model, held=name, action=action, n=len(error),
                                    median_hz=float(np.median(error)), p90_hz=p90,
                                    within_tolerance=int((error <= cfg["tau_hz"]).sum())))
                predictions.extend(
                    dict(model=model, held=name, action=action, source=held["ids"][i], target=held["ids"][j],
                         true_hz=t, estimated_hz=s)
                    for i, j, t, s in zip(a, b, truth, shift, strict=True))
            print(name, model, "/".join(f"{r['p90_hz']:.2f}" for r in metrics[-len(edges):]), flush=True)

    ranked = []
    for model in dict.fromkeys(row["model"] for row in metrics):
        rows = [row for row in metrics if row["model"] == model]
        worst = max(rows, key=lambda row: row["p90_hz"])
        ranked.append(dict(model=model, worst_p90_hz=worst["p90_hz"],
                           mean_p90_hz=float(np.mean([row["p90_hz"] for row in rows])),
                           worst_panel=worst["held"], worst_action=worst["action"],
                           cells_within_tau=sum(row["p90_hz"] <= cfg["tau_hz"] for row in rows)))
    ranked.sort(key=lambda row: (row["worst_p90_hz"], row["mean_p90_hz"], row["model"]))
    (run / "tables").mkdir(parents=True, exist_ok=False)
    write_csv(run / "tables/cross_panel.csv", metrics)
    write_csv(run / "tables/contrasts.csv", predictions)
    write_csv(run / "tables/ranking.csv", ranked)
    save_json(run / "results/comparison.json", dict(ranking=ranked, config_sha256=sha256(config),
                                                   baseline_parameters=baseline_parameters))
    save_json(run / "data.json", data)
    save_json(run / "environment.json", dict(**environment(), mlp_device=cfg["mlp_device"],
                                            gpu=(torch.cuda.get_device_name() if cfg["mlp_device"] == "cuda" else None),
                                            numpy_build=str(np.show_config(mode="dicts"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    compare(args.config, args.run)
