"""Fit and qualify a frozen readout of the VTL vocal-tract second resonance."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from build_vtl_calibration import VocalTractLab
from hubert_hidden_observer import OLD, REP, OBS, RUNS, cached
from replicate_vtl_tcy import distances
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv

API = ROOT / "local-models/vtl/API"
FFT_SIZE = 4096
PENALTY = 1e-5
WIDTH_FACTOR = 0.5
EDGES = {"TCY": (0, 1, 0), "LP+TCY": (1, 1, 0)}


def physical_f2(vtl, q):
    """Interpolate the second local magnitude peak between 100 and 5000 Hz."""
    spectrum_type = ct.c_double * FFT_SIZE
    magnitude, phase = spectrum_type(), spectrum_type()
    vtl.check(vtl.dll.vtlGetTransferFunction(vtl.T(*q), FFT_SIZE, magnitude, phase))
    db = 20 * np.log10(np.maximum(np.array(magnitude[:FFT_SIZE // 2]), 1e-9))
    freq = np.arange(len(db)) * vtl.sr / FFT_SIZE
    peaks = np.flatnonzero((db[1:-1] > db[:-2]) & (db[1:-1] >= db[2:])) + 1
    peaks = peaks[(freq[peaks] > 100) & (freq[peaks] < 5000)]
    if len(peaks) < 2:
        raise ValueError("Fewer than two local VTL resonances in the registered band")
    i = peaks[1]
    offset = 0.5 * (db[i-1] - db[i+1]) / (db[i+1] - 2*db[i] + db[i-1])
    value = float((i+offset) * vtl.sr / FFT_SIZE)
    if not np.isfinite(value) or abs(offset) > 0.500001:
        raise ValueError("Invalid parabolic interpolation at second resonance")
    return value


def physical_panel(states, summary):
    for filename, field in (("VocalTractLabApi.dll", "dll_sha256"), ("JD2.speaker", "speaker_sha256")):
        if sha256(API / filename) != summary[field]:
            raise ValueError(f"VTL fingerprint mismatch for {filename}")
    vtl = VocalTractLab(API)
    by_geometry = {}
    try:
        for state in states:
            q = tuple(state["q"])
            if q not in by_geometry:
                by_geometry[q] = physical_f2(vtl, q)
    finally:
        vtl.close()
    return np.array([by_geometry[tuple(s["q"])] for s in states])


def predict_f2(z, model):
    """Apply the frozen state readout. The final dimension is the embedding."""
    z = np.asarray(z, dtype=float)
    flat = z.reshape(-1, z.shape[-1])
    y = model["origin"] + np.exp(-distances(flat, model["z"]) / model["bandwidth"]) @ model["weights"]
    return y.reshape(z.shape[:-1])


def training_data():
    vectors, targets, index, inputs = [], [], [], []
    for run, archive in ((OLD, "vtl-signed-tcy-observer"), (REP, "vtl-tcy-replication-models")):
        states, z = cached(run)
        values = physical_panel(states, load_json(run / "results/summary.json"))
        vectors.append(z)
        targets.append(values)
        inputs.append(dict(id=run.name, states_sha256=sha256(run/"results/states.json"),
                           embedding_path=f"local-data/{archive}/embeddings.npz",
                           embedding_sha256=sha256(ROOT/"local-data"/archive/"embeddings.npz")))
        for state, value in zip(states, values, strict=True):
            index.append(dict(panel=run.name, id=state["id"], base=state["base"], noise=state["noise_seed"],
                              flags="".join(str(v) for v in state["flags"]), f2_hz=value))
    return np.concatenate(vectors).astype(float), np.concatenate(targets), index, inputs


def fit(run, output):
    z, y, index, inputs = training_data()
    sq_distances = distances(z, z)
    bandwidth = WIDTH_FACTOR * np.median(sq_distances[sq_distances > 0])
    kernel = np.exp(-sq_distances / bandwidth)
    weights = np.linalg.solve(kernel + PENALTY * np.eye(len(z)), y - y.mean())
    output.mkdir(parents=True, exist_ok=False)
    model = output / "frozen_f2.npz"
    np.savez(model, origin=y.mean(), weights=weights, z=z, bandwidth=bandwidth)
    (run / "tables").mkdir(parents=True, exist_ok=True)
    write_csv(run / "tables/training_states.csv", index)
    save_json(run / "data.json", inputs)
    models = [load_json(OLD / "models.json")[0],
              dict(id="vtl-jd2-second-resonance-krr", revision="OLD+REP / kernel ridge v1",
                   relative_path=model.resolve().relative_to(ROOT).as_posix(), weights_sha256=sha256(model))]
    save_json(run / "models.json", models)
    save_json(run / "results/fit.json", dict(weights_sha256=sha256(model), n=len(z), bandwidth=float(bandwidth),
              width_factor=WIDTH_FACTOR, ridge_penalty=PENALTY, fft_size=FFT_SIZE,
              fit_panels=[p["id"] for p in inputs], development_selection_panel=OBS.name))


def contrast_records(states, y, h, flags):
    by_key = {(r["base"], r["noise_seed"], tuple(r["flags"])): i for i,r in enumerate(states)}
    if len(by_key) != len(states):
        raise ValueError("Duplicate base/noise/state")
    records = []
    for (base, noise, f), target in by_key.items():
        if f != flags:
            continue
        source = by_key.get((base, noise, (0,0,0)))
        if source is None:
            continue
        delta, estimate = float(y[target]-y[source]), float(h[target]-h[source])
        records.append(dict(base=base, category=states[source]["category"], noise=noise,
                            source=states[source]["id"], target=states[target]["id"],
                            f2_source_hz=y[source], f2_target_hz=y[target], delta_hz=delta,
                            predicted_hz=estimate, abs_error_hz=abs(estimate-delta)))
    return records


def describe(records, expected):
    if not records:
        return dict(n=0, expected=expected, median_abs_hz=None, p90_error_hz=None)
    return dict(n=len(records), expected=expected,
                median_abs_hz=float(np.median([abs(r["delta_hz"]) for r in records])),
                p90_error_hz=float(np.quantile([r["abs_error_hz"] for r in records], .90)))


def validate(run, panel, embeddings, output, cfg):
    states = load_json(panel / "results/states.json")
    bases = load_json(panel / "results/bases.json")
    noises = set(cfg["noise_seeds"])
    groups = {c:{b["base"] for b in bases if b["category"] == c} for c in "aiu"}
    if set.union(*groups.values()) != {b["base"] for b in bases} or any(
            len(group) != cfg["bases_per_category"] for group in groups.values()):
        raise ValueError("Panel base allocation differs from preregistration")
    for s in states:
        if s["noise_seed"] not in noises or s["base"] not in groups[s["category"]]:
            raise ValueError("Unexpected geometry group or excitation noise")
    if not cfg.get("reused_development", False):
        base_q = {tuple(b["q"]) for b in bases}
        if len(base_q) != len(bases):
            raise ValueError("Repeated validation geometry")
        for prev in (OLD, REP, OBS, RUNS/"2026-11-19_vtl-source-spectrum"):
            previous = load_json(prev/"results/states.json")
            if any(s["noise_seed"] in noises or tuple(s["q"]) in base_q for s in previous):
                raise ValueError(f"Overlap with previously exposed {prev.name}")
    with np.load(embeddings) as archive:
        if list(archive["ids"]) != [s["id"] for s in states]:
            raise ValueError("Embedding state order differs from the panel")
        z = archive["z"]
    model = output / "frozen_f2.npz"
    if sha256(model) != cfg["observer_sha256"]:
        raise ValueError("Observer weights differ from preregistration")
    with np.load(model) as fitted:
        h = predict_f2(z, fitted)
    y = physical_panel(states, load_json(panel / "results/summary.json"))
    (run / "tables").mkdir(parents=True, exist_ok=True)
    write_csv(run / "tables/resonance_states.csv", [dict(id=s["id"], f2_hz=a, estimated_f2_hz=b)
              for s,a,b in zip(states, y, h, strict=True)])
    summary, contrasts = {}, []
    for action, flags in EDGES.items():
        records = contrast_records(states, y, h, flags)
        per_group = cfg["bases_per_category"] * len(noises)
        by_cat = {c:describe([r for r in records if r["category"] == c], per_group) for c in "aiu"}
        overall = describe(records, 3*per_group)
        decision = (overall["n"] == overall["expected"] and overall["p90_error_hz"] <= cfg["tau_hz"]
                    and all(v["n"] == v["expected"] and v["median_abs_hz"] >= cfg["min_effect_hz"]
                            for v in by_cat.values()))
        summary[action] = dict(overall=overall, by_category=by_cat, qualified=decision)
        contrasts.extend(dict(action=action, **r) for r in records)
    if contrasts:
        write_csv(run/"tables/resonance_contrasts.csv", contrasts)
    save_json(run/"results/resonance_validation.json", dict(contrasts=summary, model_sha256=sha256(model),
              config=cfg, data_sha256=sha256(panel/"results/states.json"), embeddings_sha256=sha256(embeddings)))


def score(model, vectors, output):
    with np.load(vectors) as data, np.load(model) as fitted:
        source = predict_f2(data["source_z"], fitted)
        target = predict_f2(data["target_z"], fitted)
    if source.ndim != 1 or source.shape != target.shape:
        raise ValueError("score requires paired matrices with one row per contrast")
    write_csv(output, [dict(row=i, source_f2_hz=a, predicted_target_f2_hz=b, predicted_delta_hz=b-a)
                       for i,(a,b) in enumerate(zip(source,target,strict=True))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="phase", required=True)
    for phase, names in (("fit", ("run","output")), ("validate", ("run","panel","embeddings","output","protocol")),
                         ("score", ("model","vectors","output"))):
        sub = cmd.add_parser(phase)
        for name in names:
            sub.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.run, args.output)
    elif args.phase == "validate":
        validate(args.run, args.panel, args.embeddings, args.output, load_json(args.protocol))
    else:
        score(args.model, args.vectors, args.output)
