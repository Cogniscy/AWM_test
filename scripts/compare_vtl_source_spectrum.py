"""Compare frozen TCY predictions to a matched ridge on pre-intervention spectra."""
import argparse
import wave
from pathlib import Path

import numpy as np

from build_formal_b1_design import load_json
from calibrate_vtl_observer import encode
from probe_vtl_source_contrast import fit_and_predict
from replicate_vtl_tcy import rows
from research_common import ROOT, save_json, sha256
from sweep_vtl_tcy import write_csv


def source_features(state, audio, cfg):
    path = audio / (state["id"] + ".wav")
    assert state["flags"] == [0, 0, 0] and sha256(path) == state["wav_sha256"]
    with wave.open(str(path), "rb") as stream:
        assert stream.getnchannels() == 1 and stream.getsampwidth() == 2
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        sr = stream.getframerate()
    tail = samples[len(samples) // 2:].astype(float) / 32767
    freq = np.fft.rfftfreq(len(tail), 1 / sr)
    power = abs(np.fft.rfft(tail * np.hanning(len(tail)))) ** 2
    low, high = cfg["band_edges_hz"]
    mask = (freq >= low) & (freq < high)
    centroid = np.average(freq[mask], weights=power[mask])
    np.testing.assert_allclose(centroid, state[cfg["measure"]], rtol=1e-11)
    count = cfg["band_count"]
    energy, _ = np.histogram(freq[mask], np.linspace(low, high, count + 1), weights=power[mask])
    envelope = np.log(np.maximum(energy / energy.sum(), cfg["power_floor"]))
    return np.r_[centroid / 1000, envelope / np.sqrt(count)]


def states_by_id(run):
    states = load_json(run / "results/states.json")
    out = {s["id"]: s for s in states}
    assert len(out) == len(states)
    return out


def tcy_pairs(run):
    return [r for r in rows(run / "tables/paired_effects.csv")
            if (r["lp"], r["tcy"], r["ja"]) == ("0", "1", "0")]


def fit(cfg, pilot, output):
    selected = [r for r in tcy_pairs(pilot) if r["base_fold"] == r["noise_fold"] == "fit"]
    states = states_by_id(pilot)
    bases = np.array([r["base"] for r in selected])
    assert len(selected) == 36 and len(set(bases)) == 18
    categories = np.array([r["category"] for r in selected])
    x = np.stack([source_features(states[r["source"]], ROOT / "local-data/vtl-signed-tcy-validation", cfg)
                  for r in selected])
    y = np.array([[float(r[cfg["measure"]])] for r in selected])
    train = np.ones(len(x), dtype=bool)
    arrays = {}
    for model, features in (("spectrum", x), ("centroid", x[:, :1])):
        weights, penalties, centers, offsets, _ = fit_and_predict(train, ~train, features, y, categories, bases)
        arrays.update({model + "_weight": weights[:, 0], model + "_ridge": penalties,
                       model + "_centers": np.stack([centers[c] for c in "aiu"])})
    arrays["offsets"] = np.array([offsets[categories == c][0, 0] for c in "aiu"])
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "spectrum.npz", **arrays)
    save_json(output / "fit.json", dict(training_sources=[r["source"] for r in selected],
              ridge={k: float(arrays[k+"_ridge"][0]) for k in ("spectrum","centroid")},
              weights_sha256=sha256(output / "spectrum.npz")))


def evaluate(cfg, protocol, pilot, run, output, audio):
    design = load_json(run / "config.json")
    assert design["protocol_sha256"] == sha256(protocol) and design["noise_held"] == cfg["noise_seeds"]
    bases = load_json(run / "results/bases.json")
    coordinates = {tuple(b["q"]) for b in bases}
    assert len(coordinates) == 99
    for previous in (pilot, run.parent / cfg["previous_replication"]):
        assert set(design["noise_held"]).isdisjoint(s["noise_seed"] for s in states_by_id(previous).values())
        assert coordinates.isdisjoint(tuple(b["q"]) for b in load_json(previous / "results/bases.json"))
    states = states_by_id(run)
    pairs = sorted(tcy_pairs(run), key=lambda r: (r["base"], int(r["noise_seed"])))
    expected = {(b["base"], seed) for b in bases for seed in cfg["noise_seeds"]}
    assert len(pairs) == 198 and expected == {(r["base"], int(r["noise_seed"])) for r in pairs}
    sources = [states[r["source"]] for r in pairs]
    x = np.stack([source_features(s, audio, cfg) for s in sources])
    model_list = load_json(pilot / "models.json")
    models = [m for m in model_list if m["id"] in ("hubert-soft-v0.1", "vtl-source-contrast-ridge")]
    paths = {m["id"]: ROOT / m["relative_path"] for m in models}
    assert all(sha256(paths[m["id"]]) == m["weights_sha256"] for m in models)
    z = encode(sources, audio, paths["hubert-soft-v0.1"], "cuda").astype(float)
    categories = np.array([s["category"] for s in sources])
    category_idx = np.array(["aiu".index(c) for c in categories])
    predictions = {}
    info = load_json(output / "fit.json")
    assert sha256(output / "spectrum.npz") == info["weights_sha256"]
    with np.load(output / "spectrum.npz") as p:
        offsets = p["offsets"][category_idx]
        predictions["category_mean"] = offsets
        for name, features in (("spectrum", x), ("centroid", x[:, :1])):
            predictions[name] = offsets + (features - p[name+"_centers"][category_idx]) @ p[name+"_weight"]
    with np.load(paths["vtl-source-contrast-ridge"]) as p:
        j = list(p["fields"]).index(cfg["measure"])
        np.testing.assert_allclose(offsets, p["TCY_offsets"][category_idx, j], atol=1e-10)
        predictions["hubert"] = offsets + (z - p["TCY_centroids"][category_idx]) @ p["TCY_weights"][:, j]
    truth = np.array([float(r[cfg["measure"]]) for r in pairs])
    for r, s, effect in zip(pairs, sources, truth, strict=True):
        t = states[r["target"]]
        assert t["flags"] == [0,1,0] and t["noise_seed"] == s["noise_seed"] and t["base"] == s["base"]
        dq = np.zeros(len(s["q"]))
        dq[design["parameter_indices"]["TCY"]] = design["base_step"]["TCY"]
        np.testing.assert_allclose(np.subtract(t["q"], s["q"]), dq, atol=1e-12)
        np.testing.assert_allclose(t[cfg["measure"]] - s[cfg["measure"]], effect)
    records = [dict(base=r["base"], category=r["category"], noise_seed=r["noise_seed"],
                    source=r["source"], target=r["target"], effect=truth[i],
                    **{key: pred[i] for key,pred in predictions.items()}) for i,r in enumerate(pairs)]
    write_csv(run / "tables/predictions.csv", records)
    hits, summary = {}, []
    for name, pred in predictions.items():
        error = abs(pred - truth)
        hits[name] = error <= cfg["tau_hz"]
        for c in ("all", "a", "i", "u"):
            mask = np.ones(len(truth), dtype=bool) if c == "all" else categories == c
            summary.append(dict(model=name, category=c, n=int(mask.sum()), hits=int(hits[name][mask].sum()),
                                mae=float(error[mask].mean()), p90=float(np.quantile(error[mask], .9))))
    write_csv(run / "tables/metrics.csv", summary)
    diff = hits["hubert"].astype(int) - hits["spectrum"].astype(int)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    means = []
    for c in "aiu":
        by_base = diff[categories == c].reshape(33, 2).mean(axis=1)
        means.append(rng.choice(by_base, (cfg["replicates"], 33), replace=True).mean(axis=1))
    low, high = np.quantile(100*np.mean(means, axis=0), [.025, .975])
    margin = cfg["margin_pp"]
    decision = ("hubert" if low > margin else "spectrum" if high < -margin else
                "comparable" if low > -margin and high < margin else "inconclusive")
    save_json(run / "results/comparison.json", dict(gain_pp=100*float(diff.mean()), ci95_pp=[low,high],
              decision=decision, hubert_only=int(sum(diff==1)), spectrum_only=int(sum(diff==-1)),
              both=int(sum(hits["hubert"] & hits["spectrum"])), neither=int(sum(~hits["hubert"] & ~hits["spectrum"]))))
    save_json(run / "results/fit.json", info)
    models.append(dict(id="centroid-and-envelope-ridges", revision="VTL source spectrum protocol v1",
                       weights_sha256=info["weights_sha256"], relative_path=(output / "spectrum.npz").as_posix()))
    save_json(run / "models.json", models)
    save_json(run / "data.json", [dict(id=p.name, state_manifest=str(p / "results/states.json"),
              sha256=sha256(p / "results/states.json")) for p in (pilot, run)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "score"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    config = load_json(args.protocol)
    old = args.run.parent / config["old_panel"]
    if args.phase == "fit":
        fit(config, old, args.output)
    else:
        evaluate(config, args.protocol, old, args.run, args.output, args.audio)
