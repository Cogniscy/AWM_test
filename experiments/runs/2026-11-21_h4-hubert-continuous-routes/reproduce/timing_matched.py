"""Recompute response-to-state scores using A in the same intervention interval."""

import argparse
import csv
import wave
from pathlib import Path

import numpy as np
import torch

from phoneme_embeddings.compositional import SharedPredictor
from research_common import save_json, sha256
from score_h4_hubert_routes import binomial_upper, l2, open_split, predict, quantile, read_json, write_rows


def prefix(path, stop):
    with wave.open(str(path)) as stream:
        return stream.readframes(round(stop * stream.getframerate()))


def add_control(config, cache, split):
    base = cache / split
    late = cache / "late-a" / split
    data = open_split(config, base)
    ctl = read_json(late / "states.json")
    provenance = read_json(late / "provenance.json")
    encoding = read_json(late / "encoding.json")
    assert provenance["config_sha256"] == sha256(config)
    assert provenance["states_sha256"] == sha256(late / "states.json")
    assert encoding["vectors_sha256"] == sha256(late / "vectors.npz")
    cfg = read_json(config)
    assert encoding["checkpoint_sha256"] == cfg["encoder_sha256"]
    records = {(r["basis"], r["noise"], r["route"]): r for r in read_json(base / "states.json")}
    assert len(ctl) == sum(len(p["bases"]) * len(p["noises"]) for p in data.values())
    for r in ctl:
        b, noise = r["basis"], r["noise"]
        hh, ah = (records[b, noise, order] for order in ("HH", "AH"))
        assert r["route"] == "HA" and r["geom"] == hh["geom"][:2] + ah["geom"][-1:]
        assert hh["starts"] == ah["starts"] == r["starts"]
        stop = r["starts"][1] + cfg["durations_s"]["hold"]
        current = late / (r["id"] + ".wav")
        assert sha256(current) == r["wav_sha256"]
        assert prefix(current, stop) == prefix(base / (hh["id"] + ".wav"), stop)
        ba, bh = (records[b, noise, order] for order in ("BA", "BH"))
        assert ba["geom"][:2] == bh["geom"][:2]
        assert prefix(base / (ba["id"] + ".wav"), stop) == prefix(base / (bh["id"] + ".wav"), stop)
    index = {(r["basis"], r["noise"]): i for i, r in enumerate(ctl)}
    with np.load(late / "vectors.npz") as a:
        assert list(a["ids"]) == [r["id"] for r in ctl]
        z, acoustic, names = a["z"], a["acoustic"], list(a["acoustic_names"])
    for family, panel in data.items():
        indices = [[index[b, noise] for noise in panel["noises"]] for b in panel["bases"]]
        panel["z"]["HA"] = z[indices]
        panel["acoustic"]["HA"] = acoustic[indices][..., names.index(cfg["families"][family]["metric"])]
    return data


def reference(family, panel, saved=None):
    y = {k: v[..., 2] for k, v in panel["acoustic"].items()}
    e0, e1 = y["HA"] - y["HH"], y["BA"] - y["BH"]
    interaction = e1 - e0
    mag = quantile(abs(interaction), .50)
    noise = quantile(abs(interaction[:, 0] - interaction[:, 1]), .90)
    noise_cal = saved["noise_p90"] if saved else noise
    z = {k: v[..., 0, 2, :] for k, v in panel["z"].items()}
    h0, h1 = z["HA"] - z["HH"], z["BA"] - z["BH"]
    effect_tau = saved["effect_tau"] if saved else quantile(np.r_[l2(h0[:, 0], h0[:, 1]), l2(h1[:, 0], h1[:, 1])], .90)
    return dict(family=family, n=len(e0), effect_a_p50=quantile(e0, .50), effect_a_after_b_p50=quantile(e1, .50),
                interaction_p50=mag, noise_p90=noise, effect_tau=effect_tau,
                latent_effect_distinct=int((l2(h0, h1) > effect_tau).all(axis=1).sum()),
                qualified=mag > max(noise, noise_cal, 1e-6))


def evaluate(config, cache, run):
    frozen = read_json(run / "results/frozen.json")
    audit = read_json(run / "results/decision.json")
    cal, test = (add_control(config, cache, s) for s in ("cal", "test"))
    calibrated = {k: reference(k, p) for k, p in cal.items()}
    observed = {k: reference(k, p, calibrated[k]) for k, p in test.items()}
    write_rows(run / "tables/timing_matched_reference.csv",
               [dict(split=split, **r) for split, panel in (("cal", calibrated), ("test", observed)) for r in panel.values()])
    assert sha256(Path(frozen["means"]["path"])) == frozen["means"]["sha256"]
    means = np.load(frozen["means"]["path"])
    results, details = [], []
    alpha = audit["alpha_per_bound"]
    for info in frozen["models"]:
        path = Path(info["path"])
        assert sha256(path) == info["weights_sha256"]
        model = SharedPredictor(means.shape[-1], 2 * len(test) + 1, info["width"], depth=1,
                                conditional=info["mode"] != "no_action").cuda()
        model.load_state_dict(torch.load(path, weights_only=True))
        model.eval()
        for mode in (("command", "donor") if info["mode"] == "command" else (info["mode"],)):
            for i, (family, panel) in enumerate(test.items()):
                z, (_, _, _, _, p0, p1) = predict(model, i, panel, means[i], mode, 2 * len(test))
                y0, y1 = z["HA"][:, 2] - z["HH"][:, 2], z["BA"][:, 2] - z["BH"][:, 2]
                matched = l2(p0, y0)**2 + l2(p1, y1)**2
                swapped = l2(p0, y1)**2 + l2(p1, y0)**2
                qualified = calibrated[family]["qualified"] and observed[family]["qualified"]
                n, repetitions = len(panel["bases"]), len(panel["noises"])
                margins = (swapped - matched).reshape(n, repetitions)
                k = int((margins > 1e-10).all(axis=1).sum())
                hi, lo = binomial_upper(k, n, alpha), 1 - binomial_upper(n - k, n, alpha)
                for b, row in zip(panel["bases"], margins, strict=True):
                    details.extend(dict(model=info["id"], input=mode, family=family, basis=b, noise=noise, margin=float(m))
                                   for noise, m in zip(panel["noises"], row, strict=True))
                results.append(dict(model=info["id"], input=mode, family=family, qualified=qualified, hits=k, n=n,
                                    rate=k/n, lower=lo, upper=hi, threshold=.50,
                                    decision=("reject" if hi < .50 else "support" if lo > .50 else "open")
                                    if qualified else "unqualified"))
    write_rows(run / "tables/timing_matched_effects.csv", results)
    write_rows(run / "tables/timing_matched_margins.csv", details)
    with (run / "tables/held_decisions.csv").open(newline="", encoding="utf-8") as stream:
        failed_end = {r["model"] for r in csv.DictReader(stream) if r["input"] == "command" and
                      r["metric"] == "endpoint" and r["decision"] == "reject"}
    failed_effect = {r["model"] for r in results if r["input"] == "command" and r["decision"] == "reject"}
    conditional = {m["id"] for m in frozen["models"] if m["mode"] == "command"}
    save_json(run / "results/timing_matched_decision.json",
              dict(conditional_models=len(conditional), failed_endpoints=sorted(failed_end),
                   failed_effects=sorted(failed_effect), all_rejected=conditional <= (failed_end | failed_effect),
                   additional_verified_waveforms=sum(len(panel["bases"]) * len(panel["noises"])
                                                     for split in (cal, test) for panel in split.values())))
    print("Verified matching HA geometry, prefix and noise. Scored same-time effects.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "cache", "run"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    evaluate(args.config, args.cache, args.run)
