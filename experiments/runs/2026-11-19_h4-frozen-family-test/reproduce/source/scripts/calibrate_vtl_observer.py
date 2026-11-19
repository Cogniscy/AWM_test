"""Fit a waveform-measurement observer and audit held-factor VTL contrasts."""
import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_b1_saved_predictions import write_rows
from build_formal_b1_design import load_json
from research_common import ROOT, save_json, sha256

sys.path.insert(0, str(ROOT / "src"))
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder


def encode(states, audio, checkpoint, device):
    encoder = HubertSoftEncoder(str(checkpoint), device)
    torch.set_num_threads(2)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(states), 16):
            waveforms = []
            for state in states[start:start + 16]:
                file = audio / (state["id"] + ".wav")
                assert sha256(file) == state["wav_sha256"]
                waveform = read_wav(file)
                waveforms.append(waveform.samples[:, 0])
            batch = torch.from_numpy(np.stack(waveforms))
            resampled = encoder.resample(batch, waveform.sample_rate, 16000)
            hidden = encoder.model.units(resampled[:, None].to(device)).mean(dim=1)
            vectors.append(torch.nn.functional.normalize(hidden, dim=1).cpu().numpy())
    return np.concatenate(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "audio", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    states_file = args.run / "results/states.json"
    states = load_json(states_file)
    config = load_json(args.run / "config.json")
    assert config["final_test_generated"] is False
    train = np.array([r["base_fold"] == "fit" and r["noise_seed"] in config["noise_train"]
                      and sum(r["flags"]) in (0, 2) and max(r["flags"]) <= 1 for r in states])
    ids = {r["id"]: i for i, r in enumerate(states)}
    by_condition = {(r["base"], r["noise_seed"], tuple(r["flags"])): i for i, r in enumerate(states)}
    train_ids = {r["id"] for selected, r in zip(train, states) if selected}
    assert all(sum(state["flags"]) not in (1, 3)
               for selected, state in zip(train, states) if selected)
    assert len(ids) == len(by_condition) == len(states)
    fields = ("rms_dbfs", "centroid_100_5000_hz", "low_high_db")
    checkpoint = ROOT / "local-models/hubert-soft/hubert-soft-0d54a1f4.pt"
    args.output.mkdir(parents=True, exist_ok=False)
    z = encode(states, args.audio, checkpoint, args.device).astype(np.float64)
    assert np.isfinite(z).all()
    truth = np.array([[r[key] for key in fields] for r in states])
    center = z[train].mean(0)
    xc = z[train] - center
    origin = truth[train].mean(0)
    ridge = .01
    matrix = np.linalg.solve(xc.T @ xc + np.eye(len(center)) * ridge, xc.T @ (truth[train] - origin))
    prediction = (z - center) @ matrix + origin
    np.savez(args.output / "observer.npz", center=center, origin=origin, weight=matrix)
    np.savez(args.output / "embeddings.npz", state_ids=np.array(list(ids)), embeddings=z.astype(np.float32))
    contrasts = []
    wanted = {"LP": (1, 0, 0), "TCY": (0, 1, 0), "JA": (0, 0, 1), "JA_double": (0, 0, 2)}
    for i, state in enumerate(states):
        if state["flags"] != [0, 0, 0]:
            continue
        base, noise = state["base"], state["noise_seed"]
        scope = (("held_base" if state["base_fold"] != "fit" else "seen_base") + "+"
                 + ("held_noise" if noise in config["noise_held"] else "seen_noise"))
        for action, flags in wanted.items():
            j = by_condition.get((base, noise, flags))
            if j is None:
                continue
            assert states[j]["id"] not in train_ids
            effect = truth[j] - truth[i]
            error = prediction[j] - prediction[i] - effect
            for key, value, difference in zip(fields, effect, error):
                contrasts.append(dict(scope=scope, base=base, category=state["category"], seed=noise,
                                      action=action, measure=key, effect=float(value), error=float(difference)))
    grouped = defaultdict(list)
    for r in contrasts:
        grouped[r["scope"], r["action"], r["measure"]].append(r)
    summary = []
    for (scope, action, field), rows in sorted(grouped.items()):
        error = np.abs([r["error"] for r in rows])
        effect = np.abs([r["effect"] for r in rows])
        by_base = {r["base"] for r in rows}
        expected = (config["bases_per_category"] - config["calibration_per_category"]
                    if scope.startswith("held_base") else config["calibration_per_category"]) * len(config["shape_categories"]) * 2
        relative_p90 = float(np.quantile(error, .9) / max(np.median(effect), 1e-12))
        summary.append(dict(scope=scope, action=action, measure=field, bases=len(by_base),
                            pairs=len(rows), expected=expected, coverage=len(rows) / expected,
                            median_effect=float(np.median(effect)), p90_error=float(np.quantile(error, .9)),
                            relative_p90=relative_p90,
                            rmse=float(np.sqrt(np.mean(error ** 2))),
                            no_effect_rmse=float(np.sqrt(np.mean(effect ** 2))),
                            cleared_screen=bool(len(rows) == expected and relative_p90 <= .25)))
    write_rows(args.run / "tables/observer_contrasts.csv", contrasts)
    write_rows(args.run / "tables/observer_summary.csv", summary)
    save_json(args.run / "results/observer.json",
              {"fit_ids": sorted(train_ids), "states_sha256": sha256(states_file),
               "fit_count": int(train.sum()), "validation_has_joint_new_bases_and_noise": True,
               "fit_omits_atomics_and_three_edits": True,
               "checkpoint_sha256": sha256(checkpoint), "observer_sha256": sha256(args.output / "observer.npz"),
               "external_embeddings_sha256": sha256(args.output / "embeddings.npz"), "ridge": ridge,
               "output": args.output.as_posix(), "final_test_loaded": False,
               "fit_id_digest": hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest()})
    print("Observer calibrated on", int(train.sum()), "endpoints")


if __name__ == "__main__":
    main()
