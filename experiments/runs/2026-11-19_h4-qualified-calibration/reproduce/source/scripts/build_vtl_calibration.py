"""Build a development calibration panel of coupled VTL acoustic interventions."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_common import ROOT, environment, save_json, sha256

sys.path.insert(0, str(ROOT / "src"))
from phoneme_embeddings.vtl import VocalTractLab


def pcm(generator, q, seed):
    signal = generator.synthesize(q, c_seed=seed)
    if np.max(np.abs(signal)) >= 1:
        raise ValueError("PCM saturation")
    return (signal * 32767).astype("<i2")


def acoustic(samples, sr):
    samples = samples[len(samples) // 2:].astype(np.float64) / 32767
    freq = np.fft.rfftfreq(len(samples), 1 / sr)
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    band = (freq >= 100) & (freq < 5000)
    low, high = spec[band & (freq < 1000)].sum(), spec[band & (freq >= 1000)].sum()
    if min(np.mean(samples ** 2), low, high) <= 1e-12:
        raise ValueError("No measurable signal in a required band")
    return {"rms_dbfs": float(10 * np.log10(np.mean(samples ** 2))),
            "centroid_100_5000_hz": float(np.dot(spec[band], freq[band]) / (low + high)),
            "low_high_db": float(10 * np.log10(low / high))}


def simulate_base(job):
    api, output, noise_seeds, row, geometry = job
    vtl = VocalTractLab(api)
    base, vowel, fold = row["base"], row["category"], row["fold"]
    states, pairs, exclusions = [], [], []
    try:
        for seed in noise_seeds:
            heard = {}
            for flags, (shifted, area) in geometry.items():
                tag = f"{base}-{seed}-" + "".join(map(str, flags))
                try:
                    samples = pcm(vtl, shifted, seed)
                    measured = acoustic(samples, vtl.sr)
                except ValueError as error:
                    exclusions.append({"base": base, "flags": flags, "seed": seed, "reason": str(error)})
                    continue
                file = output / f"{tag}.wav"
                with wave.open(str(file), "wb") as stream:
                    stream.setparams((1, 2, vtl.sr, 0, "NONE", "not compressed"))
                    stream.writeframes(samples.tobytes())
                states.append({"id": tag, "base": base, "category": vowel, "q": shifted.tolist(), "flags": flags,
                               "base_fold": fold, "noise_seed": seed, "tube_min_cm2": area,
                               "pcm_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
                               "wav_sha256": sha256(file), **measured})
                heard[flags] = tag, measured
            if (0, 0, 0) in heard:
                anchor, measured = heard[0, 0, 0]
                for flags, (target, after) in heard.items():
                    pairs.append({"source": anchor, "target": target, "base": base, "category": vowel,
                                  "base_fold": fold,
                                  "noise_fold": "fit" if seed in row.get("fit_noise", noise_seeds[:2]) else "held_noise",
                                  "noise_seed": seed, "lp": flags[0], "tcy": flags[1], "ja": flags[2],
                                  **{key: after[key] - measured[key] for key in measured}})
        # Use a different synthesis history for every re-rendered state.
        order = np.random.default_rng(7350).permutation(len(states))
        for position in order:
            state = states[position]
            repeat = pcm(vtl, state["q"], state["noise_seed"])
            assert hashlib.sha256(repeat.tobytes()).hexdigest() == state["pcm_sha256"], state["id"]
        return base, states, pairs, exclusions
    finally:
        vtl.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--protocol", type=Path, help="Frozen protocol for a fresh panel")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(parents=True, exist_ok=False)
    api = ROOT / "local-models/vtl/API"
    vtl = VocalTractLab(api)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8")) if args.protocol else {}
    sampling_seed = protocol.get("sampling_seed", 7349)
    rng = np.random.default_rng(sampling_seed)
    states, bases, pairs, exclusions, jobs = [], [], [], [], []
    try:
        anchors = np.stack([vtl.shape(vowel) for vowel in "aiu"])
        minimum, maximum = np.asarray(vtl.minimum), np.asarray(vtl.maximum)
        span = maximum - minimum
        coords = [vtl.names.index(name) for name in ("LP", "TCY", "JA")]
        scales = np.array([.15, protocol.get("tcy_pct", 8) / 100, .05])
        edits = span[coords] * scales
        noise_seeds = tuple(protocol.get("noise_seeds", (17, 42, 2026, 1009)))
        bases_per_category = protocol.get("bases_per_category", 8)
        fit_per_category = protocol.get("fit_per_category", 6)
        grid = (list(itertools.product(range(2), repeat=3)) + [(0, 0, 2)]
                if protocol else list(itertools.product(range(2), range(2), range(3))))
        replication = protocol.get("independent_donors", False)
        if replication:
            grid = [(lp, tcy, 0) for lp, tcy in itertools.product(range(2), repeat=2)]
        source_panel = protocol.get("tcy_source_panel", False)
        observer_panel = protocol.get("lp_tcy_observer_panel", False)
        specificity_panel = protocol.get("h4_specificity_panel", False)
        primary_panel = protocol.get("h4_primary_panel", False)
        if primary_panel or specificity_panel:
            if replication or observer_panel or source_panel or fit_per_category or (primary_panel and specificity_panel):
                raise ValueError("H4 evaluation requires one panel mode and held focal bases only")
            if protocol.get("tcy_pct") != -8 or len(set(noise_seeds)) != len(noise_seeds):
                raise ValueError("H4 evaluation uses TCY -8% and distinct paired noise seeds")
            if not isinstance(protocol.get("final_test_generated"), bool):
                raise ValueError("H4 evaluation requires an explicit boolean final_test_generated")
        if primary_panel:
            grid = [(0,0,0), (0,1,0), (1,1,0)]
        if specificity_panel:
            double_lp_categories = protocol.get("double_lp_categories", ["a", "i"])
            if len(set(double_lp_categories)) != len(double_lp_categories) or not set(double_lp_categories) <= set("aiu"):
                raise ValueError("double_lp_categories must be a subset of a/i/u without duplicates")
            grid = [(0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,2,0), (2,0,0)]
        if observer_panel:
            if replication or source_panel or fit_per_category:
                raise ValueError("Observer validation requires held focal bases only")
            grid = [(lp, tcy, 0) for lp, tcy in itertools.product(range(2), repeat=2)]
        if source_panel:
            if replication or fit_per_category:
                raise ValueError("The source spectrum evaluation uses only held focal bases")
            grid = [(0, 0, 0), (0, 1, 0)]
        expected_states = 0
        cfg = {"shape_categories": list("aiu"), "bases_per_category": bases_per_category,
               "calibration_per_category": fit_per_category,
               "sampling_seed": sampling_seed, "noise_train": list(noise_seeds[:2]),
               "noise_held": list(noise_seeds[2:]), "parameter_indices": dict(zip(("LP", "TCY", "JA"), coords)),
               "base_step": dict(zip(("LP", "TCY", "JA"), edits.tolist())),
               "levels": grid, "duration_seconds": .5, "pressure_pa": 8000,
               "min_tube_area_cm2": .01, "features_window": "last 250 ms",
               "final_test_generated": False}
        if args.protocol:
            cfg["protocol_sha256"] = sha256(args.protocol)
        if replication:
            cfg.update(noise_train=[], noise_held=list(noise_seeds), independent_donors=True,
                       role="independent TCY source-probe replication")
        if source_panel:
            cfg.update(noise_train=[], noise_held=list(noise_seeds), role="TCY source spectrum comparison")
        if observer_panel:
            cfg.update(noise_train=[], noise_held=list(noise_seeds), role="LP and TCY observer validation")
        if specificity_panel:
            cfg.update(noise_train=[], noise_held=list(noise_seeds), role="action specificity evaluation",
                       double_lp_categories=double_lp_categories,
                       final_test_generated=protocol["final_test_generated"],
                       levels_by_category={c:[f for f in grid if f!=(2,0,0) or c in double_lp_categories]
                                           for c in "aiu"})
        if primary_panel:
            cfg.update(noise_train=[], noise_held=list(noise_seeds), role="focused H4 acoustic evaluation",
                       final_test_generated=protocol["final_test_generated"],
                       levels_by_category={c:grid for c in "aiu"})
        save_json(args.run / "config.json", cfg)
        for category, vowel in enumerate("aiu"):
            for ordinal in range(bases_per_category):
                base = f"{vowel}{ordinal:02d}" if not protocol else f"{sampling_seed}-{vowel}{ordinal:02d}"
                concentration = np.repeat(1., 3)
                concentration[category] = 12
                weights = rng.dirichlet(concentration)
                q = weights @ anchors
                excursion = edits * [1, 1, 2]
                q[coords] = np.minimum(q[coords], maximum[coords] - np.maximum(excursion, 0) - .001)
                if protocol:
                    q[coords] = np.maximum(q[coords], minimum[coords] - np.minimum(excursion, 0) + .001)
                initial_fold = "fit" if ordinal < fit_per_category else "held_base"
                bases.append({"base": base, "category": vowel, "fold": initial_fold,
                              "weights": weights.tolist(), "q": q.tolist()})
                levels = grid
                if specificity_panel:
                    levels = cfg["levels_by_category"][vowel]
                if source_panel or observer_panel or specificity_panel or primary_panel:
                    bases[-1]["fit_noise"] = []
                if replication:
                    bases[-1].update(role="donor" if ordinal % 2 else "focal",
                                     pair_id=f"{vowel}-{ordinal // 2:02d}", fit_noise=[])
                    if ordinal % 2:
                        levels = [(0, 0, 0)]
                expected_states += len(levels) * len(noise_seeds)
                geometry = {}
                for flags in levels:
                    shifted = q.copy()
                    shifted[coords] += edits * flags
                    tube = vtl.tube(shifted)
                    area = float(np.min(tube["areas_cm2"]))
                    if (shifted < minimum - 1e-8).any() or (shifted > maximum + 1e-8).any() or area < .01:
                        exclusions.append({"base": base, "flags": flags, "tube_min_cm2": area, "reason": "geometry"})
                    else:
                        geometry[flags] = shifted, area
                jobs.append((api, args.output, noise_seeds, bases[-1], geometry))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for base, base_states, base_pairs, base_exclusions in pool.map(simulate_base, jobs):
                states.extend(base_states)
                pairs.extend(base_pairs)
                exclusions.extend(base_exclusions)
                print(base, len(base_states), "verified states", flush=True)
        save_json(args.run / "results/states.json", states)
        save_json(args.run / "results/exclusions.json", exclusions)
        save_json(args.run / "results/bases.json", bases)
        (args.run / "tables").mkdir()
        with (args.run / "tables" / "paired_effects.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        save_json(args.run / "results/summary.json",
                  {"base_count": len(bases), "states_expected": expected_states,
                   "states_retained": len(states), "pairs_retained": len(pairs), "exclusions": len(exclusions),
                   "shuffled_pcm_exact": len(states), "shuffle_seed": 7350,
                   "dll_sha256": sha256(api / "VocalTractLabApi.dll"), "speaker_sha256": sha256(api / "JD2.speaker"),
                   "runtime_sha256": sha256(Path("C:/Windows/System32/ucrtbase.dll")),
                   "final_test_generated": cfg["final_test_generated"]})
        save_json(args.run / "environment.json", environment())
    finally:
        vtl.close()


if __name__ == "__main__":
    main()
