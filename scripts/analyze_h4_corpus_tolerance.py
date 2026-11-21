"""Summarize within-speaker B1 variation and audit the registered JD2 tolerance."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth

from audit_h4_corpus_formants import write_rows
from phoneme_embeddings.vtl import VocalTractLab
from research_common import ROOT, save_json, sha256

API = ROOT / "local-models/vtl/API"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def q50(values):
    return float(np.median(values))


def q90(values):
    return float(np.quantile(values, .9))


def stats(values):
    absolute = np.abs(values)
    return dict(p50=q50(absolute), p90=q90(absolute))


def pairs(rows, group_keys, minimum, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    selected = []
    for group in groups.values():
        if len({row["stem"] for row in group}) < minimum:
            continue
        remaining = rng.permutation(len(group)).tolist()
        while len(remaining) >= 2:
            first = group[remaining.pop()]
            other = next((i for i, index in enumerate(remaining)
                          if group[index]["stem"] != first["stem"]), None)
            if other is not None:
                selected.append((first, group[remaining.pop(other)]))
    return selected


def pair_summary(rows, cfg):
    waveforms = []
    summary = []
    for joint in (False, True):
        keys = ("speaker", "label", "left", "right") if joint else ("speaker", "label")
        matched = pairs(rows, keys, cfg["minimum_context_utterances"],
                        np.random.default_rng(cfg["pair_seed"]))
        scope = "matched_context" if joint else "label_only"
        by_label = defaultdict(list)
        for first, second in matched:
            delta = [float(second[f]) - float(first[f]) for f in ("f0", "f1", "f2")]
            alt = (float(second["f2_alt"]) - float(first["f2_alt"])
                   if first["f2_alt"] and second["f2_alt"] else "")
            entry = dict(scope=scope, speaker=first["speaker"], label=first["label"],
                         left_first=first["left"], right_first=first["right"],
                         left_second=second["left"], right_second=second["right"],
                         utterance_first=first["stem"], index_first=first["index"],
                         utterance_second=second["stem"], index_second=second["index"],
                         delta_f0=delta[0], delta_f1=delta[1], delta_f2=delta[2], alt_delta_f2=alt)
            waveforms.append(entry)
            by_label[first["speaker"], first["label"]].append(entry)
        for (speaker, label), observations in sorted(by_label.items()):
            values = np.array([[r[f"delta_f{n}"] for n in range(3)] for r in observations])
            common = np.array([(r["delta_f2"], r["alt_delta_f2"])
                               for r in observations if r["alt_delta_f2"] != ""])
            summary.append(dict(scope=scope, speaker=speaker, label=label, n=len(values),
                                **{f"delta_f{i}_{k}": v for i in range(3)
                                   for k, v in stats(values[:, i]).items()},
                                within_15=float(np.mean(abs(values[:, 2]) <= 15)),
                                corr_f0_f2=float(np.corrcoef(values[:, [0, 2]], rowvar=False)[0, 1]),
                                corr_f1_f2=float(np.corrcoef(values[:, 1:], rowvar=False)[0, 1]),
                                both_ceilings_pairs=len(common),
                                f2_p90_common=q90(abs(common[:, 0])) if len(common) else "",
                                f2_p90_alternative=q90(abs(common[:, 1])) if len(common) else ""))
    return summary, waveforms


def normalization(rows):
    """Compare between-speaker centroid SD in units of within-speaker SD."""
    all_speakers = sorted({r["speaker"] for r in rows})
    stressed = [r for r in rows if r["label"].endswith("0")]
    calib, held = defaultdict(list), defaultdict(list)
    for row in stressed:
        target = calib if hashlib.sha256(row["stem"].encode()).digest()[0] % 2 == 0 else held
        target[row["speaker"]].append(row)
    transforms = {}
    for speaker, observations in calib.items():
        z = np.array([[float(r["f1"]), float(r["f2"])] for r in observations])
        transforms[speaker] = z.mean(axis=0), z.std(axis=0)
    groups = defaultdict(list)
    for speaker, observations in held.items():
        mean, sd = transforms[speaker]
        for row in observations:
            f0, f1, f2 = (float(row[f]) for f in ("f0", "f1", "f2"))
            z1, z2 = (np.array([f1, f2]) - mean) / sd
            groups[speaker, row["label"]].append((f1, f2, 12*np.log2(f1), 12*np.log2(f2),
                                                   12*np.log2(f1/f0), 12*np.log2(f2/f0), z1, z2))
    keys = ("F1_Hz", "F2_Hz", "F1_log", "F2_log", "F1_F0_logratio", "F2_F0_logratio", "F1_Lobanov", "F2_Lobanov")
    outputs = []
    for label in sorted({r["label"] for r in stressed}):
        samples = [np.asarray(groups[speaker, label]) for speaker in all_speakers]
        between = np.std([x.mean(axis=0) for x in samples], axis=0, ddof=1)
        within = np.sqrt(np.mean([x.var(axis=0, ddof=1) for x in samples], axis=0))
        outputs += [dict(label=label, measure=k, speakers=len(all_speakers),
                         tokens=sum(map(len, samples)), between_sd=b, within_sd=w, ratio=b/w)
                    for k, b, w in zip(keys, between, within, strict=True)]
    return outputs


def corpus(cache, run, cfg):
    source = cache / "measurements.csv"
    rows = read_rows(source)
    comparisons, matched = pair_summary(rows, cfg)
    write_rows(run / "tables/within_speaker.csv", comparisons)
    write_rows(run / "tables/token_pairs.csv", matched)
    write_rows(run / "tables/normalization.csv", normalization(rows))
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"], row["label"]].append(row)
    profiles = []
    for (speaker, label), measurements in sorted(groups.items()):
        alternatives = [abs(float(r["f2_alt"]) - float(r["f2"]))
                        for r in measurements if r["f2_alt"]]
        profiles.append(dict(speaker=speaker, label=label, n=len(measurements),
                             **{k: q50([float(r[k]) for r in measurements]) for k in ("f0", "f1", "f2")},
                             alt_n=len(alternatives), alt_delta_f2_p50=q50(alternatives),
                             alt_delta_f2_p90=q90(alternatives)))
    write_rows(run / "tables/central_frequencies.csv", profiles)


def vtl_audit(run, cfg):
    original = ROOT / cfg["vtl_run"]
    states = json.loads((original / "results/states.json").read_bytes())
    summary = json.loads((original / "results/summary.json").read_bytes())
    for file, key in (("VocalTractLabApi.dll", "dll_sha256"), ("JD2.speaker", "speaker_sha256")):
        if sha256(API / file) != summary[key]:
            raise ValueError(f"VTL fingerprint differs for {file}")
    vtl = VocalTractLab(API)
    try:
        nominal = {name.lower(): value for name, value in zip(vtl.glottis_names, vtl.glottis_neutral, strict=True)}["f0"]
        frequencies, records, changes = {}, {}, []
        for state in states:
            q = tuple(state["q"])
            if q not in frequencies:
                frequencies[q] = tuple(vtl.resonance(q, order=order) for order in (1, 2))
            wav = ROOT / cfg["vtl_audio"] / (state["id"] + ".wav")
            if sha256(wav) != state["wav_sha256"]:
                raise ValueError(f"WAV fingerprint differs for {wav}")
            pitch = parselmouth.Sound(str(wav)).to_pitch_ac(pitch_floor=70, pitch_ceiling=300)
            f0 = pitch.selected_array["frequency"]
            steady = f0[(pitch.xs() >= .15) & (pitch.xs() <= .4) & (f0 > 0)]
            if not len(steady):
                raise ValueError(f"No steady pitch for {wav}")
            records[state["base"], state["noise_seed"], tuple(state["flags"])] = (q50(steady), *frequencies[q])
        for row in read_rows(original / "tables/true_contrasts.csv"):
            base, noise = row["base"], int(row["noise"])
            flags = {"TCY": (0, 1, 0), "LP+TCY": (1, 1, 0)}[row["edge"]]
            source, target = records[base, noise, (0, 0, 0)], records[base, noise, flags]
            delta = np.subtract(target, source)
            if abs(delta[2] - float(row["truth"])) > 1e-8:
                raise ValueError("Recomputed difference disagrees with the physical F2 reference")
            changes.append(dict(base=base, vowel=row["category"], noise=noise, edge=row["edge"],
                                source_f0=source[0], delta_f0=delta[0], delta_f1=delta[1],
                                delta_f2=delta[2], source_f2=source[2]))
        write_rows(run / "tables/vtl_physical_covariation.csv", changes)
        save_json(run / "results/vtl.json", dict(nominal_f0=nominal, wav=len(states), paired_rows=len(changes)))
    finally:
        vtl.close()


def sensitivity(run, cfg):
    original = ROOT / cfg["vtl_run"] / "tables"
    true_errors = defaultdict(list)
    for row in read_rows(original / "true_contrasts.csv"):
        true_errors[row["edge"]].append(abs(float(row["estimate"]) - float(row["truth"])))
    errors = defaultdict(list)
    for row in read_rows(original / "acoustic_predictions.csv"):
        errors[row["model"], row["route"]].append(abs(float(row["pred"]) - float(row["truth"])))
    models = sorted({m for m, _ in errors if not m.startswith("no_action")})
    routes = sorted({route for _, route in errors})
    tests = [(model, route, np.asarray(errors[model, route])) for model in models for route in routes]
    n_bases = 144
    assert all(len(err) == 2*n_bases for _, _, err in tests)
    radius = math.sqrt(math.log(len(tests)*len(cfg["sweep_hz"])/.05)/(2*n_bases))
    results = []
    for tau in cfg["sweep_hz"]:
        by_model = defaultdict(list)
        rates_by_route = defaultdict(list)
        for model, route, err in tests:
            hit = float(np.mean(err <= tau))
            by_model[model].append(hit)
            rates_by_route[route].append(hit)
        best = max(models, key=lambda m: min(by_model[m]))
        best_joint = min(by_model[best])
        results.append(dict(tau_hz=tau, qualified_readouts=sum(q90(err) <= tau for err in true_errors.values()),
                            best_model=best, best_worst_route=best_joint,
                            simultaneous_upper_best_worst=min(1., best_joint+radius),
                            **{f"best_{route}": max(rates_by_route[route]) for route in routes}))
    write_rows(run / "tables/h4_tolerance_sweep.csv", results)
    save_json(run / "results/sweep.json", dict(comparisons=len(tests)*len(cfg["sweep_hz"]),
                                               n_bases=n_bases, alpha=.05, one_sided_radius=radius))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.config.read_bytes())
    (args.run / "tables").mkdir(parents=True, exist_ok=False)
    corpus(args.cache, args.run, protocol)
    print("CORPRES tables ready", flush=True)
    sensitivity(args.run, protocol)
    vtl_audit(args.run, protocol)
