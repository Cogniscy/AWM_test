"""Render and acoustically screen matched lip and tongue interventions in Praat."""

import argparse
import csv
import json
import subprocess
import tempfile
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import parselmouth

from research_common import ROOT, save_json, sha256

ROUTES = {"AB": ("0", "A", "AB"), "BA": ("0", "B", "AB"),
          "AH": ("0", "A", "A"), "BH": ("0", "B", "B"), "HH": ("0", "0", "0")}


def render(cfg, poses, route, seed):
    script = [f'a = Create Artword: "{route}", {cfg["duration_s"]}',
              f'Set target: 0, {cfg["lung_initial"]}, "Lungs"', 'Set target: 0.03, 0, "Lungs"']
    for name, value in cfg["voice"].items():
        script.extend((f'Set target: 0, {value}, "{name}"',
                       f'Set target: {cfg["duration_s"]}, {value}, "{name}"'))
    states = ROUTES[route]
    for name, start in poses["0"].items():
        script.append(f'Set target: 0, {start:.12f}, "{name}"')
        for before, after, end in zip(states, states[1:], cfg["starts_s"][1:]):
            script.append(f'Set target: {end-cfg["transition_s"]:.6f}, {poses[before][name]:.12f}, "{name}"')
            script.append(f'Set target: {end:.6f}, {poses[after][name]:.12f}, "{name}"')
        script.append(f'Set target: {cfg["duration_s"]}, {poses[states[-1]][name]:.12f}, "{name}"')
    script.extend(('s = Create Speaker: "adult", "Male", "2"', 'selectObject: a, s',
                   f'reset = random_initializeWithSeedUnsafelyButPredictably({seed})',
                   f'To Sound: {cfg["sample_rate"]}, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0',
                   f'Multiply: {cfg["gain"]}', 'Save as WAV file: "route.wav"'))
    with tempfile.TemporaryDirectory() as temp:
        src = Path(temp) / "route.praat"
        src.write_text("\n".join(script) + "\n", encoding="ascii")
        proc = subprocess.run([ROOT / cfg["praat"], "--run", "--FULL-TRUST", src], capture_output=True, timeout=90,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        wav = src.with_suffix(".wav")
        if proc.returncode or not wav.is_file():
            raise ValueError(proc.stderr.decode("utf-16-le", errors="replace"))
        with wave.open(str(wav), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, cfg["sample_rate"]):
                raise ValueError("Unexpected Praat WAV format")
            x = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    if np.max(np.abs(x.astype(np.int32))) >= 32767:
        raise ValueError(f"Signal requires a smaller fixed gain in {route}, noise {seed}")
    return x


def acoustic_readings(x, cfg):
    sound = parselmouth.Sound(x.astype(np.float64) / 32768, cfg["sample_rate"])
    formants = sound.to_formant_burg(time_step=.01, maximum_formant=5000)
    pitch = sound.to_pitch(pitch_floor=75, pitch_ceiling=300)
    readings = []
    for center in cfg["centers_s"]:
        # The first two encoder windows are matched to the JD2 schedule.
        times = center + np.linspace(-.035, .035, 8)
        f = [[formants.get_value_at_time(k, t) for t in times] for k in (1, 2)]
        f0 = np.asarray([pitch.get_value_at_time(t) for t in times])
        readings.append(dict(f1=float(np.median(f[0])) if np.isfinite(f[0]).all() else None,
                             f2=float(np.median(f[1])) if np.isfinite(f[1]).all() else None,
                             f0=float(np.nanmedian(f0)) if np.isfinite(f0).any() else None,
                             voiced=float(np.isfinite(f0).mean())))
    return readings


def basis_records(job):
    cfg, split, index, output = job
    part = cfg["splits"][split]
    rng = np.random.default_rng(np.random.SeedSequence([part["seed"], index]))
    perturbation = {name: float(rng.uniform(-width, width)) for name, width in cfg["perturbation"].items()}
    a, b = cfg["actions"]["A"], cfg["actions"]["B"]
    poses = {}
    for key, updates in (("0", {}), ("A", a), ("B", b), ("AB", a | b)):
        position = cfg["source"] | updates
        poses[key] = {name: value + perturbation[name] for name, value in position.items()}
    basis = f"praat-{split}-iu-{index:03}"
    rows = []
    for seed in part["noise"]:
        prefix = None
        for route, states in ROUTES.items():
            x = render(cfg, poses, route, seed)
            if split == "smoke" and route == "AB" and not np.array_equal(x, render(cfg, poses, route, seed)):
                raise ValueError("Same-seed Praat repeat differs")
            samples_before_action = round((cfg["starts_s"][1]-cfg["transition_s"])*cfg["sample_rate"])
            observed_prefix = x[:samples_before_action].tobytes()
            if prefix is not None and prefix != observed_prefix:
                raise ValueError("Matched prefixes depend on future command")
            prefix = observed_prefix
            uid = f"{basis}-{seed}-{route}"
            wav = output / f"{uid}.wav"
            with wave.open(str(wav), "wb") as writer:
                writer.setparams((1, 2, cfg["sample_rate"], 0, "NONE", None))
                writer.writeframes(x.tobytes())
            rows.append(dict(id=uid, basis=basis, family="iu", noise=seed, route=route, states=states,
                             starts=cfg["starts_s"], tract=[poses[state] for state in states],
                             acoustic=acoustic_readings(x, cfg), wav_sha256=sha256(wav)))
    return rows


def summarize(rows, screen):
    buckets = {}
    for row in rows:
        buckets.setdefault((row["basis"], row["noise"]), {})[row["route"]] = row
    out = []
    for (basis, noise), group in buckets.items():
        start = group["HH"]["acoustic"][0]
        end = {key: row["acoustic"][-1] for key, row in group.items()}
        if group["AB"]["tract"][-1] != group["BA"]["tract"][-1]:
            raise ValueError("Terminal activations differ across orders")
        f2 = {key: v["f2"] for key, v in end.items()}
        ok = None not in (*f2.values(), start["f2"], start["f1"], end["AB"]["f1"], end["BA"]["f1"])
        order = abs(f2["AB"] - f2["BA"]) if ok else None
        margin = min(abs(f2[target] - f2[control]) for target in ("AB", "BA")
                     for control in ("AH", "BH")) if ok else None
        contrast = start["f2"] - max(f2["AB"], f2["BA"]) if ok else None
        qualified = bool(ok and order <= screen["order_f2_hz"] and margin >= screen["controls_f2_hz"]
                         and contrast >= screen["source_target_f2_hz"]
                         and max(start["f1"], end["AB"]["f1"], end["BA"]["f1"]) <= screen["max_f1_hz"]
                         and min(start["voiced"], *(end[key]["voiced"] for key in ("AB", "BA", "AH", "BH")))
                         >= screen["voiced_fraction"])
        out.append(dict(basis=basis, noise=noise, order_f2_hz=order, controls_f2_hz=margin,
                        source_target_f2_hz=contrast, source_f1_hz=start["f1"],
                        source_f2_hz=start["f2"], source_f0_hz=start["f0"], hh_voiced_fraction=end["HH"]["voiced"],
                        **{f"{key}_{metric}_hz": v[metric] for key, v in end.items() for metric in ("f1", "f2", "f0")},
                        qualified=qualified))
    return out


def synthesize(config, split, output, workers):
    cfg = json.loads(config.read_bytes())
    binary_hash = sha256(ROOT / cfg["praat"])
    if binary_hash != cfg["praat_sha256"] or parselmouth.__version__ != "0.4.7":
        raise ValueError("Praat binary or acoustic-analysis version differs from the pinned version")
    if set(cfg["actions"]["A"]) & set(cfg["actions"]["B"]):
        raise ValueError("The two command groups overlap")
    output.mkdir(parents=True, exist_ok=False)
    jobs = [(cfg, split, index, output) for index in range(cfg["splits"][split]["bases"])]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(basis_records, jobs):
            rows.extend(result)
            if len(rows) % 100 == 0:
                print(split, len(rows), "WAV", flush=True)
    path = output / "states.json"
    save_json(path, rows)
    table = summarize(rows, cfg["screen"])
    with (output / "acoustic.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    differing = sum(rows[i]["wav_sha256"] != rows[i+5]["wav_sha256"] for i in range(5)) if len(cfg["splits"][split]["noise"]) == 2 else None
    save_json(output / "provenance.json", dict(config_sha256=sha256(config), states_sha256=sha256(path),
                                               praat_binary_sha256=binary_hash,
                                               analysis_praat=parselmouth.PRAAT_VERSION, parselmouth=parselmouth.__version__,
                                               wav_count=len(rows), first_basis_noise_differing_routes=differing))
    print(split, f"{sum(row['qualified'] for row in table)}/{len(table)} paired WAV sets meet the acoustic screen")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", choices=("smoke", "train", "cal", "test"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    synthesize(args.config, args.split, args.output, args.workers)
