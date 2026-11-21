"""Measure B1 vowels with Praat and retain matched within-speaker comparisons."""

import argparse
import csv
import json
import wave
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import parselmouth

from phoneme_embeddings.audited_b1 import read_b1
from research_common import ROOT, environment, save_json, sha256


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def select(cfg):
    records = json.loads((ROOT / cfg["selection"]).read_bytes())["selection"]
    rng = np.random.default_rng(cfg["sample_seed"])
    jobs = []
    for speaker, ceiling in cfg["speakers"].items():
        stems = sorted(r["stem"] for r in records if r["speaker"] == speaker)
        indices = sorted(rng.choice(len(stems), size=cfg["utterances_per_speaker"], replace=False))
        jobs.extend((speaker, stems[i], ceiling, cfg) for i in indices)
    return jobs


def frequencies(formants, times):
    return np.array([np.median([formants.get_value_at_time(n, t) for t in times])
                     for n in (1, 2)])


def plausible(freq):
    f1, f2 = freq
    return 150 <= f1 <= 1200 and 450 <= f2 <= 3500 and f2 - f1 >= 150


def measure(job):
    speaker, stem, ceiling, cfg = job
    path = ROOT / cfg["audio_root"] / stem
    wav = path.with_suffix(".wav")
    annotation = path.with_suffix(".seg_B1")
    counts = Counter(utterances=1)
    if not wav.exists() or not annotation.exists():
        return [], dict(counts, missing_pair=1), None
    with wave.open(str(wav), "rb") as file:
        sample_rate, width, channels, count = (file.getframerate(), file.getsampwidth(),
                                                file.getnchannels(), file.getnframes())
    try:
        segments = read_b1(annotation, sample_rate, width, channels, count)
    except ValueError:
        return [], dict(counts, invalid_annotation=1), None

    selected = []
    for i, seg in enumerate(segments):
        if seg["label"] not in cfg["labels"]:
            continue
        counts["labeled"] += 1
        duration = seg["end_sec"] - seg["start_sec"]
        if duration < cfg["min_duration_s"]:
            counts["short"] += 1
            continue
        selected.append((i, seg, duration))
    if not selected:
        return [], dict(counts), None

    sound = parselmouth.Sound(str(wav))
    step = cfg["formant_step_s"]
    parameters = dict(time_step=step, max_number_of_formants=5, window_length=cfg["formant_window_s"])
    formants = sound.to_formant_burg(maximum_formant=ceiling, **parameters)
    alternative = sound.to_formant_burg(maximum_formant=ceiling + cfg["ceiling_sensitivity_offset_hz"],
                                        **parameters)
    pitch = sound.to_pitch_ac(time_step=step, pitch_floor=cfg["pitch_floor_hz"],
                              pitch_ceiling=cfg["pitch_ceiling_hz"])
    pitch_t = pitch.xs()
    pitch_hz = pitch.selected_array["frequency"]
    radius = cfg["seconds_from_center"]
    rows = []
    for i, seg, duration in selected:
        center = (seg["start_sec"] + seg["end_sec"]) / 2
        times = center + np.array([-radius, 0, radius])
        values = frequencies(formants, times)
        voiced = pitch_hz[(abs(pitch_t - center) <= radius + step / 2) & (pitch_hz > 0)]
        if not len(voiced):
            counts["unvoiced"] += 1
            continue
        if not plausible(values):
            counts["bad_formants"] += 1
            continue
        sensitivity = frequencies(alternative, times)
        f1_alt, f2_alt = sensitivity if plausible(sensitivity) else ("", "")
        rows.append(dict(speaker=speaker, stem=stem, index=i, label=seg["label"],
                         left=segments[i - 1]["label"] if i else "",
                         right=segments[i + 1]["label"] if i + 1 < len(segments) else "",
                         duration_s=duration, midpoint_s=center, f0=float(np.median(voiced)),
                         f1=values[0], f2=values[1], f1_alt=f1_alt, f2_alt=f2_alt))
    counts["retained"] = len(rows)
    return rows, dict(counts), dict(stem=stem, wav_sha256=sha256(wav), b1_sha256=sha256(annotation))


def extract(config, output, workers):
    cfg = json.loads(config.read_bytes())
    jobs = select(cfg)
    output.mkdir(parents=True, exist_ok=False)
    counts, files, rows = {s: Counter() for s in cfg["speakers"]}, [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (measured, status, file) in enumerate(pool.map(measure, jobs, chunksize=20)):
            counts[jobs[i][0]].update(status)
            rows.extend(measured)
            if file:
                files.append(file)
            if (i + 1) % cfg["utterances_per_speaker"] == 0:
                print(jobs[i][0], counts[jobs[i][0]], flush=True)
    write_rows(output / "measurements.csv", rows)
    save_json(output / "inputs.json", dict(selection_sha256=sha256(ROOT / cfg["selection"]),
                                          config_sha256=sha256(config), files=files,
                                          selected_stems=[job[1] for job in jobs]))
    save_json(output / "extraction.json", dict(counts=counts, environment=dict(
        **environment(), praat=parselmouth.PRAAT_VERSION)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    extract(args.config, args.output, args.workers)
