"""Record actual acoustic windows and tube-area controls for an ArtiSynth route split."""

import argparse
import csv
import json
import wave
from pathlib import Path

import numpy as np

from research_common import save_json, sha256
from synthesize_h4_praat_routes import ROUTES, acoustic_readings, summarize


def package(config, directory):
    cfg = json.loads(config.read_bytes())
    part = cfg["splits"][directory.name]
    with (directory / "areas.csv").open(encoding="utf-8") as stream:
        areas = list(csv.reader(stream))
    if len(areas) != 2 * part["bases"]:
        raise ValueError("Incomplete area manifest")
    rows = []
    for basis in range(part["bases"]):
        p0, p1 = areas[2*basis:2*basis+2]
        if int(p0[0]) != basis or int(p1[0]) != basis or len(p0) != 41 or len(p1) != 41:
            raise ValueError("Unexpected tube-area record")
        p0, p1 = list(map(float, p0[1:])), list(map(float, p1[1:]))
        poses = {}
        for key, pose in (("0", p0), ("A", p0[:36] + p1[36:]), ("B", p1[:36] + p0[36:]), ("AB", p1)):
            poses[key] = {f"area_cm2_{i:02d}": value for i, value in enumerate(pose)}
        for seed in part["noise"]:
            for route, states in ROUTES.items():
                uid = f"jass-iu-{basis:03d}-{seed}-{route}"
                wav = directory / f"{uid}.wav"
                with wave.open(str(wav), "rb") as stream:
                    if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, cfg["sample_rate"]):
                        raise ValueError(f"Unexpected WAV format in {wav}")
                    samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
                rows.append(dict(id=uid, basis=f"jass-{directory.name}-{basis:03d}", family="iu", noise=seed,
                                 route=route, states=states, starts=cfg["starts_s"], tract=[poses[s] for s in states],
                                 acoustic=acoustic_readings(samples, cfg), wav_sha256=sha256(wav)))
    states = directory / "states.json"
    save_json(states, rows)
    table = summarize(rows, cfg["screen"])
    with (directory / "acoustic.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    save_json(directory / "provenance.json", dict(config_sha256=sha256(config), states_sha256=sha256(states),
                                                 areas_sha256=sha256(directory / "areas.csv"), wav_count=len(rows)))
    print(f"{directory.name}: {sum(row['qualified'] for row in table)}/{len(table)} paired WAV sets meet the acoustic screen")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--input", type=Path, required=True)
    args = cli.parse_args()
    package(args.config, args.input)
