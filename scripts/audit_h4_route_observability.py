"""Audit whether the two supplied acoustic states allow assignment of action effects."""

import argparse
import csv
import wave
from pathlib import Path

import numpy as np

from research_common import artifact_inventory, environment, save_json, sha256, utc_now
from score_h4_hubert_routes import read_json, write_rows


SOURCE = Path("local-data/h4-hubert-routes")
RUNS = Path("experiments/runs")
MODELS = (
    ("HuBERT-Soft", SOURCE, RUNS / "2026-11-21_h4-hubert-continuous-routes"),
    ("ContentVec L0", Path("local-data/h4-contentvec-routes-cuda/l0"), RUNS / "2026-11-21_h4-contentvec-continuous-routes/l0"),
    ("ContentVec L12", Path("local-data/h4-contentvec-routes-cuda/l12"), RUNS / "2026-11-21_h4-contentvec-continuous-routes/l12"),
    ("Speech-JEPA L12", Path("local-data/h4-speech-jepa-routes/l12"), RUNS / "2026-11-21_h4-speech-jepa-continuous-routes/l12"),
    ("WavJEPA L12", Path("local-data/h4-wavjepa-routes/l12"), RUNS / "2026-11-21_h4-wavjepa-continuous-routes/l12"),
)
CONFIG = Path("configs/h4_hubert_routes_v1.json")


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audio_before_a(directory, row, cfg):
    path = directory / (row["id"] + ".wav")
    if sha256(path) != row["wav_sha256"]:
        raise ValueError(f"Wave bytes changed: {path}")
    with wave.open(str(path)) as stream:
        if (stream.getnchannels(), stream.getsampwidth()) != (1, 2):
            raise ValueError(f"Expected mono PCM16: {path}")
        sr = stream.getframerate()
        end = round(sr * (row["starts"][1] + cfg["durations_s"]["hold"]))
        prefix = stream.readframes(end)
    length = round(sr * cfg["window_s"])
    start = round(sr * (row["starts"][1] + .145)) - length // 2
    crop = prefix[2 * start:2 * (start + length)]
    if len(prefix) != 2 * end or len(crop) != 2 * length:
        raise ValueError(f"Invalid pre-command interval: {path}")
    return prefix, crop


def inspect(config, split):
    directory = SOURCE / split
    states = directory / "states.json"
    records = read_json(states)
    ids = [r["id"] for r in records]
    index = {(r["family"], r["basis"], r["noise"], r["route"]): i for i, r in enumerate(records)}
    files = [states]
    vectors = {}
    for name, cache, _ in MODELS:
        split_cache = cache / split
        path = split_cache / "vectors.npz"
        encoding = split_cache / "encoding.json"
        if sha256(path) != read_json(encoding)["vectors_sha256"]:
            raise ValueError(f"Vector bytes changed: {path}")
        files.extend((path, encoding))
        with np.load(path) as batch:
            np.testing.assert_array_equal(batch["ids"], ids)
            np.testing.assert_array_equal(batch["modes"], ["crop", "context"])
            vectors[name] = batch["z"][:, :, 1]
    waveform_rows, vector_rows = [], []
    for family in config["families"]:
        hh, bh = np.array([(i, index[f, basis, noise, "BH"]) for (f, basis, noise, route), i in index.items()
                           if f == family and route == "HH"]).T
        equal_prefixes, equal_crops, silent_crops = 0, 0, 0
        for i, j in zip(hh, bh, strict=True):
            a, x = audio_before_a(directory, records[i], config)
            b, y = audio_before_a(directory, records[j], config)
            equal_prefixes += a == b
            equal_crops += x == y
            silent_crops += not any(x) and not any(y)
        count = len(hh)
        waveform_rows.append(dict(split=split, family=family, pairs=count, identical_prefix=equal_prefixes,
                                  identical_crop=equal_crops, silent_crop=silent_crops))
        for encoder, z in vectors.items():
            crop, context = np.linalg.norm(z[hh] - z[bh], axis=-1).T
            same_crop = np.all(z[hh, 0] == z[bh, 0], axis=-1)
            vector_rows.append(dict(split=split, family=family, encoder=encoder, pairs=count,
                                    identical_crop=int(same_crop.sum()), crop_l2_max=float(crop.max()),
                                    context_l2_max=float(context.max())))
    return waveform_rows, vector_rows, files


def compare(waves, vectors):
    model_rows, decisions, files = [], {}, []
    for name, _, run in MODELS:
        collapsed = {r["family"] for r in waves if r["identical_prefix"] == r["pairs"]}
        collapsed.update(r["family"] for r in vectors if r["encoder"] == name and r["identical_crop"] == r["pairs"])
        prefix = run / "tables"
        paths = [prefix / filename for filename in ("held_decisions.csv", "timing_matched_effects.csv", "timing_matched_margins.csv")]
        files.extend(paths)
        endpoints, effects, margins = map(table, paths)
        for r in margins:
            if r["input"] == "command" and r["family"] in collapsed and float(r["margin"]) != 0:
                raise ValueError(f"A collapsed pair did not tie: {name}, {r}")
        operators = sorted({r["model"] for r in effects if r["input"] == "command"})
        failed_end, failed_effect = set(), set()
        for r in endpoints:
            if r["input"] == "command" and r["metric"] == "endpoint" and r["decision"] == "reject":
                failed_end.add(r["model"])
        for r in effects:
            if r["input"] != "command":
                continue
            valid = r["family"] not in collapsed
            corrected = r["decision"] if valid else "unidentifiable_input"
            model_rows.append(dict(encoder=name, family=r["family"], model=r["model"], hits=r["hits"], n=r["n"],
                                   original_decision=r["decision"], corrected_decision=corrected))
            if corrected == "reject":
                failed_effect.add(r["model"])
        decisions[name] = dict(operators=len(operators), unidentifiable_effects=sorted(collapsed),
                               rejected_endpoints=sorted(failed_end), rejected_effects=sorted(failed_effect),
                               unresolved=sorted(set(operators) - failed_end - failed_effect))
    return model_rows, decisions, files


def audit(run, commit):
    cfg = read_json(CONFIG)
    waves, vectors, files = [], [], [CONFIG]
    for split in ("cal", "test"):
        a, b, c = inspect(cfg, split)
        waves.extend(a)
        vectors.extend(b)
        files.extend(c)
    models, decisions, score_files = compare(waves, vectors)
    write_rows(run / "tables/pre_action_waveforms.csv", waves)
    write_rows(run / "tables/pre_action_embeddings.csv", vectors)
    write_rows(run / "tables/corrected_effect_decisions.csv", models)
    save_json(run / "decision.json", decisions)
    save_json(run / "manifest.json", {
        "schema_version": 1, "run_id": run.name, "created_utc": utc_now(),
        "kind": "observability_audit", "status": "completed",
        "code": {"commit": commit, "dirty": False, "source_files": {}, "repository": "https://github.com/Cogniscy/AWM_test"},
        "environment": environment(), "randomness": {"seeds": [], "note": "Deterministic audit of frozen recordings and outputs."},
        "data": [{"id": p.as_posix(), "sha256": sha256(p)} for p in dict.fromkeys(files + score_files)],
        "models": [], "commands": (run / "commands.txt").read_text(encoding="utf-8").splitlines(),
        "artifacts": artifact_inventory(run),
        "reproducibility": {"level": "completed_stage_with_sources_and_exact_commands",
                            "limitations": ["Checks exact input collapses on the fixed panel.",
                                            "Partial observability above noise requires a separate qualification rule."]},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    audit(args.run, args.commit)
