"""Probe HuBERT context by giving two route histories exactly the same late audio."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from encode_h4_hubert_routes import centered, encode_batch, wave_data
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
from research_common import ROOT, sha256
from score_h4_hubert_routes import read_json, write_rows


def with_suffix(original, template, start, cfg):
    sr, history, _, _, _ = original
    _, tail, windows, centers, metrics = template
    mixed = history.copy()
    blend = round(.010 * sr)
    left, right = start - blend, start
    weight = np.linspace(0, 1, blend, dtype=mixed.dtype)
    mixed[left:right] = (1 - weight) * history[left:right] + weight * tail[left:right]
    mixed[right:] = tail[right:]
    window = centered(mixed, sr, centers[-1], cfg["window_s"])
    np.testing.assert_array_equal(window, windows[-1])
    return sr, mixed, windows, centers, metrics


def measure(config, directory, run):
    cfg = read_json(config)
    checkpoint = ROOT / cfg["encoder"]
    if sha256(checkpoint) != cfg["encoder_sha256"]:
        raise ValueError("HuBERT checkpoint has changed")
    encoder = HubertSoftEncoder(checkpoint, "cuda")
    encoder.model.eval()
    limits = {r["family"]: r["tau"] for r in read_json(run / "results/frozen.json")["calibration"]
              if r["mode"] == "context"}
    grouped = defaultdict(dict)
    for row in read_json(directory / "states.json"):
        if row["route"] in ("AB", "BA"):
            grouped[row["family"], row["basis"], row["noise"]][row["route"]] = row
    pairs = list(grouped.items())
    results = []
    prefixes = {}
    for start in range(0, len(pairs), 3):
        batch, keys = [], []
        for key, routes in pairs[start:start+3]:
            ab, ba = (wave_data(directory, routes[order], cfg, prefixes) for order in ("AB", "BA"))
            edge = round((routes["AB"]["starts"][-1] + .20) * ab[0])
            batch.extend((ab, with_suffix(ba, ab, edge, cfg), ba, with_suffix(ab, ba, edge, cfg)))
            keys.extend(((*key, "AB"), (*key, "BA")))
        vectors, _ = encode_batch(encoder, batch, cfg)
        diff = np.linalg.norm(vectors[::2, :, -1] - vectors[1::2, :, -1], axis=-1)
        for (family, basis, noise, tail), (crop, context) in zip(keys, diff, strict=True):
            if crop > 1e-6:
                raise ValueError("Encoding diverged on identical isolated windows")
            results.append(dict(family=family, basis=basis, noise=noise, suffix=tail, crop=float(crop),
                                context=float(context), tau=limits[family], exceeds=int(context > limits[family])))
    write_rows(run / "tables/matched_suffix.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "input", "run"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    measure(args.config, args.input, args.run)
