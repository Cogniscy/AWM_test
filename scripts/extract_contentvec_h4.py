"""Extract frozen ContentVec vectors for the five open H4 development panels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.encoders.contentvec import ContentVecEncoder

PANELS = {
    "old": ("experiments/runs/2026-11-19_vtl-signed-tcy-validation", "local-data/vtl-signed-tcy-validation"),
    "rep": ("experiments/runs/2026-11-19_vtl-tcy-replication", "local-data/vtl-tcy-replication"),
    "obs": ("experiments/runs/2026-11-19_hubert-observer", "local-data/hubert-observer"),
    "atlas": ("local-data/h4-atlas-development/run", "local-data/h4-atlas-development/wav"),
    "cal": ("experiments/runs/2026-11-19_h4-qualified-calibration", "local-data/h4-qualified-calibration"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(encoder, run, audio, destination):
    states = json.loads((run / "results/states.json").read_text(encoding="utf-8"))
    vectors = []
    for state in states:
        path = audio / (state["id"] + ".wav")
        if sha(path) != state["wav_sha256"]:
            raise ValueError(f"Audio hash mismatch: {path}")
        frames = encoder.encode(read_wav(path)).vectors
        vector = frames.mean(axis=0)
        vector /= np.linalg.norm(vector)
        if vector.shape != (768,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding: {path}")
        vectors.append(vector)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, ids=[s["id"] for s in states], z=np.stack(vectors))
    print(destination, len(states), sha(destination), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any((args.run, args.audio, args.output)) and not all((args.run, args.audio, args.output)):
        parser.error("--run, --audio and --output must be provided together")
    torch.set_num_threads(4)
    checkpoint = ROOT / "weights/contentvec_768_l12/checkpoint_best_legacy_500.pt"
    if sha(checkpoint) != "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96":
        raise ValueError("ContentVec checkpoint hash mismatch")
    encoder = ContentVecEncoder(checkpoint, 12, False)
    if args.run is not None:
        extract(encoder, args.run, args.audio, args.output)
        return
    for name, (run, audio) in PANELS.items():
        destination = ROOT / "local-data/contentvec-h4-open" / (name + ".npz")
        if destination.is_file():
            states = json.loads((ROOT / run / "results/states.json").read_text(encoding="utf-8"))
            with np.load(destination) as saved:
                if list(saved["ids"]) != [s["id"] for s in states] or saved["z"].shape != (len(states), 768):
                    raise ValueError(f"Invalid saved panel: {destination}")
            print(name, len(states), sha(destination), "reused", flush=True)
            continue
        extract(encoder, ROOT / run, ROOT / audio, destination)


if __name__ == "__main__":
    main()
