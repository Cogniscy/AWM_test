"""Extract frozen ContentVec vectors for the five open H4 development panels."""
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


def main():
    torch.set_num_threads(4)
    output = ROOT / "local-data/contentvec-h4-open"
    output.mkdir(parents=True, exist_ok=True)
    encoder = ContentVecEncoder(ROOT / "weights/contentvec_768_l12/checkpoint_best_legacy_500.pt", 12, False)
    for name, (run, audio) in PANELS.items():
        states = json.loads((ROOT / run / "results/states.json").read_text(encoding="utf-8"))
        destination = output / (name + ".npz")
        if destination.is_file():
            with np.load(destination) as saved:
                if list(saved["ids"]) != [s["id"] for s in states] or saved["z"].shape != (len(states), 768):
                    raise ValueError(f"Invalid saved panel: {destination}")
            print(name, len(states), sha(destination), "reused", flush=True)
            continue
        vectors = []
        for state in states:
            path = ROOT / audio / (state["id"] + ".wav")
            if sha(path) != state["wav_sha256"]:
                raise ValueError(f"Audio hash mismatch: {path}")
            frames = encoder.encode(read_wav(path)).vectors
            vector = frames.mean(axis=0)
            vector /= np.linalg.norm(vector)
            if vector.shape != (768,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid embedding: {path}")
            vectors.append(vector)
        np.savez(destination, ids=[s["id"] for s in states], z=np.stack(vectors))
        print(name, len(states), sha(destination), flush=True)


if __name__ == "__main__":
    main()
