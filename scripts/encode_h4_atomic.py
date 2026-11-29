"""Extract frozen local representations from source-only JD2 crops or training states."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from h4_atomic_panel import CACHE, read_json
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
from research_common import ROOT, save_json, sha256

CONTENTVEC = ROOT/"weights/contentvec_768_l12/checkpoint_best_legacy_500.pt"
EXPORT = ROOT/"local-data/h4-contentvec-route-export-v2"
HUBERT = ROOT/"local-models/hubert-soft/hubert-soft-0d54a1f4.pt"
ROUTE_RUNTIME = ROOT/"experiments/runs/2026-11-21_h4-hubert-continuous-routes/reproduce"


@torch.inference_mode()
def extract(folder, stage):
    sys.path.insert(0,str(ROUTE_RUNTIME))
    from encode_h4_contentvec_routes import CUDAFrames

    if stage == "targets" and folder.name == "test":
        lock = read_json(folder/"prediction_lock.json")
        if sha256(folder/"predictions.npz") != lock["files"]["predictions.npz"]:
            raise ValueError("True-intermediate diagnostic requires frozen source-only predictions")
    index = read_json(folder/f"{stage}.json")
    if sha256(folder/f"{stage}.npz") != index["arrays"]:
        raise ValueError("Panel hashes differ")
    if sha256(HUBERT) != read_json(ROOT/"configs/h4_hubert_routes_v1.json")["encoder_sha256"]:
        raise ValueError("HuBERT-Soft weights changed")
    csha = sha256(CONTENTVEC)
    if csha != read_json(ROOT/"configs/h4_contentvec_routes_v1.json")["checkpoint_sha256"]:
        raise ValueError("ContentVec weights changed")
    torch.set_num_threads(2)
    model = HubertSoftEncoder(str(HUBERT), "cuda" if torch.cuda.is_available() else "cpu")
    model.model.eval()
    content = CUDAFrames(EXPORT, csha)
    with np.load(folder/f"{stage}.npz") as archive:
        audio = archive["audio"]
    flat = audio.reshape(-1, audio.shape[-1])
    valid = np.flatnonzero(np.any(flat, axis=1))
    collected = {m: [] for m in ("contentvec", "hubert")}
    for offset in range(0, len(valid), 64):
        ids = valid[offset:offset+64]
        sample = flat[ids].astype(np.float32) / 32768
        h = model.model.units(torch.from_numpy(sample).to(model.device)[:, None]).mean(dim=1)
        conv, _ = content(sample)
        collected["hubert"].append(h.cpu().numpy())
        collected["contentvec"].append(conv.mean(dim=1).cpu().numpy())
    out = {}
    for name, seq in collected.items():
        matrix = np.concatenate(seq)
        vectors = np.full((len(flat),matrix.shape[1]), np.nan, np.float32)
        vectors[valid] = matrix
        out[name] = vectors.reshape(audio.shape[:-1]+(-1,))
    path = folder/f"{stage}_ssl.npz"
    np.savez_compressed(path, **out)
    save_json(folder/f"{stage}_ssl.json", dict(sha256=sha256(path), source=index["arrays"],
              contentvec=csha, export_sha256=sha256(EXPORT/"crop.pt"), hubert=sha256(HUBERT),
              contentvec_parity=content.parity, window_samples=audio.shape[-1],
              pooling="mean, no L2 normalization, all frames from the supplied crop",
              valid_waveforms=len(valid)))
    print(folder.name, stage, len(valid), "frozen SSL crops", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("sources", "targets"))
    cli.add_argument("split")
    cli.add_argument("--cache", type=Path, default=CACHE)
    args = cli.parse_args()
    extract(args.cache/args.split, args.stage)
