"""Extract frozen local representations from source-only JD2 crops or training states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from h4_atomic_panel import CACHE, read_json
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
from research_common import ROOT, save_json, sha256

CONTENTVEC = ROOT/"weights/contentvec_768_l12/checkpoint_best_legacy_500.pt"
EXPORT = CACHE/"l0-export"
HUBERT = ROOT/"local-models/hubert-soft/hubert-soft-0d54a1f4.pt"


@torch.inference_mode()
def extract(folder, stage, device):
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
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HubertSoftEncoder(str(HUBERT), device)
    model.model.eval()
    torch.backends.cudnn.allow_tf32 = False
    reference = read_json(EXPORT/"export.json")
    infer = EXPORT/"crop_l0.pt"
    if sha256(infer)!=reference["sha256"] or csha!=reference["checkpoint"]:
        raise ValueError("ContentVec L0 subgraph changed")
    content = torch.jit.load(str(infer),map_location="cpu").eval()
    parity_path = EXPORT/"parity.npz"
    if sha256(parity_path) != reference["parity"]:
        raise ValueError("ContentVec parity references changed")
    with np.load(parity_path) as dev:
        expected = torch.from_numpy(dev["frames"])
        actual = content(torch.from_numpy(dev["source"]))
        torch.testing.assert_close(actual,expected,atol=1e-4,rtol=2e-5)
        parity_error = float((actual-expected).abs().max())
    with np.load(folder/f"{stage}.npz") as archive:
        audio = archive["audio"]
    flat = audio.reshape(-1, audio.shape[-1])
    valid = np.flatnonzero(np.any(flat, axis=1))
    collected = {m: [] for m in ("contentvec", "hubert")}
    if audio.shape[-1] != reference["window"]:
        raise ValueError("Unexpected crop length for the calibrated subgraph")
    for offset in range(0, len(valid), 16):
        ids = valid[offset:offset+16]
        sample = flat[ids].astype(np.float32) / 32768
        tensor = torch.from_numpy(sample)
        h = model.model.units(tensor[:, None].to(device)).mean(dim=1)
        conv = content(tensor).mean(dim=1)
        h = torch.nn.functional.normalize(h,dim=1)
        conv = torch.nn.functional.normalize(conv,dim=1)
        collected["hubert"].append(h.cpu().numpy())
        collected["contentvec"].append(conv.cpu().numpy())
        if (offset+16)%256==0:
            print(folder.name, stage, offset+16, "/", len(valid), flush=True)
    out = {}
    for name, seq in collected.items():
        matrix = np.concatenate(seq)
        vectors = np.full((len(flat),matrix.shape[1]), np.nan, np.float32)
        vectors[valid] = matrix
        out[name] = vectors.reshape(audio.shape[:-1]+(-1,))
    path = folder/f"{stage}_ssl.npz"
    np.savez_compressed(path, **out)
    save_json(folder/f"{stage}_ssl.json", dict(sha256=sha256(path), source=index["arrays"],
              contentvec=csha, export_sha256=sha256(infer), hubert=sha256(HUBERT),
              contentvec_parity=parity_error, window_samples=audio.shape[-1],
              devices=dict(hubert=device,contentvec="cpu"),
              pooling="mean followed by L2 normalization, all frames from the supplied crop",
              valid_waveforms=len(valid)))
    print(folder.name, stage, len(valid), "frozen SSL crops", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("sources", "targets"))
    cli.add_argument("split")
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    args = cli.parse_args()
    extract(args.cache/args.split, args.stage, args.device)
