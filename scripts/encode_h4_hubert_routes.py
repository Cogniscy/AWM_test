"""Encode matched local and context windows on continuous JD2 waveforms."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.encoders.hubert_soft import HubertSoftEncoder
from research_common import ROOT, environment, save_json, sha256

MODES = ("crop", "context")
ACOUSTICS = ("f2_hz", "rms_db", "low_db", "high_db", "centroid_hz", "periodicity")


def acoustic(signal, sample_rate, f2):
    mean_power = max(float(np.mean(signal**2)), 1e-14)
    win = np.hanning(len(signal))
    fft = np.fft.rfft(signal * win)
    freq = np.fft.rfftfreq(len(signal), 1/sample_rate)
    power = 2 * abs(fft)**2 / (len(signal) * np.sum(win**2))
    region = (freq >= 80) & (freq < 8000)
    centroid = np.dot(freq[region], power[region]) / max(float(power[region].sum()), 1e-14)
    from_lag, to_lag = int(sample_rate/200), int(sample_rate/70)
    auto = np.fft.irfft(abs(np.fft.rfft(signal, n=2*len(signal)))**2)
    peak = auto[from_lag:to_lag].max() / max(float(auto[0]), 1e-14)
    return [f2 if f2 is not None else np.nan, 10*np.log10(mean_power),
            10*np.log10(max(float(power[(freq >= 80) & (freq < 800)].sum()), 1e-14)),
            10*np.log10(max(float(power[(freq >= 3000) & (freq < 8000)].sum()), 1e-14)),
            centroid, peak]


def centered(signal, sr, center, duration):
    width = int(round(sr*duration))
    left = int(round(sr*center)) - width//2
    crop = signal[left:left+width]
    if left < 0 or len(crop) != width:
        raise ValueError("Analysis window outside the waveform")
    return crop


def wave_data(directory, row, cfg, prefixes):
    path = directory / (row["id"]+".wav")
    if sha256(path) != row["wav_sha256"]:
        raise ValueError(f"WAV hash mismatch: {path}")
    wave = read_wav(path)
    signal = wave.samples[:, 0]
    t0, t1, t2 = row["starts"]
    centers = cfg.get("centers_s", [t0-.012 if row["family"] in ("tn", "pk") else t0+.145, t1+.145, t2+.30])
    prefix = hashlib.sha256(signal[:round((t0+.18)*wave.sample_rate)].tobytes()).hexdigest()
    if prefixes.setdefault((row["basis"], row["noise"]), prefix) != prefix:
        raise ValueError(f"Initial trajectory depends on the requested command: {path}")
    windows = [centered(signal, wave.sample_rate, t, cfg["window_s"]) for t in centers]
    readings = row.get("acoustic", row.get("geom"))
    metric_centers = cfg.get("centers_s", (t0+.145, t1+.145, t2+.30))
    metrics = [acoustic(centered(signal, wave.sample_rate, c, cfg["acoustic_window_s"]),
                        wave.sample_rate, g["f2"]) for c, g in zip(metric_centers, readings, strict=True)]
    return wave.sample_rate, signal, np.stack(windows), centers, metrics


def normalized(units):
    return torch.nn.functional.normalize(units, dim=-1).cpu().numpy()


@torch.inference_mode()
def encode_batch(encoder, group, cfg):
    rates, full, windows, centers, metrics = zip(*group, strict=True)
    if len(set(rates)) != 1:
        raise ValueError("Unexpected mixed WAV sample rates")
    cuts = np.concatenate(windows)
    local = encoder.resample(torch.from_numpy(cuts).to(encoder.device), rates[0], 16000)
    local = encoder.model.units(local[:, None]).mean(1)
    crop = normalized(local).reshape(len(group), 3, -1)
    continuous = encoder.resample(torch.from_numpy(np.stack(full)).to(encoder.device), rates[0], 16000)
    units = encoder.model.units(continuous[:, None])
    grid = (np.arange(units.shape[1])*320+160)/16000
    context = []
    for frames, times in zip(units, centers, strict=True):
        context.append(torch.stack([frames[abs(grid-c) <= cfg["window_s"]/2].mean(0) for c in times]))
    return np.stack([crop, normalized(torch.stack(context))], axis=1), np.asarray(metrics)


def encode(config, directory):
    cfg = json.loads(config.read_bytes())
    checkpoint = ROOT / cfg["encoder"]
    if sha256(checkpoint) != cfg["encoder_sha256"]:
        raise ValueError("HuBERT checkpoint has changed")
    encoder = HubertSoftEncoder(checkpoint, "cuda")
    encoder.model.eval()
    records = json.loads((directory / "states.json").read_bytes())
    vectors, acoustics, prefixes = [], [], {}
    for i in range(0, len(records), 12):
        items = [wave_data(directory, row, cfg, prefixes) for row in records[i:i+12]]
        z, y = encode_batch(encoder, items, cfg)
        vectors.append(z)
        acoustics.append(y)
        if i % 120 == 0:
            print(directory.name, min(i+12, len(records)), "/", len(records), flush=True)
    vectors = np.concatenate(vectors)
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-5):
        raise ValueError("Invalid HuBERT vectors")
    path = directory / "vectors.npz"
    np.savez(path, ids=[row["id"] for row in records], z=vectors, acoustic=np.concatenate(acoustics),
             modes=MODES, acoustic_names=ACOUSTICS)
    save_json(directory / "encoding.json", dict(environment=environment(), device=torch.cuda.get_device_name(),
                                                 checkpoint_sha256=sha256(checkpoint),
                                                 vectors_sha256=sha256(path), prefix_groups=len(prefixes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    encode(args.config, args.input)
