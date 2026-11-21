"""Encode the frozen JD2 recordings with two preregistered ContentVec layers."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchaudio.functional import resample

from encode_h4_hubert_routes import ACOUSTICS, MODES, normalized, wave_data
from matched_suffix import with_suffix
from phoneme_embeddings.encoders.contentvec import ContentVecEncoder
from research_common import ROOT, environment, save_json, sha256
from score_h4_hubert_routes import read_json, write_rows


def model_frames(encoder, source):
    outputs = encoder.model(source, padding_mask=torch.zeros_like(source, dtype=torch.bool),
                            mask=False, features_only=True, output_layer=12)
    return outputs["features"], outputs["x"]


class CUDAFrames:
    def __init__(self, directory, checkpoint_sha256):
        metadata = read_json(directory / "export.json")
        if metadata["checkpoint_sha256"] != checkpoint_sha256:
            raise ValueError("CUDA export comes from a different checkpoint")
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.hop = metadata["hop"]
        self.device = torch.cuda.get_device_name()
        self.models = {}
        self.parity = {}
        for tag, item in metadata["models"].items():
            file, sample = directory / f"{tag}.pt", directory / f"{tag}.npz"
            if sha256(file) != item["sha256"] or sha256(sample) != item["sample_sha256"]:
                raise ValueError("CUDA export or parity reference has changed")
            self.models[item["samples"]] = torch.jit.load(str(file), map_location="cuda").eval()
            with np.load(sample) as reference, torch.inference_mode():
                actual = self(reference["source"])
                max_error = {}
                for layer, value in zip(("l0", "l12"), actual, strict=True):
                    target = torch.from_numpy(reference[layer]).cuda()
                    torch.testing.assert_close(value, target, atol=1e-4, rtol=2e-5)
                    max_error[layer] = float((value-target).abs().max())
                self.parity[tag] = max_error

    def __call__(self, source):
        return self.models[source.shape[1]](torch.as_tensor(source, device="cuda"))


@torch.inference_mode()
def features(encoder, source, verify=False):
    if isinstance(encoder, CUDAFrames):
        return encoder(source)
    frames = model_frames(encoder, source)
    if verify:
        for layer, values in zip((0, 12), frames, strict=True):
            target, _ = encoder.model.extract_features(
                source[:1], padding_mask=torch.zeros_like(source[:1], dtype=torch.bool),
                ret_conv=layer == 0, output_layer=max(1, layer))
            torch.testing.assert_close(values[:1], target, atol=2e-5, rtol=2e-5)
    return frames


def encode_batch(encoder, batch, cfg, verify=False, *, frame_features=features, frame_center=None):
    rates, full, windows, centers, metrics = zip(*batch, strict=True)
    if len(set(rates)) != 1:
        raise ValueError("Mixed audio sample rates in the matched panel")
    isolated = resample(torch.from_numpy(np.concatenate(windows)), rates[0], 16000)
    whole = resample(torch.from_numpy(np.stack(full)), rates[0], 16000)
    local = frame_features(encoder, isolated, verify=verify)
    context = frame_features(encoder, whole)
    # Same center convention as the HuBERT-Soft route test.
    offset = encoder.hop / 2 if frame_center is None else frame_center
    grid = (np.arange(context[0].shape[1]) * encoder.hop + offset) / 16000
    pooled = []
    for crop, layer in zip(local, context, strict=True):
        local_z = normalized(crop.mean(1)).reshape(len(batch), 3, -1)
        context_z = [torch.stack([frames[abs(grid - t) <= cfg["window_s"] / 2].mean(0)
                                 for t in times]) for frames, times in zip(layer, centers, strict=True)]
        pooled.append(np.stack((local_z, normalized(torch.stack(context_z))), axis=1))
    return np.stack(pooled), np.asarray(metrics)


def materialize(config, source, run_cache, split, encoder, cfg, resolved, expected, *, encode=encode_batch):
    directory = source / split
    states_path = directory / "states.json"
    provenance = directory / "provenance.json"
    for path in (states_path, provenance):
        if sha256(path) != expected[f"{split}/{path.name}"]:
            raise ValueError(f"Digest differs from the HuBERT-Soft panel: {path}")
    records = read_json(states_path)
    vectors, acoustic, prefixes = [], [], {}
    for i in range(0, len(records), config["batch"]):
        batch = [wave_data(directory, row, cfg, prefixes) for row in records[i:i+config["batch"]]]
        z, metrics = encode(encoder, batch, cfg, verify=i == 0)
        vectors.append(z)
        acoustic.append(metrics)
        if i % 240 == 0:
            print(split, min(i+config["batch"], len(records)), "/", len(records), flush=True)
    vectors = np.concatenate(vectors, axis=1)
    acoustic = np.concatenate(acoustic)
    with np.load(directory / "vectors.npz") as prior:
        if sha256(directory / "vectors.npz") != expected[f"{split}/vectors.npz"]:
            raise ValueError(f"Unrecognized acoustic reference: {split}")
        np.testing.assert_allclose(acoustic, prior["acoustic"], atol=1e-6, rtol=0, equal_nan=True)
        acoustic = prior["acoustic"]
        np.testing.assert_array_equal(prior["ids"], [r["id"] for r in records])
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-5):
        raise ValueError("Invalid ContentVec vectors")
    for layer, z in zip(config["layers"], vectors, strict=True):
        out = run_cache / f"l{layer}" / split
        out.mkdir(parents=True, exist_ok=False)
        for path in (states_path, *(directory / (row["id"] + ".wav") for row in records)):
            os.link(path, out / path.name)
        target = out / "vectors.npz"
        np.savez(target, ids=[r["id"] for r in records], z=z, acoustic=acoustic,
                 modes=MODES, acoustic_names=ACOUSTICS)
        save_json(out / "provenance.json", dict(config_sha256=sha256(resolved), states_sha256=sha256(states_path),
                                               source_provenance_sha256=sha256(provenance)))
        save_json(out / "encoding.json", dict(layer=layer, environment=environment(),
                                              device=str(getattr(encoder, "device", "CPU")),
                                              parity=getattr(encoder, "parity", None),
                                              checkpoint_sha256=config["checkpoint_sha256"],
                                              vectors_sha256=sha256(target), prefix_groups=len(prefixes)))
    print(split, len(records), "verified WAV", flush=True)


def matched(encoder, cfg, source, run, layers, *, encode=encode_batch, crop_atol=1e-6):
    limits = {layer: {r["family"]: r["tau"] for r in read_json(run / f"l{layer}/results/frozen.json")["calibration"]
                      if r["mode"] == "context"} for layer in layers}
    grouped = defaultdict(dict)
    for row in read_json(source / "states.json"):
        if row["route"] in ("AB", "BA"):
            grouped[row["family"], row["basis"], row["noise"]][row["route"]] = row
    pairs, results, prefixes = list(grouped.items()), defaultdict(list), {}
    for start in range(0, len(pairs), 3):
        batch, keys = [], []
        for key, routes in pairs[start:start+3]:
            ab, ba = (wave_data(source, routes[order], cfg, prefixes) for order in ("AB", "BA"))
            edge = round((routes["AB"]["starts"][-1] + .20) * ab[0])
            batch.extend((ab, with_suffix(ba, ab, edge, cfg), ba, with_suffix(ab, ba, edge, cfg)))
            keys.extend(((*key, "AB"), (*key, "BA")))
        z, _ = encode(encoder, batch, cfg)
        distances = np.linalg.norm(z[:, ::2, :, -1] - z[:, 1::2, :, -1], axis=-1)
        for layer, values in zip(layers, distances, strict=True):
            for (family, basis, noise, tail), (crop, context) in zip(keys, values, strict=True):
                if crop > crop_atol:
                    raise ValueError(f"Identical isolated windows diverged by {crop:g} on {basis} ({noise}, {tail})")
                tau = limits[layer][family]
                results[layer].append(dict(family=family, basis=basis, noise=noise, suffix=tail,
                                           crop=float(crop), context=float(context), tau=tau, exceeds=int(context > tau)))
    for layer in layers:
        write_rows(run / f"l{layer}/tables/matched_suffix.csv", results[layer])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "source", "cache", "run", "source-manifest"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--phase", choices=("development", "test", "matched"), required=True)
    p.add_argument("--exported-encoder", type=Path)
    args = p.parse_args()
    config = read_json(args.config)
    if config["layers"] != [0, 12]:
        raise ValueError("Only the registered L0 and L12 pair is supported")
    cfg = read_json(ROOT / config["route_config"])
    checkpoint = ROOT / config["checkpoint"]
    if sha256(checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Unregistered ContentVec weights")
    resolved = args.cache / "scoring_config.json"
    expected_config = dict(cfg, encoder=config["checkpoint"], encoder_sha256=config["checkpoint_sha256"])
    if args.phase == "development":
        save_json(resolved, expected_config)
    elif read_json(resolved) != expected_config:
        raise ValueError("Resolved scoring config has changed")
    torch.set_num_threads(config["threads"])
    encoder = (CUDAFrames(args.exported_encoder, config["checkpoint_sha256"]) if args.exported_encoder
               else ContentVecEncoder(checkpoint, 12, False))
    if args.exported_encoder:
        print("CUDA export frame parity:", encoder.parity, flush=True)
    if args.phase == "matched":
        matched(encoder, cfg, args.source / "test", args.run, config["layers"])
    else:
        source_record = read_json(args.source_manifest)
        prefix = source_record["reproducibility"]["cache"] + "/"
        expected = {r["id"].removeprefix(prefix): r["sha256"] for r in source_record["data"]
                    if r["id"].startswith(prefix)}
        if args.phase == "test":
            for layer in config["layers"]:
                freeze = read_json(args.run / f"l{layer}/results/frozen.json")
                if freeze["config_sha256"] != sha256(resolved):
                    raise ValueError("Model and calibration must be frozen before encoding held audio")
                timing = read_json(args.run / f"l{layer}/results/timing_calibration.json")
                if any(sha256(Path(item["path"])) != item["sha256"] for item in timing["inputs"]):
                    raise ValueError("Timing-matched calibration inputs have changed")
        splits = ("train", "cal", "late-a/cal") if args.phase == "development" else ("test", "late-a/test")
        for split in splits:
            materialize(config, args.source, args.cache, split, encoder, cfg, resolved, expected)
