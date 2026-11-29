"""Extract frozen speech representations and test cross-place voicing transfer."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from build_articulatory_routes import write_table
from jd2_mfcc_voicing import PLACES, config_digest, identities, score_direction
from phoneme_embeddings.audio import read_wav
from research_common import ROOT, artifact_inventory, environment, save_json, sha256, utc_now

DIRECTIONS = (
    (0, 1, "t_to_d_on_p_to_b"),
    (1, 0, "p_to_b_on_t_to_d"),
    (0, 0, "t_to_d_on_t_to_d"),
    (1, 1, "p_to_b_on_p_to_b"),
)
MFCC_RUN = ROOT / "experiments/runs/2026-11-22_jd2-mfcc-voicing"


def read_json(path):
    return json.loads(path.read_bytes())


def panel_manifest(cfg, split):
    folder = ROOT / cfg["panel_cache"] / split
    manifest = folder / "waveforms.json"
    data = read_json(manifest)
    panel_config = ROOT / cfg["panel_config"]
    recorded = {item["id"]: item["sha256"] for item in read_json(MFCC_RUN / "manifest.json")["data"]}
    if (data["config_sha256"] != config_digest(panel_config)
            or sha256(manifest) != recorded[manifest.relative_to(ROOT).as_posix()]):
        raise ValueError(f"Changed JD2 panel protocol: {manifest}")
    panel = read_json(panel_config)
    return manifest, data["records"], (panel["splits"][split][0], panel["replicates"], 4)


def load_crops(cfg, split):
    import torch
    from torchaudio.transforms import Resample

    manifest, records, shape = panel_manifest(cfg, split)
    labels = [label for pair in PLACES for label in pair[:2]]
    rate = records[0]["sample_rate"]
    output_rate = cfg["sample_rate"]
    resample = Resample(rate, output_rate)
    crops = {name: np.empty((*shape, round(rate * view["length_ms"] / 1000)), dtype=np.float32)
             for name, view in cfg["views"].items()}
    seen = set()
    for row in records:
        path = manifest.parent / f'{row["id"]}.wav'
        if sha256(path) != row["wav_sha256"]:
            raise ValueError(f"Changed WAV: {path}")
        wav = read_wav(path)
        index = (row["basis"], row["replicate"], labels.index(row["label"]))
        if wav.sample_rate != rate or wav.samples.shape[1] != 1 or index in seen:
            raise ValueError(f"Unexpected WAV format or repeated condition: {path}")
        seen.add(index)
        for name, view in cfg["views"].items():
            length = crops[name].shape[-1]
            center = round(rate * view["center_ms"] / 1000) if "center_ms" in view else row["release_sample"]
            start = center - length // 2
            if start < 0 or start + length > len(wav.samples):
                raise ValueError(f"{name} crop exceeds {path}")
            crops[name][index] = wav.samples[start:start + length, 0]
    control = crops["matched_vowel"]
    if len(seen) != np.prod(shape) or np.any(control != control[:, :, :1]):
        raise ValueError("Incomplete panel or nonidentical leading vowel")
    return manifest, shape, {name: resample(torch.from_numpy(x.reshape(-1, x.shape[-1]))).numpy()
                             for name, x in crops.items()}


def verify_release(model):
    directory = ROOT / model["directory"]
    for name, digest in model["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Unexpected digest: {directory / name}")
    if "weight_url" in model:
        git = ["git", "-C", str(directory / "vendor")]
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changed = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=normal"], text=True)
        if revision != model["revision"] or changed:
            raise ValueError("CPC vendor checkout differs from recorded revision")
    return directory


def load_encoder(key, model, rate, device):
    import torch

    folder = verify_release(model)
    layers = model["layers"]
    if key == "cpc":
        sys.path.insert(0, str(folder / "vendor"))
        from cpc.model import CPCAR, CPCEncoder, CPCModel

        data = torch.load(folder / model["weights"], weights_only=True, map_location="cpu")
        cfg = data["config"]
        net = CPCModel(CPCEncoder(cfg["hiddenEncoder"], cfg["normMode"]),
                       CPCAR(cfg["hiddenEncoder"], cfg["hiddenGar"], False, cfg["nLevelsGRU"],
                             mode=cfg["arMode"], reverse=cfg["cpc_mode"] == "reverse"))
        net.load_state_dict(data["weights"], strict=True)

        def extract(batch):
            context, conv, _ = net(torch.from_numpy(batch).to(device)[:, None, :], None)
            return dict(conv=(conv, None), LSTM=(context, None))

        # Conv products of strides and padded receptive-field center, in samples.
        step, first = 160, 79.0
    else:
        from transformers import (AutoModel, SeamlessM4TFeatureExtractor, Wav2Vec2BertModel,
                                  Wav2Vec2FeatureExtractor, WavLMModel)

        constructors = {"w2vbert": Wav2Vec2BertModel, "pantagruel": AutoModel, "wavlm": WavLMModel}
        processors = {"w2vbert": SeamlessM4TFeatureExtractor, "pantagruel": Wav2Vec2FeatureExtractor,
                      "wavlm": Wav2Vec2FeatureExtractor}
        options = {"trust_remote_code": True} if key == "pantagruel" else {}
        net, loading = constructors[key].from_pretrained(
            folder, local_files_only=True, output_loading_info=True, **options)
        if any(loading[name] for name in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Uninitialized or invalid encoder tensors for {key}: {loading}")
        if loading["unexpected_keys"]:
            print(f"{key}: checkpoint tensors outside the base encoder: {loading['unexpected_keys']}", flush=True)
        processor = processors[key].from_pretrained(folder, local_files_only=True)
        step = 320
        first = 279.5 if key == "w2vbert" else 199.5
        residuals = {}
        if key == "pantagruel":
            final_layer = f"L{len(net.blocks)}"

            def remember(name):
                def store(_block, _args, output):
                    residuals[name] = output[0]
                return store

            for layer in (name for name in layers if name not in ("L0", final_layer)):
                net.blocks[int(layer[1:]) - 1].register_forward_hook(remember(layer))

        def extract(batch):
            inputs = processor(list(batch), sampling_rate=rate, return_attention_mask=True, return_tensors="pt").to(device)
            if key == "pantagruel":
                residuals.clear()
                out = net(**inputs, output_hidden_states=False)
                seq = {"L0": out.local_features, **residuals, final_layer: out.last_hidden_state}
                return {name: (seq[name], None) for name in layers}
            out = net(**inputs, output_hidden_states=True)
            mask = inputs.attention_mask.bool() if key == "w2vbert" else None
            seq = {name: (out.hidden_states[int(name[1:])], mask) for name in layers if name.startswith("L")}
            if key == "w2vbert":
                seq["fbank"] = (inputs.input_features, mask)
            return seq

    net.to(device).eval().requires_grad_(False)
    return extract, step, first


def encode(config, cfg, key, split, device):
    import torch

    cache = ROOT / cfg["cache"]
    if split == "test":
        frozen = read_json(cache / "frozen.json")
        if frozen["protocol_sha256"] != config_digest(config):
            raise ValueError("Protocol changed after freeze")
    rate = cfg["sample_rate"]
    manifest, shape, crops = load_crops(cfg, split)
    model = cfg["models"][key]
    extract, step, first = load_encoder(key, model, rate, device)
    output = {}
    frame_info = {}
    with torch.inference_mode():
        for view, batch in crops.items():
            chunks = {layer: [] for layer in model["layers"]}
            for start in range(0, len(batch), cfg["batch_size"]):
                states = extract(batch[start:start + cfg["batch_size"]])
                for layer, (states, valid) in states.items():
                    center = (batch.shape[-1] - 1) / 2
                    offsets = (first + step * np.arange(states.shape[1]) - center) * 1000 / rate
                    select = np.flatnonzero(np.abs(offsets) <= cfg["pool_ms"])
                    if not len(select) or (valid is not None and not valid[:, select].all()):
                        raise ValueError(f"Invalid frame grid or padding in {key}/{view}/{layer}")
                    frame_info[f"{view}/{layer}"] = offsets[select].tolist()
                    chunks[layer].append(states[:, select].mean(dim=1).cpu().numpy())
            for layer, parts in chunks.items():
                vectors = np.concatenate(parts).reshape(*shape, -1)
                if not np.isfinite(vectors).all():
                    raise ValueError(f"Nonfinite encoder output in {key}/{view}/{layer}")
                if view == "matched_vowel" and np.max(np.abs(vectors - vectors[:, :, :1])) > 2e-5:
                    raise ValueError(f"Identical inputs produced different states in {key}/{layer}")
                output[f"{view}/{layer}"] = vectors
            print(f"{key} {split} {view}: {len(batch)} WAV", flush=True)
    for layer in model["layers"]:
        if frame_info[f"main/{layer}"] != frame_info[f"context/{layer}"]:
            raise ValueError(f"Different pooling centers across contexts in {key}/{layer}")
    stem = cache / f"{split}-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(stem.with_suffix(".npz"), **output)
    save_json(stem.with_suffix(".json"), dict(protocol_sha256=config_digest(config), device=device,
              waveform_manifest_sha256=sha256(manifest), frame_offsets_ms=frame_info,
              vectors_sha256=sha256(stem.with_suffix(".npz"))))


def encoded(config, cfg, key, split):
    cache = ROOT / cfg["cache"]
    stem = cache / f"{split}-{key}"
    meta = read_json(stem.with_suffix(".json"))
    manifest, _, shape = panel_manifest(cfg, split)
    vectors_path = stem.with_suffix(".npz")
    if (meta["protocol_sha256"] != config_digest(config) or meta["waveform_manifest_sha256"] != sha256(manifest)
            or meta["vectors_sha256"] != sha256(vectors_path)):
        raise ValueError(f"Invalid extraction metadata: {stem}")
    with np.load(vectors_path) as data:
        fields = {f"{view}/{layer}" for view in cfg["views"] for layer in cfg["models"][key]["layers"]}
        if set(data.files) != fields or any(data[field].shape[:3] != shape for field in fields):
            raise ValueError(f"Incomplete vectors: {stem}")
        return {field: data[field] for field in sorted(fields)}, meta


def freeze(config, cfg, run):
    cache = ROOT / cfg["cache"]
    shifts, metadata = {}, {}
    for key in cfg["models"]:
        data, metadata[key] = encoded(config, cfg, key, "train")
        shifts[key] = {field: (z[:, :, 1::2].astype(np.float64) - z[:, :, ::2]).mean(axis=(0, 1)).tolist()
                       for field, z in data.items()}
    frozen = dict(protocol_sha256=config_digest(config), train=metadata, shifts=shifts,
                  donor_labels=[list(pair[:2]) for pair in PLACES])
    save_json(cache / "frozen.json", frozen)
    save_json(run / "results/frozen.json", frozen)


def evaluate(config, cfg, run):
    cache = ROOT / cfg["cache"]
    if sha256(cache / "frozen.json") != sha256(run / "results/frozen.json"):
        raise ValueError("Local fit differs from the recorded freeze")
    frozen = read_json(cache / "frozen.json")
    train_manifest, train, _ = panel_manifest(cfg, "train")
    _, test, shape = panel_manifest(cfg, "test")
    if any(a & b for a, b in zip(identities(train), identities(test), strict=True)):
        raise ValueError("Shared complete condition or seed across splits")
    if frozen["protocol_sha256"] != config_digest(config):
        raise ValueError("Protocol changed after freeze")
    bootstrap = read_json(ROOT / cfg["panel_config"])["bootstrap"]
    indices = np.random.default_rng(bootstrap["seed"]).integers(shape[0], size=(bootstrap["draws"], shape[0]))
    rows, bases, metadata = [], [], {}
    for key, model in cfg["models"].items():
        data, metadata[key] = encoded(config, cfg, key, "test")
        train_meta = frozen["train"][key]
        if (train_meta["waveform_manifest_sha256"] != sha256(train_manifest)
                or train_meta["frame_offsets_ms"] != metadata[key]["frame_offsets_ms"]):
            raise ValueError(f"Training panel or frame grid changed: {key}")
        for view in cfg["views"]:
            for layer in model["layers"]:
                field = f"{view}/{layer}"
                z = data[field].astype(np.float64)
                shifts = np.asarray(frozen["shifts"][key][field])
                for donor, target, name in DIRECTIONS:
                    score, pairs, _ = score_direction(z[..., None, :], shifts[:, None, :], donor, target,
                                                       name, indices, view, 0, coefficients=slice(None))
                    repeat = score["target_noise_mse"]
                    tags = dict(model=key, layer=layer)
                    rows.append(dict(**tags, **score, dimensions=z.shape[-1],
                                     residual_over_repeat=score["transfer_mse"]/repeat if repeat else None,
                                     identity_over_repeat=score["identity_mse"]/repeat if repeat else None))
                    bases.extend(dict(**tags, **row) for row in pairs)
    write_table(run / "tables/transfer.csv", rows)
    write_table(run / "tables/per_basis.csv", bases)
    save_json(run / "results/summary.json", dict(test=metadata, n=shape[0],
              frozen_sha256=sha256(cache / "frozen.json"),
              main=[row for row in rows if row["view"] == "main" and row["direction"] in
                    [direction[2] for direction in DIRECTIONS[:2]]]))


def record(config, cfg, run, commit):
    panel_cfg = ROOT / cfg["panel_config"]
    panel = read_json(panel_cfg)
    models = [dict(name=m["name"], revision=m["revision"], repository=m["repository"],
                   weights_sha256=m["files"][m["weights"]]) for m in cfg["models"].values()]
    sources = [config, panel_cfg, *(panel_manifest(cfg, split)[0] for split in ("train", "test")),
               MFCC_RUN / "manifest.json"]
    save_json(run / "manifest.json", dict(
        schema_version=1, run_id=run.name, kind="contrast_transfer", status="completed", created_utc=utc_now(),
        code=dict(repository="https://github.com/Cogniscy/AWM_test", commit=commit, dirty=False, source_files={}),
        environment=environment(), models=models,
        data=[dict(id=path.resolve().relative_to(ROOT).as_posix(), sha256=sha256(path)) for path in sources],
        randomness=dict(seeds=[panel["splits"][split][1] for split in ("train", "test")] + [panel["bootstrap"]["seed"]],
                        note="Same matched synthetic waveforms and paired bootstrap as MFCC; no stochastic fit."),
        commands=["commands.ps1 -Phase download", "commands.ps1 -Phase train", "commands.ps1 -Phase test",
                  "commands.ps1 -Phase report", f"commands.ps1 -Phase record -Commit {commit}"],
        artifacts=artifact_inventory(run), reproducibility=dict(level="completed_stage_with_sources_and_exact_commands",
            limitations=["one synthetic speaker, one vowel, two places, one action",
                         "GPU arithmetic can differ slightly across hardware and torch builds"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", required=True, choices=("encode", "freeze", "evaluate", "record"))
    cli.add_argument("--config", type=Path, default=ROOT / "configs/jd2_ssl_voicing_v1.json")
    cli.add_argument("--model")
    cli.add_argument("--split", choices=("train", "test"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--run", type=Path, default=ROOT / "experiments/runs/2026-11-23_jd2-ssl-voicing")
    cli.add_argument("--commit")
    args = cli.parse_args()
    cfg = read_json(args.config)
    if args.phase == "encode":
        if args.model not in cfg["models"] or args.split is None:
            cli.error("encode requires a registered --model and a --split")
        encode(args.config, cfg, args.model, args.split, args.device)
    elif args.phase == "freeze":
        freeze(args.config, cfg, args.run)
    elif args.phase == "evaluate":
        evaluate(args.config, cfg, args.run)
    elif args.commit and len(args.commit) == 40:
        record(args.config, cfg, args.run, args.commit)
    else:
        cli.error("record requires a full --commit SHA")
