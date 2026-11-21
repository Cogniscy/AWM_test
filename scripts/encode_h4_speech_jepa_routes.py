"""Use the reviewed, checksum-pinned Speech-JEPA release on the paired JD2 routes."""

import argparse
from pathlib import Path

import numpy as np
import torch
import transformers
from torchaudio.functional import resample

from encode_h4_contentvec_routes import encode_batch, matched, materialize
from encode_h4_hubert_routes import wave_data
from research_common import ROOT, environment, save_json, sha256
from score_h4_hubert_routes import read_json


class SpeechJEPA:
    def __init__(self, config):
        checkpoint = ROOT / config["checkpoint"]
        source = checkpoint.parent
        files = {**config["release_files"], checkpoint.name: config["checkpoint_sha256"]}
        if any(sha256(source / name) != expected for name, expected in files.items()):
            raise ValueError("The pinned Speech-JEPA release differs from the reviewed files")
        if transformers.__version__ != config["transformers"]:
            raise ValueError("Unexpected Speech-JEPA runtime version")
        self.device = torch.device("cuda")
        self.processor = transformers.AutoFeatureExtractor.from_pretrained(source, local_files_only=True)
        self.model = transformers.AutoModel.from_pretrained(
            source, local_files_only=True, trust_remote_code=True, use_safetensors=True
        ).to(self.device).eval().requires_grad_(False)
        field, self.hop = 1, 1
        for kernel, stride in zip(self.model.config.conv_kernel, self.model.config.conv_stride, strict=True):
            field += (kernel - 1) * self.hop
            self.hop *= stride
        self.field = field
        self.layer = config["layers"][0]
        if self.layer != self.model.config.num_hidden_layers:
            raise ValueError("The registered representation must be the final transformer layer")

    @torch.inference_mode()
    def frames(self, source, *, all_layers=False):
        inputs = self.processor(list(source.numpy()), sampling_rate=16000, return_tensors="pt").to(self.device)
        result = self.model(**inputs, output_hidden_states=all_layers)
        expected = (source.shape[-1] - self.field) // self.hop + 1
        if result.last_hidden_state.shape != (len(source), expected, self.model.config.hidden_size):
            raise ValueError("The output frame grid differs from the convolutional geometry")
        return result if all_layers else result.last_hidden_state


def selected_frames(encoder, source, verify=False):
    selected = encoder.frames(source)
    if verify:
        torch.testing.assert_close(selected[:1], encoder.frames(source[:1]), atol=1e-4, rtol=1e-4)
    return (selected,)


def encode(encoder, batch, cfg, verify=False):
    return encode_batch(encoder, batch, cfg, verify=verify, frame_features=selected_frames,
                        frame_center=(encoder.field - 1) / 2)


def preflight(encoder, config, cfg, source, run):
    selected = {}
    for row in read_json(source / "states.json"):
        if row["route"] == "AB":
            selected.setdefault(row["family"], row)
    group = [wave_data(source, row, cfg, {}) for row in selected.values()]
    padded = {}
    for name, signals in (("crop", np.concatenate([r[2] for r in group])), ("context", np.stack([r[1] for r in group]))):
        samples = resample(torch.from_numpy(signals), group[0][0], 16000)
        result = encoder.frames(samples, all_layers=True)
        assert len(result.hidden_states) == 13 and all(torch.isfinite(r).all() for r in result.hidden_states)
        padded[name] = {"samples": samples.shape[-1], "frames": result.last_hidden_state.shape[1]}
    z, _ = encode(encoder, group, cfg, verify=True)
    np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6, rtol=0)
    record = dict(checkpoint_sha256=config["checkpoint_sha256"], revision=config["revision"], representations=padded,
                  layers_available=13, layer_selected=12, hop_samples=encoder.hop, field_samples=encoder.field,
                  raw_wavs=[r["id"] for r in selected.values()], device=torch.cuda.get_device_name(), environment=environment())
    save_json(run / "preflight.json", record)
    print("Verified Speech-JEPA frame grid", padded, flush=True)


def run_routes(args, encoder_factory, preflight_fn, encode_fn, *, crop_atol=1e-6):
    config = read_json(args.config)
    cfg = read_json(ROOT / config["route_config"])
    transformers.utils.logging.disable_progress_bar()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = encoder_factory(config)
    resolved = args.cache / "scoring_config.json"
    expected_cfg = dict(cfg, encoder=config["checkpoint"], encoder_sha256=config["checkpoint_sha256"])
    if "input_normalization" in config:
        expected_cfg["encoder_config_sha256"] = sha256(args.config)
    if args.phase == "preflight":
        preflight_fn(model, config, cfg, args.source / "train", args.run)
        return
    if args.phase == "development":
        save_json(resolved, expected_cfg)
    elif read_json(resolved) != expected_cfg:
        raise ValueError("The resolved configuration changed after fitting")
    if args.phase == "matched":
        matched(model, cfg, args.source / "test", args.run, config["layers"], encode=encode_fn,
                crop_atol=crop_atol)
        return
    if args.phase == "test":
        freeze = read_json(args.run / "l12/results/frozen.json")
        timing = read_json(args.run / "l12/results/timing_calibration.json")
        if freeze["config_sha256"] != sha256(resolved) or any(
                sha256(Path(r["path"])) != r["sha256"] for r in timing["inputs"]):
            raise ValueError("The calibration or model reference was changed")
    reference = read_json(args.source_manifest)
    prefix = reference["reproducibility"]["cache"] + "/"
    expected = {r["id"].removeprefix(prefix): r["sha256"] for r in reference["data"] if r["id"].startswith(prefix)}
    splits = ("train", "cal", "late-a/cal") if args.phase == "development" else ("test", "late-a/test")
    for split in splits:
        materialize(config, args.source, args.cache, split, model, cfg, resolved, expected, encode=encode_fn)


def route_args(description):
    parser = argparse.ArgumentParser(description=description)
    for item in ("config", "source", "source-manifest", "cache", "run"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--phase", choices=("preflight", "development", "test", "matched"), required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run_routes(route_args(__doc__), SpeechJEPA, preflight, encode)
