"""Version-pinned WavLM Large or MMS-300M encoding for JD2 and CORPRES."""

import argparse
from pathlib import Path

import numpy as np
import torch
import transformers
from torchaudio.functional import resample

from encode_h4_contentvec_routes import encode_batch, matched, materialize
from encode_h4_hubert_routes import normalized, wave_data
from research_common import environment, save_json, sha256
from score_h4_hubert_routes import read_json


class SpeechEncoder:
    def __init__(self, config, layers):
        checkpoint = Path(config["checkpoint"])
        files = {**config["release_files"], checkpoint.name: config["checkpoint_sha256"]}
        if any(sha256(checkpoint.parent / name) != digest for name, digest in files.items()):
            raise ValueError("Encoder release differs from the pinned checkpoint")
        if transformers.__version__ != config["transformers"]:
            raise ValueError("Unexpected Transformers version")
        self.processor = transformers.Wav2Vec2FeatureExtractor.from_pretrained(
            checkpoint.parent, local_files_only=True)
        if not self.processor.do_normalize or self.processor.sampling_rate != 16000:
            raise ValueError("Unexpected speech encoder input processing")
        name = config.get("name", "wavlm")
        architecture = {"wavlm": transformers.WavLMModel, "mms": transformers.Wav2Vec2Model}[name]
        model, loading = architecture.from_pretrained(
            checkpoint.parent, local_files_only=True, use_safetensors=False,
            weights_only=True, output_loading_info=True)
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise ValueError(f"Incomplete {name} encoder load: {loading}")
        allowed_unused = {"project_hid.", "project_q.", "quantizer."} if name == "mms" else set()
        unexpected = loading.get("unexpected_keys", ())
        if any(not any(key.startswith(prefix) for prefix in allowed_unused) for key in unexpected):
            raise ValueError(f"Unexpected weights outside the {name} encoder: {unexpected}")
        self.model = model.cuda().eval().requires_grad_(False)
        self.loading = {key: list(value) for key, value in loading.items() if value}
        self.layers = layers
        self.device = torch.device("cuda")
        self.hop, self.field = 1, 1
        for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride, strict=True):
            self.field += (kernel - 1) * self.hop
            self.hop *= stride
        if (model.config.num_hidden_layers, model.config.hidden_size, self.hop, self.field) != (24, 1024, 320, 400):
            raise ValueError("Unexpected 24-layer speech encoder architecture")

    @torch.inference_mode()
    def frames(self, source, verify=False, frontend_only=False):
        signal = source.to(self.device)
        variance, center = torch.var_mean(signal, dim=-1, correction=0, keepdim=True)
        values = (signal - center) / torch.sqrt(variance + 1e-7)
        if verify:
            reference = self.processor(source[:2].cpu().numpy(), sampling_rate=16000, return_tensors="pt")
            torch.testing.assert_close(values[:2], reference.input_values.cuda(), atol=4e-6, rtol=1e-5)
        if frontend_only:
            if self.layers != [0] or not self.model.config.do_stable_layer_norm:
                raise ValueError("Frontend shortcut applies only to the registered L0")
            frontend = self.model.feature_extractor(values).transpose(1,2)
            state, _ = self.model.feature_projection(frontend)
            encoder = self.model.encoder
            state = encoder.dropout(state + encoder.pos_conv_embed(state))
            if verify:
                full = self.model(values, output_hidden_states=True).hidden_states[0]
                torch.testing.assert_close(state, full, atol=1e-6, rtol=1e-6)
            outputs = (state,)
        else:
            output = self.model(values, output_hidden_states=True)
            outputs = tuple(output.hidden_states[layer] for layer in self.layers)
        expected = (source.shape[-1] - self.field) // self.hop + 1
        if any(x.shape != (len(source), expected, self.model.config.hidden_size) for x in outputs):
            raise ValueError("Speech encoder frame grid changed")
        return outputs


def encode(model, batch, settings, verify=False):
    return encode_batch(model, batch, settings, verify=verify,
                        frame_features=lambda net, waveform, verify=False: net.frames(waveform, verify),
                        frame_center=(model.field - 1) / 2)


def preflight(model, settings, source, run):
    row = read_json(source / "train/states.json")[0]
    rate, signal, windows, _, _ = wave_data(source / "train", row, settings, {})
    records = {}
    for mode, samples in (("crop", windows), ("context", signal[None])):
        waveform = resample(torch.from_numpy(samples), rate, 16000)
        outputs = model.frames(waveform, verify=True)
        if not all(torch.isfinite(layer).all() for layer in outputs):
            raise ValueError("Speech encoder preflight returned invalid frames")
        records[mode] = {"samples": waveform.shape[-1], "frames": outputs[0].shape[1]}
    save_json(run / "preflight.json", dict(grid=records, hop=model.hop, field=model.field,
                                         loading=model.loading, layers=model.layers,
                                         environment=environment(), device=torch.cuda.get_device_name()))


def corpres(model, protocol, config, run, corpres_cache, chosen):
    panel = read_json(corpres_cache / "panel.json")
    source = corpres_cache / panel["waveforms"]["file"]
    tokens = corpres_cache / panel["tokens"]["file"]
    if sha256(source) != panel["waveforms"]["sha256"] or sha256(tokens) != panel["tokens"]["sha256"]:
        raise ValueError("CORPRES panel differs from the shared benchmark")
    bank = np.load(source, mmap_mode="r")
    name = config.get("name", "wavlm")
    marker = corpres_cache / f"{name}-encoding.json"
    file = corpres_cache / f"{name}.npy"
    if marker.exists():
        record = read_json(marker)
        if (record["config_sha256"] != sha256(protocol) or record["selection_sha256"] != sha256(chosen)
                or record["vectors"][name] != sha256(file)):
            raise ValueError(f"Prior CORPRES {name} embeddings differ")
    else:
        blocks = []
        batch = config["corpres_batch"]
        frontend_only = model.layers == [0]
        for start in range(0, len(bank), batch):
            samples = torch.from_numpy(bank[start:start+batch].copy())
            frames, = model.frames(samples, verify=start == 0, frontend_only=frontend_only)
            blocks.append(normalized(frames.mean(1)))
            if start % (batch * 100) == 0:
                print("CORPRES", name, start, "/", len(bank), flush=True)
        values = np.concatenate(blocks)
        if (not np.isfinite(values).all() or values.shape != (len(bank), 1024)
                or not np.allclose(np.linalg.norm(values, axis=1), 1., atol=1e-5)):
            raise ValueError(f"Invalid {name} CORPRES features")
        np.save(file, values, allow_pickle=False)
        record = dict(tokens=len(bank), layer=model.layers[0], checkpoint_sha256=config["checkpoint_sha256"],
                      vectors={name: sha256(file)}, config_sha256=sha256(protocol),
                      selection_sha256=sha256(chosen), tokens_sha256=sha256(tokens),
                      waveforms_sha256=sha256(source), frontend_parity_checked=frontend_only, environment=environment())
        save_json(marker, record)
    save_json(run / "corpres-encoding.json", record)


def run_phase(args):
    config = read_json(args.config)
    settings = read_json(Path(config["route_config"]))
    frozen_selection = args.run / "layer_selection.json"
    resolved = args.cache / "scoring_config.json"
    scoring = dict(settings, encoder=config["checkpoint"], encoder_sha256=config["checkpoint_sha256"],
                   encoder_config_sha256=sha256(args.config))
    if args.phase == "development":
        save_json(resolved, scoring)
        layers = config["layers"]
    else:
        selection = read_json(frozen_selection)
        if selection["config_sha256"] != sha256(args.config) or read_json(resolved) != scoring:
            raise ValueError("Layer selection or scoring configuration changed")
        layers = [selection["layer"]]
        if args.phase != "corpres" and args.literature_layer is not None and args.literature_layer not in layers:
            if args.literature_layer not in config["layers"]:
                raise ValueError("Literature comparison must use a screened layer")
            layers.append(args.literature_layer)
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    torch.set_float32_matmul_precision("highest")
    transformers.utils.logging.disable_progress_bar()
    model = SpeechEncoder(config, layers)
    if args.phase == "corpres":
        corpres(model, args.config, config, args.run, args.corpres_cache, frozen_selection)
        return
    if args.phase == "matched":
        matched(model, settings, args.source / "test", args.run, layers, encode=encode, crop_atol=1e-4)
        return
    if args.phase == "held":
        for layer in layers:
            frozen = args.run / f"l{layer}/results"
            references = read_json(frozen / "frozen.json")
            timing = read_json(frozen / "timing_calibration.json")
            shifts = read_json(frozen / "additive.json")
            inputs = timing["inputs"] + selection["calibration"] + [shifts["shifts"]]
            if references["config_sha256"] != sha256(resolved) or any(
                    sha256(Path(row["path"])) != row["sha256"] for row in inputs):
                raise ValueError("Calibration was changed after freezing")
    else:
        preflight(model, settings, args.source, args.run)
    registered = read_json(args.source_manifest)
    prefix = registered["reproducibility"]["cache"] + "/"
    expected = {row["id"].removeprefix(prefix): row["sha256"] for row in registered["data"]
                if row["id"].startswith(prefix)}
    splits = ("train", "cal", "late-a/cal") if args.phase == "development" else ("test", "late-a/test")
    for split in splits:
        if all((args.cache / f"l{layer}" / split / "encoding.json").is_file() for layer in layers):
            for layer in layers:
                folder = args.cache / f"l{layer}" / split
                if (read_json(folder / "provenance.json")["config_sha256"] != sha256(resolved)
                        or read_json(folder / "encoding.json")["vectors_sha256"] != sha256(folder / "vectors.npz")):
                    raise ValueError(f"Existing encoding is inconsistent: {folder}")
            continue
        materialize(dict(config, layers=layers), args.source, args.cache, split, model,
                    settings, resolved, expected, encode=encode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development","held","matched","corpres"), required=True)
    for key in ("config","source","source-manifest","cache","run"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--corpres-cache", type=Path, default=Path("local-data/corpres-route-transfer"))
    parser.add_argument("--literature-layer", type=int)
    run_phase(parser.parse_args())
