"""Encode the registered JD2 route panel with CPC, Pantagruel, or w2v-BERT."""

import argparse
from pathlib import Path

import torch
import transformers

from encode_h4_contentvec_routes import encode_batch, materialize
from jd2_ssl_voicing import load_encoder
from research_common import save_json, sha256
from score_h4_hubert_routes import read_json

PROTOCOL = Path("configs/h4_new_ssl_routes_v1.json")
RUN = Path("experiments/runs/2026-11-29_h4-new-ssl-routes")
RECORDS = ("states.json", "vectors.npz", "provenance.json", "encoding.json")


def index(layer):
    return int(layer[1:]) if layer.startswith("L") and layer[1:].isdigit() else layer.lower()


def layer_path(root, layer):
    return root / f"l{index(layer)}"


class RouteEncoder:
    def __init__(self, key, release, layers):
        self.layers = layers
        self.device = "cuda"
        if key == "speechjepa":
            from encode_h4_speech_jepa_routes import SpeechJEPA

            model = SpeechJEPA(release["speech_config"])
            self.hop, self.first = model.hop, (model.field-1)/2

            def extract(waves):
                out = model.frames(torch.from_numpy(waves), all_layers=True)
                return {name: (out.hidden_states[index(name)] if index(name) < 12 else out.last_hidden_state, None)
                        for name in layers}

            self.extract = extract
        else:
            self.extract, self.hop, self.first = load_encoder(
                key, dict(release, layers=layers), 16000, self.device)

    def frames(self, waves, verify=False):
        states = self.extract(waves.numpy())
        outputs = []
        for layer in self.layers:
            z, valid = states[layer]
            if valid is not None:
                n = int(valid[0].sum())
                if n == 0 or not valid[:, :n].all() or valid[:, n:].any():
                    raise ValueError("Unexpected fbank frame lengths in equal-duration input")
                z = z[:, :n]
            if z.ndim != 3 or z.shape[0] != len(waves) or not z.shape[1]:
                raise ValueError(f"Unexpected frame shape for {layer}: {z.shape}")
            if verify and not torch.isfinite(z).all():
                raise ValueError(f"Nonfinite initial frames in {layer}")
            outputs.append(z)
        return outputs


def encode(encoder, batch, cfg, verify=False):
    with torch.inference_mode():
        return encode_batch(encoder, batch, cfg, verify,
                            frame_features=RouteEncoder.frames, frame_center=encoder.first)


def model_release(cfg, key):
    root = Path(cfg["releases"])
    if key == "speechjepa":
        original = read_json(root)
        checkpoint = Path(original["checkpoint"])
        return dict(name="Speech-JEPA Base", revision=original["revision"],
                    directory=checkpoint.parent.as_posix(), weights=checkpoint.name,
                    files={**original["release_files"], checkpoint.name: original["checkpoint_sha256"]},
                    speech_config=original)
    return read_json(root)["models"][key]


def checkpoint_config(protocol, key):
    cfg = read_json(protocol)
    release_file = Path(cfg["releases"])
    release = model_release(cfg, key)
    settings = read_json(Path(cfg["route_config"]))
    path = f'{release["directory"]}/{release["weights"]}'
    scoring = dict(settings, encoder=path, encoder_sha256=release["files"][release["weights"]],
                   encoder_config_sha256=sha256(release_file), protocol_sha256=sha256(protocol))
    cache = Path(cfg["cache"]) / key
    resolved = cache / "scoring_config.json"
    if resolved.is_file():
        if read_json(resolved) != scoring:
            raise ValueError(f"Recorded scoring settings changed for {key}")
    else:
        save_json(resolved, scoring)
    return cfg, cache, resolved, settings, release


def encode_splits(protocol, key, layers, splits):
    cfg, cache, resolved, settings, release = checkpoint_config(protocol, key)
    checkpoint_sha = release["files"][release["weights"]]
    if transformers.__version__ != cfg["transformers"]:
        raise ValueError("Unexpected Transformers version")
    source = Path(cfg["source"])
    registered = read_json(Path(cfg["source_manifest"]))
    prefix = registered["reproducibility"]["cache"] + "/"
    expected = {row["id"].removeprefix(prefix): row["sha256"] for row in registered["data"]
                if row["id"].startswith(prefix)}
    encoder = None
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    transformers.utils.logging.disable_progress_bar()
    for split in splits:
        missing = []
        for layer in layers:
            directory = layer_path(cache, layer) / split
            if not directory.exists():
                missing.append(layer)
                continue
            metadata = read_json(directory / "encoding.json")
            inputs = read_json(directory / "provenance.json")
            if (metadata["vectors_sha256"] != sha256(directory / "vectors.npz")
                    or metadata["checkpoint_sha256"] != checkpoint_sha
                    or inputs["config_sha256"] != sha256(resolved)
                    or sha256(directory / "states.json") != expected[f"{split}/states.json"]
                    or inputs["source_provenance_sha256"] != expected[f"{split}/provenance.json"]):
                raise ValueError(f"Existing encoded split differs from manifest: {directory}")
        if missing:
            if encoder is None or encoder.layers != missing:
                encoder = None
                torch.cuda.empty_cache()
                encoder = RouteEncoder(key, release, missing)
            print(f"{key} {', '.join(missing)} {split}", flush=True)
            materialize(dict(batch=cfg["batch"], layers=[index(layer) for layer in missing],
                             checkpoint_sha256=checkpoint_sha), source, cache, split,
                        encoder, settings, resolved, expected, encode=encode)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = cli.parse_args()
    screen = read_json(args.protocol)["screen"][args.model]
    encode_splits(args.protocol, args.model, screen["layers"], ("cal", "late-a/cal"))
