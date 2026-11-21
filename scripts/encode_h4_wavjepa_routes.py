"""Encode matched short JD2 windows with the checksum-pinned WavJEPA Base release."""

import importlib
import sys
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_model
from torchaudio.functional import resample

from encode_h4_contentvec_routes import encode_batch
from encode_h4_hubert_routes import wave_data
from encode_h4_speech_jepa_routes import route_args, run_routes
from research_common import ROOT, environment, save_json, sha256
from score_h4_hubert_routes import read_json


class WavJEPA:
    def __init__(self, config):
        checkpoint = ROOT / config["checkpoint"]
        source = checkpoint.parent
        files = {**config["release_files"], checkpoint.name: config["checkpoint_sha256"]}
        if any(sha256(source / name) != digest for name, digest in files.items()):
            raise ValueError("The pinned WavJEPA release differs from the reviewed files")
        if transformers.__version__ != config["transformers"]:
            raise ValueError("Unexpected WavJEPA runtime version")
        self.device = torch.device("cuda")
        # Import the verified files as one local package. The Hub dynamic loader does not
        # stage all transitive relative imports in this release on Windows.
        package = ModuleType("awm_wavjepa_release")
        package.__path__ = [str(source)]
        sys.modules[package.__name__] = package
        configuration = importlib.import_module(package.__name__ + ".configuration_wavjepa")
        architecture = configuration.WavJEPAConfig.from_pretrained(source, local_files_only=True)
        model_class = importlib.import_module(package.__name__ + ".modeling_wavjepa").WavJEPAModel
        loaded = model_class(architecture).eval().requires_grad_(False)
        load_model(loaded, checkpoint, strict=True)
        self.model = loaded.model
        self.normalize = importlib.import_module(package.__name__ + ".utils").normalize
        self.extract = self.model.extract_audio.to(self.device)
        self.model.feature_norms.to(self.device)
        if self.model.post_extraction_mapper is not None:
            self.model.post_extraction_mapper.to(self.device)
        self.encoder = self.model.encoder.to(self.device)
        self.positions = self.model.pos_encoding_encoder.to(self.device)
        self.field, self.hop = 1, 1
        for conv in (m for m in self.extract.modules() if isinstance(m, torch.nn.Conv1d)):
            self.field += (conv.kernel_size[0] - 1) * conv.dilation[0] * self.hop
            self.hop *= conv.stride[0]
        if len(self.encoder.layers) != config["layers"][0]:
            raise ValueError("The registered representation must be the final encoder output")
        if config["input_normalization"] != "official_padded_mean_std_then_valid_attention":
            raise ValueError("Unknown input convention")

    def valid_frames(self, samples):
        return (samples - self.field) // self.hop + 1

    @torch.inference_mode()
    def frames(self, source, verify=False):
        samples = source.shape[-1]
        if not self.field <= samples <= self.model.target_length:
            raise ValueError("Expected one short WavJEPA segment with at least one supported frame")
        count = self.valid_frames(samples)
        padded = F.pad(source[:, None].to(self.device), (0, self.model.target_length - samples))
        local = self.extract(self.normalize(padded))
        if local.shape[1] != self.positions.shape[1]:
            raise ValueError("The padded frontend grid differs from the release positional grid")
        local = self.model.feature_norms(local)
        if self.model.post_extraction_mapper is not None:
            local = self.model.post_extraction_mapper(local)
        tokens = local + self.positions
        output = self.encoder(tokens[:, :count].contiguous())
        if verify:
            # Compare the faster truncated encoder with the equivalent full padding mask.
            invalid = torch.arange(tokens.shape[1], device=self.device)[None, :] >= count
            reference = self.encoder(tokens[:1], src_key_padding_mask=invalid)
            torch.testing.assert_close(output[:1], reference[:, :count], atol=8e-5, rtol=1e-4)
        return output


def selected_frames(encoder, source, verify=False):
    return (encoder.frames(source, verify=verify),)


def encode(encoder, batch, cfg, verify=False):
    return encode_batch(encoder, batch, cfg, verify=verify, frame_features=selected_frames,
                        frame_center=(encoder.field - 1) / 2)


def preflight(encoder, config, cfg, source, run):
    selected = {}
    for row in read_json(source / "states.json"):
        if row["route"] == "AB":
            selected.setdefault(row["family"], row)
    group = [wave_data(source, row, cfg, {}) for row in selected.values()]
    verified = {}
    for name, signal in (("crop", np.concatenate([r[2] for r in group])),
                         ("context", np.stack([r[1] for r in group]))):
        samples = resample(torch.from_numpy(signal), group[0][0], 16000)
        frames = encoder.frames(samples, verify=True)
        if frames.shape[-1] != 768 or not torch.isfinite(frames).all():
            raise ValueError("Invalid WavJEPA hidden states")
        verified[name] = dict(samples=samples.shape[-1], frames=frames.shape[1])
    z, _ = encode(encoder, group, cfg, verify=True)
    np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6, rtol=0)
    save_json(run / "preflight.json", dict(checkpoint_sha256=config["checkpoint_sha256"], revision=config["revision"],
              representations=verified, hop_samples=encoder.hop, field_samples=encoder.field,
              padded_samples=encoder.model.target_length, masked_encoder_parity=True,
              raw_wavs=[r["id"] for r in selected.values()], device=torch.cuda.get_device_name(), environment=environment()))
    print("Verified WavJEPA frame grid", verified, flush=True)


if __name__ == "__main__":
    # The matched wave windows are checked byte for byte. Batched CUDA kernels can
    # differ slightly between positions for the same input, as in the preflight.
    run_routes(route_args(__doc__), WavJEPA, preflight, encode, crop_atol=1e-4)
