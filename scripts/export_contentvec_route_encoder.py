"""Export frozen ContentVec for the CUDA runtime and retain a development parity sample."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torchaudio.functional import resample

from encode_h4_contentvec_routes import model_frames
from encode_h4_hubert_routes import wave_data
from phoneme_embeddings.encoders.contentvec import ContentVecEncoder
from research_common import ROOT, environment, save_json, sha256
from score_h4_hubert_routes import read_json


class Frames(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.model = encoder.model

    def forward(self, samples):
        return model_frames(self, samples)


def fixed_time_padding(x, multiple, dim=-1, value=0):
    if x is None:
        return None, 0
    remainder = -int(x.shape[dim]) % multiple
    if not remainder:
        return x, 0
    offsets = (0,) * (-1 - dim) * 2
    return torch.nn.functional.pad(x, (*offsets, 0, remainder), value=value), remainder


def export(config, directory, output, crop_only=False):
    setup = read_json(config)
    cfg = read_json(ROOT / setup["route_config"])
    checkpoint = ROOT / setup["checkpoint"]
    if sha256(checkpoint) != setup["checkpoint_sha256"]:
        raise ValueError("Wrong source checkpoint")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    if crop_only:
        torch.backends.cudnn.enabled = False
    torch.set_float32_matmul_precision("highest")
    encoder = ContentVecEncoder(checkpoint, 12, False)
    wrapper = Frames(encoder).eval()
    chosen = {}
    for record in read_json(directory / "states.json"):
        if record["route"] == "AB":
            chosen.setdefault(record["family"], record)
    panels = [wave_data(directory, row, cfg, {}) for row in chosen.values()]
    rate = panels[0][0]
    samples = {"crop": resample(torch.from_numpy(np.concatenate([r[2] for r in panels])), rate, 16000)}
    if not crop_only:
        samples["context"] = resample(torch.from_numpy(np.stack([r[1] for r in panels])), rate, 16000)
    output.mkdir(parents=True, exist_ok=False)
    saved = {}
    for tag, batch in samples.items():
        file = output / f"{tag}.pt"
        with torch.inference_mode():
            with (patch("fairseq.models.wav2vec.wav2vec2.pad_to_multiple", fixed_time_padding),
                  patch.object(wrapper.model, "feature_grad_mult", 1.0)):
                trace = torch.jit.trace(wrapper, batch[:2], check_trace=False)
            values = wrapper(batch)
            for width in (1, len(batch)):
                for result, reference in zip(trace(batch[:width]), values, strict=True):
                    torch.testing.assert_close(result, reference[:width], atol=3e-5, rtol=2e-5)
            torch.jit.save(trace, str(file))
        np.savez(output / f"{tag}.npz", source=batch.numpy(), l0=values[0].numpy(), l12=values[1].numpy())
        saved[tag] = dict(samples=batch.shape[1], sha256=sha256(file), sample_sha256=sha256(output / f"{tag}.npz"))
        print("Exported", tag, batch.shape[1], "samples", flush=True)
    save_json(output / "export.json", dict(models=saved, checkpoint_sha256=setup["checkpoint_sha256"],
                                            hop=encoder.hop, environment=environment(),
                                            parity_wavs=[r["id"] for r in chosen.values()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "development", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--crop-only", action="store_true", help="Export the fixed crop with native convolution.")
    args = parser.parse_args()
    export(args.config, args.development, args.output, args.crop_only)
