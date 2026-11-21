"""Extract matched ContentVec layer means on complete repeated JD2 triplets."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from extract_contentvec_h4 import PANELS
from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.encoders._torch_audio import waveform_16k
from phoneme_embeddings.encoders.contentvec import ContentVecEncoder
from research_common import ROOT, environment, save_json, sha256


def select_triplets(ref, cfg):
    state_flags = [tuple(f) for f in cfg["flags"]]
    required = set(state_flags)
    indices = defaultdict(lambda: defaultdict(dict))
    for i, (base, noise, f) in enumerate(zip(ref["base"], ref["noise"], ref["flags"], strict=True)):
        indices[base][int(noise)][tuple(f)] = i
    selected = []
    for noises in indices.values():
        complete = [noise for noise in sorted(noises) if required <= noises[noise].keys()]
        if len(complete) >= cfg["noises_per_base"]:
            for noise in complete[:cfg["noises_per_base"]]:
                selected.extend(noises[noise][flags] for flags in state_flags)
    return np.array(sorted(selected), dtype=int)


def layer_vectors(encoder, source, layers):
    outputs = []
    handle = encoder.model.encoder.register_forward_hook(
        lambda _module, _args, output: outputs.extend(block[0] for block in output[1]))
    try:
        with torch.inference_mode():
            states = encoder.model(source, padding_mask=torch.zeros_like(source, dtype=torch.bool),
                                   mask=False, features_only=True, output_layer=layers[-1])
            frames = [states["features"], *(block.transpose(0, 1) for block in outputs)]
            if len(frames) != layers[-1] + 1:
                raise ValueError("Layer count does not match ContentVec config")
            pooled = torch.stack([frames[i].mean(dim=1).float() for i in layers])
            return torch.nn.functional.normalize(pooled, dim=-1).numpy()
    finally:
        handle.remove()


def check_numbering(encoder, wave, layers):
    actual = layer_vectors(encoder, wave[None], layers)[:, 0]
    with torch.inference_mode():
        for i, layer in enumerate(layers):
            reference, _ = encoder.model.extract_features(
                wave[None], padding_mask=torch.zeros_like(wave[None], dtype=torch.bool),
                ret_conv=layer == 0, output_layer=max(1, layer))
            expected = torch.nn.functional.normalize(reference.mean(dim=1).float(), dim=-1)[0].numpy()
            np.testing.assert_allclose(actual[i], expected, atol=1e-6, rtol=0)


def extract(config, output):
    cfg = json.loads(config.read_bytes())
    torch.set_num_threads(cfg["extraction_threads"])
    checkpoint = ROOT / "weights/contentvec_768_l12/checkpoint_best_legacy_500.pt"
    if sha256(checkpoint) != cfg["checkpoint_sha256"]:
        raise ValueError("ContentVec checkpoint hash mismatch")
    encoder = ContentVecEncoder(checkpoint, cfg["layers"][-1], False)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for name in cfg["panels"]:
        run, audio = PANELS[name]
        states_path = ROOT / run / "results/states.json"
        states = json.loads(states_path.read_bytes())
        reference = ROOT / f"local-data/h4-f2-transfer-data/{name}.npz"
        baseline = ROOT / f"local-data/contentvec-h4-open/{name}.npz"
        with np.load(reference) as ref, np.load(baseline) as prior:
            ids = [s["id"] for s in states]
            if list(ref["ids"]) != ids or list(prior["ids"]) != ids:
                raise ValueError(f"Reference or baseline IDs differ on panel {name}")
            subset = select_triplets(ref, cfg)
            data = {key: ref[key][subset] for key in ref.files if key != "z"}
            legacy_l12 = prior["z"][subset]
        batches = defaultdict(list)
        for i, index in enumerate(subset):
            state = states[index]
            path = ROOT / audio / (state["id"] + ".wav")
            if sha256(path) != state["wav_sha256"]:
                raise ValueError(f"WAV digest differs for {path}")
            wave = waveform_16k(read_wav(path))
            batches[len(wave)].append((i, wave))
        check_numbering(encoder, next(iter(batches.values()))[0][1], cfg["layers"])
        z = np.empty((len(cfg["layers"]), len(subset), 768), dtype=np.float32)
        for group in batches.values():
            for start in range(0, len(group), cfg["batch"]):
                ix, waves = zip(*group[start:start + cfg["batch"]])
                z[:, ix] = layer_vectors(encoder, torch.stack(waves), cfg["layers"])
        if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-5):
            raise ValueError(f"Invalid ContentVec layer vectors on {name}")
        l12_error = float(np.max(np.abs(z[-1] - legacy_l12)))
        if l12_error > 1e-5:
            raise ValueError(f"Legacy L12 parity failed on {name}: {l12_error}")
        destination = output / f"{name}.npz"
        np.savez(destination, **data, layers=cfg["layers"], z=z)
        entry = dict(panel=name, states=len(subset), bases=len(set(data["base"])),
                     max_l12_difference=l12_error, inputs=[
                         dict(id=p.relative_to(ROOT).as_posix(), sha256=sha256(p))
                         for p in (states_path, reference, baseline)],
                     features=dict(id=destination.resolve().relative_to(ROOT).as_posix(), sha256=sha256(destination)))
        records.append(entry)
        print(name, entry["states"], "WAV, max L12 difference", l12_error, flush=True)
    if (sum(r["states"] for r in records), sum(r["bases"] for r in records)) != (
            cfg["expected_states"], cfg["expected_bases"]):
        raise ValueError("Unexpected selected panel sizes")
    save_json(output / "extraction.json", dict(panels=records, config_sha256=sha256(config),
                                              environment=environment()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.config, args.output)
