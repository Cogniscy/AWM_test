"""Freeze the screened L0 reader and check its independent acoustic measurements."""

import argparse
from pathlib import Path

import numpy as np

from research_common import ROOT, save_json, sha256

BASE = Path("configs/contentvec_h4_f2_layers.json")
RULE = Path("configs/contentvec_h4_f2_fit.json")
PANEL = Path("configs/contentvec_l0_f2_qualification_v1.json")
RUN = Path("experiments/runs/2026-11-29_contentvec-l0-f2-qualification")
CACHE = Path("local-data/contentvec-l0-f2-qualification")
FREEZE = Path("openspec/changes/h4-test-measurability")


def fit():
    from compare_contentvec_f2_layers import load_panels, take_layer
    from h4_f2_transfer import combine, exact_models
    from score_h4_hubert_routes import read_json

    cfg, extraction, panels = load_panels(BASE, Path("local-data/contentvec-h4-layers"))
    cfg_path = Path(cfg["readout_config"])
    old_fit = Path(read_json(cfg_path)["baseline_fit"]) / "results/fit.json"
    params = read_json(old_fit)["parameters"]
    model = next(exact_models(combine(list(take_layer(panels, 0).values())), [params]))
    weights = CACHE.parent / f"{CACHE.name}-krr.npz"
    np.savez(weights, **model)
    save_json(FREEZE / "frozen.json", dict(weights=weights.as_posix(), weights_sha256=sha256(weights),
              fit_config=RULE.as_posix(), panel=PANEL.as_posix(), panel_sha256=sha256(PANEL),
              embeddings=(CACHE / "embeddings.npz").as_posix(), parameters=params, states=cfg["expected_states"],
              source_extraction=extraction["panels"], baseline_fit_sha256=sha256(old_fit)))


def extract(run, cache, audio, states_file):
    from collections import defaultdict

    import torch

    from extract_contentvec_f2_layers import check_numbering, layer_vectors
    from phoneme_embeddings.audio import read_wav
    from phoneme_embeddings.encoders._torch_audio import waveform_16k
    from phoneme_embeddings.encoders.contentvec import ContentVecEncoder
    from research_common import environment
    from score_h4_hubert_routes import read_json

    cfg = read_json(BASE)
    checkpoint = ROOT / "weights/contentvec_768_l12/checkpoint_best_legacy_500.pt"
    if sha256(checkpoint) != cfg["checkpoint_sha256"]:
        raise ValueError("Wrong ContentVec release")
    torch.set_num_threads(cfg["extraction_threads"])
    encoder = ContentVecEncoder(checkpoint, 1, False)
    states = read_json(states_file)
    groups = defaultdict(list)
    for i, row in enumerate(states):
        path = audio / f'{row["id"]}.wav'
        if sha256(path) != row["wav_sha256"]:
            raise ValueError(f"WAV changed: {path}")
        sound = waveform_16k(read_wav(path))
        groups[len(sound)].append((i, sound))
    check_numbering(encoder, next(iter(groups.values()))[0][1], [0, 1])
    z = np.empty((len(states), 768), dtype=np.float32)
    for group in groups.values():
        for start in range(0, len(group), cfg["batch"]):
            idx, waves = zip(*group[start:start + cfg["batch"]], strict=True)
            z[list(idx)] = layer_vectors(encoder, torch.stack(waves), [0, 1])[0]
    if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=1), 1., atol=1e-5):
        raise ValueError("Invalid ContentVec L0 vectors")
    target = cache / "embeddings.npz"
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(target, ids=[r["id"] for r in states], z=z)
    save_json(run / "results/encoded.json", dict(sha256=sha256(target), layer=0,
              checkpoint_sha256=sha256(checkpoint), offset_comparison="Fairseq ret_conv parity", environment=environment()))
    print(f"Encoded {len(z)} WAV", flush=True)


def qualify():
    from contentvec_h4_f2 import qualify as evaluate
    from score_h4_hubert_routes import read_json

    frozen = read_json(FREEZE / "frozen.json")
    if frozen["panel_sha256"] != sha256(PANEL):
        raise ValueError("Panel settings changed after model freeze")
    if read_json(RUN / "results/encoded.json")["sha256"] != sha256(Path(frozen["embeddings"])):
        raise ValueError("Qualification embeddings differ from the extraction record")
    evaluate(read_json(RULE), frozen, RUN)
    print(read_json(RUN / "results/qualification.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=("fit", "extract", "qualify"), required=True)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--audio", type=Path)
    cli.add_argument("--states", type=Path)
    args = cli.parse_args()
    if args.phase == "extract":
        extract(args.run, args.cache, args.audio or args.cache, args.states or args.run / "results/states.json")
    else:
        {"fit": fit, "qualify": qualify}[args.phase]()
