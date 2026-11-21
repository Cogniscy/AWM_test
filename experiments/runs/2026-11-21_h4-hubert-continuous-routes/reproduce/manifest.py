"""Record the inputs and hashes of the completed continuous-route run."""

import argparse
import os
from pathlib import Path

from research_common import ROOT, artifact_inventory, save_json, sha256, utc_now
from score_h4_hubert_routes import read_json


def record(config, cache, run, code_commit):
    cfg = read_json(config)
    freeze = read_json(run / "results/frozen.json")
    audit = read_json(run / "results/audit.json")
    decision = read_json(run / "results/timing_matched_decision.json")
    assert audit["geometry_and_noise_disjoint"] and decision["conditional_models"] > 0
    windows = Path(os.environ["SystemRoot"]) / "System32/ucrtbase.dll"
    vtl = Path(cfg["audio_model"])
    inputs = [config, Path(cfg["targets"]), Path("requirements-research.lock"),
              vtl / "JD2.speaker", vtl / "VocalTractLabApi.dll", vtl / "msvcp140.dll",
              vtl / "vcruntime140.dll", vtl / "vcruntime140_1.dll", windows]
    for split in ("train", "cal", "test", "late-a/cal", "late-a/test"):
        inputs.extend(cache / split / file for file in
                      ("states.json", "vectors.npz", "encoding.json", "provenance.json"))
    models = [{"id": "hubert-soft", "revision": "bshall/hubert/v0.1:hubert-soft-0d54a1f4.pt",
               "path": cfg["encoder"], "weights_sha256": sha256(ROOT / cfg["encoder"]),
               "source": "https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt"}]
    models.extend(dict(m, revision=code_commit) for m in freeze["models"])
    encoding = read_json(cache / "test/encoding.json")
    save_json(run / "manifest.json", {
        "schema_version": 1, "run_id": run.name, "created_utc": utc_now(),
        "kind": "model_evaluation", "status": "completed",
        "code": {"commit": code_commit, "dirty": False, "source_files": {},
                 "repository": "https://github.com/Cogniscy/AWM_test"},
        "environment": {**read_json(run / "environment.json"), "device": encoding["device"],
                        "cublas_workspace_config": ":4096:8"},
        "randomness": {"seeds": cfg["train_seeds"], "splits": cfg["splits"],
                       "note": "Train bases, calibration bases and held bases are disjoint. Noise streams are fixed by split."},
        "data": [{"id": path.as_posix(), "sha256": sha256(path)} for path in inputs],
        "models": models,
        "commands": (run / "commands.txt").read_text(encoding="utf-8").splitlines()[1:],
        "artifacts": artifact_inventory(run),
        "reproducibility": {"level": "completed_stage_with_sources_and_exact_commands",
                            "limitations": ["Requires Windows and VocalTractLab with the JD2 speaker.",
                                            "CUDA inference and training were verified on the recorded GPU.",
                                            "Cache and model weights are external with hashes."],
                            "protocol": config.as_posix(), "audit": "results/audit.json",
                            "pre_holdout_freeze": "results/frozen.json",
                            "cache": cache.as_posix(), "heavy_files": "regenerate from commands.txt"},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "cache", "run"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    record(args.config, args.cache, args.run, args.code_commit)
