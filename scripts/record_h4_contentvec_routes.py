"""Write the research manifest for the matched two-layer ContentVec run."""

import argparse
from pathlib import Path

from research_common import ROOT, artifact_inventory, save_json, sha256, utc_now
from score_h4_hubert_routes import read_json


def record(config, cache, exported, hubert, run, commit):
    registered = read_json(config)
    route_config = Path(registered["route_config"])
    d = read_json(run / "decision.json")
    inputs = [config, route_config, cache / "scoring_config.json", hubert / "manifest.json",
              Path("requirements-research.lock"), Path(read_json(route_config)["targets"])]
    for name in ("held_reference.csv", "held_decisions.csv", "timing_matched_effects.csv", "matched_suffix.csv"):
        inputs.append(hubert / "tables" / name)
    if exported:
        inputs.extend(exported / item for item in ("export.json", "context.pt", "crop.pt", "context.npz", "crop.npz"))
    models = []
    for layer in registered["layers"]:
        analysis = run / f"l{layer}"
        freeze = read_json(analysis / "results/frozen.json")
        checked = read_json(analysis / "results/audit.json")
        extra = read_json(analysis / "results/timing_matched_decision.json")
        assert checked["verified_waveforms"] + extra["additional_verified_waveforms"] == 4080
        assert d[f"ContentVec L{layer}"]["conditional_models"] == 9
        assert sha256(ROOT / registered["checkpoint"]) == registered["checkpoint_sha256"]
        models.append(dict(id=f"contentvec-legacy-500-L{layer}", revision=registered["revision"],
                           path=registered["checkpoint"], weights_sha256=registered["checkpoint_sha256"], layer=layer))
        models.extend(dict(m, id=f"l{layer}-{m['id']}", revision=commit) for m in freeze["models"])
        for split in ("train", "cal", "test", "late-a/cal", "late-a/test"):
            inputs.extend(cache / f"l{layer}" / split / p for p in
                          ("states.json", "vectors.npz", "encoding.json", "provenance.json"))
    encoded = read_json(cache / "l12/test/encoding.json")
    limits = ["Matched synthetic JD2 routes and fixed-size interventions.",
              "WAV, checkpoint, embeddings and predictors are external with hashes."]
    save_json(run / "manifest.json", {
        "schema_version": 1, "run_id": run.name, "created_utc": utc_now(),
        "kind": "model_evaluation", "status": "completed",
        "code": {"commit": commit, "dirty": False, "source_files": {},
                 "repository": "https://github.com/Cogniscy/AWM_test"},
        "environment": {"encoding": encoded, "fit": read_json(run / "l12/environment.json"),
                        "export": read_json(exported / "export.json") if exported else None},
        "randomness": {"seeds": read_json(route_config)["train_seeds"], "splits": read_json(route_config)["splits"],
                       "note": "Both layers and HuBERT-Soft share the recorded disjoint geometry splits and fixed noise streams."},
        "data": [{"id": path.as_posix(), "sha256": sha256(path)} for path in inputs],
        "models": models,
        "commands": (run / "commands.ps1").read_text(encoding="utf-8").splitlines(),
        "artifacts": artifact_inventory(run),
        "reproducibility": {"level": "completed_stage_with_sources_and_exact_commands", "limitations": limits,
                            "protocol": config.as_posix(), "matched_hubert_run": hubert.as_posix(),
                            "cache": cache.as_posix(), "decision": "decision.json"},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "cache", "hubert", "run"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exported", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    record(args.config, args.cache, args.exported, args.hubert, args.run, args.commit)
