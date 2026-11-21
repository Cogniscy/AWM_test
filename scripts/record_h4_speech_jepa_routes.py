"""Record paired control evidence and the Speech-JEPA route experiment manifest."""

import argparse
import math
from pathlib import Path

from research_common import ROOT, artifact_inventory, save_json, sha256, utc_now
from score_h4_hubert_routes import read_json, write_rows
from summarize_h4_contentvec_routes import paired_hits, rows


def controls(layer, run):
    tables = layer / "tables"
    scores = [dict(r, metric="endpoint") for r in rows(tables / "held_decisions.csv") if r["metric"] == "endpoint"]
    scores.extend(dict(r, metric="effect") for r in rows(tables / "timing_matched_effects.csv"))
    paired = paired_hits(tables)
    results = []
    for row in scores:
        if row["input"] != "command" or row["qualified"] != "True":
            continue
        family, metric, model = row["family"], row["metric"], row["model"]
        actual = paired[family, metric, "command", model]
        assert len(actual) == int(row["n"]) and sum(actual.values()) == int(row["hits"])
        for mode in ("no_action", "family", "donor"):
            control = model if mode == "donor" else model.replace("command", mode, 1)
            baseline = paired[family, metric, mode, control]
            assert baseline.keys() == actual.keys()
            wins = sum(v and not baseline[key] for key, v in actual.items())
            losses = sum(baseline[key] and not v for key, v in actual.items())
            n = wins + losses
            p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
            results.append(dict(family=family, metric=metric, model=model, control=mode,
                                wins=wins, losses=losses, p_adjusted=min(1., p * 9 * 4 * 2 * 3)))
    write_rows(run / "tables/paired_controls.csv", results)


def record(config, cache, source_run, run, commit):
    cfg = read_json(config)
    layer = run / "l12"
    frozen = read_json(layer / "results/frozen.json")
    audit = read_json(layer / "results/audit.json")
    result = read_json(layer / "results/timing_matched_decision.json")
    assert audit["verified_waveforms"] + result["additional_verified_waveforms"] == 4080
    calibration = [r for r in rows(layer / "tables/timing_matched_reference.csv") if r.pop("split") == "cal"]
    original = read_json(layer / "results/timing_calibration.json")["families"]
    assert calibration == [{k: str(v) for k, v in r.items()} for r in original]
    controls(layer, run)
    release = Path(cfg["checkpoint"])
    inputs = [config, Path(cfg["route_config"]), cache / "scoring_config.json", source_run / "manifest.json"]
    inputs.extend(release.parent / name for name in cfg["release_files"])
    for split in ("train", "cal", "test", "late-a/cal", "late-a/test"):
        inputs.extend(cache / "l12" / split / name for name in ("states.json", "vectors.npz", "encoding.json", "provenance.json"))
    checkpoint = dict(id=cfg["repository"], revision=cfg["revision"], path=release.as_posix(),
                      weights_sha256=sha256(ROOT / release), source=(
                          f'https://huggingface.co/{cfg["repository"]}/resolve/{cfg["revision"]}/{release.name}'))
    assert checkpoint["weights_sha256"] == cfg["checkpoint_sha256"]
    base = read_json(Path(cfg["route_config"]))
    save_json(run / "manifest.json", {
        "schema_version": 1, "run_id": run.name, "created_utc": utc_now(), "kind": "model_evaluation", "status": "completed",
        "code": {"commit": commit, "dirty": False, "source_files": {}, "repository": "https://github.com/Cogniscy/AWM_test"},
        "environment": {"encoding": read_json(cache / "l12/test/encoding.json"), "training": read_json(layer / "environment.json")},
        "randomness": {"seeds": base["train_seeds"], "splits": base["splits"],
                       "note": "Fixed noise streams and disjoint geometry splits shared with HuBERT-Soft and ContentVec."},
        "data": [{"id": p.as_posix(), "sha256": sha256(p)} for p in inputs],
        "models": [checkpoint, *(dict(m, revision=commit) for m in frozen["models"])],
        "commands": (run / "commands.ps1").read_text(encoding="utf-8").splitlines(), "artifacts": artifact_inventory(run),
        "reproducibility": {"level": "completed_stage_with_sources_and_exact_commands",
                            "limitations": ["A frozen L12 encoder with external operators on fixed synthetic routes.",
                                            "WAV, weights and embeddings are external with hashes."],
                            "cache": cache.as_posix(), "protocol": config.as_posix()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "cache", "source-run", "run"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    record(args.config, args.cache, args.source_run, args.run, args.code_commit)
