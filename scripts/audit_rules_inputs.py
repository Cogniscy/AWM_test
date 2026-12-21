"""Retrospective audit of the fixed in-range JD2 pair from experiment 1b."""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from research_common import ROOT, artifact_inventory, environment, save_json, sha256, utc_now

RUN = ROOT / "experiments/runs/2026-12-21_rules-by-input"
SOURCE = RUN.parent / "2026-12-21_rules-transfer"
SEED = 592123
REPS = 200000
NAMES = ("A", "E", "G", "E-A", "E-G")


def joint_by_block(lock):
    assert lock["paths"]["held"] == [[-6, 9], [9, -6]]
    with np.load(SOURCE / "truth.npz") as raw:
        grid = {tuple(p): f for p, f in zip(raw["grid"], raw["f2"].T)}
    ok = np.isfinite([grid[p] for p in [(0, 0), (-6, 0), (0, 9), (-6, 9)]]).all(0)
    target = (grid[-6, 9] - grid[0, 0])[ok]
    with np.load(SOURCE / "forecasts.npz") as archive:
        cats = archive["category"][ok]
        ends = archive["held"][:, :, :, ok, :, :, -1]
    assert np.bincount(cats).tolist() == [96, 95, 96]
    assert ends.shape == (9, 5, 7, 287, 2, 2) and np.isfinite(ends).all()
    # Joint hit iff the physical target and both final forecasts span at most 15 Hz.
    maximum = np.maximum(ends.max(-1), target[:, None])
    minimum = np.minimum(ends.min(-1), target[:, None])
    rates = 100 * (maximum - minimum <= 15).mean(axis=(1, 4))
    a, e, g = (rates[:, lock["modes"].index(k)] for k in "AEG")
    return np.stack((a, e, g, e-a, e-g), axis=1), cats


def intervals(values, cats):
    rng = np.random.default_rng(SEED)
    groups = [values[..., cats == i] for i in range(3)]
    mean = np.mean([g.mean(-1) for g in groups], axis=0)
    draws = np.zeros((REPS, *mean.shape))
    for group in groups:
        n = group.shape[-1]
        for start in range(0, REPS, 2000):
            out = draws[start:start+2000]
            counts = rng.multinomial(n, np.full(n, 1/n), size=len(out))
            out += (counts @ group.reshape(-1, n).T).reshape(out.shape) / (3*n)
    tail = .05 / (2*mean.size)
    lo, hi = np.quantile(draws, (tail, 1-tail), axis=0)
    return mean, lo, hi


def main():
    src = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    hashes = {a["path"]: a["sha256"] for a in src["artifacts"]}
    files = ["freeze.json", "forecasts.npz", "truth.npz", "tables/summary.csv"]
    for file in files:
        assert sha256(SOURCE / file) == hashes[file]
    lock = json.loads((SOURCE / "freeze.json").read_text(encoding="utf-8"))
    with (SOURCE / "tables/summary.csv").open(encoding="utf-8") as f:
        ref = {(r["input"], r["mode"]): float(r["joint"]) for r in csv.DictReader(f)
               if r["route"] == "held"}
    mean, lo, hi = intervals(*joint_by_block(lock))
    for i, key in enumerate(lock["inputs"]):
        np.testing.assert_allclose(mean[i, :3], [ref[key, m] for m in "AEG"], atol=1e-10, rtol=0)
    dest = RUN / "tables/intervals.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "quantity", "estimate", "lower", "upper"])
        for i, key in enumerate(lock["inputs"]):
            for j, name in enumerate(NAMES):
                writer.writerow([key, name, mean[i,j], lo[i,j], hi[i,j]])
            print(key, np.round([mean[i,1], hi[i,1], lo[i,3], lo[i,4], hi[i,4]], 3))
    script = Path(__file__).resolve().relative_to(ROOT).as_posix()
    revision = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", script],
                                       cwd=ROOT, text=True).strip()
    assert subprocess.check_output(["git", "show", f"{revision}:{script}"], cwd=ROOT) == Path(__file__).read_bytes()
    save_json(RUN / "manifest.json", dict(
        schema_version=1, run_id=RUN.name, kind="audit", status="completed", created_utc=utc_now(),
        code=dict(repository=src["code"]["repository"], commit=revision, dirty=False,
                  source_files={}, script_sha256=sha256(Path(__file__))),
        environment=environment(), models=[],
        data=[dict(id=f"{SOURCE.name}/{f}", sha256=hashes[f]) for f in files],
        randomness=dict(seeds=[SEED], note="Resampling only. All archived predictions are fixed."),
        commands=[".venv-awm/Scripts/python.exe scripts/audit_rules_inputs.py"],
        artifacts=artifact_inventory(RUN),
        reproducibility=dict(level="archived predictions", limitations=[
            "Retrospective, one JD2 speaker, conditional on fitted weights. See original 1b manifest for models."])))


if __name__ == "__main__":
    main()
