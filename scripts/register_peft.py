"""Store the fitted parameter fingerprints and verification diagnostics."""
import subprocess
from peft_panel import ROOT, WORK, RUN, base, sha256, save_json
from research_common import utc_now, artifact_inventory


def rev(path):
    return subprocess.check_output(["git","log","-1","--format=%H","--",path],text=True).strip()


def main():
    frozen = base.read_json(RUN/"freeze.json")
    environment = base.read_json(WORK/"environment.json")
    prior = base.read_json(ROOT/"experiments/runs/2026-12-21_rules-transfer/manifest.json")
    models = []
    diagnostics = {}
    trainer = rev("scripts/peft_fit.py")
    for name in frozen["inputs"]:
        suffix = {split:base.read_json(WORK/split/f"{name}.json") for split in ("train","dev","blind")}
        diagnostics[name] = suffix
        digests = {s["checkpoint"] for s in suffix.values()}
        assert len(digests)==1
        models.append(next(m for m in prior["models"] if m["weights_sha256"] in digests))
        for phase in ["joint","fresh"]:
            file = WORK/f"{name}_{phase}.npz"
            models.append(dict(id=f"{name} {phase}",revision=trainer,weights_sha256=sha256(file),
                               path=file.relative_to(ROOT).as_posix()))
    for m in models:
        assert sha256(ROOT/m["path"])==m["weights_sha256"]
    save_json(RUN/"suffix_checks.json",diagnostics)
    save_json(RUN/"manifest.json",dict(schema_version=1,run_id=RUN.name,kind="training",status="completed",
        created_utc=utc_now(),code=dict(repository=prior["code"]["repository"],commit=rev("scripts"),
            dirty=False,source_files={},training_commit=trainer,
            forecast_commit=rev((RUN/"freeze.json").relative_to(ROOT))),
        environment=environment["environment"],gpu=environment["gpu"],models=models,
        data=[dict(id=k,sha256=v) for k,v in frozen["hashes"].items()],
        randomness=dict(seeds=frozen["seeds"]+[292123,292124,292125],
            note="Head initialization offsets and minibatch seeds in peft_fit.py. Replacement seed offset 50000."),
        commands=(RUN/"commands.txt").read_text(encoding="utf-8").splitlines(),
        artifacts=artifact_inventory(RUN),reproducibility=dict(level="frozen joint and replacement predictions",
            limitations=["Single JD2, inference conditional on fixed fitted models. Weights, audio, suffix cache external.",
                         "Transformers 5.2.0 for extraction via local runtime. See commands."])))


if __name__=="__main__":
    main()
