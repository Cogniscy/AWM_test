"""Store the fitted parameter fingerprints and verification diagnostics."""
import subprocess
import sys
from geometry_panel import ROOT, WORK, RUN, base, sha256, save_json
from peft_panel import WORK as OLD
from research_common import utc_now, artifact_inventory


LORA = sys.argv[1:]==["lora"]
if LORA:
    from geometry_lora_panel import WORK, RUN


def rev(path):
    return subprocess.check_output(["git","log","-1","--format=%H","--",path],text=True).strip()


def main():
    frozen = base.read_json(RUN/"freeze.json")
    environment = base.read_json(WORK/"environment.json")
    prior = base.read_json(ROOT/"experiments/runs/2026-12-21_rules-transfer/manifest.json")
    models = []
    diagnostics = {}
    trainer = rev("scripts/geometry_lora_fit.py" if LORA else "scripts/geometry_fit.py")
    for name in frozen["inputs"]:
        suffix = {split:base.read_json((WORK if split=="blind" else OLD)/split/f"{name}.json") for split in ("train","dev","blind")}
        diagnostics[name] = suffix
        digests = {s["checkpoint"] for s in suffix.values()}
        assert len(digests)==1
        models.append(next(m for m in prior["models"] if m["weights_sha256"] in digests))
        for phase in (["adapt",90] if LORA else ["adapt",9,23,45,90]):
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
        randomness=dict(seeds=frozen["seeds"]+[392126,392127]+([492123,492124,492125] if LORA else [392123,392124,392125]),
            note="Head initialization offsets and minibatch seeds in geometry_fit.py and peft_fit.py. Replacement seed offset 50000."),
        commands=(RUN/"commands.txt").read_text(encoding="utf-8").splitlines(),
        artifacts=artifact_inventory(RUN),reproducibility=dict(level="frozen replacement predictions",
            limitations=["Single JD2, inference conditional on fixed fitted models. Weights, audio, suffix cache external.",
                         "Transformers 5.2.0 for extraction via local runtime. See commands."])))


if __name__=="__main__":
    main()
