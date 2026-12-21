"""Register archived outputs after independent replay and reporting."""
import subprocess
from rules_b_panel import RUN, WORK, base
from research_common import ROOT, utc_now, save_json, artifact_inventory, sha256


def rev(path):
    return subprocess.check_output(["git","log","-1","--format=%H","--",path],text=True).strip()


def main():
    frozen = base.read_json(RUN/"freeze.json")
    fit = base.read_json(WORK/"fit.json")
    prior = base.read_json(ROOT/"experiments/runs/2026-12-21_transition-rules/manifest.json")
    models = prior["models"][:2]
    for name in ("wavlm","mms","speech_jepa","wavjepa"):
        info = base.read_json(ROOT/f"configs/h4_{name}_routes_v1.json")
        models.append(dict(id=info["repository"],revision=info["revision"],path=info["checkpoint"],
                           weights_sha256=info["checkpoint_sha256"]))
    cpc = base.read_json(ROOT/"configs/jd2_ssl_voicing_v1.json")["models"]["cpc"]
    models.append(dict(id=cpc["name"],revision=cpc["revision"],weights_sha256=cpc["files"][cpc["weights"]],
                       path=cpc["directory"]+"/"+cpc["weights"]))
    commit = rev("scripts/rules_b_fit.py")
    for name,h in fit["weights"].items():
        models.append(dict(id=name+" transition operators",revision=commit,weights_sha256=h,
                           path=(WORK/f"{name}_params.npz").relative_to(ROOT).as_posix()))
    for m in models:
        assert sha256(ROOT/m["path"])==m["weights_sha256"]
    data = [dict(id=k,sha256=v) for k,v in frozen["hashes"].items()]
    lock = rev((RUN/"freeze.json").relative_to(ROOT))
    save_json(RUN/"manifest.json",dict(schema_version=1,run_id=RUN.name,kind="training",status="completed",
        created_utc=utc_now(),code=dict(repository=prior["code"]["repository"],commit=rev("scripts"),
            dirty=False,source_files={},training_commit=commit,forecast_commit=lock),
        environment=fit["environment"],gpu=fit["gpu"],data=data,models=models,
        randomness=dict(seeds=frozen["seeds"]+[292087,292088],
            note="Five operator initializations, fresh panel and bootstrap. Batch seeds add 100000."),
        commands=(RUN/"commands.txt").read_text(encoding="utf-8").splitlines(),
        artifacts=artifact_inventory(RUN),reproducibility=dict(level="frozen forecasts and physical references",
            limitations=["Single JD2. External audio, checkpoints, embeddings and CUDA runtime. Fixed fitted models.",
                         "Transformers 5.2.0 for JEPA, MMS and WavLM via local runtime, see commands."])))


if __name__=="__main__":
    main()
