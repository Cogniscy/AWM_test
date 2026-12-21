"""Publish the state experiment. Raw waveforms, features and fitted models stay external."""
import subprocess
from pathlib import Path
from state4_panel import ROOT, WORK, RUN, ENCODERS, CELLS, CAL, OLD, read, sha256, save_json, check_lock
from research_common import utc_now, artifact_inventory, validate_record


def rev(path):
    return subprocess.check_output(["git","log","-1","--format=%H","--",path],cwd=ROOT,text=True).strip()


def main():
    check_lock()
    frozen = read(RUN/"freeze.json")
    trainer = rev("scripts/state4_fit.py")
    scripts = sorted((ROOT/"scripts").glob("state4_*.py"))
    for file in scripts:
        rel = file.relative_to(ROOT).as_posix()
        assert file.read_bytes()==subprocess.check_output(["git","show","HEAD:"+rel],cwd=ROOT)
    other = [OLD/"cal/states.json",OLD/"test/states.json"]
    models,extra = [],{}
    for key in ENCODERS:
        cfg = read(ROOT/f"configs/h4_{key}_routes_v1.json")
        assert sha256(ROOT/cfg["checkpoint"])==cfg["checkpoint_sha256"]
        models.append(dict(id=key,revision=cfg["revision"],path=cfg["checkpoint"],
                           weights_sha256=cfg["checkpoint_sha256"]))
        other.append(RUN.parent/CAL[key]/"results/timing_calibration.json")
    for key,f in CELLS:
        file = WORK/f"model-{key}-{f}.npz"
        models.append(dict(id=f"{key}-{f} operators",path=file.relative_to(ROOT).as_posix(),
                           weights_sha256=sha256(file),revision=trainer))
        extra[key+"-"+f] = {}
        for stage in ("train","source","target"):
            p = WORK/"vectors"/f"{stage}-{key}-{f}.json"
            m = read(p)
            assert m["checkpoint"]==read(ROOT/f"configs/h4_{key}_routes_v1.json")["checkpoint_sha256"]
            assert sha256(p.with_suffix(".npz"))==m["sha256"]
            extra[key+"-"+f][stage] = m
    save_json(RUN/"encoding.json",extra)
    hashes = dict(frozen["hashes"])
    for f in [*other,*scripts,*WORK.glob("target/*.npz"),*WORK.glob("vectors/target-*")]:
        hashes[f.relative_to(ROOT).as_posix()] = sha256(f)
    env = read(WORK/"environment.json")
    save_json(RUN/"manifest.json",dict(schema_version=1,run_id=RUN.name,status="completed",kind="training",
        created_utc=utc_now(),code=dict(repository="https://github.com/Cogniscy/AWM_test",commit=rev("scripts"),
            dirty=False,source_files={},training_commit=trainer,
            freeze_commit=rev((RUN/"freeze.json").relative_to(ROOT).as_posix())),
        environment=env["environment"],gpu=env["gpu"],models=models,
        data=[dict(id=k,sha256=v) for k,v in sorted(hashes.items())],
        randomness=dict(seeds=frozen["seeds"]+[272101,272107,692123,692124],
                        note="Original H4 train, held offsets per route and noise per configuration in state4_panel.py."),
        commands=(RUN/"commands.txt").read_text(encoding="utf-8").splitlines(),
        artifacts=artifact_inventory(RUN),reproducibility=dict(level="per-configuration distances",
        limitations=["One JD2 anatomy. Fixed thresholds from the original H4 calibration.",
                     "Complete reconstruction requires the local archives and checkpoints in commands.txt."])))
    assert not validate_record(RUN),validate_record(RUN)


if __name__=="__main__":
    main()
