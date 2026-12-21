"""Publish scalar path diagnostics and provenance. Heavy arrays remain external."""
import subprocess
from move6_panel import RUN, WORK, ROOT, ENCODERS, SEEDS, check_lock, sha256, read, save_json
from research_common import utc_now, artifact_inventory, validate_record


def rev(path):
    return subprocess.check_output(["git","log","-1","--format=%H","--",path],cwd=ROOT,text=True).strip()


def main():
    check_lock()
    lock = read(RUN/"freeze.json")
    hashes = dict(lock["hashes"])
    for f in (ROOT/"scripts").glob("move6_*.py"):
        rel = f.relative_to(ROOT).as_posix()
        assert f.read_bytes()==subprocess.check_output(["git","show","HEAD:"+rel],cwd=ROOT)
        hashes[rel] = sha256(f)
    for file in WORK.glob("test*"):
        hashes[file.relative_to(ROOT).as_posix()] = sha256(file)
    models,encoding = [],{}
    for k in ENCODERS:
        cfg = read(ROOT/f"configs/h4_{k}_routes_v1.json")
        assert sha256(ROOT/cfg["checkpoint"])==cfg["checkpoint_sha256"]
        models.append(dict(id=k,revision=cfg["revision"],path=cfg["checkpoint"],weights_sha256=cfg["checkpoint_sha256"]))
        path = f"local-data/{WORK.name}/weights-{k}.npz"
        models.append(dict(id=k+" mechanical operators",revision=rev("scripts/move6_fit.py"),
                           path=path,weights_sha256=hashes[path]))
        encoding[k] = {}
        for stage in ("dev","cal","train","source","test"):
            v = read(WORK/f"{stage}-{k}.json")
            assert v["checkpoint"]==cfg["checkpoint_sha256"]
            assert v["sha256"]==sha256(WORK/f"{stage}-{k}.npy")
            assert v["source"]==sha256(WORK/f"{stage}.npy")
            encoding[k][stage] = v
    save_json(RUN/"encoding.json",encoding)
    env = read(WORK/"environment.json")
    save_json(RUN/"manifest.json",dict(schema_version=1,run_id=RUN.name,status="completed",kind="training",
        created_utc=utc_now(),code=dict(repository="https://github.com/Cogniscy/AWM_test",commit=rev("scripts"),
           dirty=False,source_files={},training_commit=rev("scripts/move6_fit.py"),
           freeze_commit=rev((RUN/"freeze.json").relative_to(ROOT).as_posix())),
        environment=env["environment"],gpu=env["gpu"],models=models,
        data=[dict(id=k,sha256=v) for k,v in sorted(hashes.items())],
        randomness=dict(seeds=lock["seeds"]+list(SEEDS.values())+[796705,796706],
                        note="Split-specific block generators in move6_panel.py, paired noises and training seeds."),
        commands=(RUN/"commands.txt").read_text(encoding="utf-8").splitlines(),
        artifacts=artifact_inventory(RUN),reproducibility=dict(level="path distances and staged provenance",
            limitations=["Single JD2 anatomy, frozen encoder checkpoints, steady-state vowels and paired noise.",
                         "Full synthesis and fitting require the registered local JD2 binary and encoder sources."])))
    assert not validate_record(RUN),validate_record(RUN)


if __name__=="__main__":
    main()
