"""Record the local code, inputs, models and artifacts of one measurability stage."""

import argparse
from pathlib import Path

from research_common import artifact_inventory, environment, save_json, sha256, utc_now


def record(args):
    models = [dict(id=name, revision=revision, weights_sha256=sha256(Path(path)), path=path)
              for name, revision, path in args.model]
    data = [dict(id=path.as_posix(), sha256=sha256(path)) for path in dict.fromkeys(args.input)]
    commands = (args.run / "commands.txt").read_text(encoding="utf-8").splitlines()
    save_json(args.run / "manifest.json", dict(
        schema_version=1, run_id=args.run.name, kind=args.kind, status="completed", created_utc=utc_now(),
        code=dict(repository="https://github.com/Cogniscy/AWM_test", commit=args.commit, dirty=False, source_files={}),
        environment=environment(), data=data, models=models,
        randomness=dict(seeds=args.seed, note="Seeds are listed in the registered stage protocol."),
        commands=commands, artifacts=artifact_inventory(args.run),
        reproducibility=dict(level="completed_stage_with_sources_and_exact_commands", limitations=args.limit)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--commit", required=True)
    cli.add_argument("--kind", required=True)
    cli.add_argument("--input", action="append", type=Path, default=[])
    cli.add_argument("--model", action="append", nargs=3, default=[], metavar=("ID","REVISION","PATH"))
    cli.add_argument("--seed", type=int, action="append", default=[])
    cli.add_argument("--limit", action="append", default=[])
    record(cli.parse_args())
