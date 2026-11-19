"""Archive the ready development atlas with fixed ordering, timestamps and compression."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    panel, archive = args.panel, args.archive
    states = json.loads((panel / "run/results/states.json").read_bytes())
    members = ["protocol.json", "run/config.json", "run/results/states.json",
               "run/results/bases.json", "run/results/summary.json", "run/results/exclusions.json",
               "run/tables/paired_effects.csv", "features/embeddings.npz"]
    members += [f"wav/{r['id']}.wav" for r in states]
    assert len(set(members)) == len(members)
    with zipfile.ZipFile(archive, mode="x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(1980,1,1,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with (panel / name).open("rb") as src, z.open(info, "w") as dst:
                shutil.copyfileobj(src,dst)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(f"wav/{s['id']}.wav")).hexdigest()==s["wav_sha256"] for s in states)
        assert all(hashlib.sha256(z.read(name)).hexdigest()==sha(panel/name) for name in members if not name.startswith("wav/"))
    print(json.dumps(dict(archive=archive.as_posix(), sha256=sha(archive), bytes=archive.stat().st_size,
                          members=len(members), wavs=len(states)),indent=2))


if __name__ == "__main__":
    main()
