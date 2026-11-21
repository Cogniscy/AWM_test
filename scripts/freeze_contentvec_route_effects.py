"""Fix timing-matched calibration and its inputs before held ContentVec extraction."""

import argparse
from pathlib import Path

from research_common import save_json, sha256
from timing_matched import add_control, reference


def freeze(cache, run):
    config = cache / "scoring_config.json"
    for layer in ("l0", "l12"):
        data = cache / layer
        panel = add_control(config, data, "cal")
        inputs = [data / split / name for split in ("cal", "late-a/cal")
                  for name in ("states.json", "vectors.npz", "encoding.json", "provenance.json")]
        save_json(run / layer / "results/timing_calibration.json", {
            "inputs": [{"path": path.as_posix(), "sha256": sha256(path)} for path in inputs],
            "families": [reference(family, values) for family, values in panel.items()],
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "run"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    freeze(args.cache, args.run)
