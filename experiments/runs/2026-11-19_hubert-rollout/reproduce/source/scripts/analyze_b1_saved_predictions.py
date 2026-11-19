"""Audit the 80 saved B1 two-step predictions and quantify paired error distributions."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from research_common import ROOT, sha256
from build_formal_b1_design import load_json

sys.path.insert(0, str(ROOT / "src"))
from phoneme_embeddings.compositional import PhonemeReadout


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(values, groups):
    return np.array([values[indices].mean() for indices in groups.values()])


def stats(values):
    return dict(mean=float(np.mean(values)), p50=float(np.median(values)),
                p90=float(np.quantile(values, .9)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    index = load_json(args.arrays / "index.json")
    x = np.load(args.arrays / "validation/x.npy")
    label = np.load(args.arrays / "validation/label.npy")
    wav = np.load(args.arrays / "validation/utterance.npy")
    families = [r["family"] for r in index["utterances"]]
    distributions, endpoints, cdf, paired, provenance = [], [], [], [], []
    for name in ("full-development-capacity", "full-depth-control"):
        old = ROOT / "experiments/runs" / f"2026-11-18_{name}"
        config = load_json(old / "config.json")
        assert config["array_index_sha256"] == sha256(args.arrays / "index.json")
        checkpoint = Path(config["model_directory"]) / "phoneme-readout.pt"
        frozen_sha = sha256(checkpoint)
        assert frozen_sha == load_json(old / "results/readout.json")["weights_sha256"]
        decoder = PhonemeReadout(x.shape[1], len(index["labels"]))
        decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        decoder.eval()
        with (old / "tables/metrics.csv").open(encoding="utf-8") as stream:
            expected = {(r["experiment"], r["model"], int(r["width"]), int(r["seed"])): r
                        for r in csv.DictReader(stream)}
        for axis in config["experiments"]:
            file = args.arrays / f"{old.name}-{axis}-validation-predictions.npz"
            provenance.append({"path": file.as_posix(), "sha256": sha256(file), "readout_sha256": frozen_sha})
            with np.load(file, allow_pickle=False) as archive:
                s, t, actions = (archive[key] for key in ("sources", "targets", "actions"))
                groups, by_endpoint = defaultdict(list), defaultdict(list)
                for i, (a, b) in enumerate(zip(s, t)):
                    groups[int(a), int(b)].append(i)
                    by_endpoint[int(label[a]), int(label[b])].append(i)
                with np.load(args.arrays / f"{old.name}-{axis}-pairs.npz", allow_pickle=False) as design:
                    for observed, key in zip((s, t, actions), ("sources", "targets", "actions")):
                        assert np.array_equal(observed, design[f"validation_{key}"])
                baseline = archive["predicted_class_symbolic_prototype"]
                baseline_mse = ((baseline - x[t]) ** 2).mean(1)
                with torch.inference_mode():
                    baseline_error = (decoder(torch.from_numpy(baseline)).argmax(1).numpy() != label[t]).astype(float)
                for condition in config["conditions"]:
                    for width in config["widths"]:
                        for seed, prediction in zip(config["seeds"], archive[f"{condition}-{width}"], strict=True):
                            mse = ((prediction - x[t]) ** 2).mean(1)
                            with torch.inference_mode():
                                error = (decoder(torch.from_numpy(prediction)).argmax(1).numpy() != label[t]).astype(float)
                            ref = expected[axis, condition, width, seed]
                            assert abs(mse.mean() - float(ref["mse"])) < 1e-7
                            assert abs(error.mean() - float(ref["phoneme_error"])) < 1e-7
                            keys = dict(axis=axis, depth=config["depth"], width=width, seed=seed, condition=condition)
                            pairwise = aggregate(mse, groups)
                            distributions.append({**keys, "route_rows": len(mse), "unique_pairs": len(groups),
                                                  "family_pairs": len({(families[wav[a]], families[wav[b]]) for a,b in groups}),
                                                  "phoneme_error": float(aggregate(error, groups).mean()),
                                                  "route_mean_mse": float(mse.mean()), **stats(pairwise)})
                            for metric, gains in (("mse", baseline_mse - mse), ("phoneme_error", baseline_error - error)):
                                values = aggregate(gains, groups)
                                paired.append({**keys, "metric": metric, "win_fraction": float(np.mean(values > 0)),
                                               **stats(values)})
                            for (a, b), indices in by_endpoint.items():
                                unique = {pair: [i for i in groups[pair]] for pair in set(zip(s[indices], t[indices]))}
                                endpoints.append({**keys, "source": index["labels"][a], "target": index["labels"][b],
                                                  "route_rows": len(indices), "pairs": len(unique),
                                                  "orders": len({tuple(actions[i]) for i in indices}),
                                                  "error": float(aggregate(error, unique).mean()),
                                                  "paired_mse_gain": float(aggregate(baseline_mse - mse, unique).mean()),
                                                  **stats(aggregate(mse, unique))})
                            for probability, value in zip(np.linspace(0, 1, 101), np.quantile(pairwise, np.linspace(0, 1, 101))):
                                cdf.append({**keys, "fraction": probability, "mse": value})
    assert len(distributions) == 80
    for name, rows in (("distribution", distributions), ("paired_gains", paired),
                       ("endpoints", endpoints), ("quantile_curves", cdf)):
        write_rows(args.run / "tables" / f"{name}.csv", rows)
    (args.run / "data.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Reproduced terminal metrics of", len(distributions), "saved fits")


if __name__ == "__main__":
    main()
