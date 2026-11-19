"""Describe the same family bounds when allowing 2.5% one-sided family error."""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    directory = parser.parse_args().run / "tables"
    with (directory / "requirements.csv").open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    fields = ["domain", "requirement", "model", "qualified", "evaluated", "family_alpha",
              "family_size", "n_bases", "hit_rate", "upper", "rejected"]
    with (directory / "alpha_025.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            family_size = int(row["family_size"])
            assert family_size == len(records)
            count = int(row["complete_bases"])
            result = {key: row[key] for key in ("domain", "requirement", "model", "qualified", "family_size", "hit_rate")}
            result.update(evaluated=bool(row["upper"]), family_alpha=0.025, n_bases=count)
            if row["upper"]:
                # The allocation across vowels, repeats and bases is identical in both readings.
                ratio = math.sqrt(math.log(family_size/0.025)/math.log(family_size/float(row["alpha"])))
                upper = min(1., float(row["hit_rate"]) + ratio * float(row["radius"]))
                result.update(upper=upper, rejected=upper < float(row["threshold"]))
            writer.writerow(result)


if __name__ == "__main__":
    main()
