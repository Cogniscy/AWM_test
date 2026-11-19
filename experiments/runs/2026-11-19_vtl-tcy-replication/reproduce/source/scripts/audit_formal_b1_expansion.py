"""Audit train support for the new codes needed by formal length-five routes."""
import argparse
from collections import defaultdict
from pathlib import Path

from build_formal_b1_design import load_json
from research_common import save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = load_json(args.design)
    assert design["final_test_loaded"] is False
    routes = design["routes"]
    supported = {tuple(edit) for row in routes if row["known"] for edit in row["steps"]}
    five = [row for row in routes if len(row["steps"]) == 5 and not row["hidden_application"]]
    extra = {tuple(edit) for row in five for edit in row["steps"]} - supported
    acoustic = {fold: {(source, target): len(pairs) for source, target, pairs in records}
                for fold, records in design["pairs"].items()}
    train_support = defaultdict(set)
    for row in routes:
        endpoint = (row["source"], row["target"])
        if len(row["steps"]) <= 4 and not row["hidden_application"] and endpoint in acoustic["train"]:
            for edit in set(map(tuple, row["steps"])) & extra:
                train_support[edit].add(endpoint)
    endpoints = sorted({(row["source"], row["target"]) for row in five})
    save_json(args.output, {"version": "formal-b1-length-five-expansion-v1",
                            "design_sha256": sha256(args.design), "final_test_loaded": False,
                            "endpoints": [{"source": a, "target": b,
                                           "development_pairs": {fold: counts.get((a, b), 0)
                                                                 for fold, counts in acoustic.items()}}
                                          for a, b in endpoints],
                            "additional_actions": [{"edit": edit, "eligible_train_endpoint_pairs": sorted(train_support[edit]),
                                                    "count": len(train_support[edit])}
                                                   for edit in sorted(extra)],
                            "length_five_routes_after_application_filter": len(five),
                            "assumptions": ["Обучение до длины 4 допускает только train записи.",
                                            "Поддержка правки в составных целях означает экспозицию.",
                                            "Отдельно проверяются обобщение на новые классы и акустика промежуточных состояний."]})


if __name__ == "__main__":
    main()
