"""Replay formal B1 routes and build audited development-only transfer splits."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

from research_common import ROOT, save_json, sha256


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reverse(sequence):
    return tuple((feature, end, start) for feature, start, end in reversed(sequence))


def composition(sequence):
    return min(tuple(sorted(sequence)), tuple(sorted(reverse(sequence))))


def fragments(sequence):
    for start in range(len(sequence)):
        for end in range(start + 1, len(sequence) + 1):
            yield sequence[start:end]


def inventory():
    config = ROOT / "configs"
    catalog = ROOT / "paper/tables/formal_transition_catalog.csv"
    feature_file = config / "corpres_b1_features_v1.json"
    graph_file = config / "corpres_b1_graph_v1.json"
    old_file = config / "corpres_b1_benchmark_paths_v1.json"
    states = {label: {key: str(value) for key, value in row["features"].items()}
              for label, row in load_json(feature_file)["labels"].items()}

    def state_key(state):
        return tuple(sorted(state.items()))

    labels = {state_key(state): label for label, state in states.items()}
    hidden_edges = {(state_key(states[a]), state_key(states[b]))
                    for group in load_json(graph_file)["application_holdout"].values()
                    for a, b in group}
    known = {tuple(str(edit[key]) for key in ("feature", "from", "to"))
             for path in load_json(old_file)["composition"]["train"] for edit in path["actions"]}
    routes = []
    pairs = set()
    with catalog.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            a, b = row["source_b1"], row["target_b1"]
            assert (a, b) not in pairs and states[a]["type"] == states[b]["type"] == row["type"]
            pairs.add((a, b))
            edits = tuple(tuple(row[f"step_{i}_{key}"] for key in ("feature", "from", "to"))
                          for i in range(1, 1 + int(row["steps"])))
            assert len(edits) == len({edit[0] for edit in edits})
            assert {edit[0] for edit in edits} == {key for key in states[a] if states[a][key] != states[b][key]}
            for order in permutations(edits):
                current = states[a].copy()
                intermediate = []
                blocked = False
                for feature, start, end in order:
                    assert current[feature] == start
                    previous = state_key(current)
                    current[feature] = end
                    key = state_key(current)
                    blocked |= (previous, key) in hidden_edges
                    intermediate.append(labels.get(key))
                assert current == states[b] and intermediate[-1] == b
                routes.append({"source": a, "target": b, "steps": order,
                               "intermediate": intermediate[:-1], "known": set(order) <= known,
                               "hidden_application": blocked})
    assert pairs == {(a, b) for a, av in states.items() for b, bv in states.items()
                     if a != b and av["type"] == bv["type"]}
    assert len(routes) == 11058 and sum(row["known"] for row in routes) == 3478
    files = {str(path.relative_to(ROOT).as_posix()): sha256(path)
             for path in (catalog, feature_file, graph_file, old_file)}
    return routes, files


def acoustic_pairs(arrays, fold, endpoints, seed, limit):
    """Draw distinct, within-speaker pairs across disjoint WAV/text families."""
    index = load_json(arrays / "index.json")
    utterances = index["utterances"]
    labels, speakers, wavs = (np.load(arrays / fold / f"{key}.npy", mmap_mode="r")
                              for key in ("label", "speaker", "utterance"))
    members = [(row["speaker"], row["family"]) for row in utterances if row["fold"] == fold]
    other = [(row["speaker"], row["family"]) for row in utterances if row["fold"] != fold]
    assert not {s for s, _ in members} & {s for s, _ in other}
    assert not {f for _, f in members} & {f for _, f in other}
    assert all(utterances[int(wav)]["fold"] == fold for wav in np.unique(wavs))
    families = np.unique([row["family"] for row in utterances], return_inverse=True)[1][wavs]
    ids = {label: i for i, label in enumerate(index["labels"])}
    by_speaker_label = {(int(s), i): np.flatnonzero((speakers == s) & (labels == i))
                        for s in np.unique(speakers) for i in range(len(ids))}
    rng = np.random.default_rng(seed)
    result = {}
    for a, b in sorted(endpoints):
        sources, targets = [], {}
        for s in np.unique(speakers):
            source, target = by_speaker_label[s, ids[a]], by_speaker_label[s, ids[b]]
            if len(target):
                distinct = np.unique(families[target])
                if len(distinct) == 1:
                    source = source[families[source] != distinct[0]]
            if len(source) and len(target):
                sources.append(source)
                targets[s] = target
        if not sources:
            continue
        sources = np.concatenate(sources)
        pairs = set()
        for _ in range(limit * 5):
            source = int(rng.choice(sources))
            candidates = targets[speakers[source]]
            target = int(rng.choice(candidates[families[candidates] != families[source]]))
            pairs.add((source, target))
            if len(pairs) == limit:
                break
        result[a, b] = sorted(pairs)
    return result, (speakers, wavs, families)


def coverage(ids, routes, pair_map, metadata):
    grouped = defaultdict(list)
    for i in ids:
        row = routes[i]
        grouped[len(row["steps"])].append(row)
    result = []
    for length in range(1, 6):
        rows = grouped[length]
        endpoints = {(r["source"], r["target"]) for r in rows}
        pairs = {pair for key in endpoints for pair in pair_map[key]}
        report = {"length": length, "endpoints": len(endpoints), "routes": len(rows),
                  "virtual_routes": sum(None in row["intermediate"] for row in rows),
                  "real_routes": sum(None not in row["intermediate"] for row in rows),
                  "codes": len({edit for r in rows for edit in r["steps"]}),
                  "acoustic_pairs": len(pairs)}
        for name, values in zip(("speakers", "wavs", "families"), metadata):
            report[name] = len({int(values[i]) for pair in pairs for i in pair})
        result.append(report)
    return result


def split_routes(routes, train, validation, axis, seed):
    sequences = {i: routes[i]["steps"] for i in train | validation}
    test_groups = {}
    if axis.startswith("length"):
        maximum = int(axis[-1])
        learn = {i for i in train if len(sequences[i]) <= maximum}
        held = {i for i in validation if len(sequences[i]) == maximum + 1}
        references = set()
    else:
        order = axis == "order"
        group = (lambda seq: min(seq, reverse(seq))) if order else composition
        groups = {i: group(sequence) for i, sequence in sequences.items()}
        candidates = sorted({groups[i] for i in validation if len(sequences[i]) in (3, 4)})
        rng = np.random.default_rng(seed)
        rng.shuffle(candidates)
        fragments_by_group = defaultdict(set)
        for i in train:
            for fragment in fragments(sequences[i]):
                if len(fragment) >= 3:
                    fragments_by_group[group(fragment)].add(i)
        length_counts = Counter()
        initial_codes = {edit for i in train for edit in sequences[i]}
        learn = train.copy()
        held = set()
        for key in candidates:
            length = len(key)
            if length_counts[length] >= 12:
                continue
            proposed = learn - fragments_by_group[key]
            held_candidate = {i for i in validation if groups[i] == key}
            if {edit for i in proposed for edit in sequences[i]} != initial_codes:
                continue
            if order:
                counts = Counter((routes[i]["source"], routes[i]["target"]) for i in proposed)
                if any(counts[routes[i]["source"], routes[i]["target"]] < 2
                       for i in held | held_candidate):
                    continue
            learn = proposed
            held |= held_candidate
            length_counts[length] += 1
            test_groups[key] = sorted(held_candidate)
        assert all(group(fragment) not in test_groups for i in learn for fragment in fragments(sequences[i]))
        learned_groups = {groups[i] for i in learn}
        references = {i for i in validation if groups[i] in learned_groups
                      and len(sequences[i]) in length_counts}
    codes = {edit for i in learn for edit in sequences[i]}
    unsupported = {i for i in held if not set(sequences[i]) <= codes}
    return {"train": sorted(learn), "validation": sorted(held - unsupported),
            "known_reference": sorted(references), "unsupported_codes": sorted(unsupported),
            "held_groups": list(test_groups.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    routes, files = inventory()
    endpoints = {(r["source"], r["target"]) for r in routes}
    train_pairs, train_meta = acoustic_pairs(args.arrays, "train", endpoints, 17, 64)
    val_pairs, val_meta = acoustic_pairs(args.arrays, "validation", endpoints, 42, 64)
    eligible = {i for i, row in enumerate(routes) if row["known"] and not row["hidden_application"]}
    train = {i for i in eligible if (routes[i]["source"], routes[i]["target"]) in train_pairs}
    val = {i for i in eligible if (routes[i]["source"], routes[i]["target"]) in val_pairs}
    splits = {axis: split_routes(routes, train, val, axis, 2026)
              for axis in ("order", "composition", "length2", "length3")}
    assert all(split["train"] and split["validation"] for split in splits.values())
    report = {axis: {name: coverage(split[name], routes, pairs, metadata)
                     for name, pairs, metadata in (("train", train_pairs, train_meta),
                                                 ("validation", val_pairs, val_meta),
                                                 ("known_reference", val_pairs, val_meta),
                                                 ("unsupported_codes", val_pairs, val_meta))}
              for axis, split in splits.items()}
    for axis, split in splits.items():
        assert all(not routes[i]["hidden_application"] for i in split["train"])
        train_codes = {edit for i in split["train"] for edit in routes[i]["steps"]}
        assert all(set(routes[i]["steps"]) <= train_codes for i in split["validation"])
        print(axis, [(r["length"], r["endpoints"], r["routes"], r["virtual_routes"])
                     for r in report[axis]["validation"] if r["routes"]])
    args.run.mkdir(parents=True, exist_ok=False)
    design = {"version": "formal-b1-v1", "source_sha256": files, "routes": routes, "splits": splits,
               "array_sha256": {f"{f}/{k}.npy": sha256(args.arrays / f / f"{k}.npy")
                                for f in ("train", "validation") for k in ("x", "label", "speaker", "utterance")},
               "array_index_sha256": sha256(args.arrays / "index.json"),
               "pairs": {fold: [[a, b, records] for (a, b), records in pairs.items()]
                         for fold, pairs in (("train", train_pairs), ("validation", val_pairs))},
               "seeds": {"train_pairs": 17, "validation_pairs": 42, "design": 2026},
               "final_test_loaded": False}
    save_json(args.run / "results/coverage.json", report)
    (args.run / "results/design.json").write_text(
        json.dumps(design, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    with (args.run / "results/coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        records = [{"axis": axis, "fold": fold, **row} for axis, folds in report.items()
                   for fold, rows in folds.items() for row in rows]
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
