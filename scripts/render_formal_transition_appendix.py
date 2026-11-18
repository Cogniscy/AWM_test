"""Render one canonical feature-edit path for every same-type B1 endpoint pair."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from itertools import combinations

from research_common import ROOT


FEATURES = {
    "consonant": (
        ("voice", "V", {"voiced": "+", "voiceless": "-"}),
        ("place", "P", {
            "bilabial": "bil", "labiodental": "lab", "dental": "dent",
            "alveolar": "alv", "postalveolar": "post", "alveolo-palatal": "alvpal",
            "palatal": "pal", "velar": "vel",
        }),
        ("manner", "M", {
            "stop": "stop", "affricate": "affr", "fricative": "fric",
            "nasal": "nas", "lateral": "lat", "trill": "trill", "approximant": "appr",
        }),
        ("secondary_palatalization", "S", {True: "+", False: "-"}),
        ("length", "L", {"short": "short", "long": "long"}),
    ),
    "vowel": (
        ("height", "H", {"open": "open", "mid": "mid", "close": "close"}),
        ("backness", "B", {"front": "front", "central": "central", "back": "back"}),
        ("rounded", "R", {True: "+", False: "-"}),
    ),
}


def render_catalog():
    source = ROOT / "configs/corpres_b1_features_v1.json"
    source_text = source.read_text(encoding="utf-8")
    inventory = json.loads(source_text)
    digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    labels = inventory["labels"]
    by_type = {kind: [] for kind in FEATURES}
    for label, entry in sorted(labels.items()):
        values = entry["features"]
        kind = values["type"]
        if set(values) != {"type", *(feature for feature, _, _ in FEATURES[kind])}:
            raise ValueError(f"Unrecognized feature schema for {label}")
        by_type[kind].append(label)

    stream = io.StringIO(newline="")
    header = ["type", "source_b1", "source_ipa", "target_b1", "target_ipa", "steps"]
    width = max(map(len, FEATURES.values()))
    header.extend(f"step_{n}_{part}" for n in range(1, width + 1)
                  for part in ("feature", "from", "to"))
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)

    tex = [
        f"% Generated from {inventory['version']} (LF-normalized SHA256 {digest}).",
        r"\begin{center}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Тип & 1 шаг & 2 шага & 3 шага & 4 шага & 5 шагов & Всего \\",
        r"\midrule",
    ]
    tables = []
    for kind, members in by_type.items():
        title = {"consonant": "Согласные", "vowel": "Гласные"}[kind]
        pairs = []
        for source_id, target_id in combinations(members, 2):
            source_features = labels[source_id]["features"]
            target_features = labels[target_id]["features"]
            changes = tuple(
                (feature, source_features[feature], target_features[feature])
                for feature, _, _ in FEATURES[kind]
                if source_features[feature] != target_features[feature]
            )
            if not changes:
                raise ValueError(f"No feature difference between {source_id} and {target_id}")
            pairs.append((source_id, target_id, changes))
        pairs.sort(key=lambda item: (-len(item[2]), item[0], item[1]))
        counts = Counter(len(changes) for _, _, changes in pairs)
        histogram = " & ".join(str(counts[n]) for n in range(1, width + 1))
        tex.append(f"{title} & {histogram} & {len(pairs)} " + r"\\")

        tables.extend([
            r"\begingroup\small",
            r"\begin{longtable}{@{}r l p{0.72\linewidth}@{}}",
            rf"\caption{{{title}. Формальные пути по разности признаков.}}\\",
            r"\toprule",
            r"Шагов & Пара в IPA & Шаги слева направо \\",
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            r"Шагов & Пара в IPA & Шаги слева направо \\",
            r"\midrule",
            r"\endhead",
            r"\bottomrule",
            r"\endlastfoot",
        ])
        notation = {feature: (code, values) for feature, code, values in FEATURES[kind]}
        previous_length = None
        for source_id, target_id, changes in pairs:
            length = len(changes)
            if previous_length is not None and length != previous_length:
                tables.append(r"\midrule")
            previous_length = length
            source_ipa, target_ipa = (labels[key]["ipa"] for key in (source_id, target_id))
            tokens = []
            for feature, before, after in changes:
                code, values = notation[feature]
                tokens.append(rf"\mbox{{{code}\,{values[before]}\(\to\){values[after]}}}")
            actions = r"\enspace ".join(tokens)
            tables.append(rf"{length} & [{source_ipa}] \(\leftrightarrow\) [{target_ipa}] & {actions} \\")
            for start, end, edits in (
                (source_id, target_id, changes),
                (target_id, source_id, tuple((key, after, before) for key, before, after in changes)),
            ):
                fields = [item for edit in edits for item in edit]
                writer.writerow([kind, start, labels[start]["ipa"], end, labels[end]["ipa"],
                                 length, *fields, *([""] * (3 * (width - length)))])
        tables.extend([r"\end{longtable}", r"\endgroup"])
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}", "", *tables])
    return {
        "formal_transition_catalog.tex": "\n".join(tex) + "\n",
        "formal_transition_catalog.csv": stream.getvalue(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare generated files to the tree.")
    args = parser.parse_args()
    for name, content in render_catalog().items():
        output = ROOT / "paper/tables" / name
        if args.check:
            if not output.is_file() or output.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Catalog is stale: {output}")
        else:
            output.write_text(content, encoding="utf-8", newline="\n")
        print(f"{'Checked' if args.check else 'Wrote'} {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
