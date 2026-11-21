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


# Phonetic order for display. A group keeps hard/soft partners together.
MATRIX_GROUPS = {
    "vowel": [("i0", "y0", "u0"), ("e0", "o0"), ("a0",)],
    "consonant": [
        ("p", "p'", "b", "b'", "t", "t'", "d", "d'", "k", "k'", "g", "g'"),
        ("c", "ch"), ("m", "m'", "n", "n'"),
        ("f", "f'", "v", "v'", "s", "s'", "z", "z'", "sh", "zh", "sc", "h", "h'"),
        ("l", "l'"), ("r", "r'"), ("j",),
    ],
}

NASAL_COUNTERPARTS = {frozenset(pair) for pair in (("b", "m"), ("b'", "m'"), ("d", "n"), ("d'", "n'"))}

def matrix_panels(kind, labels, members, pairs):
    groups = MATRIX_GROUPS[kind]
    order = [key for group in groups for key in group]
    if sorted(order) != sorted(members):
        raise ValueError(f"Matrix order must cover each {kind} label exactly once")
    codes = {feature: code for feature, code, _ in FEATURES[kind]}
    cells = {frozenset((a, b)): codes[changes[0][0]] if len(changes) == 1 else r"\(\cdot\)"
             for a, b, changes in pairs}
    if kind == "consonant":
        for pair in NASAL_COUNTERPARTS:
            if cells[pair] != "M":
                raise ValueError(f"Oral and nasal counterparts should differ only in B1 manner: {pair}")
            cells[pair] = r"\(M^{N}\)"
    group_starts = {group[0] for group in groups}
    panels = []
    for start in range(0, len(order), 18):
        columns = order[start:start + 18]
        title = "Гласные" if kind == "vowel" else f"Согласные, столбцы {start + 1}--{start + len(columns)}"
        panels.extend([r"\par\noindent\textbf{" + title + r"}\par\nobreak",
                       r"\begin{center}\normalsize\setlength{\tabcolsep}{6pt}",
                       r"\begin{tabular}{@{}l" + "c" * len(columns) + r"@{}}",
                       r"\toprule", "IPA & " + " & ".join(labels[k]["ipa"] for k in columns) + r" \\",
                       r"\midrule"])
        for i, a in enumerate(order[:start + len(columns)]):
            if i and a in group_starts:
                panels.append(r"\addlinespace[2pt]")
            row = [labels[a]["ipa"]]
            for j, b in enumerate(columns, start):
                if j < i:
                    row.append("")
                elif j == i:
                    row.append(r"\textendash")
                else:
                    row.append(cells[frozenset((a, b))])
            panels.append(" & ".join(row) + r" \\")
        panels.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
        if kind == "consonant" and start == 0:
            panels.extend([r"\clearpage", r"\noindent\textit{Одношаговые переходы.} "
                           r"$V$ --- звонкость, $P$ --- место, $M$ --- способ, "
                           r"$S$ --- вторичная палатализация, $L$ --- долгота. "
                           r"$M^N$ --- ротовая и носовая смычка. Точка означает два и более различия.\par\medskip"])
    return panels


def recoding_summary(labels, pairs):
    features = labels["sc"]["features"]
    alternative = dict(features, place=labels["sh"]["features"]["place"], secondary_palatalization=True)
    counts = Counter()
    affected = 0
    for a, b, changes in pairs:
        base_length = len(changes)
        if "sc" in (a, b):
            other = labels[b if a == "sc" else a]["features"]
            length = sum(alternative[key] != other[key] for key, _, _ in FEATURES["consonant"])
        else:
            length = base_length
        counts[length] += 1
        affected += length != base_length
    original = Counter(len(changes) for _, _, changes in pairs)
    rows = [r"\begin{center}\begin{tabular}{lrrrrr}\toprule",
            r"Кодировка щ & 1 шаг & 2 шага & 3 шага & 4 шага & 5 шагов \\ \midrule"]
    for name, histogram in (("B1 v1", original), ("Альтернативная", counts)):
        rows.append(name + " & " + " & ".join(str(histogram[i]) for i in range(1, 6)) + r" \\")
    rows.extend([r"\bottomrule\end{tabular}\end{center}",
                 f"При перекодировке щ длина меняется у {affected} из {len(pairs)} пар согласных."])
    return "\n".join(rows) + "\n"


def recoding_examples(labels, pairs):
    """Compare complete feature codings so coarsening exposes label collisions."""
    base = {key: entry["features"] for key, entry in labels.items()
            if entry["features"]["type"] == "consonant"}
    nasal, denti, post, coronal = ({key: dict(values) for key, values in base.items()} for _ in range(4))
    for key, values in base.items():
        is_nasal = values["manner"] == "nasal"
        nasal[key]["nasality"] = is_nasal
        if is_nasal:
            nasal[key]["manner"] = "stop"
        if values["place"] in {"dental", "alveolar"}:
            denti[key]["place"] = "denti-alveolar"
        if key in {"ch", "sc"}:
            post[key].update(place="postalveolar", secondary_palatalization=True)
            coronal[key]["secondary_palatalization"] = True
        if values["place"] in {"dental", "alveolar", "postalveolar", "alveolo-palatal"}:
            coronal[key]["place"] = "coronal"
    codes = {feature: code for feature, code, _ in FEATURES["consonant"]}
    codes["nasality"] = "N"

    def changes(table, a, b):
        return [code for feature, code in codes.items() if feature in table[a] and table[a][feature] != table[b][feature]]

    def display(table, a, b):
        return "$" + "+".join(changes(table, a, b)) + "$"

    rows = [r"\begin{center}\small",
            r"\begin{tabular}{@{}llll@{}}\toprule",
            r"Пара & B1 v1 & При перекодировке & Условие \\ \midrule"]
    for a, b, alternate, label in (
        ("b", "m", nasal, "Отдельная носовость"),
        ("d", "n", nasal, "Отдельная носовость"),
        ("t", "n", nasal, "Отдельная носовость"),
        ("t", "c", denti, "Общее зубно-альвеолярное место"),
        ("ch", "sh", post, "Общее постальвеолярное место"),
        ("r", "zh", coronal, "Общее корональное место"),
    ):
        ipa_a, ipa_b = (labels[key]["ipa"] for key in (a, b))
        rows.append(rf"\mbox{{[{ipa_a}] \(\leftrightarrow\) [{ipa_b}]}} & {display(base, a, b)} & "
                    rf"{display(alternate, a, b)} & {label} \\")
    rows += [r"\bottomrule\end{tabular}", r"\end{center}", "",
             r"\begin{center}\small",
             r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
             r"Кодировка & 0 & 1 & 2 & 3 & 4 & 5 & 6 \\ \midrule"]
    for name, table in (("B1 v1", base), ("Отдельная носовость", nasal),
                        ("Зубно-альвеолярное место", denti), ("Постальвеолярные ч и щ", post),
                        ("Корональное место", coronal)):
        histogram = Counter(len(changes(table, a, b)) for a, b, _ in pairs)
        rows.append(name + " & " + " & ".join(str(histogram[i]) for i in range(7)) + r" \\")
    collisions = [(a, b) for a, b, _ in pairs if not changes(coronal, a, b)]
    examples = ", ".join(rf"[{labels[a]['ipa']}]--[{labels[b]['ipa']}]" for a, b in collisions)
    rows.extend([r"\bottomrule\end{tabular}", r"\end{center}",
                 f"При корональном укрупнении одинаковые векторы получают {examples}."])
    return "\n".join(rows) + "\n"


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
    matrices = {}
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
        matrices[kind] = matrix_panels(kind, labels, members, pairs)
        if kind == "consonant":
            sensitivity = recoding_summary(labels, pairs)
            recodings = recoding_examples(labels, pairs)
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
        "formal_transition_matrices.tex": "\n".join(matrices["vowel"] + matrices["consonant"]) + "\n",
        "formal_transition_sensitivity.tex": sensitivity,
        "formal_transition_recodings.tex": recodings,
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
