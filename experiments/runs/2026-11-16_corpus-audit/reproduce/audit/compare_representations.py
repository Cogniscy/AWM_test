"""Classify SEG/JSON differences; never treat normalization as an audio repair."""
import collections
import json
import pathlib
import sqlite3
import sys


def normalize(rows, width, n):
    result = [[r[2].strip(), [r[0] // width,
                rows[i + 1][0] // width if i + 1 < len(rows) else n]]
              for i, r in enumerate(rows)]
    # A zero-length terminal sentinel at exactly wave end is a valid marker.
    if result and result[-1][0] == '' and result[-1][1] == [n, n]:
        result.pop()
    invalid = any(b <= a or a < 0 or b > n for _, (a, b) in result)
    if result and result[0][1][0] > 0:
        result.insert(0, ['', [0, result[0][1][0]]])
    merged = []
    for row in result:
        if merged and row[0] == '' and merged[-1][0] == '' and row[1][0] == merged[-1][1][1]:
            merged[-1][1][1] = row[1][1]
        else:
            merged.append(row)
    return merged, invalid


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    root = pathlib.Path(__file__).resolve().parent
    db = sqlite3.connect('file:' + str(root / 'corpres_full/corpres_index.sqlite') + '?mode=ro', uri=True)
    results, examples = {}, {}
    for layer in ['B2', 'Y1', 'G3', 'Y2', 'R2']:
        counts = collections.Counter()
        examples[layer] = []
        query = '''SELECT m.stem,m.content,l.parameters,l.rows,w.n FROM metadata m
            JOIN layers l ON m.stem=l.stem AND l.layer=? JOIN wav w ON w.stem=m.stem
            WHERE m.kind='.json' OR (m.kind='.meta' AND NOT EXISTS
            (SELECT 1 FROM metadata j WHERE j.stem=m.stem AND j.kind='.json'))'''
        for stem, content, params, rows, n in db.execute(query, (layer,)):
            obj = json.loads(content)
            actual = obj.get('segmentations', {}).get(layer)
            if actual is None:
                continue
            params, rows = json.loads(params), json.loads(rows)
            width = int(params['BYTE_PER_SAMPLE']) * int(params['N_CHANNEL'])
            expected, invalid = normalize(rows, width, n)
            actual = [[x[0].strip(), x[1]] for x in actual]
            counts['compared'] += 1
            if expected == actual:
                counts['normalized_exact'] += 1
            else:
                counts['residual_mismatch'] += 1
                if len(examples[layer]) < 5:
                    examples[layer].append({'stem': stem,
                        'expected_length': len(expected), 'actual_length': len(actual),
                        'first_differences': [(a,b) for a,b in zip(expected,actual) if a!=b][:3]})
            if invalid:
                counts['source_with_nonpositive_or_out_of_bounds_interval'] += 1
        results[layer] = dict(counts)
        print(layer, dict(counts), flush=True)
    result = {'normalization': ['strip outer label whitespace', 'convert byte offsets to sample indices by floor',
                'prepend unlabelled initial interval', 'omit empty sentinel at exactly audio end',
                'merge adjacent empty intervals only'], 'comparisons': results,
              'residual_examples': examples,
              'warning': 'A matching serialized representation does not validate its acoustic boundaries. No invalid intervals repaired.'}
    (root / 'representation_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
