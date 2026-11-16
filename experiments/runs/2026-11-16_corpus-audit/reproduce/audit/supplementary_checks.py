"""Recreate compact duration-review and metadata-layer summaries after analysis."""
import collections
import csv
import json
import pathlib
import sqlite3


def main():
    root = pathlib.Path(__file__).resolve().parent
    analysis = root / 'analysis'
    selected, counts, labels = [], collections.Counter(), collections.Counter()
    with (analysis / 'real_phone_segments.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if not row['label']:
                continue
            duration = float(row['duration_s'])
            if duration < .005 or duration > .5:
                reason = 'under_5ms' if duration < .005 else 'over_500ms'
                row['review_reason'] = reason
                selected.append(row)
                counts[reason] += 1
                labels[row['label'] + ':' + reason] += 1
    with (analysis / 'duration_review.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]) if selected else ['review_reason'])
        writer.writeheader()
        writer.writerows(selected)
    (analysis / 'duration_review_summary.json').write_text(json.dumps({
        'counts': dict(counts), 'counts_by_label': dict(labels),
        'criteria': 'Review flags only: duration <5ms or >500ms; long vowels, expressive speech and special add-ons can be valid.'
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    connection = sqlite3.connect(str(root / 'corpres_full/corpres_index.sqlite'))
    keysets = collections.Counter()
    with_b1 = 0
    for (content,) in connection.execute("SELECT content FROM metadata WHERE kind='.meta'"):
        keys = tuple(sorted(json.loads(content).get('segmentations', {})))
        keysets[keys] += 1
        with_b1 += int(any(key.lower() == 'b1' for key in keys))
    (root / 'metadata_layers_summary.json').write_text(json.dumps({
        'meta_files_with_B1_segmentations': with_b1,
        'segmentations_keysets': [{'layers': keys, 'files': count} for keys, count in keysets.most_common()]
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Supplementary audit summaries regenerated.')


if __name__ == '__main__':
    main()
