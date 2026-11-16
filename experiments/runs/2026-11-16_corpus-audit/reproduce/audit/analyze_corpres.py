"""Derive actual-phone inventory, empirical lexicon, QA and IPA candidates.

This reads the full structural index. IPA is a broad correspondence, not an
acoustic retranscription. Rare corpus-specific labels stay explicitly tentative.
"""
import bisect
import collections
import csv
import html
import json
import pathlib
import re
import sqlite3
import sys
import time

from audit_corpres import dump_csv


SOURCE_CORPUS = 'https://aclanthology.org/L10-1188.pdf'
SOURCE_SAMPA = 'https://www.coli.uni-saarland.de/elaut/Languages_Sites/sampaRussisch.htm'
SOURCE_IPA = 'https://www.internationalphoneticassociation.org/content/full-ipa-chart'


def ipa_entry(label):
    entry = {'raw_label': label, 'broad_ipa': '', 'class': 'unresolved',
             'base': '', 'stress_position': '', 'mapping_status': 'unresolved',
             'notes': '', 'source': SOURCE_CORPUS}
    if label == '':
        entry.update({'class': 'silence_or_unlabelled', 'mapping_status': 'non_phone',
                      'notes': 'Empty annotation is not a phoneme; preserve interval and context.'})
        return entry
    match = re.fullmatch(r'([aeiouy])([01248]?)', label)
    if match:
        base, position = match.groups()
        entry.update({'broad_ipa': {'y': 'ɨ'}.get(base, base), 'base': base,
                      'class': 'vowel', 'mapping_status': 'broad_correspondence',
                      'stress_position': {'0': 'stressed', '1': 'pretonic',
                          '4': 'posttonic', '2': 'other_pretonic_candidate_unverified',
                          '8': 'unverified', '': 'unspecified'}[position],
                      'notes': 'Broad vowel identity only. Reduction and coarticulation require context; do not map a1/a2/a4 to one narrow IPA automatically.'})
        if position in ('2', '8'):
            entry['notes'] += ' Original codebook needed to confirm numeric suffix.'
        return entry
    ordinary = set('bpdtgkfvszmnlr')
    soft = label.endswith("'")
    base = label[:-1] if soft else label
    if base in ordinary or label == 'j':
        base = 'j' if label == 'j' else base
        entry.update({'class': 'consonant', 'base': base,
                      'broad_ipa': ('ɡ' if base == 'g' else base) + ('ʲ' if soft else ''),
                      'mapping_status': 'broad_correspondence', 'source': SOURCE_SAMPA,
                      'notes': 'Broad notation; detailed dental articulation, velarization and trill/tap realization not asserted.'})
        return entry
    special = {'c': ('t͡s', 'Russian ц'), 'ch': ('t͡ɕ', 'Russian ч'),
               'sh': ('ʂ', 'Russian hard ш; convention ʃ also exists'),
               'zh': ('ʐ', 'Russian hard ж; convention ʒ also exists'),
               'sc': ('ɕː', 'Russian щ; convention ʃʲː also exists'),
               'h': ('x', 'Russian х, not IPA h'),
               "h'": ('xʲ', 'Palatalized х'),
               "zh'": ('ʑ', 'Soft voiced sibilant candidate; exact length unverified'),
               'H': ('ɣ', 'Voiced х candidate, inferred from corpus contexts'),
               "H'": ('ɣʲ', 'Voiced palatalized х candidate'),
               'C': ('d͡z', 'Voiced ц candidate, inferred from corpus contexts'),
               'CH': ('d͡ʑ ~ d͡ʐ', 'Voiced affricate; softness must be verified'),
               'SC': ('ʑː', 'Voiced щ candidate in заезжих, позже; exact realization must be verified'),
               'ch_': ('t͡ʂ', 'Hard ч candidate, often before ш; must be verified')}
    if label in special:
        ipa, note = special[label]
        tentative = label in ('H', "H'", 'C', 'CH', 'SC', 'ch_', "zh'")
        entry.update({'broad_ipa': ipa, 'base': label, 'class': 'consonant',
                      'mapping_status': 'tentative_corpus_specific' if tentative else 'broad_correspondence',
                      'notes': note + '; this is not a supplied CORPRES codebook.',
                      'source': SOURCE_CORPUS + ' ; ' + SOURCE_SAMPA})
    elif label == '~':
        entry.update({'class': 'nonlexical_or_annotation_event', 'mapping_status': 'unresolved_nonphone_candidate',
                      'notes': 'Often at utterance edges. Do not interpret as IPA nasalization or as a phoneme without codebook.'})
    elif ' ' in label:
        entry.update({'class': 'composite', 'mapping_status': 'composite_label',
                      'notes': 'Multiple symbols share one interval. Do not invent internal boundaries.'})
    return entry


def word_key(text):
    text = re.sub(r'\[[+-]\]', '', text).strip().lower()
    return text.strip(' \t\r\n.,!?;:…"«»„“”()[]—–-')


def sequence_in_word(rows, starts, lo, hi):
    first = bisect.bisect_left(starts, lo)
    last = bisect.bisect_left(starts, hi)
    return tuple(row[2].strip() for row in rows[first:last] if row[2].strip())


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    root = pathlib.Path(__file__).resolve().parent
    folder = root / 'corpres_full'
    if not (folder / 'summary.json').exists():
        raise SystemExit('Wait for full audit to finish')
    db = sqlite3.connect('file:' + str(folder / 'corpres_index.sqlite') + '?mode=ro', uri=True)
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    counts = collections.Counter()
    inv = collections.Counter()
    by_speaker = collections.defaultdict(collections.Counter)
    durations = collections.defaultdict(list)
    partitions = collections.defaultdict(collections.Counter)
    metadata_counts = collections.defaultdict(collections.Counter)
    md5s = collections.defaultdict(list)
    utterance_texts = collections.defaultdict(set)
    lexicon = collections.Counter()
    lexicon_examples = {}
    word_differences = []
    rare_contexts = collections.defaultdict(list)
    bad_examples = []
    no_center = collections.Counter()
    eligible_labels = collections.Counter()
    started = time.time()
    # Full audit flags for each B1 file. Never sort bad boundaries into correctness.
    bad_b1 = collections.defaultdict(list)
    for stem, cat, detail in db.execute("SELECT * FROM issues WHERE category LIKE 'B1:%'"):
        bad_b1[stem].append(cat)
    with (out / 'real_phone_segments.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['stem', 'segment_index', 'speaker', 'label', 'start_sample',
                         'end_sample', 'sample_rate', 'duration_s', 'left_label',
                         'right_label', 'source_layer', 'quality_flags'])
        query = '''SELECT l.stem,l.parameters,l.rows,w.sr,w.n,w.duration,
                   b.rows,y.rows,g.rows,m.content,j.content,l.layer FROM layers l
                   LEFT JOIN wav w ON l.stem=w.stem
                   LEFT JOIN layers b ON l.stem=b.stem AND b.layer='B2'
                   LEFT JOIN layers y ON l.stem=y.stem AND y.layer='Y1'
                   LEFT JOIN layers g ON l.stem=g.stem AND g.layer='G3'
                   LEFT JOIN metadata m ON l.stem=m.stem AND m.kind='.meta'
                   LEFT JOIN metadata j ON l.stem=j.stem AND j.kind='.json'
                   WHERE l.layer IN ('B1','b1') ORDER BY l.stem'''
        for number, record in enumerate(db.execute(query), 1):
            stem, params, rows, sr, n, wave_duration, canonical, words, text_words, meta, js, source_layer = record
            rows, params = json.loads(rows), json.loads(params)
            speaker = stem.split('/')[1]
            path_parts = stem.split('/')
            partition = '/'.join(path_parts[2:4])
            counts['B1_files'] += 1
            if source_layer == 'b1':
                counts['lowercase_b1_files_included'] += 1
            inv.update(row[2] for row in rows)
            by_speaker[speaker].update(row[2] for row in rows)
            partitions[partition]['files'] += 1
            partitions[partition]['seconds'] += wave_duration or 0
            if sr is None:
                counts['B1_without_wav'] += 1
                continue
            obj = json.loads(js or meta or '{}')
            for key in ('sex', 'style', 'emo', 'language'):
                metadata_counts[speaker + ':' + key][str(obj.get(key))] += 1
            if obj.get('wave_md5'):
                md5s[obj['wave_md5']].append(stem)
            stride = int(params.get('BYTE_PER_SAMPLE', 2)) * int(params.get('N_CHANNEL', 1))
            is_bad = stem in bad_b1
            if is_bad:
                bad_examples.append({'stem': stem, 'flags': bad_b1[stem]})
            for i, (position, _, label) in enumerate(rows):
                a = position / stride
                b = rows[i + 1][0] / stride if i + 1 < len(rows) else n
                flags = list(bad_b1.get(stem, []))
                if a == b:
                    counts['zero_length_B1_intervals'] += 1
                    continue
                if not (0 <= a < b <= n):
                    counts['invalid_B1_intervals'] += 1
                    continue
                duration = (b - a) / sr
                durations[label].append(duration)
                counts['valid_B1_intervals'] += 1
                if label:
                    counts['nonempty_B1_intervals'] += 1
                if duration < .02:
                    flags.append('under_20ms')
                    if label:
                        counts['nonempty_under_20ms'] += 1
                # Frame center coverage, using continuous support midpoint and no chunk shift.
                for model, offset in [('hf_base', .0125), ('hubert_soft', .01)]:
                    first = max(0, int(__import__('math').ceil((a / sr - offset) / .02 - 1e-10)))
                    time_center = offset + first * .02
                    n_resampled = (n * 16000 + sr - 1) // sr
                    frame_n = max(0, int((n_resampled + (80 if model == 'hubert_soft' else 0) - 400) // 320 + 1))
                    if label and (first >= frame_n or time_center >= b / sr):
                        no_center[model] += 1
                if not is_bad and label and ipa_entry(label)['mapping_status'] == 'broad_correspondence':
                    eligible_labels[label] += 1
                writer.writerow([stem, i, speaker, label, int(a), int(b), sr,
                                 '%.9f' % duration, rows[i-1][2] if i else '',
                                 rows[i+1][2] if i+1<len(rows) else '', source_layer, ';'.join(flags)])
            actual_starts = [row[0] for row in rows]
            canonical_rows = json.loads(canonical) if canonical else []
            canonical_starts = [row[0] for row in canonical_rows]
            word_rows = json.loads(words or text_words or '[]')
            if any(b < a for a, b in zip(actual_starts, actual_starts[1:])):
                continue
            if any(b < a for a, b in zip(canonical_starts, canonical_starts[1:])):
                canonical_rows, canonical_starts = [], []
            if any(b[0] < a[0] for a, b in zip(word_rows, word_rows[1:])):
                continue
            cleaned_utterance = []
            for i, word_row in enumerate(word_rows):
                lo, word = word_row[0], word_row[2]
                hi = word_rows[i+1][0] if i+1<len(word_rows) else n * stride
                key = word_key(word)
                if not key:
                    continue
                cleaned_utterance.append(key)
                actual = sequence_in_word(rows, actual_starts, lo, hi)
                canon = sequence_in_word(canonical_rows, canonical_starts, lo, hi)
                # Empirical, context-dependent pronunciations; not normative dictionary entries.
                if actual:
                    lex_key = (key, ' '.join(actual), ' '.join(canon))
                    lexicon[lex_key] += 1
                    lexicon_examples.setdefault(lex_key, stem)
                    counts['word_instances_with_B1'] += 1
                    if canon:
                        counts['word_instances_B1_B2_compared'] += 1
                    if canon and actual != canon:
                        counts['word_instances_B1_B2_different'] += 1
                        if len(word_differences) < 50:
                            word_differences.append({'stem': stem, 'word': word,
                                                     'B1_actual': actual, 'B2_canonical': canon})
                    for label in actual:
                        if ipa_entry(label)['mapping_status'] not in ('broad_correspondence', 'non_phone') and len(rare_contexts[label]) < 8:
                            rare_contexts[label].append({'stem': stem, 'word': word, 'B1': actual, 'B2': canon})
            if cleaned_utterance:
                utterance_texts[' '.join(cleaned_utterance)].add(speaker)
            if number % 5000 == 0:
                print('ANALYZED', number, 'B1 files;', round(time.time()-started), 'seconds', flush=True)
    mapping_rows = []
    for label, count in inv.most_common():
        mapping = ipa_entry(label)
        mapping['count_B1_rows'] = count
        mapping['speakers_present'] = sum(bool(x[label]) for x in by_speaker.values())
        mapping_rows.append(mapping)
    columns = ['raw_label','count_B1_rows','speakers_present','broad_ipa','class','base',
               'stress_position','mapping_status','notes','source']
    dump_csv(out / 'ipa_mapping.csv', columns, [[m[c] for c in columns] for m in mapping_rows])
    dump_csv(out / 'real_labels_by_speaker.csv', ['speaker','label','count'],
             [(s,l,c) for s, inventory in sorted(by_speaker.items()) for l,c in inventory.most_common()])
    dump_csv(out / 'empirical_lexicon.csv', ['word','B1_actual','B2_canonical','occurrences','example_stem'],
             [list(k)+[v,lexicon_examples[k]] for k,v in lexicon.most_common()])
    duration_rows = []
    for label, values in durations.items():
        values.sort()
        q = lambda t: values[int((len(values)-1)*t)]
        duration_rows.append([label,len(values),min(values),q(.01),q(.5),q(.99),max(values),sum(v<.02 for v in values),sum(v<.025 for v in values)])
    dump_csv(out / 'real_phone_durations.csv', ['label','n','min_s','p01_s','median_s','p99_s','max_s','under_20ms','under_25ms'], sorted(duration_rows))
    (out / 'rare_label_contexts.json').write_text(json.dumps(dict(rare_contexts),ensure_ascii=False,indent=2),encoding='utf-8')
    (out / 'B1_B2_word_examples.json').write_text(json.dumps(word_differences,ensure_ascii=False,indent=2),encoding='utf-8')
    duplicate_audio = [v for v in md5s.values() if len(v)>1]
    text_shared = [(t,sorted(s)) for t,s in utterance_texts.items() if len(s)>1]
    dump_csv(out / 'shared_texts.csv', ['normalized_text','speakers'], [(t,';'.join(s)) for t,s in text_shared])
    dump_csv(out / 'partitions.csv', ['partition','B1_files','wav_hours'], [(p,c['files'],c['seconds']/3600) for p,c in sorted(partitions.items())])
    # Store old QA reports separately; historical warnings are not new verified defects.
    qa = []
    for p in (folder / 'corpus_documents').rglob('!results.html'):
        b = p.read_bytes()
        try: text=b.decode('utf-8')
        except UnicodeDecodeError: text=b.decode('cp1251')
        text = re.sub(r'\s+',' ',html.unescape(re.sub('<[^>]+>',' ',text)))
        qa.append({'path':str(p.relative_to(root)), 'text':text})
    (out / 'historical_QA_reports.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
    summary = {'counts':dict(counts),'unique_B1_labels':len(inv),
               'nonempty_B1_labels':len(inv)-int('' in inv), 'B1_bad_files':bad_examples,
               'speakers_B1':{s:sum(v.values()) for s,v in by_speaker.items()},
               'metadata_by_speaker':{k:dict(v) for k,v in metadata_counts.items()},
               'B1_wave_hours':sum(v['seconds'] for v in partitions.values())/3600,
               'lexicon_entries':len(lexicon),'lexicon_words':len(set(k[0] for k in lexicon)),
               'word_comparison_note':'Raw sequence differences include composite symbols and boundary conventions, not an acoustic error rate.',
               'md5_scope':'Metadata MD5 values for B1-associated files only; not recomputed PCM hashes.',
               'no_frame_center_nonempty_intervals':dict(no_center),
               'metadata_audio_duplicate_groups':len(duplicate_audio),
               'metadata_audio_duplicate_examples':duplicate_audio[:20],
               'shared_text_groups_across_speakers':len(text_shared),
               'historical_QA_reports':len(qa),
               'mapping_status_counts':dict(collections.Counter(m['mapping_status'] for m in mapping_rows)),
               'safe_broad_label_counts':dict(eligible_labels),
               'lexicon_method':'Phone onsets inside Y1 interval; empirical and contextual. Boundary-crossing phones not resegmented; not a normative or fully word-aligned dictionary.',
               'limits':'Structural checks do not establish auditory boundary accuracy; broad IPA does not assert exact allophones.'}
    (out / 'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
