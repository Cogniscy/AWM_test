"""Stream split CORPRES tar.gz, index annotations, and check structural consistency.

Python 3.7+, standard library only. Audio is never extracted in full.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import pathlib
import sqlite3
import sys
import tarfile
import time
import wave


class PartsReader(io.RawIOBase):
    def __init__(self, paths):
        self.paths = paths
        self.index = 0
        self.handle = None
        self.position = 0
        self.hashes = []
        self.digest = None

    def readable(self):
        return True

    def tell(self):
        return self.position

    def read(self, size=-1):
        if size < 0:
            raise ValueError('Unbounded archive read disabled')
        result = bytearray()
        while len(result) < size:
            if self.handle is None:
                if self.index >= len(self.paths):
                    break
                self.handle = self.paths[self.index].open('rb')
                self.digest = hashlib.sha256()
            chunk = self.handle.read(size - len(result))
            if chunk:
                self.digest.update(chunk)
                self.position += len(chunk)
                result.extend(chunk)
            else:
                self.hashes.append({'name': self.paths[self.index].name,
                                    'bytes': self.paths[self.index].stat().st_size,
                                    'sha256': self.digest.hexdigest()})
                self.handle.close()
                self.handle = None
                self.index += 1
        return bytes(result)

    def readinto(self, buffer):
        result = self.read(len(buffer))
        buffer[:len(result)] = result
        return len(result)

    def close(self):
        if self.handle is not None:
            self.handle.close()
        super().close()


def decode(data):
    for encoding in ('utf-8-sig', 'cp1251'):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            pass
    raise ValueError('Neither UTF-8 nor CP1251')


def segmentation(text):
    parameters, rows, malformed = {}, [], []
    in_labels = False
    for line in text.replace('\r', '\n').splitlines():
        line = line.strip('\ufeff')
        if not line.strip():
            continue
        if line.strip() == '[LABELS]':
            in_labels = True
        elif in_labels:
            fields = line.split(',', 2)
            try:
                rows.append([int(fields[0]), int(fields[1]), fields[2]])
            except (ValueError, IndexError):
                malformed.append(line[:200])
        elif '=' in line:
            key, value = line.split('=', 1)
            parameters[key.strip()] = value.strip()
    return parameters, rows, malformed


def dump_csv(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parts-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-members', type=int, default=0)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    output = pathlib.Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    db_path = output / 'corpres_index.sqlite'
    if db_path.exists():
        raise SystemExit('Use a fresh output directory; index already exists')
    parts = sorted(pathlib.Path(args.parts_dir).glob('CORPRES.tar.gz.part_*'))
    if not parts:
        raise SystemExit('No archive parts found')
    db = sqlite3.connect(str(db_path))
    db.executescript('''
        PRAGMA journal_mode=WAL;
        CREATE TABLE files(path TEXT PRIMARY KEY, stem TEXT, speaker TEXT, ext TEXT, bytes INTEGER);
        CREATE TABLE wav(stem TEXT PRIMARY KEY, sr INTEGER, n INTEGER, channels INTEGER,
                         width INTEGER, duration REAL);
        CREATE TABLE metadata(stem TEXT, kind TEXT, content TEXT, PRIMARY KEY(stem,kind));
        CREATE TABLE layers(stem TEXT, layer TEXT, parameters TEXT, rows TEXT,
                            encoding TEXT, PRIMARY KEY(stem,layer));
        CREATE TABLE issues(stem TEXT, category TEXT, detail TEXT);
        CREATE INDEX file_stem ON files(stem);
    ''')
    counts = collections.Counter()
    labels = collections.defaultdict(collections.Counter)
    encodings = collections.Counter()
    layer_stats = collections.defaultdict(collections.Counter)
    started = time.time()
    last_update = started
    full = True

    def issue(stem, category, detail):
        db.execute('INSERT INTO issues VALUES(?,?,?)', (stem, category, str(detail)[:3000]))

    raw = PartsReader(parts)
    with gzip.GzipFile(fileobj=raw) as compressed:
        with tarfile.open(fileobj=compressed, mode='r|') as archive:
            for number, member in enumerate(archive, 1):
                if args.max_members and number > args.max_members:
                    full = False
                    break
                counts['tar_members'] += 1
                if not member.isfile():
                    continue
                path = pathlib.PurePosixPath(member.name)
                stem = str(path.with_suffix(''))
                ext = path.suffix
                speaker = path.parts[1] if len(path.parts) > 2 else ''
                try:
                    db.execute('INSERT INTO files VALUES(?,?,?,?,?)',
                               (member.name, stem, speaker, ext, member.size))
                except sqlite3.IntegrityError:
                    issue(stem, 'duplicate_archive_path', member.name)
                counts['files'] += 1
                try:
                    if ext == '.wav':
                        header = archive.extractfile(member).read(min(member.size, 65536))
                        with wave.open(io.BytesIO(header), 'rb') as audio:
                            sr, n = audio.getframerate(), audio.getnframes()
                            db.execute('INSERT OR REPLACE INTO wav VALUES(?,?,?,?,?,?)',
                                       (stem, sr, n, audio.getnchannels(), audio.getsampwidth(), n / sr))
                    elif ext in ('.json', '.meta'):
                        if member.size > 16 * 1024 * 1024:
                            raise ValueError('Metadata exceeds 16 MiB limit')
                        text, encoding = decode(archive.extractfile(member).read())
                        obj = json.loads(text)
                        db.execute('INSERT OR REPLACE INTO metadata VALUES(?,?,?)',
                                   (stem, ext, json.dumps(obj, ensure_ascii=False)))
                        encodings[ext + ':' + encoding] += 1
                    elif ext.startswith('.seg_'):
                        if member.size > 16 * 1024 * 1024:
                            raise ValueError('Segmentation exceeds 16 MiB limit')
                        text, encoding = decode(archive.extractfile(member).read())
                        params, rows, malformed = segmentation(text)
                        layer = ext[5:]
                        encodings[ext + ':' + encoding] += 1
                        layer_stats[layer]['files'] += 1
                        layer_stats[layer]['rows'] += len(rows)
                        if malformed:
                            issue(stem, layer + ':malformed_rows', malformed[:5])
                        if 'N_LABEL' in params and int(params['N_LABEL']) != len(rows):
                            issue(stem, layer + ':N_LABEL_mismatch', (params['N_LABEL'], len(rows)))
                        positions = [r[0] for r in rows]
                        if any(b < a for a, b in zip(positions, positions[1:])):
                            issue(stem, layer + ':decreasing_offsets', '')
                        if any(b == a for a, b in zip(positions, positions[1:])):
                            issue(stem, layer + ':duplicate_offsets', '')
                        if any(a < 0 for a in positions):
                            issue(stem, layer + ':negative_offsets', '')
                        if layer in ('B1', 'B2', 'B3', 'R2', 'G2'):
                            labels[layer].update(r[2] for r in rows)
                        # Pitch periods can be very numerous; validate them but retain only summary.
                        stored_rows = rows if layer != 'G1' else rows[:2] + rows[-2:]
                        db.execute('INSERT OR REPLACE INTO layers VALUES(?,?,?,?,?)',
                                   (stem, layer, json.dumps(params),
                                    json.dumps(stored_rows, ensure_ascii=False), encoding))
                    elif (ext.lower() in ('.txt', '.md', '.pdf', '.csv', '.html', '.htm', '.doc', '.docx', '.xls', '.xlsx')
                          or 'readme' in path.name.lower()):
                        counts['document_candidates'] += 1
                        if member.size <= 16 * 1024 * 1024:
                            destination = (output / 'corpus_documents').joinpath(*path.parts)
                            if '..' not in path.parts and not path.is_absolute():
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                destination.write_bytes(archive.extractfile(member).read())
                except Exception as exc:
                    issue(stem, 'parse_error:' + ext, repr(exc))
                now = time.time()
                if now - last_update > 10:
                    db.commit()
                    print(json.dumps({'stage': 'scan', 'members': number,
                                      'compressed_MiB': round(raw.tell() / 1048576, 1),
                                      'elapsed_seconds': round(now - started)}, ensure_ascii=False), flush=True)
                    last_update = now
        if full:
            # Read through gzip trailer to check CRC and all concatenated data.
            while compressed.read(1024 * 1024):
                pass
    raw.close()
    db.commit()
    print('SCAN COMPLETE; checking joins', flush=True)
    comparison = collections.Counter()
    durations = collections.defaultdict(list)
    coverage = collections.defaultdict(collections.Counter)
    speaker_labels = collections.defaultdict(collections.Counter)
    metadata_variants = collections.defaultdict(collections.Counter)
    for stem, kind, content, sr, n, channels, width in db.execute('''
        SELECT m.stem,m.kind,m.content,w.sr,w.n,w.channels,w.width
        FROM metadata m LEFT JOIN wav w ON m.stem=w.stem
        ORDER BY m.stem,m.kind'''):
        obj = json.loads(content)
        # Prefer .json where both JSON representations exist.
        if kind == '.meta' and db.execute("SELECT 1 FROM metadata WHERE stem=? AND kind='.json'", (stem,)).fetchone():
            continue
        speaker = stem.split('/')[1]
        coverage[speaker]['metadata'] += 1
        for key in ('speaker_name', 'sex', 'language', 'style', 'emo'):
            metadata_variants[key][str(obj.get(key))] += 1
        if sr is None:
            issue(stem, 'metadata_without_wav', kind)
        else:
            comparison['metadata_wav_compared'] += 1
            for key, actual in [('wave_sr', sr), ('wave_n_samples', n), ('wave_n_channels', channels)]:
                if key in obj and obj[key] != actual:
                    issue(stem, 'metadata_wav_mismatch:' + key, (obj[key], actual))
        for layer, spans in obj.get('segmentations', {}).items():
            if layer == 'B2':
                coverage[speaker]['B2_metadata_utterances'] += 1
                for label, (a, b) in spans:
                    speaker_labels[speaker][label] += 1
                    if sr and b > a:
                        durations[label].append((b - a) / sr)
            bad = [entry for entry in spans if len(entry) != 2 or len(entry[1]) != 2
                   or entry[1][0] < 0 or entry[1][1] <= entry[1][0]
                   or (n is not None and entry[1][1] > n)]
            if bad:
                issue(stem, layer + ':invalid_metadata_spans', bad[:5])
            if any(b[1][0] < a[1][1] for a, b in zip(spans, spans[1:])):
                issue(stem, layer + ':metadata_overlap', '')
            match = db.execute('SELECT parameters,rows FROM layers WHERE stem=? AND layer=?', (stem, layer)).fetchone()
            if match and layer != 'G1' and n is not None:
                params, rows = json.loads(match[0]), json.loads(match[1])
                stride = int(params.get('BYTE_PER_SAMPLE', width or 2)) * int(params.get('N_CHANNEL', channels or 1))
                if any(row[0] % stride for row in rows):
                    issue(stem, layer + ':unaligned_byte_offset', stride)
                expected = [[row[2], [row[0] // stride,
                            rows[i + 1][0] // stride if i + 1 < len(rows) else n]]
                            for i, row in enumerate(rows)]
                expected = [entry for entry in expected if entry[1][1] > entry[1][0]]
                comparison[layer + ':metadata_seg_compared'] += 1
                if expected != spans:
                    comparison[layer + ':metadata_seg_mismatch'] += 1
                    issue(stem, layer + ':metadata_seg_mismatch', 'See SQLite records')
    for stem, layer, params, rows, n, sr in db.execute('''
        SELECT l.stem,l.layer,l.parameters,l.rows,w.n,w.sr FROM layers l
        LEFT JOIN wav w ON l.stem=w.stem'''):
        params, rows = json.loads(params), json.loads(rows)
        if n is None:
            issue(stem, layer + ':annotation_without_wav', '')
            continue
        stride = int(params.get('BYTE_PER_SAMPLE', 2)) * int(params.get('N_CHANNEL', 1))
        if any(r[0] > n * stride for r in rows):
            issue(stem, layer + ':offset_past_wave_end', '')
        if int(params.get('SAMPLING_FREQ', sr)) != sr:
            issue(stem, layer + ':sampling_frequency_mismatch', params.get('SAMPLING_FREQ'))
    db.commit()
    for layer, inventory in labels.items():
        dump_csv(output / ('labels_' + layer + '.csv'), ['label', 'count'], inventory.most_common())
    speaker_rows = list(db.execute('''
        SELECT f.speaker,COUNT(*),SUM(w.duration),MIN(w.sr),MAX(w.sr),
        MIN(w.channels),MAX(w.channels) FROM wav w JOIN files f
        ON f.stem=w.stem AND f.ext='.wav' GROUP BY f.speaker ORDER BY f.speaker'''))
    dump_csv(output / 'speakers.csv', ['speaker', 'wav_files', 'duration_seconds', 'sr_min', 'sr_max', 'channels_min', 'channels_max'], speaker_rows)
    dump_csv(output / 'labels_by_speaker.csv', ['speaker', 'label', 'count'],
             [(s, l, c) for s, inv in sorted(speaker_labels.items()) for l, c in inv.most_common()])
    dump_csv(output / 'issues.csv', ['stem', 'category', 'detail'], db.execute('SELECT * FROM issues ORDER BY category,stem'))
    dump_csv(output / 'files.csv', ['path', 'stem', 'speaker', 'extension', 'bytes'], db.execute('SELECT * FROM files ORDER BY path'))
    def quantile(values, q):
        return values[min(len(values) - 1, int((len(values) - 1) * q))]
    duration_rows = []
    for label, values in sorted(durations.items()):
        values.sort()
        duration_rows.append([label, len(values), min(values), quantile(values, .01), quantile(values, .5),
                              quantile(values, .99), max(values), sum(v < .02 for v in values), sum(v < .025 for v in values)])
    dump_csv(output / 'phone_durations.csv', ['label', 'n', 'min_s', 'p01_s', 'median_s', 'p99_s', 'max_s', 'under_20ms', 'under_25ms'], duration_rows)
    summary = {
        'complete_archive_scan': full, 'gzip_crc_checked': full,
        'part_hashes': raw.hashes, 'counts': dict(counts),
        'extensions': dict(db.execute('SELECT ext,COUNT(*) FROM files GROUP BY ext')),
        'wav_formats': list(db.execute('SELECT sr,channels,width,COUNT(*) FROM wav GROUP BY sr,channels,width')),
        'total_wav_hours': db.execute('SELECT SUM(duration)/3600 FROM wav').fetchone()[0],
        'speakers': speaker_rows,
        'metadata_values': {k: dict(v) for k, v in metadata_variants.items()},
        'coverage_by_speaker': {k: dict(v) for k, v in coverage.items()},
        'annotation_layers': {k: dict(v) for k, v in layer_stats.items()},
        'encodings': dict(encodings), 'comparisons': dict(comparison),
        'issues_by_category': dict(db.execute('SELECT category,COUNT(*) FROM issues GROUP BY category')),
        'elapsed_seconds': time.time() - started,
        'limitations': ['Structural consistency only; no expert auditory boundary validation.',
                       'G1 pitch rows checked in stream; only first/last rows retained in SQLite.',
                       'Missing paired records in bounded runs do not establish missing corpus files.']}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
