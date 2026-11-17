"""Strict B1 intervals and HuBERT-Soft center pooling, separate from legacy B2."""
from pathlib import Path
import numpy as np


def read_b1(path: Path, sample_rate: int, width: int, channels: int, samples: int):
    raw = path.read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('cp1251')
    params, markers, active = {}, [], False
    for line in text.splitlines():
        line = line.strip().lstrip('\ufeff')
        if line == '[LABELS]':
            active = True
        elif line.startswith('['):
            active = False
        elif active and line:
            offset, _, label = line.split(',', 2)
            offset = int(offset)
            if offset % (width * channels):
                raise ValueError('Unaligned byte boundary')
            point = offset // (width * channels)
            if not 0 <= point <= samples or markers and point <= markers[-1][0]:
                raise ValueError('Non-increasing or out-of-bounds boundary')
            markers.append((point, label.strip()))
        elif '=' in line:
            key, value = line.split('=', 1)
            params[key.strip()] = value.strip()
    expected = {'SAMPLING_FREQ': sample_rate, 'BYTE_PER_SAMPLE': width, 'N_CHANNEL': channels}
    if any(int(params.get(k, -1)) != v for k, v in expected.items()):
        raise ValueError('Annotation/WAV format mismatch')
    if not markers:
        raise ValueError('No markers')
    if 'N_LABEL' in params and int(params['N_LABEL']) != len(markers):
        raise ValueError('Annotation count mismatch')
    if markers[0][0] > 0:
        markers.insert(0, (0, ''))
    if markers[-1][0] < samples:
        markers.append((samples, ''))
    return [{'id': i, 'label': label, 'start_sample': a, 'end_sample': b,
             'start_sec': a/sample_rate, 'end_sec': b/sample_rate}
            for i, ((a,label),(b,_)) in enumerate(zip(markers,markers[1:]))]


def hubert_centers(count: int):
    # kernels 10,3,3,3,3,2,2; strides 5,2,2,2,2,2,2;
    # receptive field 400 samples, waveform padding 40 on either side.
    return (np.arange(count, dtype=np.float64)*320 + 160) / 16000


def pool_centers(vectors, segments):
    centers = hubert_centers(len(vectors))
    output, rows = [], []
    for segment in segments:
        selected = vectors[(centers >= segment['start_sec']) & (centers < segment['end_sec'])]
        row = None
        reason = 'empty_label' if not segment['label'] else 'no_frame_center' if not len(selected) else None
        if reason is None:
            row = len(output)
            output.append(selected.mean(axis=0))
        rows.append({**segment, 'row': row, 'frame_count': len(selected), 'exclusion': reason})
    return np.asarray(output, dtype=vectors.dtype).reshape(-1,vectors.shape[1]), rows
