"""Repeat the lightweight repository study; no encoder weights are loaded."""
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from phoneme_embeddings.audio import read_wav
from phoneme_embeddings.segmentation import read_seg_b2
from phoneme_embeddings.alignment import frame_metadata, segment_means
from phoneme_embeddings.encoders.base import Frames
from transition_graph import initial_graph, transition, two_step_paths


def main():
    graph = initial_graph(ROOT / 'configs')
    for edge in graph['edges']:
        assert edge == transition(graph['labels'], edge['source'], edge['target'])
    paths = two_step_paths(graph['edges'])
    audio = read_wav(ROOT / 'data/examples/ata1101.wav')
    segments = read_seg_b2(ROOT / 'data/examples/ata1101.seg_B2', audio.duration)
    vectors = np.load(ROOT / 'data/examples/ata1101_no_av_embs.npy', allow_pickle=False)
    length = int(np.ceil(len(audio.samples) * 16000 / audio.sample_rate))
    edges = np.linspace(0, length / 16000, len(vectors) + 1)
    frames = Frames(vectors, np.column_stack((edges[:-1], edges[1:])))
    labels = ['_'.join(row['labels']) for row in frame_metadata(frames.intervals, segments, .001)]
    expected = (ROOT / 'data/examples/ata1101_no_av_ph.txt').read_text().splitlines()
    assert labels == expected
    means, _ = segment_means(frames, segments, 'none')
    metrics = json.loads((ROOT / 'src/phoneme_embeddings/classifier/recovery/metrics.json').read_text())
    verified = {}
    for model in ('VACXUXVEXO', 'RGCAIQYZHB'):
        with (ROOT / f'src/phoneme_embeddings/classifier/recovery/{model}_center_confusion.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.reader(stream))
        matrix = np.array([[int(value) for value in row[1:]] for row in rows[1:]])
        support, predicted, correct = matrix.sum(1), matrix.sum(0), matrix.diagonal()
        present, union = support > 0, support + predicted > 0
        actual = {'frames': int(matrix.sum()), 'accuracy': float(correct.sum()/matrix.sum()),
            'balanced_accuracy': float((correct[present]/support[present]).mean()),
            'macro_f1': float((2*correct[union]/(support+predicted)[union]).mean())}
        for key, value in actual.items():
            assert abs(value - metrics['local_test_center'][model][key]) < 1e-12
        verified[model] = actual
    parsed = 0
    for source in (ROOT / 'src').rglob('*.py'):
        ast.parse(source.read_text(encoding='utf-8-sig'))
        parsed += 1
    result = {'graph_labels': len(graph['labels']), 'graph_edges': len(graph['edges']),
        'two_step_routes': sum(len(value) for value in paths.values()),
        'control_embedding_shape': list(vectors.shape), 'control_segment_means_shape': list(means.shape),
        'regenerated_labels': len(labels), 'label_mismatches': 0,
        'saved_confusion_metrics_verified': verified, 'src_python_files_parsed': parsed,
        'checkpoint_inference_executed': False}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
