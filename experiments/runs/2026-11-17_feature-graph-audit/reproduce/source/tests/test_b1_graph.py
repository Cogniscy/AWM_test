import json
import unittest
from pathlib import Path


class GraphTests(unittest.TestCase):
    def test_holdout_never_occurs_in_train_edges_and_codes_are_shared(self):
        root=Path(__file__).resolve().parents[1]
        graph=json.loads((root/'configs/corpres_b1_graph_v1.json').read_text(encoding='utf-8'))
        held={tuple(p) for split in graph['application_holdout'].values() for p in split}
        train=graph['train_edges'];labels=graph['labels']
        codes={(e['feature'],str(e['from']),str(e['to'])) for e in train}
        self.assertFalse(held&{(e['source'],e['target']) for e in train})
        for edge in graph['edges']:
            a=labels[edge['source']]['features'];b=labels[edge['target']]['features']
            self.assertEqual([k for k in a if a[k]!=b[k]],[edge['feature']])
            if (edge['source'],edge['target']) in held:
                self.assertIn((edge['feature'],str(edge['from']),str(edge['to'])),codes)
        self.assertNotIn('a4',labels)
        self.assertNotIn('i4',labels)
        self.assertNotIn('vowel_variant',labels['a0']['features'])
