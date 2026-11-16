"""Check tamper detection and manuscript freshness without running TeX or ML."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_paper import freshness_errors, source_hashes
from research_common import artifact_inventory, save_json, sha256, validate_record


class ResearchRecordTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'result.csv').write_text('x,y\n1,2\n')
        self.record = {'schema_version': 1, 'run_id': 'test', 'status': 'completed',
            'kind': 'corpus_audit', 'created_utc': '2026-11-16T00:00:00Z',
            'code': {'commit': 'a'*40, 'dirty': False}, 'environment': {'python': 'test'},
            'randomness': {'seeds': [], 'note': 'No randomness'}, 'data': [], 'models': [],
            'commands': ['python audit.py'], 'artifacts': artifact_inventory(self.root),
            'reproducibility': {'level': 'test', 'limitations': []}}
        save_json(self.root / 'manifest.json', self.record)

    def test_changed_result_is_rejected(self):
        self.assertEqual(validate_record(self.root), [])
        (self.root / 'result.csv').write_text('x,y\n1,999\n')
        self.assertTrue(any('artifact mismatch' in x for x in validate_record(self.root)))

    def test_dirty_code_requires_retained_source(self):
        self.record['code']['dirty'] = True
        save_json(self.root / 'manifest.json', self.record)
        self.assertTrue(any('source snapshot' in x for x in validate_record(self.root)))

    def test_completed_training_requires_model_identity_and_seed(self):
        self.record['kind'] = 'training'
        save_json(self.root / 'manifest.json', self.record)
        errors = validate_record(self.root)
        self.assertTrue(any('requires models' in x for x in errors))
        self.assertTrue(any('seed required' in x for x in errors))

    def test_tex_change_invalidates_current_pdf(self):
        (self.root / 'main.tex').write_text('first version')
        (self.root / 'current.pdf').write_bytes(b'%PDF-test')
        save_json(self.root / 'build_manifest.json', {'sources': source_hashes(self.root),
            'pdf_sha256': sha256(self.root / 'current.pdf')})
        self.assertEqual(freshness_errors(self.root), [])
        (self.root / 'main.tex').write_text('second version')
        self.assertTrue(any('sources changed' in x for x in freshness_errors(self.root)))


if __name__ == '__main__':
    unittest.main()
