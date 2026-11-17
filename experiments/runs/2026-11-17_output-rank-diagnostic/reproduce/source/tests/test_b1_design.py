import importlib.util
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
spec=importlib.util.spec_from_file_location('b1_design',Path(__file__).resolve().parents[1]/'scripts/build_b1_design.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class DesignTests(unittest.TestCase):
    def test_text_families_ignore_case_punctuation_and_annotations(self):
        self.assertEqual(module.text_key([[0,1,'Hello, WORLD!']]),module.text_key([[0,1,'hello [noise] world']]))
        self.assertNotEqual(module.text_key([[0,1,'hello world']]),module.text_key([[0,1,'hello other']]))

    def test_count_grid_and_order_checks(self):
        params={'SAMPLING_FREQ':22050,'N_CHANNEL':1,'BYTE_PER_SAMPLE':2,'N_LABEL':2}
        self.assertIsNone(module.audit_rows(params,[[0,0,'a'],[440,0,'']],(22050,220,1,2)))
        self.assertEqual(module.audit_rows(params,[[0,0,'a'],[439,0,'']],(22050,220,1,2)),'unaligned_byte_boundary')
        self.assertEqual(module.audit_rows(params,[[0,0,'a'],[0,0,'']],(22050,220,1,2)),'nonincreasing')
