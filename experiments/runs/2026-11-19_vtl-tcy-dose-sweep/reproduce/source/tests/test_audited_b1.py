import tempfile
import unittest
from pathlib import Path
import numpy as np
from phoneme_embeddings.audited_b1 import read_b1, pool_centers, hubert_centers


class AuditedB1Tests(unittest.TestCase):
    def test_byte_conversion_and_final_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.seg_B1'
            path.write_text('[PARAMETERS]\nSAMPLING_FREQ=22050\nBYTE_PER_SAMPLE=2\nN_CHANNEL=1\n[LABELS]\n0,0,a\n882,0,\n',encoding='utf-8')
            result=read_b1(path,22050,2,1,441)
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]['end_sec'],.02)
            path.write_text(path.read_text()+'440,0,b\n')
            with self.assertRaises(ValueError): read_b1(path,22050,2,1,441)

    def test_short_segment_not_zero_and_half_open_selection(self):
        vectors=np.array([[1.,2.],[3.,4.]],dtype=np.float32)
        segments=[{'label':'a','start_sec':0.,'end_sec':.005},
                  {'label':'b','start_sec':.01,'end_sec':.03},
                  {'label':'','start_sec':.03,'end_sec':.05}]
        means,rows=pool_centers(vectors,segments)
        np.testing.assert_allclose(hubert_centers(2),[.01,.03])
        np.testing.assert_array_equal(means,[[1.,2.]])
        self.assertEqual(rows[0]['exclusion'],'no_frame_center')
        self.assertEqual(rows[2]['exclusion'],'empty_label')
