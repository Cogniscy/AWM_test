import gzip
import hashlib
import io
import pathlib
import tarfile
import tempfile
import unittest

from audit_corpres import PartsReader, decode, segmentation
from compare_representations import normalize
from frame_alignment import frame_count, geometry, select_frames, support


class InspectionTests(unittest.TestCase):
    def test_gzip_tar_crosses_part_boundaries(self):
        data = io.BytesIO()
        payload = 'фонетика'.encode('utf-8')
        with tarfile.open(fileobj=data, mode='w') as archive:
            member = tarfile.TarInfo('CORPRES/example.txt')
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        compressed = gzip.compress(data.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for start in range(0, len(compressed), 17):
                path = pathlib.Path(tmp) / str(start)
                path.write_bytes(compressed[start:start+17])
                paths.append(path)
            raw = PartsReader(paths)
            with gzip.GzipFile(fileobj=raw) as unpacked:
                with tarfile.open(fileobj=unpacked, mode='r|') as archive:
                    member = next(iter(archive))
                    self.assertEqual(archive.extractfile(member).read(), payload)
                while unpacked.read(1024):
                    pass
            self.assertEqual(raw.tell(), len(compressed))
            self.assertEqual(len(raw.hashes), len(paths))
            self.assertEqual(raw.hashes[0]['sha256'], hashlib.sha256(paths[0].read_bytes()).hexdigest())
            raw.close()

    def test_segmentation_preserves_commas_and_empty_labels(self):
        text = '[PARAMETERS]\r\r\nBYTE_PER_SAMPLE=2\r\r\n[LABELS]\r\r\n0,8,слово,\r\r\n4,8,\r\r\n'
        params, rows, malformed = segmentation(text)
        self.assertEqual(params['BYTE_PER_SAMPLE'], '2')
        self.assertEqual(rows, [[0,8,'слово,'],[4,8,'']])
        self.assertFalse(malformed)
        self.assertEqual(decode('текст'.encode('cp1251'))[0], 'текст')

    def test_representation_normalization_keeps_repeated_phones(self):
        rows = [[4,32,'a0 '],[8,32,'a0'],[12,32,''],[16,32,'']]
        spans, invalid = normalize(rows,2,8)
        self.assertEqual(spans,[['',[0,2]],['a0',[2,4]],['a0',[4,6]],['',[6,8]]])
        self.assertFalse(invalid)
        self.assertTrue(normalize([[8,32,'t'],[4,32,'a0']],2,10)[1])

    def test_model_specific_padding_and_short_phones(self):
        kernels, strides = [10,3,3,3,3,2,2], [5,2,2,2,2,2,2]
        self.assertEqual(geometry(kernels,strides),(320,400))
        self.assertEqual(frame_count(16000,kernels,strides),49)
        self.assertEqual(frame_count(16000,kernels,strides,40,40),50)
        self.assertAlmostEqual(float(support(0,16000,kernels,strides)[1]),.0125)
        self.assertAlmostEqual(float(support(0,16000,kernels,strides,40)[1]),.01)
        self.assertTrue(select_frames(0,110,22050,49,16000,kernels,strides)['empty'])


if __name__ == '__main__':
    unittest.main()
