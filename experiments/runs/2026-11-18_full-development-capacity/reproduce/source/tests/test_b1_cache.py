import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from phoneme_embeddings.b1_cache import B1Cache


class CacheTests(unittest.TestCase):
    def test_transient_windows_rename_denial_is_retried(self):
        from phoneme_embeddings.b1_cache import atomic_json
        import os
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'progress.json'
            original=os.replace;attempts=[]
            def transient(source,target):
                attempts.append(1)
                if len(attempts)<3:raise PermissionError('temporary read handle')
                return original(source,target)
            with patch('phoneme_embeddings.b1_cache.os.replace',side_effect=transient),patch('phoneme_embeddings.b1_cache.time.sleep'):
                atomic_json(path,{'complete':True})
            self.assertEqual(len(attempts),3)
            self.assertTrue(path.is_file())

    def example(self,cache,stem='CORPRES/speaker/u'):
        return cache.store(stem,{'wav':'abc','b1':'def'},np.ones((2,3)),np.ones((1,3)),
                           np.array([.01,.03]),[{'row':0}],{'seconds':.1})

    def test_restart_preserves_valid_and_rejects_changed_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            self.example(B1Cache(directory,{'model':'a','pooling':'center'}))
            restarted=B1Cache(directory,{'model':'a','pooling':'center'})
            self.assertIsNotNone(restarted.load('CORPRES/speaker/u',{'wav':'abc','b1':'def'}))
            self.assertIsNone(restarted.load('CORPRES/speaker/u',{'wav':'changed','b1':'def'}))
            with self.assertRaises(ValueError):B1Cache(directory,{'model':'b','pooling':'center'})

    def test_interruption_between_array_and_marker_recomputes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=B1Cache(directory,{'model':'a'});self.example(cache)
            arrays,marker=cache.paths('CORPRES/speaker/u')
            marker.unlink()
            self.assertIsNone(cache.load('CORPRES/speaker/u',{'wav':'abc','b1':'def'}))
            self.example(cache)
            arrays.write_bytes(b'truncated')
            self.assertIsNone(cache.load('CORPRES/speaker/u',{'wav':'abc','b1':'def'}))
            self.example(cache)
            self.assertIsNotNone(cache.load('CORPRES/speaker/u',{'wav':'abc','b1':'def'}))

    def test_partial_junk_ignored_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=B1Cache(directory,{'model':'a'})
            (Path(directory)/'orphan.partial').write_bytes(b'partial')
            with self.assertRaises(ValueError):
                cache.store('u',{},np.array([[np.nan]]),np.ones((1,1)),np.array([.01]),[{'row':0}],{})
            with self.assertRaises(ValueError):cache.paths('../outside')
