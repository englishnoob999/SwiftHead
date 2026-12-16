"""Exercise partial offline Hub snapshots and missing required model files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from huggingface_hub import constants
from swifthead.assets import resolve_model, load_model


class TestModelCache(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.cache = Path(td.name)
        self.repo = self.cache / 'models--example--model'
        self.commit = 'a' * 40
        self.snapshot = self.repo / 'snapshots' / self.commit
        self.snapshot.mkdir(parents=True)
        (self.repo / 'refs').mkdir()
        self.ref = self.repo / 'refs' / 'main'
        self.ref.write_text(self.commit)
        (self.repo / 'blobs').mkdir()
        blob = self.repo / 'blobs' / 'config'
        blob.write_text(json.dumps({'vocab_size': 4, 'hidden_size': 8}))
        (self.snapshot / 'config.json').symlink_to('../../blobs/config')
        env = patch.object(constants, 'HF_HUB_CACHE', str(self.cache))
        env.start(); self.addCleanup(env.stop)

    def test_partial_snapshot(self):
        # No README.md or .gitattributes; no snapshot_download call allowed.
        with patch('huggingface_hub.snapshot_download', side_effect=AssertionError('must not call')):
            self.assertEqual(resolve_model('example/model'), self.snapshot)
            with self.assertRaisesRegex(FileNotFoundError, 'No model download'):
                resolve_model('example/missing')

    def test_local_directory(self):
        self.assertEqual(resolve_model(self.snapshot), self.snapshot)
        (self.snapshot / 'config.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing config.json'):
            resolve_model(self.snapshot)

    def test_missing_absolute_path(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Model directory not found'):
            resolve_model(self.cache / 'missing')

    def test_without_ref(self):
        self.ref.unlink()
        self.assertEqual(resolve_model('example/model'), self.snapshot)
        (self.repo / 'snapshots' / ('b' * 40)).mkdir()
        with self.assertRaisesRegex(ValueError, 'Multiple cached snapshots'):
            resolve_model('example/model')

    def test_stale_main_does_not_silently_switch(self):
        self.ref.write_text('b' * 40)
        with self.assertRaisesRegex(FileNotFoundError, 'Cached main snapshot missing'):
            resolve_model('example/model')

    def test_broken_config_symlink(self):
        (self.repo / 'blobs' / 'config').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing config.json'):
            resolve_model('example/model')

    def test_load_partial_sharded_model(self):
        key = 'lm_head.weight'
        shard = 'model-00002-of-00002.safetensors'
        w = torch.arange(32, dtype=torch.float16).reshape(4, 8)
        blob = self.repo / 'blobs' / 'weights'
        save_file({key: w}, str(blob))
        (self.snapshot / shard).symlink_to('../../blobs/weights')
        (self.snapshot / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {key: shard, 'other.weight': 'model-00001-of-00002.safetensors'}}))
        actual, meta = load_model('example/model', 'cpu')
        self.assertTrue(torch.equal(actual, w))
        self.assertEqual(meta['n'], 4)
        blob.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing LM Head weight shard'):
            load_model('example/model', 'cpu')


if __name__ == '__main__':
    unittest.main()
