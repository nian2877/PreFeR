"""CPU regression tests for portable inputs and deterministic batch coverage."""
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from prefer.config import load_config
from prefer.data import Store, groups
from prefer.prepare import prepare, extract_packages


class DataContractTests(unittest.TestCase):
    def test_all_published_configs_construct(self):
        from prefer.model import PreFeR
        root = Path(__file__).resolve().parents[1]
        for path in sorted((root / 'configs').glob('*.yaml')):
            config = load_config(path)
            self.assertGreater(config['lr'], 0)
            model = PreFeR(config)
            self.assertEqual(tuple(model.slot_attention.shape), (4, 768))

    def test_move_change_and_reprepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            source = root / 'charades'
            for folder in ('FeatureData', 'TextData'):
                (source / folder).mkdir(parents=True)
            rng = np.random.RandomState(1)
            video = source / 'FeatureData/charades_clip_L14.h5'
            with h5py.File(video, 'w') as h:
                for name in ('a', 'b', 'c'):
                    h[name] = rng.randn(3, 768).astype('float32')
            with h5py.File(source / 'TextData/charades_clip_L14.h5', 'w') as h:
                for name in ('a#0', 'a#1', 'b#0', 'c#0'):
                    h[name] = rng.randn(2, 768).astype('float32')
            (source / 'TextData/charadestrain.caption.txt').write_text('a#0 one\na#1 two\nb#0 three\n')
            (source / 'TextData/charadesval.caption.txt').write_text('c#0 four\n')
            with patch.dict('prefer.prepare.COUNTS', charades=((2, 3), (1, 1))):
                initial = prepare('charades', root)
                moved = Path(tmp) / 'moved'
                shutil.copytree(root, moved)
                store = Store(moved, 'charades', 'train')
                before = store.video_batch([0], 'cpu')['sample128'][0].clone()
                store.close()
                changed = moved / 'charades/FeatureData/charades_clip_L14.h5'
                with h5py.File(changed, 'r+') as h:
                    h['a'][0] = -h['a'][0]
                with self.assertRaisesRegex(ValueError, 'Prepared input changed'):
                    Store(moved, 'charades', 'train')
                updated = prepare('charades', moved)
                self.assertNotEqual(initial['fingerprint'], updated['fingerprint'])
                store = Store(moved, 'charades', 'train')
                self.assertFalse(torch.equal(before, store.video_batch([0], 'cpu')['sample128'][0]))
                store.close()

    def test_qvhighlights_npz_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'qvhighlights'
            (source / 'clip_text').mkdir(parents=True)
            (source / 'prepared').mkdir()
            projection = np.eye(512, dtype='float32')
            np.save(source / 'prepared/text_projection.npy', projection)
            rng = np.random.RandomState(2)
            with h5py.File(source / 'real_slowfast_clip.h5', 'w') as h:
                for video in ('train_video', 'val_video'):
                    h[video] = rng.randn(5, 2816).astype('float32')
            originals = {}
            for i, split in enumerate(('train', 'val')):
                tokens = rng.randn(i + 2, 512).astype('float32')
                originals[split] = tokens
                np.savez(source / f'clip_text/qid{i}.npz', last_hidden_state=tokens,
                         pooler_output=tokens[-1])
                row = dict(vid=f'{split}_video_0_10', qid=i, query='sample query')
                (source / f'highlight_{split}_release.jsonl').write_text(json.dumps(row) + '\n')
            with patch.dict('prefer.prepare.COUNTS', qvhighlights=((1, 1), (1, 1))):
                prepare('qvhighlights', root)
                store = Store(root, 'qvhighlights', 'train')
                raw = store.query_batch([0], 'cpu')
                self.assertEqual(store.qids, ['train_video#0'])
                self.assertEqual(raw['tokens'].shape, (1, 2, 768))
                self.assertEqual(torch.count_nonzero(raw['tokens'][:, :, 512:]).item(), 0)
                self.assertEqual(raw['tc_teacher_eos'].shape, (1, 512))
                self.assertEqual(store.video_batch([0], 'cpu')['sample128'][0].shape, (1, 128, 768))
                store.close()

    def test_hard_batches_preserve_coverage(self):
        n = 397
        graph = np.array([[(i + j) % n for j in range(1, 33)] for i in range(n)])
        first = list(groups(n, 1, 7, graph))
        second = list(groups(n, 1, 7, graph))
        seen = np.concatenate([rows for rows, _ in first])
        expected = np.random.RandomState(1 + 7 * 1009).permutation(n)[:384]
        np.testing.assert_array_equal(np.sort(seen), np.sort(expected))
        self.assertEqual(len(set(seen)), 384)
        for (a, hits_a), (b, hits_b) in zip(first, second):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(hits_a, hits_b)

    def test_archive_paths_cannot_escape(self):
        for name in ('../outside.txt', '..\\outside.txt', '/absolute.txt'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with zipfile.ZipFile(root / 'bad.zip', 'w') as z:
                    z.writestr(name, 'test')
                with self.assertRaisesRegex(ValueError, 'Unsafe archive'):
                    extract_packages(root)


if __name__ == '__main__':
    unittest.main()
