"""Synthetic-data local tests; no real CLIP checkpoint, CUDA or Slurm required."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cache import choose_candidates, extract_chunks, load_cache
from common import RunLock, SOURCES, identity, read_json, save_json, save_torch, sha
from data import audit, inspect_image, split_rows
from reporting import choose_examples, evaluate, prediction_row
from training import calibrate, infer, metrics, select_threshold, train_arrays


class SplitTests(unittest.TestCase):
    def test_expected_full_counts_and_no_overlap(self):
        rows = [{'path': f'/{label}/{i}', 'label': label} for label in [0, 1] for i in range(162000)]
        splits = split_rows(rows)
        self.assertEqual([len(splits[k]) for k in ['train', 'validation', 'calibration']], [291600, 16200, 16200])
        paths = [r['path'] for group in splits.values() for r in group]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(splits['train'][:5], split_rows(rows)['train'][:5])

    def test_duplicate_corruption_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new('RGB', (20, 30), (10, 20, 30)).save(root / 'a.png')
            shutil.copy2(root / 'a.png', root / 'b.png')
            (root / 'bad.png').write_bytes(b'bad')
            rows = [{'path': str(root / p), 'label': 0} for p in ['a.png', 'b.png', 'bad.png']]
            accepted, rejected = audit(rows)
            self.assertEqual(len(accepted), 1)
            self.assertEqual({r['reason'] for r in rejected}, {'exact_duplicate', 'unreadable_image'})
            rows[1]['label'] = 1
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                audit(rows)


class CacheTests(unittest.TestCase):
    def test_interruption_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{'path': str(i), 'label': i % 2} for i in range(20)]
            def encoder(part):
                return np.array([[float(r['path'])] * 768 for r in part], np.float32)
            calls = []
            def interrupted(part):
                calls.extend(r['path'] for r in part)
                if int(part[0]['path']) >= 8:
                    raise RuntimeError('Simulated interruption')
                return encoder(part)
            with self.assertRaises(RuntimeError):
                extract_chunks(rows, root, 4, 0, interrupted, chunk_size=8)
            self.assertEqual(len(read_json(root / 'index.json')['chunks']), 1)
            resumed = []
            def callback(part):
                resumed.extend(r['path'] for r in part)
                return encoder(part)
            extract_chunks(rows, root, 4, 0, callback, chunk_size=8)
            self.assertNotIn('0', resumed)
            features, labels = load_cache(root, rows)
            np.testing.assert_array_equal(features[:, 0], np.arange(20))
            with self.assertRaises(ValueError):
                load_cache(root, list(reversed(rows)))
            index = read_json(root / 'index.json')
            (root / index['chunks'][0]['file']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                load_cache(root, rows)

    def test_nonfinite_features_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                extract_chunks([{'label': 0}], temp, 1, 0, lambda _: np.full((1, 768), np.nan))

    def test_benchmark_selection(self):
        rows = [dict(batch_size=64, status='passed', images_per_second=96),
                dict(batch_size=128, status='passed', images_per_second=100),
                dict(batch_size=256, status='rejected', images_per_second=110)]
        self.assertEqual(choose_candidates(rows)[0]['batch_size'], 64)
        rows[0]['images_per_second'] = 90
        self.assertEqual(choose_candidates(rows)[0]['batch_size'], 128)


class TrainingTests(unittest.TestCase):
    def arrays(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(600, 768)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.float32)
        return x[:500], y[:500], x[500:], y[500:]

    def config(self, epochs):
        return dict(seed=42, cpu_threads=1, head_batch_size=256, max_epochs=epochs, patience=5, min_delta=1e-4)

    def test_epoch_resume_matches_uninterrupted_training(self):
        import torch
        arrays = self.arrays()
        with tempfile.TemporaryDirectory() as temp:
            first, resumed = Path(temp) / 'first', Path(temp) / 'resumed'
            first.mkdir(); resumed.mkdir()
            train_arrays(self.config(4), first, *arrays, context='fixed')
            train_arrays(self.config(2), resumed, *arrays, context='fixed')
            train_arrays(self.config(4), resumed, *arrays, context='fixed')
            a = torch.load(first / 'last.pth', weights_only=False)
            b = torch.load(resumed / 'last.pth', weights_only=False)
            for key in a['head']:
                self.assertTrue(torch.equal(a['head'][key], b['head'][key]))
            self.assertEqual(a['history'], b['history'])
            self.assertTrue(read_json(first / 'training_complete.json')['checkpoint_reload_passed'])

    def test_early_stopping(self):
        with tempfile.TemporaryDirectory() as temp:
            c = self.config(10)
            c['patience'], c['min_delta'] = 2, 100
            train_arrays(c, Path(temp), *self.arrays(), context='fixed')
            result = read_json(Path(temp) / 'training_complete.json')
            self.assertEqual(result['epochs_completed'], 3)
            self.assertEqual(result['stop_reason'], 'early_stopping')

    def test_threshold_ties_and_metrics(self):
        y = np.array([0, 0, 1, 1], np.float32)
        p = np.array([.1, .2, .8, .9], np.float32)
        self.assertEqual(select_threshold(y, p), .5)
        tied = np.array([.5] * 4, np.float32)
        self.assertEqual(metrics(y, tied)['auroc'], .5)
        self.assertEqual(metrics(y, tied)['ap'], .5)
        self.assertEqual(metrics(y, p, .5)['auroc'], metrics(y, p, .8)['auroc'])
        self.assertIn('denominator', metrics(y, p, 1)['notes'])
        row = prediction_row('source', {'path': 'image', 'label': 1}, .3, .2)
        self.assertEqual(row['calibrated_prediction'], 'AI-Generated')
        self.assertEqual(row['calibrated_confidence'], .3)

    def test_stage_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            with RunLock(temp):
                with self.assertRaises(FileExistsError):
                    with RunLock(temp):
                        pass
            self.assertFalse((Path(temp) / '.stage.lock').exists())


class EndToEndTests(unittest.TestCase):
    def test_synthetic_calibration_and_evaluation_outputs(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            out = Path(os.getenv('UFD_FULL_TEST_OUTPUT', temp))
            out.mkdir(parents=True, exist_ok=True)
            tests = {}
            number = 0
            for source in SOURCES:
                rows = []
                for label in (0, 1):
                    for i in range(3):
                        path = out / 'synthetic_images' / source / f'{label}_{i}.png'
                        path.parent.mkdir(parents=True, exist_ok=True)
                        number += 1
                        Image.new('RGB', (50, 30), (number, 40, 80)).save(path)
                        rows.append({'path': str(path), 'label': label, **inspect_image(path)})
                tests[source] = rows
            def encode(part):
                x = np.zeros((len(part), 768), np.float32)
                x[:, 0] = [2 if r['label'] else -2 for r in part]
                return x
            for source, rows in tests.items():
                extract_chunks(rows, out / f'features/test_{source}', 4, 0, encode)
            calibration = tests['SD_v1.4']
            extract_chunks(calibration, out / 'features/calibration', 4, 0, encode)
            save_json(out / 'manifest.json', {'calibration': calibration})
            head = torch.nn.Linear(768, 1)
            with torch.no_grad():
                head.weight.zero_(); head.weight[0, 0] = 1; head.bias.zero_()
            save_torch(out / 'best.pth', head.state_dict())
            save_json(out / 'training_complete.json', {'checkpoint_sha256': sha(out / 'best.pth'),
                       'epochs_completed': 2, 'best_epoch': 2, 'stop_reason': 'maximum_epochs'})
            save_json(out / 'example_manifest.json', choose_examples(tests))
            c = {'cpu_threads': 1}
            calibrate(c, out)
            evaluate(c, out, tests)
            with (out / 'predictions.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 48)
            self.assertEqual(len(list((out / 'panels').glob('*.png'))), 8)
            self.assertEqual(read_json(out / 'summary.json')['default']['accuracy']['avg8'], 1)
            with (out / 'metrics_by_source.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 16)
            for path in list((out / 'plots').glob('*.png')) + list((out / 'panels').glob('*.png')):
                with Image.open(path) as image:
                    image.verify()
            for path in out.glob('*'):
                if path.suffix in {'.md', '.csv', '.json'}:
                    text = path.read_text()
                    self.assertFalse(any('\u4e00' <= ch <= '\u9fff' for ch in text), str(path))
            with self.assertRaises(ValueError):
                prediction_row('source', {'path': 'test', 'label': 0}, float('nan'), .5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
