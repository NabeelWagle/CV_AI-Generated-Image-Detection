"""Synthetic local checks. No real-image training scores or GPU claims are produced."""
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, SEEDS, SOURCES, identity, read_json, save_json, sha, seed_all, tensor_hash
from data import inspect_cache, validate_reference
from models import Detector, autoencoder, frozen_hash
from reporting import evaluate_seed, prediction_row
from run_experiment import (calibrate_all, context_for, evaluate_all, lock_entry, prepare,
                            train_all, validate_run, verify_lock)
from training import fit, infer, load_detector, metrics, select_threshold
from export_results import export_results


def protocol(experiment='E3', epochs=2):
    p = read_json(ROOT / 'experiment.json')
    p.update(experiment=experiment, name={'E1': 'Raw CLIP + MLP', 'E2': 'GFRE residual + Linear',
                                        'E3': 'GFRE residual + MLP'}[experiment],
             residual=experiment != 'E1', kind='linear' if experiment == 'E2' else 'mlp')
    p['ae'].update(max_epochs=epochs, batch_size=8)
    p['classifier'].update(max_epochs=epochs, batch_size=8)
    return p


def fixture(root):
    b, images = root / 'baseline', root / 'images'
    b.mkdir(); images.mkdir()
    rng = np.random.default_rng(123)
    groups = {}
    for split, n in [('train', 32), ('validation', 12), ('calibration', 12)]:
        groups[split] = [{'path': f'/original/Datasets/{split}/{i}.png', 'label': i % 2,
                          'sha256': identity([split, i]), 'pixel_sha256': identity(['pixel', split, i])}
                         for i in range(n)]
    for number, source in enumerate(SOURCES):
        group = []
        for y in (0, 1):
            for i in range(3):
                relative = Path(source) / f'{y}_{i}.png'
                path = images / relative
                path.parent.mkdir(exist_ok=True)
                Image.new('RGB', (43+i, 31), (number*20+i, y*100+30, 70+i)).save(path)
                group.append({'path': '/original/Datasets/' + relative.as_posix(), 'label': y,
                              'sha256': sha(path), 'pixel_sha256': identity([source, y, i])})
        groups['test_' + source] = group
    dev = {k: groups[k] for k in ('train', 'validation', 'calibration')}
    save_json(b / 'manifest.json', {**dev, 'test_paths': {s: groups['test_'+s] for s in SOURCES}})
    binding = {'manifest_sha256': sha(b / 'manifest.json'), 'clip_sha256': 'a'*64}
    save_json(b / 'identity.json', binding)
    save_json(b / 'config.json', {'data_root': '/original/Datasets'})
    save_json(b / 'test_manifest.json', {'rows': {s: groups['test_'+s] for s in SOURCES}})
    save_json(b / 'example_manifest.json', {s: groups['test_'+s] for s in SOURCES})
    save_json(b / 'counts.json', {k: {'total': len(v)} for k, v in dev.items()})
    for split, rows in groups.items():
        d = b / 'features' / split
        d.mkdir(parents=True)
        y = np.asarray([r['label'] for r in rows])
        x = (rng.normal(0, .15, (len(rows), 768)) + (2*y[:, None]-1)*.5).astype(np.float32)
        np.save(d / 'part.npy', x)
        token = identity({'rows': rows, 'context': binding['manifest_sha256'] + binding['clip_sha256']})
        save_json(d / 'index.json', {'n': len(rows), 'rows_sha256': identity(rows), 'binding': token,
                  'chunks': [{'file': 'part.npy', 'start': 0, 'end': len(rows), 'sha256': sha(d / 'part.npy')}]})
    names = ['manifest.json', 'identity.json', 'config.json', 'test_manifest.json', 'example_manifest.json', 'counts.json']
    names += [str(p.relative_to(b)) for p in sorted((b / 'features').glob('*/index.json'))]
    expected = {'files': {name: sha(b / name) for name in names}}
    c = {'baseline_dir': str(b), 'image_root': str(images), 'output_dir': str(root / 'results'),
         'device': 'cpu', 'cpu_threads': 1}
    return c, expected, groups


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def arrays(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(40, 768)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.float32)
        return x[:28], y[:28], x[28:], y[28:]

    def test_classifier_recovery_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/'a', Path(temp)/'b'
            a.mkdir(); b.mkdir()
            p = protocol('E1', 3)
            arrays = self.arrays()
            seed_all(42); first = Detector('mlp')
            fit(first, *arrays, a, p, 42, {'test': 1}, 'cpu')
            seed_all(42); interrupted = Detector('mlp')
            fit(interrupted, *arrays, b, p, 42, {'test': 1}, 'cpu', stop_after=1)
            seed_all(42); resumed = Detector('mlp')
            fit(resumed, *arrays, b, p, 42, {'test': 1}, 'cpu')
            sa = torch.load(a/'last.pth', weights_only=False)
            sb = torch.load(b/'last.pth', weights_only=False)
            self.assertEqual(sa['history'], sb['history'])
            self.assertEqual(tensor_hash(sa['model']), tensor_hash(sb['model']))

    def test_ae_recovery_and_l1(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/'a', Path(temp)/'b'
            a.mkdir(); b.mkdir()
            tx, _, vx, _ = self.arrays()
            p = protocol('E3', 3)
            for d, cut in [(a, None), (b, 1)]:
                seed_all(43)
                fit(autoencoder(), tx, None, vx, None, d, p, 43, {}, 'cpu', reconstruction=True, stop_after=cut)
            seed_all(43)
            fit(autoencoder(), tx, None, vx, None, b, p, 43, {}, 'cpu', reconstruction=True)
            sa = torch.load(a/'ae_last.pth', weights_only=False)
            sb = torch.load(b/'ae_last.pth', weights_only=False)
            self.assertEqual(sa['history'], sb['history'])
            self.assertEqual(tensor_hash(sa['model']), tensor_hash(sb['model']))
            zero = torch.nn.Linear(768, 768)
            with torch.no_grad():zero.weight.zero_(); zero.bias.zero_()
            _, loss = infer(zero, vx, None, reconstruction=True)
            self.assertAlmostEqual(loss, float(np.abs(vx).mean()), places=6)

    def test_residual_vector_and_frozen_ae(self):
        seed_all(42)
        ae = autoencoder()
        model = Detector('linear', ae)
        before = frozen_hash(model)
        x = torch.randn(4, 768)
        captured = []
        hook = model.head.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
        expected = (x-ae(x)).abs().detach()
        model(x).sum().backward()
        hook.remove()
        self.assertTrue(torch.equal(captured[0], expected))
        self.assertEqual(captured[0].shape, (4, 768))
        self.assertTrue(all(v.grad is None for v in ae.parameters()))
        self.assertEqual(before, frozen_hash(model))

    def test_early_stopping_and_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            p = protocol('E1', 10)
            p['classifier'].update(patience=2, min_delta=100)
            seed_all(42)
            fit(Detector('mlp'), *self.arrays(), Path(temp), p, 42, {}, 'cpu')
            self.assertEqual(read_json(Path(temp)/'training_complete.json')['epochs_completed'], 3)
        y, scores = np.array([0, 0, 1, 1], np.float32), np.array([.1,.2,.8,.9], np.float32)
        self.assertEqual(select_threshold(y, scores), .5)
        self.assertEqual(metrics(y, scores)['auroc'], metrics(y, scores, .8)['auroc'])
        self.assertEqual(prediction_row('x', {'path': 'x', 'label': 1}, .3, .2)['calibrated_confidence'], .3)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_identity_corruption_and_image_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            c, expected, groups = fixture(Path(temp))
            validate_reference(c, expected)
            with self.assertRaises(ValueError):
                inspect_cache(c['baseline_dir'], 'train', list(reversed(groups['train'])))
            p = Path(c['baseline_dir'])/'features/train/part.npy'
            with p.open('ab') as stream:stream.write(b'corrupt')
            with self.assertRaises(ValueError):validate_reference(c, expected)

    def test_classifier_uses_fake_only_ae_training(self):
        from training import train_seed
        with tempfile.TemporaryDirectory() as temp:
            c, _, groups = fixture(Path(temp))
            b = c['baseline_dir']
            tx, ty = inspect_cache(b, 'train', groups['train'], True)
            vx, vy = inspect_cache(b, 'validation', groups['validation'], True)
            out = Path(c['output_dir']); out.mkdir()
            seen = []
            import training
            original = training.fit
            def recorder(model, x, y, val_x, val_y, *args, **kwargs):
                if kwargs.get('reconstruction'):
                    seen.append((x.copy(), val_x.copy(), y, val_y))
                return original(model, x, y, val_x, val_y, *args, **kwargs)
            with patch('training.fit', recorder):
                train_seed(c, protocol('E2', 1), 42, out, {}, tx, ty, vx, vy)
            self.assertEqual(len(seen), 1)
            np.testing.assert_array_equal(seen[0][0], tx[ty == 1])
            np.testing.assert_array_equal(seen[0][1], vx[vy == 1])
            self.assertIsNone(seen[0][2])


class IntegrationTests(unittest.TestCase):
    def test_all_three_experiments_outputs_and_comparison(self):
        import importlib.util
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c, expected, _ = fixture(root)
            fake_package = root/'package_metadata'; fake_package.mkdir()
            save_json(fake_package/'expected_baseline.json', expected)
            results = {}
            for experiment in ('E1','E2','E3'):
                cfg = {**c, 'output_dir': str(root/experiment)}
                p = protocol(experiment, 1)
                out = Path(cfg['output_dir'])
                prepare(cfg, p, expected)
                validate_run(cfg, p, expected)
                train_all(cfg, p, out)
                with self.assertRaises(FileNotFoundError):verify_lock(cfg, p, out)
                calibrate_all(cfg, p, out)
                locked_model = out/'seed_42/best.pth'
                original_bytes = locked_model.read_bytes()
                locked_model.write_bytes(original_bytes + b'changed')
                with self.assertRaises(ValueError):verify_lock(cfg, p, out)
                locked_model.write_bytes(original_bytes)
                with patch('run_experiment.ROOT', fake_package):
                    evaluate_all(cfg, p, out)
                self.assertEqual(read_json(out/'completed.json')['seeds'], [42,43,44])
                seed = out/'seed_42'
                self.assertEqual(len(list((seed/'panels').glob('*.png'))), 8)
                self.assertEqual(len(list((seed/'plots').glob('*.png'))), 16)
                with (seed/'metrics_by_source.csv').open() as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames, ['source','threshold_type','threshold','n','n_real','n_fake',
                         'correct','accuracy','precision','recall','f1','auroc','ap','TP','TN','FP','FN','notes'])
                    self.assertEqual(len(list(reader)), 16)
                with (seed/'predictions.csv').open() as stream:
                    self.assertEqual(csv.DictReader(stream).fieldnames,
                        ['source','image_path','true_label','true_class','p_ai','p_real','default_threshold',
                         'default_prediction','default_confidence','default_correct','calibrated_threshold',
                         'calibrated_prediction','calibrated_confidence','calibrated_correct'])
                with (seed/'training_history.csv').open() as stream:
                    self.assertEqual(csv.DictReader(stream).fieldnames,
                        ['epoch','steps','train_loss','validation_loss','train_accuracy','train_auroc','train_ap',
                         'validation_accuracy','validation_auroc','validation_ap'])
                for image in (seed/'panels').glob('*.png'):
                    with Image.open(image) as im:im.verify()
                archive = root/f'{experiment}_results.tar.gz'
                export_results(out, archive)
                import tarfile
                with tarfile.open(archive) as tar:
                    self.assertFalse(any(n.endswith('/manifest.json') for n in tar.getnames()))
                    self.assertTrue(any(n.endswith('/best.pth') for n in tar.getnames()))
                results[experiment] = out
            # Independently trained identical AE protocol must match across E2/E3 on the same CPU.
            for seed in SEEDS:
                a = read_json(results['E2']/f'seed_{seed}/ae_training_complete.json')
                b = read_json(results['E3']/f'seed_{seed}/ae_training_complete.json')
                self.assertEqual(a['model_state_sha256'], b['model_state_sha256'])
            # A synthetic historical result supplies the original result schema to comparison tests.
            baseline = Path(c['baseline_dir'])
            for name in ('completed.json','predictions.csv','metrics_by_source.csv','summary.json','threshold.json'):
                shutil.copy2(results['E1']/'seed_42'/name, baseline/name)
            script = Path(os.getenv('GFRE_COMPARE_SCRIPT', str(ROOT/'compare_results.py')))
            spec = importlib.util.spec_from_file_location('comparison', script)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            module.compare(baseline, results, root/'comparison')
            with (root/'comparison/comparison_by_source.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 64)
            self.assertTrue(all(r['accuracy_std'] == '' for r in rows if r['experiment'] == 'E0'))
            # Altering one image identity must fail even when its numerical score remains valid.
            d = results['E3']/'seed_44'
            with (d/'predictions.csv').open() as stream:rows = list(csv.DictReader(stream))
            rows[0]['image_path'] += '.changed'
            from reporting import write_csv
            write_csv(d/'predictions.csv', rows)
            done = read_json(d/'completed.json'); done['predictions_sha256'] = sha(d/'predictions.csv')
            save_json(d/'completed.json', done)
            with self.assertRaises(ValueError):module.compare(baseline, results, root/'bad_comparison')
            preview = os.getenv('GFRE_TEST_PREVIEW')
            if preview:
                target = Path(preview); target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(results['E3']/'seed_42/panels/ADM.png', target/'synthetic_ADM_panel.png')
                shutil.copy2(root/'comparison/comparison_default.png', target/'synthetic_comparison.png')


if __name__ == '__main__':
    unittest.main(verbosity=2)
