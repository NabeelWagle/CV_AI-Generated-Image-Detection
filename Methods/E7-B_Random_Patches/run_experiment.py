"""Ablation training, calibration and evaluation on the original E7 protocol."""
import argparse
import fcntl
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from common import SOURCES, environment, identity, read_json, save_json, sha
from comparison import recall_at_fpr, summary_for
from data import inspect_cache, mapped_image
from metrics import metrics, select_threshold
from patches import load_patches
from prepare_cache import ROOT, baseline_files, cache_metadata, check_inputs
from reporting import prediction_row, source_plots, write_csv
from result_checks import inspect_seed

VARIANTS = {
    'E7-A': 'Two SRM-based local encoders and a 2048-dimensional linear head.',
    'E7-B': 'Fixed random patches, two SRM-based encoders and frozen CLIP fusion.',
    'E7-C': 'DCT patches, normalized RGB input with the official RGB stem, and frozen CLIP fusion.',
    'E7-D': 'One shared SRM-based encoder processes four DCT patches jointly. '
             'The comparison measures shared versus independent encoders, including the capacity difference.',
}


class Run:
    def __init__(self, variant, base, images, cache, out, weights):
        self.variant = variant
        self.base, self.images, self.cache, self.out, self.weights = base, images, cache, out, weights
        self.use_clip = variant != 'E7-A'
        self.rows = check_inputs(base, require_clip=self.use_clip)
        method = 'random' if variant == 'E7-B' else 'dct'
        self.patch_context, prepared_sha = cache_metadata(cache, self.rows, method)
        self.binding = {'experiment': variant, 'baseline': baseline_files(), 'patch_method': method,
                        'prepared_sha256': prepared_sha,
                        'code': {p.name: sha(p) for p in sorted(ROOT.glob('*.py'))}}

    def load_split(self, split):
        from training import SplitData
        rows = self.rows[split]
        patches = load_patches(self.cache/'patch_cache'/split, rows, self.patch_context)
        if self.use_clip:
            clip, labels = inspect_cache(self.base, split, rows, load=True)
        else:
            clip, labels = None, np.asarray([r['label'] for r in rows], dtype=np.float32)
        return SplitData(patches, labels, clip)

    def gpu(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Allocate one BF16-capable H800 for E7 ablations.')
        if 'H800' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Use an H800 allocation to match the full E7 run.')
        torch.set_num_threads(4)
        return torch.device('cuda:0')

    def completed_training(self):
        from training import EPOCHS
        from prepare_cache import TRAIN_COUNT
        record = read_json(self.out/'training_complete.json')
        context = record['context']
        if (record['status'] != 'passed' or record['epochs'] != EPOCHS
                or context['train_count'] != TRAIN_COUNT
                or context['binding_sha256'] != identity(self.binding)
                or record['checkpoint_sha256'] != sha(self.out/'best.pth')):
            raise ValueError('The completed training record does not match this run.')
        return record

    def train(self):
        import torch
        import torchvision
        from model import initialize, full_e7_parameter_count, parameter_count, weight_identity
        from training import fit, seed_all
        if self.weights is None:
            raise ValueError('Supply --resnet-weights for training.')
        digest = weight_identity(self.weights)
        if (self.out/'training_complete.json').exists():
            if self.completed_training()['context']['resnet_weights_sha256'] != digest:
                raise ValueError('Pretrained weights differ from the completed run.')
            print('Verified completed 50-epoch training.', flush=True)
            return
        device = self.gpu()
        seed_all()
        model = initialize(self.weights, self.variant)
        context = {'binding_sha256': identity(self.binding), 'resnet_weights_sha256': digest,
                   'trainable_parameters': parameter_count(model),
                   'full_e7_trainable_parameters': full_e7_parameter_count(),
                   'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                   'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(device)}
        fit(model, self.load_split('train'), self.load_split('validation'), self.out, context, device)

    def selected_model(self, record):
        import torch
        from model import Fusion
        device = self.gpu()
        state = torch.load(self.out/'best.pth', map_location='cpu', weights_only=True)
        if state['context'] != record['context'] or state['epoch'] != record['best_epoch']:
            raise ValueError('Checkpoint differs from the completion record.')
        model = Fusion(self.variant)
        model.load_state_dict(state['model'], strict=True)
        return model.to(device), device

    def calibration_hashes(self, record):
        return {'best.pth': record['checkpoint_sha256'],
                **{name: sha(self.out/name) for name in ('training_complete.json', 'threshold.json',
                                                         'calibration_predictions.csv')}}

    def calibrate(self):
        from training import score
        record = self.completed_training()
        lock = self.out/'calibration_lock.json'
        if lock.exists():
            if read_json(lock) != self.calibration_hashes(record):
                raise ValueError('Locked calibration artifacts changed.')
            print('Verified completed calibration.', flush=True)
            return
        model, device = self.selected_model(record)
        data = self.load_split('calibration')
        p, loss = score(model, data, device)
        threshold = select_threshold(data.labels, p)
        save_json(self.out/'threshold.json',
                  {'threshold': threshold, 'comparison': '>=', 'criterion': 'accuracy',
                   'source': 'independent SD_v1.4 calibration split',
                   'checkpoint_sha256': record['checkpoint_sha256'],
                   'manifest_sha256': self.binding['baseline']['manifest.json'],
                   'patch_index_sha256': sha(self.cache/'patch_cache/calibration/index.json'),
                   'calibration_accuracy': float(np.mean((p >= threshold) == data.labels)),
                   'calibration_bce': loss})
        write_csv(self.out/'calibration_predictions.csv',
                  ({'image_path': row['path'], 'true_label': row['label'], 'p_ai': float(value)}
                   for row, value in zip(self.rows['calibration'], p)))
        save_json(lock, self.calibration_hashes(record))
        print(f'{self.variant} threshold locked: {threshold:.9g}', flush=True)

    def evaluate(self):
        from training import score
        record = self.completed_training()
        lock = read_json(self.out/'calibration_lock.json')
        if lock != self.calibration_hashes(record):
            raise ValueError('Complete and lock calibration before evaluation.')
        destination = self.out/'results'
        if destination.exists():
            inspect_seed(destination, self.variant, 42)
            if (read_json(destination/'identity.json') != self.binding
                    or read_json(destination/'calibration_lock.json') != lock):
                raise ValueError('Completed evaluation belongs to different inputs.')
            print(f'Verified completed {self.variant} evaluation.', flush=True)
            return
        model, device = self.selected_model(record)
        _, fingerprint = inspect_seed(self.base, 'E0', 42)
        ordered = [(s, r['path'], r['label']) for s in SOURCES for r in self.rows[f'test_{s}']]
        if identity(ordered) != fingerprint:
            raise ValueError('Test manifest and E0 predictions differ.')
        examples = read_json(self.base/'example_manifest.json')
        image_config = {'baseline_dir': str(self.base), 'image_root': str(self.images)}

        def image_map(path):
            return mapped_image(image_config, path)

        for panels in examples.values():
            for row in panels:
                if sha(image_map(row['path'])) != row['sha256']:
                    raise ValueError('Fixed panel image does not match the first round.')
        threshold = read_json(self.out/'threshold.json')['threshold']
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='.evaluation-', dir=self.out) as temp:
            result = Path(temp)/'results'
            result.mkdir()
            table, predictions, diagnostics = [], [], []
            for source in SOURCES:
                split = f'test_{source}'
                group = self.rows[split]
                data = self.load_split(split)
                p, _ = score(model, data, device)
                y = data.labels
                for mode, cutoff in [('default', .5), ('calibrated', threshold)]:
                    table.append({'source':source, 'threshold_type':mode, 'threshold':cutoff,
                                  **metrics(y, p, cutoff)})
                diagnostics.append({'experiment': self.variant, 'source': source,
                                    'auroc': table[-1]['auroc'], **recall_at_fpr(y, p)})
                predictions.extend(prediction_row(source, r, v, threshold) for r, v in zip(group, p))
                source_plots(result, source, group, y, p, threshold, examples[source], image_map)
                print(f'{self.variant} {source}: evaluated {len(group)} images', flush=True)
            self.export(result, record, table, predictions, diagnostics, threshold, image_config, start)
            if lock != self.calibration_hashes(self.completed_training()):
                raise ValueError('Checkpoint or calibration changed during evaluation.')
            artifacts = {p.relative_to(result).as_posix(): sha(p) for p in sorted(result.rglob('*')) if p.is_file()}
            save_json(result/'completed.json',
                      {'status':'passed', 'experiment':self.variant, 'seed':42, 'test_images':len(predictions),
                       'example_panels':8, 'predictions_sha256':artifacts['predictions.csv'],
                       'metrics_sha256':artifacts['metrics_by_source.csv'],
                       'summary_sha256':artifacts['summary.json'], 'threshold_sha256':artifacts['threshold.json'],
                       'prediction_identity_sha256':fingerprint, 'artifacts_sha256':artifacts})
            inspect_seed(result, self.variant, 42)
            result.rename(destination)
        print(f'Completed {self.variant} evaluation: {destination}', flush=True)

    def export(self, result, record, table, predictions, diagnostics, threshold, image_config, start):
        for name in ('threshold.json', 'calibration_predictions.csv', 'training_history.csv',
                     'training_complete.json', 'calibration_lock.json'):
            shutil.copy2(self.out/name, result/name)
        save_json(result/'config.json', {**image_config, 'seed':42, 'patch_cache':str(self.cache)})
        save_json(result/'identity.json', self.binding)
        save_json(result/'environment_evaluate.json', environment())
        save_json(result/'evaluation_timing.json', {'elapsed_seconds': time.perf_counter()-start})
        write_csv(result/'predictions.csv', predictions)
        write_csv(result/'metrics_by_source.csv', table)
        write_csv(result/'roc_diagnostics_by_source.csv', diagnostics)
        save_json(result/'summary.json', summary_for(table))
        settings = record['context']
        lines = [f'# {self.variant} full-data evaluation', '', VARIANTS[self.variant], '',
                 f'Trained for {record["epochs"]} epochs. Selected epoch {record["best_epoch"]}. '
                 f'The independently selected threshold is {threshold:.10g}.', '',
                 f'Trainable parameters {settings["trainable_parameters"]:,}. '
                 f'Full E7 has {settings["full_e7_trainable_parameters"]:,}.', '']
        (result/'experiment_report.md').write_text('\n'.join(lines), encoding='utf-8')


def main(variant):
    parser = argparse.ArgumentParser(description=VARIANTS[variant])
    parser.add_argument('stage', choices=('train', 'calibrate', 'evaluate'))
    for name in ('e0','image-root','patch-cache','output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--resnet-weights', type=Path)
    args = parser.parse_args()
    base, images, cache, out = (p.expanduser().resolve() for p in
                                (args.e0, args.image_root, args.patch_cache, args.output))
    if not images.is_dir() or any(out.is_relative_to(p) for p in (base, images, cache)):
        raise ValueError('Use an existing image directory and an output separate from input directories.')
    run = Run(variant, base, images, cache, out, args.resnet_weights)
    if args.stage == 'train':
        out.mkdir(parents=True, exist_ok=True)
    with (out/'.stage.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out/'run_identity.json'
        if path.exists():
            if read_json(path) != run.binding:
                raise ValueError('Output directory belongs to different inputs or code.')
        else:
            if args.stage != 'train' or any(p.name != '.stage.lock' for p in out.iterdir()):
                raise ValueError('Start training with a new output directory.')
            save_json(path, run.binding)
        getattr(run, args.stage)()
