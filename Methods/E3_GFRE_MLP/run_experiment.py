#!/usr/bin/env python3
"""Independent cached-feature experiment: prepare, train, calibrate, lock, evaluate."""
import argparse
import os
from pathlib import Path
import shutil
import time
import traceback

from common import (ROOT, SEEDS, SOURCES, RunLock, code_identity, environment, identity,
                    load_config, read_json, save_json, sha)
from data import inspect_cache, manifests, validate_reference


def prepare(c, protocol, expected):
    out = Path(c['output_dir'])
    if out.exists():
        raise FileExistsError('Output already exists. Resume it unchanged, or choose a new output directory.')
    report = validate_reference(c, expected)
    out.mkdir(parents=True)
    save_json(out / 'config.json', c)
    save_json(out / 'experiment_matrix.json', {
        'experiment': protocol['experiment'], 'protocol': protocol, 'seeds': list(SEEDS),
        'primary_method': 'E3', 'test_policy': 'Lock all three seeds before testing; do not tune on test results.'})
    binding = {'code': code_identity(), 'protocol_sha256': identity(protocol),
               'reference_sha256': identity(expected), 'baseline_files': expected['files'],
               'environment': environment()}
    save_json(out / 'identity.json', binding)
    save_json(out / 'cache_reuse.json', {
        'baseline_dir': c['baseline_dir'], 'checks': report, 'clip_reencoded': False,
        'benchmark_rerun': False, 'image_augmentation': False,
        'note': 'Only frozen first-round feature caches are reused; no extraction time is claimed.'})
    snapshot = out / 'code_snapshot'
    snapshot.mkdir()
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ('.py', '.json', '.sbatch', '.txt', '.md'):
            shutil.copy2(p, snapshot / p.name)
    b = Path(c['baseline_dir'])
    for seed in SEEDS:
        d = out / f'seed_{seed}'
        d.mkdir()
        save_json(d / 'config.json', {**c, 'seed': seed, 'experiment': protocol['experiment'], 'protocol': protocol})
        save_json(d / 'identity.json', binding)
        save_json(d / 'cache_reuse.json', read_json(out / 'cache_reuse.json'))
        for name in ('manifest.json', 'test_manifest.json', 'example_manifest.json', 'counts.json',
                     'clean_test_counts.json', 'test_deduplication_provenance.json',
                     'excluded_training_images.json', 'excluded_test_images.json', 'excluded_test_overlaps.csv'):
            source = b / name
            if source.exists():
                shutil.copy2(source, d / name)
    save_json(out / 'prepared.json', {'status': 'passed', 'protocol_sha256': identity(protocol),
              'seeds': list(SEEDS), 'baseline_reference_sha256': identity(expected)})
    print(f'Prepared {protocol["experiment"]}: seeds 42,43,44; first-round caches verified.', flush=True)


def validate_run(c, protocol, expected, check_environment=True):
    out = Path(c['output_dir'])
    if not (out / 'prepared.json').exists():
        raise ValueError('Prepare did not finish. Preserve this partial directory and choose a new output directory.')
    if read_json(out / 'config.json') != c:
        raise ValueError('Configuration changed after prepare; restore it or prepare a fresh directory.')
    saved = read_json(out / 'identity.json')
    if (saved['code'] != code_identity() or saved['protocol_sha256'] != identity(protocol)
            or saved['reference_sha256'] != identity(expected)):
        raise ValueError('Experiment code or protocol changed after prepare.')
    if check_environment and saved['environment'] != environment():
        raise ValueError('Python/package environment changed; restore the original run environment.')
    b = Path(c['baseline_dir'])
    for name, digest in saved['baseline_files'].items():
        if sha(b / name) != digest:
            raise ValueError(f'Reference metadata changed: {name}')
    return out


def context_for(c, protocol):
    b = Path(c['baseline_dir'])
    return {'manifest_sha256': sha(b / 'manifest.json'),
            'test_manifest_sha256': sha(b / 'test_manifest.json'),
            'example_manifest_sha256': sha(b / 'example_manifest.json'),
            'clip_sha256': read_json(b / 'identity.json')['clip_sha256'],
            'train_cache': sha(b / 'features/train/index.json'),
            'validation_cache': sha(b / 'features/validation/index.json'),
            'calibration_cache': sha(b / 'features/calibration/index.json'),
            'protocol_sha256': identity(protocol)}


def lock_entry(directory):
    d = Path(directory)
    names = ['best.pth', 'training_complete.json', 'threshold.json', 'calibration_predictions.csv']
    if (d / 'ae_best.pth').exists():
        names += ['ae_best.pth', 'ae_training_complete.json']
    return {name: sha(d / name) for name in names}


def train_all(c, protocol, out):
    from training import train_seed
    rows = manifests(c['baseline_dir'])
    tx, ty = inspect_cache(c['baseline_dir'], 'train', rows['train'], load=True)
    vx, vy = inspect_cache(c['baseline_dir'], 'validation', rows['validation'], load=True)
    context = context_for(c, protocol)
    for seed in SEEDS:
        train_seed(c, protocol, seed, out / f'seed_{seed}', context, tx, ty, vx, vy)


def calibrate_all(c, protocol, out):
    from training import calibrate
    rows = manifests(c['baseline_dir'])
    context = context_for(c, protocol)
    for seed in SEEDS:
        if not (out / f'seed_{seed}/training_complete.json').exists():
            raise ValueError('Complete all three classifier training runs before calibration.')
    x, y = inspect_cache(c['baseline_dir'], 'calibration', rows['calibration'], load=True)
    for seed in SEEDS:
        calibrate(c, protocol, seed, out / f'seed_{seed}', x, y, context)
    save_json(out / 'models_locked.json', {'status': 'locked', 'context': context,
              'experiment': protocol['experiment'],
              'seeds': {str(seed): lock_entry(out / f'seed_{seed}') for seed in SEEDS}})
    print('All three models and thresholds are locked. Testing may now begin.', flush=True)


def verify_lock(c, protocol, out):
    locked = read_json(out / 'models_locked.json')
    if locked['context'] != context_for(c, protocol):
        raise ValueError('Locked data/protocol context changed.')
    if set(locked['seeds']) != {str(s) for s in SEEDS}:
        raise ValueError('Lock does not contain all three fixed seeds.')
    for seed in SEEDS:
        if locked['seeds'][str(seed)] != lock_entry(out / f'seed_{seed}'):
            raise ValueError('Locked model or threshold changed; do not retrain after inspecting tests.')


def evaluate_all(c, protocol, out):
    from reporting import evaluate_seed
    verify_lock(c, protocol, out)
    # Revalidate every referenced test chunk and all fixed original example images on resume too.
    validate_reference(c, read_json(ROOT / 'expected_baseline.json'))
    tests = {s: group for s, group in read_json(Path(c['baseline_dir']) / 'test_manifest.json')['rows'].items()}
    context = context_for(c, protocol)
    for seed in SEEDS:
        d = out / f'seed_{seed}'
        finished = d / 'completed.json'
        if finished.exists():
            done = read_json(finished)
            for name, key in [('predictions.csv', 'predictions_sha256'),
                              ('metrics_by_source.csv', 'metrics_sha256'), ('summary.json', 'summary_sha256')]:
                if sha(d / name) != done[key]:
                    raise ValueError(f'Completed evaluation output changed: {d / name}')
            for name, digest in done['artifacts_sha256'].items():
                if sha(d / name) != digest:
                    raise ValueError(f'Completed figure/report changed: {d / name}')
            print(f'Skipping verified completed evaluation: seed={seed}', flush=True)
        else:
            started = time.perf_counter()
            evaluate_seed(c, protocol, seed, d, tests, context)
            save_json(d / 'stage_evaluate.json', {'status': 'passed',
                      'elapsed_seconds': time.perf_counter() - started})
    save_json(out / 'completed.json', {'status': 'passed', 'experiment': protocol['experiment'],
              'seeds': list(SEEDS), 'models_locked_sha256': sha(out / 'models_locked.json'),
              'note': 'All prespecified seeds completed; return the documented results, not feature caches.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check', 'prepare', 'train', 'calibrate', 'evaluate', 'all'])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    c = load_config(args.config)
    protocol = read_json(ROOT / 'experiment.json')
    expected = read_json(ROOT / 'expected_baseline.json')
    if args.stage == 'check':
        validate_reference(c, expected)
        print('All fixed baseline metadata, feature caches and example images passed.', flush=True)
        return
    if args.stage == 'prepare' or (args.stage == 'all' and not Path(c['output_dir']).exists()):
        prepare(c, protocol, expected)
        if args.stage == 'prepare':
            return
    out = validate_run(c, protocol, expected)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.set_num_threads(c['cpu_threads'])
    if c['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Request a GPU allocation; no CPU fallback is performed.')
    # Do not load an encoder or require CLIP/UFD packages: this experiment consumes verified caches only.
    with RunLock(out):
        started = time.perf_counter()
        try:
            save_json(out / f'environment_{args.stage}.json', environment())
            if args.stage == 'train':
                if (out / 'models_locked.json').exists():
                    raise ValueError('Models are already locked. Resume evaluation instead of training.')
                train_all(c, protocol, out)
            elif args.stage == 'calibrate':
                if (out / 'models_locked.json').exists():
                    verify_lock(c, protocol, out)
                else:
                    calibrate_all(c, protocol, out)
            elif args.stage == 'evaluate':
                evaluate_all(c, protocol, out)
            else:
                if not (out / 'models_locked.json').exists():
                    train_all(c, protocol, out)
                    calibrate_all(c, protocol, out)
                evaluate_all(c, protocol, out)
            stage = {'status': 'passed', 'elapsed_seconds': time.perf_counter() - started}
            if c['device'] == 'cuda':
                stage.update(gpu_name=torch.cuda.get_device_name(),
                             peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                             peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9)
            save_json(out / f'stage_{args.stage}.json', stage)
            (out / f'failure_{args.stage}.json').unlink(missing_ok=True)
        except Exception as error:
            save_json(out / f'failure_{args.stage}.json', {'error_type': type(error).__name__,
                      'error': str(error), 'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
