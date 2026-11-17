#!/usr/bin/env python3
"""Staged full-data experiment. All generated experiment text is English."""
import argparse
import importlib.metadata
from pathlib import Path
import platform
import sys
import time
import traceback

from common import RunLock, load_config, read_json, save_json, sha, validate_run


def environment():
    result = {'python': sys.version, 'platform': platform.platform()}
    for name in ['torch', 'torchvision', 'numpy', 'Pillow', 'matplotlib', 'scikit-learn', 'setuptools']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not_installed'
    return result


def extract(c, out, binding, testing=False):
    import numpy as np
    import torch
    from cache import benchmark, encode, extract_split, load_cache, load_encoder, loader, state_hash
    from data import prepare_tests
    from reporting import choose_examples
    if testing:
        threshold = read_json(out / 'threshold.json')
        if threshold['checkpoint_sha256'] != sha(out / 'best.pth'):
            raise ValueError('Locked checkpoint changed.')
    selection = read_json(out / 'selected_batch.json')
    if selection['manifest_sha256'] != sha(out / 'manifest.json'):
        raise ValueError('Selected batch belongs to another manifest.')
    # Recheck selected size in a separate process before occupying GPU memory here.
    import subprocess
    command = [sys.executable, str(Path(__file__).resolve()), '_benchmark_worker', '--config',
               c['_config_path'], '--batch', str(selection['batch_size']), '--stability']
    result = subprocess.run(command, check=False)
    stability_path = out / 'benchmark' / f'candidate_{selection["batch_size"]}_stability.json'
    if result.returncode or not stability_path.exists() or read_json(stability_path)['status'] != 'passed':
        benchmark({k: v for k, v in c.items() if not k.startswith('_')}, out, c['_config_path'])
        selection = read_json(out / 'selected_batch.json')
    batch = selection['batch_size']
    if testing:
        tests = prepare_tests(c, out)
        splits = {f'test_{s}': rows for s, rows in tests.items()}
        if not (out / 'example_manifest.json').exists():
            save_json(out / 'example_manifest.json', choose_examples(tests))
    else:
        manifest = read_json(out / 'manifest.json')
        splits = {s: manifest[s] for s in ['train', 'validation', 'calibration']}
    model = load_encoder(c, binding)
    before = state_hash(model)
    started = time.perf_counter()
    checks = {}
    context = binding['manifest_sha256'] + binding['clip_sha256']
    for name, rows in splits.items():
        destination = out / 'features' / name
        extract_split(model, rows, destination, batch, c, context)
        # Check cache vs direct encoding (different mini-batch grouping).
        x, _ = load_cache(destination, rows)
        sample = rows[:32]
        direct = np.concatenate([encode(model, images).cpu().numpy() for images in loader(sample, 16, 0)])
        if not np.allclose(x[:len(sample)], direct, atol=1e-5, rtol=1e-5):
            raise ValueError(f'Cached/direct feature consistency failed: {name}')
        head = torch.nn.Linear(768, 1)
        with torch.no_grad():
            left = head(torch.from_numpy(x[:len(sample)]))
            right = head(torch.from_numpy(direct))
        if not torch.allclose(left, right, atol=1e-5, rtol=1e-5):
            raise ValueError(f'Cached/direct classifier logit consistency failed: {name}')
        checks[name] = {'feature_check_passed': True, 'logit_check_passed': True,
                        'image_count': len(rows), 'cache_index_sha256': sha(destination / 'index.json')}
        del x
    after = state_hash(model)
    if before != after or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen CLIP identity/gradient check failed.')
    label = 'test' if testing else 'development'
    save_json(out / f'extraction_{label}_checks.json', {
        'splits': checks, 'clip_before': before, 'clip_after': after, 'clip_unchanged': True,
        'batch_size': batch, 'gpu_name': torch.cuda.get_device_name(0),
        'peak_allocated_gb': torch.cuda.max_memory_allocated()/1e9,
        'elapsed_seconds_this_invocation': time.perf_counter()-started,
        'note': 'Elapsed time includes cache verification; resumed chunks are not re-encoded.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'benchmark', 'extract', 'train', 'calibrate',
                                         'extract-test', 'evaluate', '_benchmark_worker'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--batch', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--stability', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    c = load_config(args.config)
    if args.stage == 'prepare':
        from data import prepare
        prepare(c)
        return
    out, binding = validate_run(c)
    if args.stage == '_benchmark_worker':
        from cache import benchmark_worker
        benchmark_worker(c, out, binding, args.batch, args.stability)
        return
    with RunLock(out):
        started = time.perf_counter()
        try:
            save_json(out / f'environment_{args.stage}.json', environment())
            if args.stage == 'benchmark':
                from cache import benchmark
                benchmark(c, out, Path(args.config).resolve())
            elif args.stage in ('extract', 'extract-test'):
                extract({**c, '_config_path': str(Path(args.config).resolve())}, out, binding,
                        testing=args.stage == 'extract-test')
            elif args.stage == 'train':
                from training import train
                train(c, out)
            elif args.stage == 'calibrate':
                from training import calibrate
                calibrate(c, out)
            else:
                from reporting import evaluate
                evaluate(c, out, read_json(out / 'test_manifest.json')['rows'])
            save_json(out / f'stage_{args.stage}.json', {'status': 'passed',
                       'elapsed_seconds': time.perf_counter()-started})
            (out / f'failure_{args.stage}.json').unlink(missing_ok=True)
            print(f'Stage completed: {args.stage}', flush=True)
        except Exception as error:
            save_json(out / f'failure_{args.stage}.json', {'error_type': type(error).__name__,
                      'error': str(error), 'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
