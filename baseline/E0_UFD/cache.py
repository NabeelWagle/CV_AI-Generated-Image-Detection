"""CUDA extraction, isolated batch benchmarks and atomic resumable feature chunks."""
import csv
import itertools
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from common import identity, read_json, save_json, seed_all, sha
from data import ImageRows


def load_encoder(c, binding):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Request an H800 GPU allocation before this stage.')
    if sha(c['clip_weights']) != binding['clip_sha256']:
        raise ValueError('CLIP checkpoint changed after prepare.')
    repo = Path(c['ufd_repo'])
    current = {str(p.relative_to(repo)): sha(p) for p in sorted(repo.rglob('*.py'))}
    if current != binding['ufd_files']:
        raise ValueError('UFD code changed after prepare.')
    seed_all(c['seed'])
    sys.path.insert(0, str(repo))
    from models.clip import clip
    model, _ = clip.load(c['clip_weights'], device='cpu', jit=False)
    visual = model.visual
    if (visual.input_resolution != 224 or visual.output_dim != 768
            or not hasattr(visual, 'transformer') or len(visual.transformer.resblocks) != 24
            or tuple(visual.conv1.kernel_size) != (14, 14)):
        raise ValueError('Expected CLIP ViT-L/14 with 224 input and 768 output features.')
    return model.float().requires_grad_(False).eval().cuda()


def loader(rows, batch, workers):
    from torch.utils.data import DataLoader
    return DataLoader(ImageRows(rows), batch_size=batch, shuffle=False,
                      num_workers=workers, pin_memory=True, drop_last=False)


def encode(model, images):
    import torch
    if not torch.isfinite(images).all() or tuple(images.shape[1:]) != (3, 224, 224):
        raise ValueError('Invalid input image tensor.')
    with torch.no_grad():
        features = model.encode_image(images.cuda(non_blocking=True)).float()
    if features.shape != (len(images), 768) or not torch.isfinite(features).all():
        raise ValueError('Invalid encoded feature tensor.')
    return features


def save_array(path, array):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def state_hash(model):
    import hashlib
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def extract_chunks(rows, destination, batch, workers, encode_fn, chunk_size=8192, context=''):
    """A chunk is committed only after all rows have been written and hashed."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    token = identity({'rows': rows, 'context': context})
    metadata_path = destination / 'index.json'
    index = read_json(metadata_path) if metadata_path.exists() else {'binding': token, 'rows_sha256': identity(rows), 'n': len(rows), 'chunks': []}
    if index['binding'] != token or index['n'] != len(rows):
        raise ValueError('Feature cache identity does not match this split/model.')
    expected = list(range(0, len(rows), chunk_size))
    for item in index['chunks']:
        if item['start'] not in expected or sha(destination / item['file']) != item['sha256']:
            raise ValueError('Corrupt or incompatible committed feature chunk.')
    if [v['start'] for v in index['chunks']] != expected[:len(index['chunks'])]:
        raise ValueError('Feature chunks are not a contiguous prefix.')
    for start in expected[len(index['chunks']):]:
        end = min(len(rows), start + chunk_size)
        values = []
        # encode_fn receives image rows, enabling real extraction and lightweight tests.
        for offset in range(start, end, batch):
            value = np.asarray(encode_fn(rows[offset:min(offset + batch, end)]), dtype=np.float32)
            if value.shape != (min(batch, end - offset), 768) or not np.isfinite(value).all():
                raise ValueError('Invalid features while writing cache.')
            values.append(value)
        array = np.concatenate(values)
        filename = f'features_{start:09d}_{end:09d}.npy'
        save_array(destination / filename, array)
        index['chunks'].append({'file': filename, 'start': start, 'end': end,
                                'sha256': sha(destination / filename)})
        save_json(metadata_path, index)
        print(f'Feature cache committed: {destination.name} {end}/{len(rows)}', flush=True)
    if not metadata_path.exists():
        save_json(metadata_path, index)
    return index


def extract_split(model, rows, destination, batch, c, context):
    # Parallel decoding is handled at chunk granularity to avoid spawning workers per batch.
    def parallel_callback(part):
        return np.concatenate([encode(model, images).cpu().numpy()
                               for images in loader(part, batch, c['extraction_workers'])])
    return extract_chunks(rows, destination, 8192, 0, parallel_callback,
                          chunk_size=8192, context=context)


def load_cache(destination, rows):
    destination = Path(destination)
    index = read_json(destination / 'index.json')
    if index['n'] != len(rows) or index['rows_sha256'] != identity(rows):
        raise ValueError('Feature/label count mismatch.')
    run_identity = destination.parent.parent / 'identity.json'
    if run_identity.exists():
        binding = read_json(run_identity)
        expected = identity({'rows': rows, 'context': binding['manifest_sha256'] + binding['clip_sha256']})
        if index['binding'] != expected:
            raise ValueError('Cached features belong to a different model or experiment.')
    arrays, cursor = [], 0
    for item in index['chunks']:
        if item['start'] != cursor or sha(destination / item['file']) != item['sha256']:
            raise ValueError('Missing/corrupt feature chunk.')
        value = np.load(destination / item['file'], allow_pickle=False)
        if value.dtype != np.float32 or value.shape != (item['end'] - cursor, 768) or not np.isfinite(value).all():
            raise ValueError('Invalid cached features.')
        arrays.append(value)
        cursor = item['end']
    if cursor != len(rows):
        raise ValueError('Feature extraction is incomplete.')
    return np.concatenate(arrays), np.array([r['label'] for r in rows], dtype=np.float32)


def benchmark_worker(c, out, binding, batch, stability=False):
    import torch
    model = load_encoder(c, binding)
    rows = read_json(out / 'benchmark_rows.json')
    directory = out / 'benchmark'
    directory.mkdir(exist_ok=True)
    name = f'{batch}_stability' if stability else str(batch)
    destination = directory / f'candidate_{name}.json'
    record = {'batch_size': batch, 'status': 'failed', 'feature_check_passed': False, 'error': ''}
    try:
        for images in itertools.islice(itertools.cycle(loader(rows[:batch * 10], batch, c['extraction_workers'])), 10):
            encode(model, images)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        count = 0
        iterator = loader(rows, batch, c['extraction_workers'])
        if stability:
            def repeated():
                while True:
                    yield from loader(rows, batch, c['extraction_workers'])
            iterator = itertools.islice(repeated(), 100)
        first = None
        for i, images in enumerate(iterator):
            values = encode(model, images).cpu().numpy()
            if first is None:
                first = values[:32].copy()
            save_array(directory / f'temporary_{name}.npy', values)
            count += len(values)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        baseline = directory / 'reference.npy'
        if batch == 64 and not stability:
            save_array(baseline, first)
        passed = baseline.exists() and np.allclose(first, np.load(baseline), atol=1e-5, rtol=1e-5)
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        total = torch.cuda.get_device_properties(0).total_memory
        record.update(image_count=count, elapsed_seconds=elapsed, images_per_second=count/elapsed,
                      peak_allocated_gb=allocated/1e9, peak_reserved_gb=reserved/1e9,
                      gpu_total_memory_gb=total/1e9, gpu_name=torch.cuda.get_device_name(0),
                      feature_check_passed=bool(passed),
                      status='passed' if passed and max(allocated, reserved) <= total * .85 else 'rejected')
        # If 64 failed/OOM, 32 becomes the new valid reference before testing 16.
        if not baseline.exists() and batch in (32, 16):
            save_array(baseline, first)
            record['feature_check_passed'] = True
            record['status'] = 'passed' if max(allocated, reserved) <= total * .85 else 'rejected'
    except Exception as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        (directory / f'temporary_{name}.npy').unlink(missing_ok=True)
        save_json(destination, record)


def choose_candidates(records):
    valid = [r for r in records if r.get('status') == 'passed']
    if not valid:
        return []
    # Repeatedly pick near-best smaller candidate, then try alternatives if stability fails.
    order = []
    while valid:
        maximum = max(r['images_per_second'] for r in valid)
        chosen = min((r for r in valid if r['images_per_second'] >= maximum * .95), key=lambda r: r['batch_size'])
        order.append(chosen)
        valid.remove(chosen)
    return order


def benchmark(c, out, config_path):
    manifest = read_json(out / 'manifest.json')
    if len(manifest['train']) < 8192:
        raise ValueError('Full-data benchmark requires at least 8192 training images.')
    import random
    rows = random.Random(42).sample(manifest['train'], 8192)
    save_json(out / 'benchmark_rows.json', rows)
    records = []
    def launch(batch, stability=False):
        command = [sys.executable, str(Path(__file__).parent / 'run_experiment.py'), '_benchmark_worker',
                   '--config', str(config_path), '--batch', str(batch)]
        if stability:
            command.append('--stability')
        result = subprocess.run(command, check=False)
        suffix = f'{batch}_stability' if stability else str(batch)
        record_path = out / 'benchmark' / f'candidate_{suffix}.json'
        if result.returncode or not record_path.exists():
            return {'batch_size': batch, 'status': 'failed', 'error': 'Benchmark subprocess failed.'}
        return read_json(record_path)
    if (out / 'benchmark').exists():
        for p in (out / 'benchmark').glob('candidate_*.json'):
            p.unlink()
        (out / 'benchmark/reference.npy').unlink(missing_ok=True)
    for batch in [64, 128, 256]:
        records.append(launch(batch))
    if records[0]['status'] != 'passed':
        records.extend(launch(b) for b in [32, 16])
    fields = sorted(set().union(*(r.keys() for r in records)))
    with (out / 'batch_benchmark.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    for chosen in choose_candidates(records):
        stable = launch(chosen['batch_size'], True)
        if stable['status'] == 'passed':
            save_json(out / 'selected_batch.json', {'batch_size': chosen['batch_size'], 'benchmark': chosen,
                       'stability': stable, 'manifest_sha256': sha(out / 'manifest.json'),
                       'reason': 'Highest eligible end-to-end throughput; prefer smaller batch within 5 percent.'})
            print(f'Selected extraction batch size: {chosen["batch_size"]}', flush=True)
            return
    raise RuntimeError('No candidate passed the benchmark and stability confirmation.')
