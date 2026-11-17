"""Extend E5's fixed training cache and preserve its support scale."""
from pathlib import Path

import numpy as np
import torch

from common import identity, read_json, save_json, sha
from data import inspect_cache
from engine import load_keys, normalize

SHOTS = 128
REFERENCE_SHOTS = 16
BETA = 5.5


def extension_indices(train, retained):
    rng = np.random.default_rng(42)
    retained_set = set(retained)
    added = []
    for label in (0, 1):
        candidates = [i for i, row in enumerate(train) if row['label'] == label and i not in retained_set]
        if len(candidates) < SHOTS - REFERENCE_SHOTS:
            raise ValueError('Training split has too few remaining samples for 128 shots per class.')
        added.extend(rng.choice(candidates, SHOTS - REFERENCE_SHOTS, replace=False).tolist())
    return added


def build_cache(base, e4, train, excluded):
    original = read_json(e4 / 'cache_manifest.json')['selected_samples']
    retained = [r['train_manifest_index'] for r in original]
    added = extension_indices(train, retained)
    indices = retained + added
    if len(set(indices)) != 2 * SHOTS or any(train[i]['pixel_sha256'] in excluded for i in indices):
        raise ValueError('Cache duplicates or overlaps development/test images.')
    info = inspect_cache(base, 'train', train)
    directory = Path(base) / 'features/train'
    index = read_json(directory / 'index.json')
    extra = np.empty((len(added), 768), dtype=np.float32)
    loaded = 0
    for part in index['chunks']:
        requested = [(j, i - part['start']) for j, i in enumerate(added) if part['start'] <= i < part['end']]
        if requested:
            path = directory / part['file']
            if sha(path) != part['sha256']:
                raise ValueError('Training feature chunk changed during cache construction.')
            block = np.load(path, mmap_mode='r', allow_pickle=False)
            for j, i in requested:
                extra[j] = block[i]
                loaded += 1
    if loaded != len(added):
        raise ValueError('Missing selected training features.')
    old_keys, old_labels = load_keys(e4, 'cpu')
    keys = torch.cat((old_keys, torch.from_numpy(normalize(extra))))
    labels = torch.tensor([train[i]['label'] for i in indices], dtype=torch.int64)
    if labels[:32].tolist() != old_labels.tolist() or torch.bincount(labels).tolist() != [SHOTS, SHOTS]:
        raise ValueError('Expanded cache has invalid class membership.')
    metadata = {'source_split': 'train', 'seed': 42, 'shots_per_class': SHOTS,
                'reference_shots': REFERENCE_SHOTS, 'train_rows_sha256': identity(train),
                'train_index_sha256': info['index_sha256'],
                'parent_cache_manifest_sha256': sha(e4 / 'cache_manifest.json'),
                'selected_samples': [{'train_manifest_index': i, **train[i],
                                      'retained_from_e5': j < len(retained)} for j, i in enumerate(indices)]}
    return keys, labels, metadata


def write_cache(out, keys, labels, metadata):
    np.save(out / 'cache_keys.npy', keys.numpy(), allow_pickle=False)
    np.save(out / 'cache_labels.npy', labels.numpy(), allow_pickle=False)
    save_json(out / 'cache_manifest.json', {**metadata, 'keys_sha256': sha(out / 'cache_keys.npy'),
              'labels_sha256': sha(out / 'cache_labels.npy')})


def scaled_support(weights, labels):
    """Float64 reductions preserve the 16-shot sum at 16 keys per class."""
    return torch.stack([weights[:, labels == label].mean(dim=1, dtype=torch.float64) * REFERENCE_SHOTS
                        for label in (0, 1)], dim=1)


def cache_support(raw, keys, labels, batch_size=128):
    query = normalize(raw)
    batches = []
    with torch.no_grad():
        for start in range(0, len(query), batch_size):
            q = torch.from_numpy(query[start:start + batch_size])
            weights = torch.exp(-BETA * (1 - (q @ keys.T).clamp(-1, 1)))
            batches.append(scaled_support(weights, labels).numpy())
    result = np.concatenate(batches)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite E6 cache support.')
    return result
