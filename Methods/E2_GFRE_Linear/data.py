"""Read-only reuse of the audited first-round manifests and feature chunks."""
from pathlib import Path

import numpy as np
from PIL import Image

from common import SOURCES, identity, read_json, sha


def manifests(baseline):
    baseline = Path(baseline)
    dev = read_json(baseline / 'manifest.json')
    tests = read_json(baseline / 'test_manifest.json')['rows']
    return {**{k: dev[k] for k in ('train', 'validation', 'calibration')},
            **{f'test_{s}': tests[s] for s in SOURCES}}


def inspect_cache(baseline, split, rows, load=False):
    baseline = Path(baseline)
    d = baseline / 'features' / split
    index = read_json(d / 'index.json')
    binding = read_json(baseline / 'identity.json')
    token = identity({'rows': rows, 'context': binding['manifest_sha256'] + binding['clip_sha256']})
    if (index['n'] != len(rows) or index['rows_sha256'] != identity(rows)
            or index['binding'] != token):
        raise ValueError(f'Feature identity or label order mismatch: {split}')
    arrays, cursor = [], 0
    for part in index['chunks']:
        name = part['file']
        if Path(name).name != name or part['start'] != cursor or part['end'] <= cursor:
            raise ValueError(f'Invalid chunk sequence: {split}')
        p = d / name
        if sha(p) != part['sha256']:
            raise ValueError(f'Corrupt feature chunk: {p}')
        a = np.load(p, mmap_mode='r', allow_pickle=False)
        if a.shape != (part['end'] - cursor, 768) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f'Invalid feature array: {p}')
        if load:
            arrays.append(a)
        cursor = part['end']
    if cursor != len(rows):
        raise ValueError(f'Incomplete feature cache: {split}')
    if load:
        return np.concatenate(arrays), np.asarray([r['label'] for r in rows], dtype=np.float32)
    return {'n': cursor, 'index_sha256': sha(d / 'index.json'), 'status': 'passed'}


def mapped_image(c, original):
    old_root = Path(read_json(Path(c['baseline_dir']) / 'config.json')['data_root'])
    try:
        relative = Path(original).relative_to(old_root)
    except ValueError as error:
        raise ValueError('Example path is outside the original data_root.') from error
    return Path(c['image_root']) / relative


def rgb_input(path):
    with Image.open(path) as image:
        image.load()
        return image.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)


def validate_reference(c, expected):
    b = Path(c['baseline_dir'])
    for name, digest in expected['files'].items():
        if sha(b / name) != digest:
            raise ValueError(f'Baseline identity differs from the fixed first-round experiment: {name}')
    rows = manifests(b)
    report = {k: inspect_cache(b, k, group) for k, group in rows.items()}
    seen = {}
    for split in ('train', 'validation', 'calibration'):
        labels = {r['label'] for r in rows[split]}
        if labels != {0, 1}:
            raise ValueError(f'Development split lacks a class: {split}')
        for r in rows[split]:
            pixel = r['pixel_sha256']
            if pixel in seen:
                raise ValueError('Image content overlaps across development samples.')
            seen[pixel] = r['label']
    examples = read_json(b / 'example_manifest.json')
    for source in SOURCES:
        test = rows[f'test_{source}']
        if {r['label'] for r in test} != {0, 1}:
            raise ValueError(f'Test source lacks a class: {source}')
        if any(r['pixel_sha256'] in seen for r in test):
            raise ValueError(f'Test/development content overlap: {source}')
        lookup = {r['path']: r for r in test}
        sample = examples[source]
        if len(sample) != 6 or [sum(r['label'] == y for r in sample) for y in (0, 1)] != [3, 3]:
            raise ValueError(f'Expected six fixed examples: {source}')
        for r in sample:
            if lookup.get(r['path']) != r:
                raise ValueError('Fixed example no longer matches its test row.')
            p = mapped_image(c, r['path'])
            if sha(p) != r['sha256']:
                raise ValueError(f'Missing or changed original example image: {p}')
            rgb_input(p)
    return report
