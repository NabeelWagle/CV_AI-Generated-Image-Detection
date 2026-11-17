"""Read original feature arrays and fixed example images."""
from pathlib import Path

import numpy as np
from PIL import Image

from common import identity, read_json, sha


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
