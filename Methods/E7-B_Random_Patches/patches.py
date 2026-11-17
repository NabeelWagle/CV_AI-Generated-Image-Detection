"""Deterministic AIDE-style patch selection and resumable uint8 caches."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from common import identity, read_json, save_json

WINDOW = 32
STRIDE = 16
SHARD = 512
frequency = np.add.outer(np.arange(WINDOW), np.arange(WINDOW))
BAND_WEIGHTS = np.zeros((WINDOW, WINDOW), dtype=np.float32)
for band in range(6):
    mask = (frequency >= 64 * band / 6) & (frequency <= 64 * (band + 1) / 6)
    BAND_WEIGHTS[mask] += np.float32(2**band / mask.sum())


def patch_windows(rgb):
    h, w = rgb.shape[:2]
    padded = np.pad(rgb, ((0, max(0, 48-h)), (0, max(0, 48-w)), (0, 0)), mode='edge')
    return np.lib.stride_tricks.sliding_window_view(padded, (WINDOW, WINDOW), axis=(0, 1))[::STRIDE, ::STRIDE]


def select_patches(rgb):
    """Return two high then two low patches and their (y, x) coordinates."""
    windows = patch_windows(rgb)
    ny, nx = windows.shape[:2]
    scores = np.empty(ny*nx, dtype=np.float32)
    for start in range(0, len(scores), 128):
        end = min(start+128, len(scores))
        iy, ix = np.divmod(np.arange(start, end), nx)
        batch = windows[iy, ix].astype(np.float32) / np.float32(255)
        coefficients = dctn(batch, type=2, norm='ortho', axes=(-2, -1), workers=1)
        scores[start:end] = (np.log1p(np.abs(coefficients)) * BAND_WEIGHTS).sum(axis=(1,2,3))
    high = np.argsort(-scores, kind='stable')[:2]
    low_order = np.argsort(scores, kind='stable')
    low = low_order[~np.isin(low_order, high)][:2]
    iy, ix = np.divmod(np.r_[high, low], nx)
    return windows[iy, ix], np.column_stack((iy, ix)).astype(np.int32) * STRIDE


def select_random_patches(rgb, split_id, row_index):
    windows = patch_windows(rgb)
    ny, nx = windows.shape[:2]
    rng = np.random.default_rng([42, split_id, row_index])
    iy, ix = np.divmod(rng.choice(ny * nx, size=4, replace=False), nx)
    return windows[iy, ix], np.column_stack((iy, ix)).astype(np.int32) * STRIDE


def extract_one(task):
    path, checksum, split_id, row_index = task
    try:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError('Image byte checksum differs from the first-round manifest.')
        with Image.open(BytesIO(content)) as image:
            rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
        if split_id is None:
            return select_patches(rgb)
        return select_random_patches(rgb, split_id, row_index)
    except Exception as error:
        raise RuntimeError(f'Cannot prepare patch data for {path}: {error}') from error


def block_digest(patches, coordinates):
    h = hashlib.sha256()
    for a in (patches, coordinates):
        h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return h.hexdigest()


def shapes(n):
    return (n, 4, 3, WINDOW, WINDOW), (n, 4, 2)


def cache_context(rows, context):
    return {'data': context, 'rows_sha256': identity(rows), 'n': len(rows)}


def open_arrays(directory, n, mode):
    patches = np.load(directory/'patches.npy', mmap_mode=mode, allow_pickle=False)
    coords = np.load(directory/'coordinates.npy', mmap_mode=mode, allow_pickle=False)
    if (patches.shape, coords.shape) != shapes(n) or patches.dtype != np.uint8 or coords.dtype != np.int32:
        raise ValueError(f'Patch array shape or dtype mismatch: {directory}')
    return patches, coords


def validate_blocks(index, patches, coords, context, complete):
    if index['context'] != context:
        raise ValueError('Patch cache context differs from the requested split.')
    cursor = 0
    for block in index['chunks']:
        end = min(cursor + SHARD, context['n'])
        if cursor == end or (block['start'], block['end']) != (cursor, end):
            raise ValueError('Patch cache has noncontiguous blocks.')
        if block_digest(patches[cursor:end], coords[cursor:end]) != block['sha256']:
            raise ValueError(f'Corrupt patch block at manifest index {cursor}.')
        cursor = end
    if complete and cursor != context['n']:
        raise ValueError('Patch cache is incomplete.')
    return cursor


def prepare_split(directory, rows, paths, context, workers, split_id=None):
    directory.mkdir(parents=True, exist_ok=True)
    index_file = directory/'index.json'
    binding = cache_context(rows, context)
    if index_file.exists():
        index = read_json(index_file)
        patches, coords = open_arrays(directory, len(rows), 'r+')
        cursor = validate_blocks(index, patches, coords, binding, complete=False)
    else:
        patch_shape, coord_shape = shapes(len(rows))
        patches = np.lib.format.open_memmap(directory/'patches.npy', mode='w+', dtype=np.uint8, shape=patch_shape)
        coords = np.lib.format.open_memmap(directory/'coordinates.npy', mode='w+', dtype=np.int32, shape=coord_shape)
        index, cursor = {'context': binding, 'chunks': []}, 0
        save_json(index_file, index)
    if cursor == len(rows):
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(cursor, len(rows), SHARD):
            end = min(start+SHARD, len(rows))
            tasks = ((paths[i], rows[i]['sha256'], split_id, i) for i in range(start, end))
            for i, (p, c) in enumerate(pool.map(extract_one, tasks, chunksize=4), start):
                patches[i] = p
                coords[i] = c
            patches.flush()
            coords.flush()
            index['chunks'].append({'start': start, 'end': end,
                                    'sha256': block_digest(patches[start:end], coords[start:end])})
            save_json(index_file, index)
            print(f'Prepared {directory.name}: {end}/{len(rows)}', flush=True)


def load_patches(directory, rows, context):
    patches, coords = open_arrays(directory, len(rows), 'r')
    validate_blocks(read_json(directory/'index.json'), patches, coords, cache_context(rows, context), complete=True)
    return patches
