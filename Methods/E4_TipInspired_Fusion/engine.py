"""Frozen original classifier, deterministic 16-shot cache and additive class scores."""
from pathlib import Path

import numpy as np
import torch

from common import environment, identity, read_json, save_json, sha
from data import inspect_cache

COLUMNS = ['z_original', 'p_original', 'u_real', 'u_ai', 'z_final', 'p_cache', 'p_final']


def save_array(path, array):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 768 or not np.isfinite(x).all():
        raise ValueError('Expected finite 768-dimensional features.')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('Zero-norm or invalid feature cannot be normalized.')
    return np.ascontiguousarray(x / norms)


def selected_indices(rows):
    rng = np.random.default_rng(42)
    indices = []
    for label in (0, 1):
        candidates = np.asarray([i for i, r in enumerate(rows) if r['label'] == label])
        if len(candidates) < 16:
            raise ValueError('At least 16 training samples per class are required.')
        indices.extend(rng.choice(candidates, size=16, replace=False).tolist())
    return indices


def build_cache(c, out, rows):
    """Only train indices enter this cache; never read validation/test vectors here."""
    b, out = Path(c['baseline_dir']), Path(out)
    indices = selected_indices(rows)
    raw = np.empty((32, 768), dtype=np.float32)
    index = read_json(b / 'features/train/index.json')
    found = set()
    for part in index['chunks']:
        matches = [(j, i-part['start']) for j, i in enumerate(indices) if part['start'] <= i < part['end']]
        if matches:
            path = b / 'features/train' / part['file']
            if sha(path) != part['sha256']:
                raise ValueError('Training feature chunk changed during cache construction.')
            a = np.load(path, mmap_mode='r', allow_pickle=False)
            for j, offset in matches:
                raw[j] = a[offset]
                found.add(j)
    if len(found) != 32:
        raise ValueError('Selected training features are missing.')
    keys = normalize(raw)
    labels = np.asarray([rows[i]['label'] for i in indices], dtype=np.int64)
    save_array(out / 'cache_keys.npy', keys)
    save_array(out / 'cache_labels.npy', labels)
    save_json(out / 'cache_manifest.json', {
        'seed': 42, 'shots_per_class': 16, 'class_order': ['Real', 'AI'], 'source_split': 'train',
        'train_rows_sha256': identity(rows), 'train_index_sha256': sha(b / 'features/train/index.json'),
        'keys_sha256': sha(out / 'cache_keys.npy'), 'labels_sha256': sha(out / 'cache_labels.npy'),
        'selected_samples': [{'train_manifest_index': i, **rows[i]} for i in indices]})


def load_head(baseline):
    state = torch.load(Path(baseline) / 'best.pth', map_location='cpu', weights_only=True)
    if set(state) != {'weight', 'bias'} or tuple(state['weight'].shape) != (1, 768) or tuple(state['bias'].shape) != (1,):
        raise ValueError('Expected the unchanged original Linear(768,1) checkpoint.')
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid original classifier parameters.')
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(state)
    return head.requires_grad_(False).eval()


def load_keys(out, device):
    out = Path(out)
    m = read_json(out / 'cache_manifest.json')
    for name, field in [('cache_keys.npy', 'keys_sha256'), ('cache_labels.npy', 'labels_sha256')]:
        if sha(out / name) != m[field]:
            raise ValueError('Cache changed after construction.')
    keys = np.load(out / 'cache_keys.npy', allow_pickle=False)
    labels = np.load(out / 'cache_labels.npy', allow_pickle=False)
    if (keys.shape != (32, 768) or labels.shape != (32,) or keys.dtype != np.float32
            or not np.isfinite(keys).all() or not np.allclose(np.linalg.norm(keys, axis=1), 1, atol=1e-6)
            or labels.tolist() != [0]*16 + [1]*16):
        raise ValueError('Invalid 16-shot cache.')
    return torch.from_numpy(keys).to(device), torch.from_numpy(labels).to(device)


def score_block(head, raw, keys, labels, query_batch=128):
    """Original head receives raw CPU features; only cache similarity uses unit vectors."""
    if len(raw) > 1024:
        raise ValueError('Original head batch must not exceed 1024.')
    query = normalize(raw)
    with torch.no_grad():
        z = head(torch.from_numpy(np.ascontiguousarray(raw))).flatten()
        p_original = z.sigmoid().numpy()  # Preserve original float32 sigmoid behavior.
        supports = []
        for start in range(0, len(raw), query_batch):
            q = torch.from_numpy(query[start:start+query_batch]).to(keys.device)
            similarity = (q @ keys.T).clamp(-1, 1)
            weights = torch.exp(-5.5 * (1 - similarity))
            supports.append(torch.stack([weights[:, labels == y].sum(dim=1, dtype=torch.float64)
                                         for y in (0, 1)], dim=1).cpu().numpy())
    u = np.concatenate(supports)
    final_logit = z.numpy().astype(np.float64) + u[:, 1] - u[:, 0]
    p_cache = torch.from_numpy(u[:, 1]-u[:, 0]).sigmoid().numpy()
    p_final = torch.from_numpy(final_logit).sigmoid().numpy()
    result = np.column_stack([z.numpy(), p_original, u, final_logit, p_cache, p_final])
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite branch or fused score.')
    return result


def score_split(c, out, split, rows, head, keys, labels, stop_after=None):
    """Atomic 1024-query commits. Uncommitted blocks are recomputed after interruption."""
    b, out = Path(c['baseline_dir']), Path(out)
    directory = out / 'score_chunks' / split
    directory.mkdir(parents=True, exist_ok=True)
    context = {'rows_sha256': identity(rows), 'input_index_sha256': sha(b / 'features' / split / 'index.json'),
               'head_sha256': sha(b / 'best.pth'), 'keys_sha256': sha(out / 'cache_keys.npy'),
               'labels_sha256': sha(out / 'cache_labels.npy'), 'code': read_json(out / 'identity.json')['code'],
               'environment': environment(), 'device': c['device'], 'threads': torch.get_num_threads(),
               'gpu': torch.cuda.get_device_name() if c['device'] == 'cuda' else None}
    path = directory / 'index.json'
    index = read_json(path) if path.exists() else {'context': context, 'columns': COLUMNS, 'n': len(rows), 'chunks': []}
    if index['context'] != context or index['columns'] != COLUMNS or index['n'] != len(rows):
        raise ValueError('Scoring resume identity or environment mismatch.')
    arrays, cursor = [], 0
    for part in index['chunks']:
        p = directory / part['file']
        if Path(part['file']).name != part['file'] or part['start'] != cursor or sha(p) != part['sha256']:
            raise ValueError('Corrupt score chunk or invalid order.')
        a = np.load(p, allow_pickle=False)
        if a.shape != (part['end']-cursor, 7) or not np.isfinite(a).all():
            raise ValueError('Invalid score chunk.')
        arrays.append(a)
        cursor = part['end']
    if cursor > len(rows):
        raise ValueError('Scoring cursor exceeds the split.')
    if cursor == len(rows):
        inspect_cache(b, split, rows)
    if cursor < len(rows):
        x, _ = inspect_cache(b, split, rows, load=True)
        commits = 0
        for start in range(cursor, len(rows), 1024):
            end = min(start+1024, len(rows))
            values = score_block(head, x[start:end], keys, labels)
            name = f'scores_{start:09d}_{end:09d}.npy'
            save_array(directory / name, values)
            index['chunks'].append({'file': name, 'start': start, 'end': end, 'sha256': sha(directory / name)})
            save_json(path, index)
            arrays.append(values)
            commits += 1
            print(f'Score block committed: {split} {end}/{len(rows)}', flush=True)
            if stop_after is not None and commits >= stop_after:
                raise InterruptedError('Synthetic interruption after a complete query block.')
    return np.concatenate(arrays)
