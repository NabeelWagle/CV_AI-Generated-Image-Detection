"""Reuse E5 input checks and scoring conventions."""
import csv

import numpy as np

from common import SOURCES, identity, read_json, sha
from e4_reference import verify_results
from result_checks import inspect_seed

ALPHA = 3 / 7
COLUMNS = ('z_original', 'p_original', 'u_real', 'u_ai', 'z_final', 'p_cache', 'p_final')


def sigmoid(logit):
    return np.exp(-np.logaddexp(0, -np.asarray(logit, dtype=np.float64)))


def fuse(scores):
    z = scores[:, 0] + ALPHA * (scores[:, 3] - scores[:, 2])
    return z, sigmoid(z)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def require_alignment(rows, recorded, source=None):
    if len(rows) != len(recorded) or any(
        (r['path'], r['label']) != (v['image_path'], int(v['true_label']))
        or (source is not None and v['source'] != source)
        for r, v in zip(rows, recorded)
    ):
        raise ValueError('Prediction rows do not match the first-round manifest.')


def validate_scores(scores):
    if not np.isfinite(scores).all() or np.any((scores[:, 2:4] < 0) | (scores[:, 2:4] > 16.00001)):
        raise ValueError('Invalid E4 branch scores.')
    delta = scores[:, 3] - scores[:, 2]
    for column, reference in [(1, sigmoid(scores[:, 0])), (4, scores[:, 0] + delta),
                              (5, sigmoid(delta)), (6, sigmoid(scores[:, 0] + delta))]:
        if not np.allclose(scores[:, column], reference, atol=1e-7, rtol=1e-6):
            raise ValueError('E4 branch scores do not reproduce the alpha=1 formula.')


def validate_inputs(base, e4, manifest, tests):
    verify_results(e4)
    protocol = read_json(e4 / 'experiment.json')
    if tuple(protocol[k] for k in ('experiment', 'seed', 'shots_per_class', 'alpha', 'beta')) != ('E4', 42, 16, 1, 5.5):
        raise ValueError('Expected E4 with alpha=1, beta=5.5 and seed 42.')
    lock = read_json(e4 / 'models_locked.json')
    binding = read_json(e4 / 'identity.json')['baseline_files']
    if not {'branch_scores.csv', 'predictions.csv', 'metrics_by_source.csv', 'summary.json'} <= set(
            read_json(e4 / 'completed.json')['artifacts_sha256']):
        raise ValueError('E4 completion marker lacks required artifacts.')
    for name in ('manifest.json', 'test_manifest.json', 'example_manifest.json', 'config.json', 'best.pth',
                 'threshold.json', 'predictions.csv', 'metrics_by_source.csv', 'summary.json', 'completed.json',
                 'calibration_predictions.csv', 'features/train/index.json', 'features/calibration/index.json'):
        if sha(base / name) != binding[name]:
            raise ValueError(f'First-round input differs from the E4 reference: {name}')
    if (lock['manifest_sha256'] != binding['manifest.json'] or lock['test_manifest_sha256'] != binding['test_manifest.json']
            or lock['protocol_sha256'] != identity(protocol) or sha(e4 / 'original_head.pth') != binding['best.pth']):
        raise ValueError('E4 model lock refers to different inputs.')
    cache = read_json(e4 / 'cache_manifest.json')
    rng = np.random.default_rng(42)
    selected = []
    for label in (0, 1):
        candidates = [i for i, r in enumerate(manifest['train']) if r['label'] == label]
        selected.extend(rng.choice(candidates, size=16, replace=False).tolist())
    if (cache['source_split'] != 'train' or cache['train_rows_sha256'] != identity(manifest['train'])
            or cache['train_index_sha256'] != binding['features/train/index.json']
            or cache['selected_samples'] != [{'train_manifest_index': i, **manifest['train'][i]} for i in selected]
            or cache['keys_sha256'] != sha(e4 / 'cache_keys.npy')
            or cache['labels_sha256'] != sha(e4 / 'cache_labels.npy')):
        raise ValueError('E4 cache differs from the fixed training sample.')
    labels = np.load(e4 / 'cache_labels.npy', allow_pickle=False)
    keys = np.load(e4 / 'cache_keys.npy', allow_pickle=False)
    if labels.tolist() != [0]*16 + [1]*16 or keys.shape != (32, 768) or not np.allclose(
            np.linalg.norm(keys, axis=1), 1, atol=1e-6):
        raise ValueError('Invalid E4 cache arrays.')
    original, e0_identity = inspect_seed(base, 'E0', 42)
    adapted, e4_identity = inspect_seed(e4, 'E4', 42)
    ordered = [(s, r['path'], r['label']) for s in SOURCES for r in tests[s]]
    if identity(ordered) != e0_identity or e0_identity != e4_identity:
        raise ValueError('E0 and E4 test rows differ.')
    return original, adapted


def groups():
    return {'avg8': SOURCES, 'unseen7': [s for s in SOURCES if s != 'SD_v1.4'],
            'sd14': ['SD_v1.4'], 'target3': ['ADM','VQDM','BigGAN']}
