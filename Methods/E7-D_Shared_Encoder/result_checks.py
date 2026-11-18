"""Result schema and prediction-based metric verification shared with earlier experiments."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

SOURCES = ('Midjourney', 'SD_v1.4', 'SD_v1.5', 'ADM', 'GLIDE', 'Wukong', 'VQDM', 'BigGAN')
MODES = ('default', 'calibrated')
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'auroc', 'ap', 'false_positive_rate')
SUMMARY_METRICS = ('accuracy', 'auroc', 'ap')
PREDICTION_FIELDS = ['source', 'image_path', 'true_label', 'true_class', 'p_ai', 'p_real',
                     'default_threshold', 'default_prediction', 'default_confidence', 'default_correct',
                     'calibrated_threshold', 'calibrated_prediction', 'calibrated_confidence', 'calibrated_correct']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def close(a, b, label):
    if not math.isfinite(float(a)) or not math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(f'Result inconsistency: {label}: {a} versus {b}')

def inspect_predictions(directory):
    """Recompute confusion counts and verify per-image decisions; no model inference."""
    d = Path(directory)
    threshold = float(read_json(d / 'threshold.json')['threshold'])
    counts = {(s, m): {'TP': 0, 'TN': 0, 'FP': 0, 'FN': 0} for s in SOURCES for m in MODES}
    ordered, seen = [], set()
    scores = {s: ([], []) for s in SOURCES}
    with (d / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != PREDICTION_FIELDS:
            raise ValueError(f'Prediction CSV schema differs from the baseline: {d}')
        for r in reader:
            source, path, y = r['source'], r['image_path'], int(r['true_label'])
            p = float(r['p_ai'])
            if source not in SOURCES or y not in (0, 1) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('Invalid prediction row.')
            if (source, path) in seen:
                raise ValueError('Duplicate test image row.')
            seen.add((source, path))
            ordered.append((source, path, y))
            scores[source][0].append(y)
            scores[source][1].append(p)
            if r['true_class'] != ('AI-Generated' if y else 'Real'):
                raise ValueError('True label/name mismatch.')
            close(r['p_real'], 1-p, 'p_real')
            for mode, t in [('default', .5), ('calibrated', threshold)]:
                close(r[f'{mode}_threshold'], t, 'threshold')
                pred = int(p >= t)
                if r[f'{mode}_prediction'] != ('AI-Generated' if pred else 'Real'):
                    raise ValueError('Prediction does not match threshold.')
                if int(r[f'{mode}_correct']) != int(pred == y):
                    raise ValueError('Incorrect correctness flag.')
                close(r[f'{mode}_confidence'], p if pred else 1-p, 'confidence')
                key = 'TP' if y and pred else 'FN' if y else 'FP' if pred else 'TN'
                counts[source, mode][key] += 1
    return counts, identity(ordered), ordered, scores

def inspect_seed(directory, experiment, seed):
    from sklearn.metrics import average_precision_score, roc_auc_score
    d = Path(directory)
    done = read_json(d / 'completed.json')
    if done['status'] != 'passed':
        raise ValueError(f'Incomplete run: {d}')
    if sha(d / 'predictions.csv') != done['predictions_sha256']:
        raise ValueError(f'Prediction checksum mismatch: {d}')
    if experiment != 'E0':
        if done['experiment'] != experiment or done['seed'] != seed:
            raise ValueError('Experiment/seed label mismatch.')
        for name, field in [('metrics_by_source.csv', 'metrics_sha256'), ('summary.json', 'summary_sha256'),
                            ('threshold.json', 'threshold_sha256')]:
            if sha(d / name) != done[field]:
                raise ValueError(f'Output checksum mismatch: {d / name}')
        for name, digest in done['artifacts_sha256'].items():
            if sha(d / name) != digest:
                raise ValueError(f'Figure/report checksum mismatch: {d / name}')
    counts, fingerprint, ordered, scores = inspect_predictions(d)
    if experiment != 'E0' and fingerprint != done['prediction_identity_sha256']:
        raise ValueError('Prediction image identity mismatch.')
    if len(ordered) != done['test_images']:
        raise ValueError('Completed test count mismatch.')
    with (d / 'metrics_by_source.csv').open(newline='', encoding='utf-8') as stream:
        table = list(csv.DictReader(stream))
    if len(table) != 16 or {(r['source'], r['threshold_type']) for r in table} != set(counts):
        raise ValueError('Expected exactly eight sources times two thresholds.')
    result = []
    for r in table:
        s, mode = r['source'], r['threshold_type']
        n = counts[s, mode]
        tp, tn, fp, fn = (n[k] for k in ('TP', 'TN', 'FP', 'FN'))
        total = tp + tn + fp + fn
        if not total or not tn+fp or not tp+fn:
            raise ValueError('Test source is missing one class.')
        for key, value in {**n, 'n': total, 'n_real': tn+fp, 'n_fake': tp+fn, 'correct': tp+tn}.items():
            close(r[key], value, key)
        values = {'accuracy': (tp+tn)/total, 'precision': tp/(tp+fp) if tp+fp else 0,
                  'recall': tp/(tp+fn), 'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                  'auroc': roc_auc_score(*scores[s]), 'ap': average_precision_score(*scores[s])}
        for key, value in values.items():
            close(r[key], value, key)
        values['false_positive_rate'] = fp/(fp+tn)
        result.append({'experiment': experiment, 'seed': seed, 'source': s, 'threshold_type': mode,
                       **values})
    summary = read_json(d / 'summary.json')
    for mode in MODES:
        for key in SUMMARY_METRICS:
            group = [r for r in result if r['threshold_type'] == mode]
            for name, subset in [('avg8', group), ('unseen7', [r for r in group if r['source'] != 'SD_v1.4']),
                                 ('sd14', [r for r in group if r['source'] == 'SD_v1.4'])]:
                close(summary[mode][key][name], statistics.mean(r[key] for r in subset), name)
    return result, fingerprint
