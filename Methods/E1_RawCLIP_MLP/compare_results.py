#!/usr/bin/env python3
"""Verify and compare completed E1/E2/E3 outputs and the single-seed first-round E0."""
import argparse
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


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def compare(e0, experiments, output):
    # Validate all inputs before creating any output directory.
    records, reference_fingerprint, lineage = [], None, None
    baseline_manifest = sha(Path(e0) / 'manifest.json')
    baseline_tests = sha(Path(e0) / 'test_manifest.json')
    records0, reference_fingerprint = inspect_seed(e0, 'E0', 42)
    records += records0
    source_bindings = {}
    for experiment, root in experiments.items():
        root = Path(root)
        done = read_json(root / 'completed.json')
        locked = read_json(root / 'models_locked.json')
        if (done['status'] != 'passed' or done['experiment'] != experiment
                or done['seeds'] != [42, 43, 44]
                or done['models_locked_sha256'] != sha(root / 'models_locked.json')):
            raise ValueError(f'Incomplete experiment or changed model lock: {experiment}')
        context = locked['context']
        current_lineage = {k: context[k] for k in ('manifest_sha256', 'test_manifest_sha256',
                                                  'example_manifest_sha256', 'clip_sha256',
                                                  'train_cache', 'validation_cache', 'calibration_cache')}
        if context['manifest_sha256'] != baseline_manifest or context['test_manifest_sha256'] != baseline_tests:
            raise ValueError('New experiments do not reference the supplied E0 data.')
        if lineage is not None and lineage != current_lineage:
            raise ValueError('Experiments use different data, CLIP or cache identities.')
        lineage = current_lineage
        p = read_json(root / 'experiment_matrix.json')['protocol']
        if (p['experiment'] != experiment or p['residual'] != (experiment != 'E1')
                or p['kind'] != ('linear' if experiment == 'E2' else 'mlp')):
            raise ValueError('Incorrect experiment protocol.')
        source_bindings[experiment] = p
        for seed in (42, 43, 44):
            d = root / f'seed_{seed}'
            completed = read_json(d / 'completed.json')
            if completed['context'] != context:
                raise ValueError('Seed result context differs from experiment lock.')
            for name, field in [('best.pth', 'checkpoint_sha256'), ('threshold.json', 'threshold_sha256')]:
                if completed[field] != locked['seeds'][str(seed)][name]:
                    raise ValueError('Seed checkpoint/threshold differs from locked model.')
            for name, digest in locked['seeds'][str(seed)].items():
                # Recovery checkpoints are not required, but every locked file is exported.
                if sha(d / name) != digest:
                    raise ValueError(f'Locked result file changed: {d / name}')
            found, fingerprint = inspect_seed(d, experiment, seed)
            if fingerprint != reference_fingerprint:
                raise ValueError('Test images, labels or order differ across experiments.')
            records += found
    normalized = [{k: v for k, v in p.items() if k not in ('experiment', 'name', 'kind', 'residual')}
                  for p in source_bindings.values()]
    if normalized[1:] != normalized[:-1]:
        raise ValueError('Shared training protocols differ between experiments.')
    out = Path(output)
    if out.exists():
        raise FileExistsError('Comparison output already exists. Choose a new directory.')
    out.mkdir(parents=True)
    write_csv(out / 'comparison_per_seed.csv', records)
    by_source = []
    for experiment in ('E0', 'E1', 'E2', 'E3'):
        for source in SOURCES:
            for mode in MODES:
                group = [r for r in records if r['experiment'] == experiment and r['source'] == source
                         and r['threshold_type'] == mode]
                row = {'experiment': experiment, 'source': source, 'threshold_type': mode, 'n_seeds': len(group)}
                for key in METRICS:
                    values = [r[key] for r in group]
                    row[key + '_mean'] = statistics.mean(values)
                    row[key + '_std'] = statistics.stdev(values) if len(values) > 1 else ''
                by_source.append(row)
    write_csv(out / 'comparison_by_source.csv', by_source)
    summary = []
    for experiment in ('E0', 'E1', 'E2', 'E3'):
        for mode in MODES:
            for group_name, sources in [('avg8', SOURCES), ('unseen7', tuple(s for s in SOURCES if s != 'SD_v1.4')),
                                        ('sd14', ('SD_v1.4',)), ('target3', ('ADM', 'VQDM', 'BigGAN'))]:
                seeds = [42] if experiment == 'E0' else [42, 43, 44]
                row = {'experiment': experiment, 'threshold_type': mode, 'group': group_name, 'n_seeds': len(seeds)}
                for key in METRICS:
                    values = [statistics.mean(r[key] for r in records if r['experiment'] == experiment
                              and r['seed'] == seed and r['threshold_type'] == mode and r['source'] in sources)
                              for seed in seeds]
                    row[key + '_mean'] = statistics.mean(values)
                    row[key + '_std'] = statistics.stdev(values) if len(values) > 1 else ''
                summary.append(row)
    write_csv(out / 'comparison_summary.csv', summary)
    deltas = []
    for left, right in [('E3', 'E1'), ('E3', 'E2'), ('E2', 'E0'), ('E3', 'E0')]:
        for seed in ([42] if right == 'E0' else [42, 43, 44]):
            for source in SOURCES:
                for mode in MODES:
                    a = next(r for r in records if (r['experiment'], r['seed'], r['source'], r['threshold_type']) == (left, seed, source, mode))
                    b = next(r for r in records if (r['experiment'], r['seed'], r['source'], r['threshold_type']) == (right, seed, source, mode))
                    deltas.append({'comparison': f'{left}_minus_{right}', 'seed': seed, 'source': source,
                                   'threshold_type': mode, **{key + '_delta': a[key] - b[key] for key in METRICS}})
    write_csv(out / 'paired_deltas.csv', deltas)
    ae_checks = []
    for seed in (42, 43, 44):
        first = read_json(Path(experiments['E2']) / f'seed_{seed}/ae_training_complete.json')
        second = read_json(Path(experiments['E3']) / f'seed_{seed}/ae_training_complete.json')
        ae_checks.append({'seed': seed, 'E2_ae_state_sha256': first['model_state_sha256'],
                          'E3_ae_state_sha256': second['model_state_sha256'],
                          'identical_ae_weights': first['model_state_sha256'] == second['model_state_sha256']})
    write_csv(out / 'ae_consistency.csv', ae_checks)
    plot_comparison(out, by_source)
    lines = ['# E1 / E2 / E3 comparison', '',
             'E3 was prespecified as the primary method; no winning seed or method is selected here.',
             'Means and sample standard deviations (ddof=1) summarize seeds 42,43,44.',
             'E0 has seed 42 only: standard deviation is left empty; E0 paired deltas use seed 42 only.',
             'Model training, source validation and test evaluation use the original fixed data splits.',
             'Decision-threshold calibration does not calibrate probabilities.',
             'The previously inspected first-round tests make this an exploratory follow-up.',
             'CPU versus CUDA training and architecture-dependent initialization limit strict equivalence to old E0.', '',
             '| Experiment | Threshold | Group | Accuracy mean | AUROC mean | AP mean |',
             '|---|---|---|---:|---:|---:|']
    for row in summary:
        lines.append(f'| {row["experiment"]} | {row["threshold_type"]} | {row["group"]} | '
                     f'{row["accuracy_mean"]:.4f} | {row["auroc_mean"]:.4f} | {row["ap_mean"]:.4f} |')
    if not all(r['identical_ae_weights'] for r in ae_checks):
        lines += ['', 'E2/E3 autoencoder weights differ for at least one seed. Inspect hardware, environment and AE histories;',
                  'the E3 versus E2 comparison is not solely a classifier-head change in this case. See ae_consistency.csv.']
    (out / 'comparison_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'comparison_identity.json').write_text(json.dumps({'lineage': lineage,
        'test_image_identity_sha256': reference_fingerprint, 'primary_method': 'E3',
        'input_result_dirs': {'E0': str(Path(e0).resolve()), **{k: str(Path(v).resolve()) for k, v in experiments.items()}}}, indent=2) + '\n')
    print(f'Validated all 10 result sets and wrote comparison: {out}')


def plot_comparison(out, table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    for mode in MODES:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        x = np.arange(len(SOURCES))
        for ax, key in zip(axes, ('accuracy', 'auroc')):
            for j, experiment in enumerate(('E0', 'E1', 'E2', 'E3')):
                rows = [next(r for r in table if r['experiment'] == experiment and r['source'] == s
                             and r['threshold_type'] == mode) for s in SOURCES]
                ax.bar(x+(j-1.5)*.2, [r[key+'_mean'] for r in rows], .2, label=experiment,
                       yerr=[float(r[key+'_std'] or 0) for r in rows], capsize=2)
            ceiling = max(1.05, max(r[key+'_mean'] + float(r[key+'_std'] or 0)
                                   for r in table if r['threshold_type'] == mode) * 1.04)
            ax.set(xticks=x, xticklabels=SOURCES, ylim=(0, ceiling), ylabel=key.upper())
            ax.grid(axis='y', alpha=.2)
        axes[0].legend(ncol=4)
        fig.suptitle(f'{mode.capitalize()} threshold: E0 single seed; E1/E2/E3 mean +/- sample SD')
        fig.tight_layout()
        fig.savefig(out / f'comparison_{mode}.png', dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('e0', 'e1', 'e2', 'e3', 'output'):
        parser.add_argument('--' + key, required=True)
    args = parser.parse_args()
    compare(args.e0, {'E1': args.e1, 'E2': args.e2, 'E3': args.e3}, args.output)


if __name__ == '__main__':
    main()
