#!/usr/bin/env python3
"""E4: immutable original head plus a frozen 16-shot Tip-inspired cache; no training."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from common import (ROOT, SOURCES, RunLock, code_identity, environment, identity, load_config,
                    read_json, save_json, seed_all, sha)
from data import inspect_cache, manifests, validate_reference
from engine import build_cache, load_head, load_keys, score_split
from metrics import metrics, select_threshold
from reporting import prediction_row, source_plots, write_csv


def assert_original(rows, scores, references):
    errors = []
    for r, score in zip(rows, scores):
        reference = references.get(r['path'])
        if reference is None or int(reference['true_label']) != r['label']:
            raise ValueError('Missing or mismatched original branch reference.')
        p = float(reference['p_ai'])
        if not np.isclose(score[1], p, atol=1e-6, rtol=1e-5):
            raise ValueError('Frozen original branch differs from first-round predictions.')
        errors.append(abs(score[1] - p))
    return float(max(errors, default=0))


def read_references(path, source=None):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        result = {}
        for r in csv.DictReader(stream):
            if source is not None and r.get('source') != source:
                continue
            if r['image_path'] in result:
                raise ValueError('Duplicate original prediction reference.')
            result[r['image_path']] = r
    return result


def prepare(c, protocol, expected):
    out, b = Path(c['output_dir']), Path(c['baseline_dir'])
    if out.exists():
        raise FileExistsError('Output exists. Resume unchanged, or choose a fresh output directory.')
    checked = validate_reference(c, expected)
    checkpoint = sha(b / 'best.pth')
    if (read_json(b / 'training_complete.json')['checkpoint_sha256'] != checkpoint
            or read_json(b / 'threshold.json')['checkpoint_sha256'] != checkpoint
            or read_json(b / 'threshold.json')['threshold'] != protocol['legacy_threshold']):
        raise ValueError('Original classifier or threshold lineage mismatch.')
    load_head(b)
    out.mkdir(parents=True)
    save_json(out / 'config.json', c)
    save_json(out / 'experiment.json', protocol)
    save_json(out / 'identity.json', {'code': code_identity(), 'protocol': identity(protocol),
              'baseline_files': expected['files'], 'environment': environment()})
    build_cache(c, out, manifests(b)['train'])
    save_json(out / 'cache_reuse.json', {'baseline_dir': c['baseline_dir'], 'checks': checked,
              'clip_reencoded': False, 'training_performed': False, 'seed': 42, 'cache_samples': 32,
              'head_sha256': checkpoint, 'note': 'No training, augmentation or new classifier checkpoint.'})
    for name in ('manifest.json', 'test_manifest.json', 'example_manifest.json', 'counts.json',
                 'clean_test_counts.json', 'test_deduplication_provenance.json',
                 'excluded_training_images.json', 'excluded_test_images.json', 'excluded_test_overlaps.csv'):
        if (b / name).exists():
            shutil.copy2(b / name, out / name)
    shutil.copy2(b / 'best.pth', out / 'original_head.pth')
    snapshot = out / 'code_snapshot'
    snapshot.mkdir()
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in ('.py', '.json', '.md', '.txt', '.sbatch'):
            shutil.copy2(path, snapshot / path.name)
    save_json(out / 'prepared.json', {'status': 'passed', 'cache_manifest_sha256': sha(out / 'cache_manifest.json')})
    print('Prepared E4: seed 42, 16 Real + 16 AI cache samples; alpha=1, beta=5.5.', flush=True)


def validate_run(c, protocol, expected):
    out, b = Path(c['output_dir']), Path(c['baseline_dir'])
    if not (out / 'prepared.json').exists():
        raise ValueError('Prepare did not complete. Preserve the partial output and choose a new directory.')
    binding = read_json(out / 'identity.json')
    if (read_json(out / 'config.json') != c or binding['code'] != code_identity()
            or binding['protocol'] != identity(protocol) or read_json(out / 'experiment.json') != protocol
            or binding['baseline_files'] != expected['files'] or binding['environment'] != environment()):
        raise ValueError('Configuration, protocol, code or environment changed since prepare.')
    for name, digest in expected['files'].items():
        if sha(b / name) != digest:
            raise ValueError(f'Fixed first-round input changed: {name}')
    if sha(out / 'cache_manifest.json') != read_json(out / 'prepared.json')['cache_manifest_sha256']:
        raise ValueError('Selected cache sample manifest changed.')
    if sha(out / 'original_head.pth') != sha(b / 'best.pth'):
        raise ValueError('Original classifier copy changed.')
    load_keys(out, 'cpu')
    return out


def lock_files(out):
    return {name: sha(Path(out) / name) for name in ('original_head.pth', 'cache_keys.npy', 'cache_labels.npy',
            'cache_manifest.json', 'experiment.json', 'threshold.json', 'calibration_predictions.csv')}


def verify_lock(out):
    if read_json(Path(out) / 'models_locked.json')['files'] != lock_files(out):
        raise ValueError('Locked classifier, cache, protocol or threshold changed.')


def calibrate(c, protocol, out):
    b = Path(c['baseline_dir'])
    rows = manifests(b)['calibration']
    head, (keys, labels) = load_head(b), load_keys(out, c['device'])
    scores = score_split(c, out, 'calibration', rows, head, keys, labels)
    if sha(b / 'best.pth') != sha(out / 'original_head.pth'):
        raise ValueError('Original classifier changed during calibration.')
    error = assert_original(rows, scores, read_references(b / 'calibration_predictions.csv'))
    y, p = np.array([r['label'] for r in rows], np.float32), scores[:, 6]
    threshold = select_threshold(y, p)
    save_json(out / 'threshold.json', {'threshold': threshold, 'comparison': '>=', 'criterion': 'accuracy',
              'source': 'independent SD_v1.4 calibration split for E4 fused score',
              'checkpoint_sha256': sha(b / 'best.pth'), 'manifest_sha256': sha(b / 'manifest.json'),
              'calibration_cache_sha256': sha(b / 'features/calibration/index.json'),
              'calibration_accuracy': metrics(y, p, threshold)['accuracy'],
              'legacy_threshold': protocol['legacy_threshold'],
              'note': 'Decision threshold selection is not probability calibration.'})
    write_csv(out / 'calibration_predictions.csv',
              ({'image_path': r['path'], 'true_label': r['label'], 'p_ai': float(v)} for r, v in zip(rows, p)))
    save_json(out / 'original_branch_calibration_check.json', {'status': 'passed', 'max_absolute_error': error})
    save_json(out / 'models_locked.json', {'status': 'locked', 'experiment': 'E4', 'seed': 42,
              'files': lock_files(out), 'protocol_sha256': identity(protocol),
              'manifest_sha256': sha(b / 'manifest.json'), 'test_manifest_sha256': sha(b / 'test_manifest.json')})
    print(f'Cache and E4 threshold locked: {threshold:.8g}. No test-based parameter selection.', flush=True)


def summary_for(table, modes):
    result = {}
    for mode in modes:
        group = [r for r in table if r['threshold_type'] == mode]
        result[mode] = {key: {'avg8': sum(r[key] for r in group)/8,
                             'unseen7': sum(r[key] for r in group if r['source'] != 'SD_v1.4')/7,
                             'sd14': next(r[key] for r in group if r['source'] == 'SD_v1.4')}
                        for key in ('accuracy', 'auroc', 'ap')}
    return result


def check_completed(out):
    done = read_json(Path(out) / 'completed.json')
    for name, digest in done['artifacts_sha256'].items():
        if sha(Path(out) / name) != digest:
            raise ValueError(f'Completed output changed or missing: {name}')
    return done


def evaluate(c, protocol, out):
    from data import mapped_image
    verify_lock(out)
    if (out / 'completed.json').exists():
        check_completed(out)
        print('Skipping verified completed E4 evaluation.', flush=True)
        return
    b = Path(c['baseline_dir'])
    tests = read_json(b / 'test_manifest.json')['rows']
    examples = read_json(b / 'example_manifest.json')
    threshold = read_json(out / 'threshold.json')['threshold']
    head, (keys, labels) = load_head(b), load_keys(out, c['device'])
    table, legacy, branches, errors, identities, total = [], [], [], {}, [], 0
    error_examples = []
    predictions_tmp, branch_tmp = out / 'predictions.csv.tmp', out / 'branch_scores.csv.tmp'
    with predictions_tmp.open('w', newline='', encoding='utf-8') as pf, branch_tmp.open('w', newline='', encoding='utf-8') as bf:
        pw, bw = None, None
        for source in SOURCES:
            rows = tests[source]
            scores = score_split(c, out, f'test_{source}', rows, head, keys, labels)
            errors[source] = assert_original(rows, scores, read_references(b / 'predictions.csv', source))
            y = np.asarray([r['label'] for r in rows], dtype=np.float32)
            p = scores[:, 6]
            for row, score in zip(rows, scores):
                predicted = prediction_row(source, row, score[6], threshold)
                branch = {'source': source, 'image_path': row['path'], 'true_label': row['label'],
                          'z_original': float(score[0]), 'p_original': float(score[1]),
                          'u_real': float(score[2]), 'u_ai': float(score[3]),
                          'z_final': float(score[4]), 'p_cache': float(score[5]), 'p_final': float(score[6])}
                if pw is None:
                    pw, bw = csv.DictWriter(pf, fieldnames=list(predicted)), csv.DictWriter(bf, fieldnames=list(branch))
                    pw.writeheader(); bw.writeheader()
                pw.writerow(predicted); bw.writerow(branch)
                if not predicted['default_correct'] and len(error_examples) < 8:
                    error_examples.append(predicted)
                identities.append((source, row['path'], row['label']))
                total += 1
            for mode, t in [('default', .5), ('calibrated', threshold)]:
                table.append({'source': source, 'threshold_type': mode, 'threshold': t, **metrics(y, p, t)})
            legacy.append({'source': source, 'threshold_type': 'legacy_transfer',
                           'threshold': protocol['legacy_threshold'], **metrics(y, p, protocol['legacy_threshold'])})
            for name, column in [('original_head', 1), ('cache_only', 5)]:
                branches.append({'branch': name, 'source': source, 'threshold_type': 'default',
                                 'threshold': .5, **metrics(y, scores[:, column], .5)})
            source_plots(out, source, rows, y, p, threshold, examples[source],
                         image_map=lambda path: mapped_image(c, path))
            print(f'Evaluated E4 {source}: {len(rows)} images', flush=True)
    predictions_tmp.replace(out / 'predictions.csv')
    branch_tmp.replace(out / 'branch_scores.csv')
    write_csv(out / 'metrics_by_source.csv', table)
    write_csv(out / 'legacy_threshold_metrics_by_source.csv', legacy)
    write_csv(out / 'branch_metrics_by_source.csv', branches)
    save_json(out / 'summary.json', summary_for(table, ('default', 'calibrated')))
    save_json(out / 'legacy_threshold_summary.json', summary_for(legacy, ('legacy_transfer',)))
    if sha(b / 'best.pth') != sha(out / 'original_head.pth'):
        raise ValueError('Original classifier changed during test evaluation.')
    save_json(out / 'original_branch_test_check.json', {'status': 'passed', 'max_absolute_error_by_source': errors,
              'checkpoint_unchanged': sha(b / 'best.pth') == sha(out / 'original_head.pth')})
    report(out, table, threshold, protocol, error_examples)
    verify_lock(out)
    artifacts = [out / name for name in ('predictions.csv', 'branch_scores.csv', 'metrics_by_source.csv',
                  'summary.json', 'legacy_threshold_metrics_by_source.csv', 'legacy_threshold_summary.json',
                  'branch_metrics_by_source.csv', 'experiment_report.md', 'original_branch_test_check.json')]
    artifacts += sorted((out / 'plots').glob('*.png')) + sorted((out / 'panels').glob('*.png'))
    if len(list((out / 'plots').glob('*.png'))) != 16 or len(list((out / 'panels').glob('*.png'))) != 8:
        raise ValueError('Incomplete first-round-compatible plots or example panels.')
    save_json(out / 'completed.json', {'status': 'passed', 'experiment': 'E4', 'seed': 42,
              'test_images': total, 'example_panels': 8, 'training_performed': False,
              'predictions_sha256': sha(out / 'predictions.csv'), 'metrics_sha256': sha(out / 'metrics_by_source.csv'),
              'summary_sha256': sha(out / 'summary.json'), 'threshold_sha256': sha(out / 'threshold.json'),
              'models_locked_sha256': sha(out / 'models_locked.json'),
              'prediction_identity_sha256': identity(identities),
              'artifacts_sha256': {str(p.relative_to(out)): sha(p) for p in artifacts}})


def report(out, table, threshold, protocol, error_examples):
    lines = ['# E4: Tip-inspired cache logit addition', '', '## Method', '',
             'Frozen first-round CLIP ViT-L/14 and original Linear(768,1); no training or augmentation.',
             'Original head receives unchanged raw features on CPU; only cache keys and queries are L2-normalized.',
             'Training-only cache: 16 Real + 16 AI, sampled without replacement with numpy.default_rng(42).',
             'alpha=1; beta=5.5; unnormalized class support sums over all 32 selected cache samples.',
             'Original class scores [0,z]; final scores [u_real,z+u_ai]; P(AI)=sigmoid(z+u_ai-u_real).',
             'This replaces probability averaging. Alpha is not a branch percentage.',
             'Tip-inspired adaptation uses the existing binary head and omits cache augmentation; not an exact paper reproduction.', '',
             '## Results', '', '| Source | Threshold type | Accuracy | Precision | Recall | F1 | AUROC | AP |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f'| {r["source"]} | {r["threshold_type"]} | ' +
                     ' | '.join(f'{r[k]:.4f}' for k in ('accuracy','precision','recall','f1','auroc','ap')) + ' |')
    lines += ['', '## Summary', '']
    for mode, values in summary_for(table, ('default','calibrated')).items():
        lines.append(f'- {mode}: average-eight accuracy={values["accuracy"]["avg8"]:.4f}; '
                     f'unseen-seven accuracy={values["accuracy"]["unseen7"]:.4f}; '
                     f'SD v1.4 accuracy={values["accuracy"]["sd14"]:.4f}.')
    lines += ['', '## Actual error examples at the primary threshold', '']
    for row in error_examples:
        lines.append(f'- {row["source"]}: `{row["image_path"]}`; true={row["true_class"]}, '
                     f'prediction={row["default_prediction"]}, P(AI)={row["p_ai"]:.5f}.')
    if not error_examples:
        lines.append('No classification errors were observed in this evaluation.')
    lines += ['', '## Thresholds and limitations', '', f'Primary threshold: 0.5; new calibration threshold: {threshold:.8g}.',
              f'Legacy transfer threshold: {protocol["legacy_threshold"]:.17g}; separate results are provided.',
              'Only the independent original calibration split selects the new threshold; alpha, beta and cache membership remain fixed.',
              'Source calibration improvement does not guarantee unseen-generator improvement.',
              'All displayed probabilities are uncalibrated model scores, not verified correctness rates.',
              'A single fixed cache seed is evaluated; no cross-seed standard deviation is claimed.',
              'Previously inspected first-round tests make this an exploratory follow-up.',
              'Cache-only and original-head diagnostics use threshold 0.5; they are not alternative selected methods.',
              'No training loss, optimizer, new classifier checkpoint or encoder extraction timing is fabricated.',
              'Image perturbation robustness remains separate future work.', '']
    (out / 'experiment_report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check','prepare','calibrate','evaluate','all'])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    c, protocol = load_config(args.config), read_json(ROOT / 'experiment.json')
    if (protocol['seed'], protocol['shots_per_class'], protocol['alpha'], protocol['beta']) != (42,16,1,5.5):
        raise ValueError('This fixed protocol requires seed=42, 16 shots per class, alpha=1, beta=5.5.')
    expected = read_json(ROOT / 'expected_baseline.json')
    if args.stage == 'check':
        validate_reference(c, expected); load_head(c['baseline_dir'])
        print('First-round metadata, caches, example images and classifier passed.')
        return
    if args.stage == 'prepare' or (args.stage == 'all' and not Path(c['output_dir']).exists()):
        prepare(c, protocol, expected)
        if args.stage == 'prepare':
            return
    out = validate_run(c, protocol, expected)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.set_num_threads(c['cpu_threads'])
    seed_all(42)
    if c['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Request a GPU allocation or explicitly prepare a separate CPU run.')
    with RunLock(out):
        started = time.perf_counter()
        try:
            save_json(out / f'environment_{args.stage}.json', environment())
            if args.stage in ('all','calibrate'):
                if (out / 'models_locked.json').exists():
                    verify_lock(out)
                else:
                    calibrate(c, protocol, out)
            if args.stage in ('all','evaluate'):
                # Recheck data and original images even when recovering scoring chunks.
                validate_reference(c, expected)
                evaluate(c, protocol, out)
            stage = {'status': 'passed', 'elapsed_seconds': time.perf_counter()-started, 'training_performed': False}
            if c['device'] == 'cuda':
                stage.update(gpu_name=torch.cuda.get_device_name(), peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                             peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9)
            save_json(out / f'stage_{args.stage}.json', stage)
            (out / f'failure_{args.stage}.json').unlink(missing_ok=True)
        except Exception as error:
            save_json(out / f'failure_{args.stage}.json', {'error_type': type(error).__name__,
                      'error': str(error), 'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
