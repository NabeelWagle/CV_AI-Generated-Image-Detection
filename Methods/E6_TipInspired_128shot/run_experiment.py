"""Evaluate 128-shot cache expansion on the same E0/E5 test images."""
import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from cache128 import BETA, SHOTS, build_cache, cache_support, write_cache
from common import SOURCES, environment, identity, read_json, save_json, sha
from data import inspect_cache, mapped_image
from e5_reference import (ALPHA, COLUMNS, fuse, groups, read_csv, require_alignment,
                          sigmoid, validate_inputs, validate_scores)
from engine import load_head
from metrics import metrics, select_threshold
from reporting import prediction_row, source_plots, write_csv
from result_checks import inspect_seed

FPR_CAP = .05


def recall_at_fpr(y, scores):
    """Use attainable thresholds with tied scores kept together."""
    fpr, recall, thresholds = roc_curve(y, scores, pos_label=1, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= FPR_CAP)
    best = eligible[np.argmax(recall[eligible])]
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(float(scores.max()), np.inf))
    predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & (y == 1)))
    fp = int(np.count_nonzero(predicted & (y == 0)))
    return {'fpr_cap': FPR_CAP, 'ai_recall_at_5pct_fpr': float(recall[best]),
            'actual_real_fpr': float(fpr[best]), 'threshold': threshold,
            'true_positives': tp, 'false_positives': fp}


def load_bound_features(base, split, rows, binding):
    if sha(base / 'features' / split / 'index.json') != binding[f'features/{split}/index.json']:
        raise ValueError(f'Feature identity differs from E4 reference: {split}')
    return inspect_cache(base, split, rows, load=True)


def raw_head_scores(head, x):
    with torch.no_grad():
        z = torch.cat([head(torch.from_numpy(x[i:i+1024])).flatten() for i in range(0, len(x), 1024)])
    return z.numpy().astype(np.float64), z.sigmoid().numpy()


def validate_e5(base, e4, e5, ordered):
    protocol = read_json(e5 / 'experiment.json')
    if tuple(protocol[k] for k in ('experiment', 'seed', 'shots_per_class', 'alpha', 'beta')) != ('E5', 42, 16, ALPHA, BETA):
        raise ValueError('Expected completed E5 with the fixed 3/7 coefficient.')
    lineage = read_json(e5 / 'identity.json')
    required = {'baseline_manifest_sha256': sha(base / 'manifest.json'),
                'test_manifest_sha256': sha(base / 'test_manifest.json'),
                'e4_lock_sha256': sha(e4 / 'models_locked.json'),
                'e4_branch_scores_sha256': sha(e4 / 'branch_scores.csv')}
    if any(lineage[k] != v for k, v in required.items()):
        raise ValueError('E5 provenance does not match E0 and E4.')
    done = read_json(e5 / 'completed.json')
    if not {'branch_scores.csv', 'calibration_predictions.csv', 'identity.json', 'experiment.json'} <= set(done['artifacts_sha256']):
        raise ValueError('E5 completion record lacks required inputs.')
    records, fingerprint = inspect_seed(e5, 'E5', 42)
    if fingerprint != identity(ordered):
        raise ValueError('E5 uses different test images or order.')
    return records


def verify_e5_branch(group, e4_rows, p0, p5):
    scores = np.array([[float(r[k]) for k in COLUMNS] for r in group])
    validate_scores(scores)
    e4_scores = np.array([[float(r[k]) for k in COLUMNS] for r in e4_rows])
    z5, fused = fuse(scores)
    if (not np.array_equal(scores, e4_scores)
            or not np.allclose(scores[:, 1], p0, atol=1e-6, rtol=1e-5)
            or not np.allclose(z5, [float(r['z_e5']) for r in group], atol=1e-12, rtol=1e-10)
            or not np.allclose(fused, p5, atol=1e-12, rtol=1e-10)
            or not np.allclose(fused, [float(r['p_e5']) for r in group], atol=1e-12, rtol=1e-10)):
        raise ValueError('E5 sidecar does not match locked E4 branch scores and E5 predictions.')
    return scores[:, 0]


def summary_for(table):
    return {mode: {metric: {name: float(np.mean([r[metric] for r in table if r['threshold_type'] == mode
                                               and r['source'] in sources]))
                           for name, sources in groups().items() if name != 'target3'}
                   for metric in ('accuracy', 'auroc', 'ap')} for mode in ('default', 'calibrated')}


def write_comparisons(out, e0, e5, e6, diagnostics):
    fields = ('accuracy', 'precision', 'recall', 'f1', 'auroc', 'ap', 'false_positive_rate')
    by_source, summaries, roc_summary = [], [], []
    for method, rows in [('E0', e0), ('E5', e5), ('E6', e6)]:
        for r in rows:
            by_source.append({'experiment': method, 'source': r['source'], 'threshold_type': r['threshold_type'],
                              **{k: r[k] for k in fields}})
        for group, sources in groups().items():
            roc_rows = [r for r in diagnostics if r['experiment'] == method and r['source'] in sources]
            roc_summary.append({'experiment': method, 'group': group, 'sources': len(roc_rows),
                                **{k: float(np.mean([r[k] for r in roc_rows])) for k in
                                   ('auroc', 'ai_recall_at_5pct_fpr', 'actual_real_fpr')}})
            for mode in ('default', 'calibrated'):
                subset = [r for r in rows if r['threshold_type'] == mode and r['source'] in sources]
                summaries.append({'experiment': method, 'threshold_type': mode, 'group': group,
                                  **{k: float(np.mean([r[k] for r in subset])) for k in fields}})
    write_csv(out / 'comparison_by_source.csv', by_source)
    write_csv(out / 'comparison_summary.csv', summaries)
    write_csv(out / 'roc_diagnostics_by_source.csv', diagnostics)
    write_csv(out / 'roc_diagnostics_summary.csv', roc_summary)
    return roc_summary


def report(out, threshold, summary, diagnostics):
    lines = ['# E6 cache expansion', '',
             'E6 retains the 32 E5 cache items and adds 112 training items per class using seed 42. '
             'The support is 16 times the class mean at beta=5.5. The final logit is '
             'z_original + (3/7) * (u_ai - u_real).', '',
             f'The default threshold is 0.5 and the independently calibrated E6 threshold is {threshold:.10g}. '
             'Scores are uncalibrated model probabilities.', '',
             'ROC diagnostics use the best attainable recall at real FPR at most 0.05. '
             'Groups average the source-level values. This run uses one fixed cache draw.', '',
             '| Experiment | Group | AUROC | AI recall at FPR ≤ 5% | Actual real FPR |',
             '|---|---|---:|---:|---:|']
    for r in summary + [{**r, 'group': r['source']} for r in diagnostics if r['source'] == 'ADM']:
        lines.append(f'| {r["experiment"]} | {r["group"]} | {r["auroc"]:.4f} | '
                     f'{r["ai_recall_at_5pct_fpr"]:.4f} | {r["actual_real_fpr"]:.4f} |')
    (out / 'experiment_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(base, e4, e5, images, output):
    started = time.perf_counter()
    base, e4, e5, images, output = (Path(p).expanduser().resolve() for p in (base,e4,e5,images,output))
    if output.exists() or any(output.is_relative_to(p) for p in (base,e4,e5)):
        raise ValueError('Choose a new output directory outside the inputs.')
    torch.set_num_threads(4)
    manifest = read_json(base / 'manifest.json')
    tests = read_json(base / 'test_manifest.json')['rows']
    examples = read_json(base / 'example_manifest.json')
    ordered = [(s, r['path'], r['label']) for s in SOURCES for r in tests[s]]
    e0_metrics, _ = validate_inputs(base, e4, manifest, tests)
    e5_metrics = validate_e5(base, e4, e5, ordered)
    binding = read_json(e4 / 'identity.json')['baseline_files']
    excluded = {r['pixel_sha256'] for split in ('validation','calibration') for r in manifest[split]}
    excluded.update(r['pixel_sha256'] for rows in tests.values() for r in rows)
    image_config = {'baseline_dir': str(base), 'image_root': str(images)}
    for source in SOURCES:
        for example in examples[source]:
            if sha(mapped_image(image_config, example['path'])) != example['sha256']:
                raise ValueError('Fixed example image does not match the first round.')
    keys, labels, cache = build_cache(base, e4, manifest['train'], excluded)
    calibration = manifest['calibration']
    x, y = load_bound_features(base, 'calibration', calibration, binding)
    z, original_p = raw_head_scores(load_head(base), x)
    reference = read_csv(base / 'calibration_predictions.csv')
    require_alignment(calibration, reference)
    original_error = float(np.max(np.abs(original_p - [float(r['p_ai']) for r in reference])))
    if not np.allclose(original_p, [float(r['p_ai']) for r in reference], atol=1e-6, rtol=1e-5):
        raise ValueError('Frozen calibration head does not reproduce E0.')
    u = cache_support(x, keys, labels)
    p_cal = sigmoid(z + ALPHA * (u[:, 1] - u[:, 0]))
    threshold = select_threshold(y, p_cal)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.e6-', dir=output.parent) as temp:
        out = Path(temp) / 'result'
        out.mkdir()
        write_cache(out, keys, labels, cache)
        save_json(out/'config.json', {**image_config, 'e4_dir':str(e4), 'e5_dir':str(e5), 'output_dir':str(output), 'device':'cpu'})
        save_json(out/'experiment.json', {'experiment':'E6','alpha':ALPHA,'alpha_fraction':'3/7','beta':BETA,'seed':42,
                                          'shots_per_class':SHOTS,'reference_shots':16,'training':False})
        save_json(out/'environment.json',environment())
        save_json(out/'identity.json', {'manifest_sha256':binding['manifest.json'],
                  'test_manifest_sha256':binding['test_manifest.json'],'checkpoint_sha256':binding['best.pth'],
                  'e4_lock_sha256':sha(e4/'models_locked.json'),'e5_completed_sha256':sha(e5/'completed.json'),
                  'e5_branch_scores_sha256':sha(e5/'branch_scores.csv'),
                  'cache_manifest_sha256':sha(out/'cache_manifest.json'),
                  'test_logit_source':'E5 branch_scores.csv z_original',
                  'calibration_logit_source':'original CPU head on first-round calibration features',
                  'original_calibration_max_absolute_error':original_error})
        save_json(out/'threshold.json', {'threshold':threshold,'comparison':'>=','criterion':'accuracy',
                  'source':'independent SD_v1.4 calibration split for E6 fused score',
                  'checkpoint_sha256':binding['best.pth'],'manifest_sha256':binding['manifest.json'],
                  'calibration_cache_sha256':binding['features/calibration/index.json'],
                  'calibration_accuracy':float(np.mean((p_cal>=threshold)==y)),
                  'note':'Decision threshold selection is not probability calibration.'})
        write_csv(out/'calibration_predictions.csv', ({'image_path':r['path'],'true_label':r['label'],'p_ai':float(p)}
                                                      for r,p in zip(calibration,p_cal)))
        preds0, preds5 = read_csv(base/'predictions.csv'), read_csv(e5/'predictions.csv')
        branches4, branches5 = read_csv(e4/'branch_scores.csv'), read_csv(e5/'branch_scores.csv')
        table, predictions, diagnostics, sidecar = [], [], [], []
        offset = 0
        for source in SOURCES:
            rows = tests[source]
            end = offset + len(rows)
            p0_rows, p5_rows, b4_rows, b5_rows = [a[offset:end] for a in (preds0,preds5,branches4,branches5)]
            for group in (p0_rows,p5_rows,b4_rows,b5_rows):
                require_alignment(rows,group,source)
            p0,p5 = [np.array([float(r['p_ai']) for r in a]) for a in (p0_rows,p5_rows)]
            z = verify_e5_branch(b5_rows,b4_rows,p0,p5)
            raw,y = load_bound_features(base,f'test_{source}',rows,binding)
            u = cache_support(raw,keys,labels)
            fused = z + ALPHA * (u[:,1]-u[:,0])
            p6 = sigmoid(fused)
            predictions.extend(prediction_row(source,r,p,threshold) for r,p in zip(rows,p6))
            for row, original, support, f, p in zip(rows,z,u,fused,p6):
                sidecar.append({'source':source,'image_path':row['path'],'true_label':row['label'],
                                'z_original':float(original),'u_real_scaled':float(support[0]),
                                'u_ai_scaled':float(support[1]),'z_final':float(f),'p_final':float(p)})
            for mode,t in [('default',.5),('calibrated',threshold)]:
                table.append({'source':source,'threshold_type':mode,'threshold':t,**metrics(y,p6,t)})
            for method,p in [('E0',p0),('E5',p5),('E6',p6)]:
                diagnostics.append({'experiment':method,'source':source,'auroc':float(roc_auc_score(y,p)),
                                    **recall_at_fpr(y,p)})
            source_plots(out,source,rows,y,p6,threshold,examples[source],
                         image_map=lambda path: mapped_image(image_config,path))
            offset = end
            print(f'E6 {source}: scored {len(rows)} cached test features',flush=True)
        if any(len(a) != offset for a in (preds0,preds5,branches4,branches5)):
            raise ValueError('Unexpected extra prediction rows.')
        write_csv(out/'predictions.csv',predictions)
        write_csv(out/'branch_scores.csv',sidecar)
        write_csv(out/'metrics_by_source.csv',table)
        save_json(out/'summary.json',summary_for(table))
        e6_metrics = [{**r,'false_positive_rate':r['FP']/(r['FP']+r['TN'])} for r in table]
        report(out,threshold,write_comparisons(out,e0_metrics,e5_metrics,e6_metrics,diagnostics),diagnostics)
        save_json(out/'timing.json',{'elapsed_seconds':time.perf_counter()-started})
        if sha(base/'best.pth') != binding['best.pth']:
            raise ValueError('Original classifier changed during evaluation.')
        artifacts = {p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        save_json(out/'completed.json',{'status':'passed','experiment':'E6','seed':42,'test_images':len(predictions),
                  'example_panels':8,'training_performed':False,'predictions_sha256':artifacts['predictions.csv'],
                  'metrics_sha256':artifacts['metrics_by_source.csv'],'summary_sha256':artifacts['summary.json'],
                  'threshold_sha256':artifacts['threshold.json'],'prediction_identity_sha256':identity(ordered),
                  'artifacts_sha256':artifacts})
        inspect_seed(out,'E6',42)
        if output.exists():
            raise FileExistsError(output)
        out.rename(output)
    print(f'Completed E6 with calibration threshold {threshold:.8g}: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('e0','e4','e5','image-root','output'):
        parser.add_argument('--'+arg,required=True)
    args = parser.parse_args()
    run(args.e0,args.e4,args.e5,args.image_root,args.output)


if __name__ == '__main__':
    main()
