"""Evaluate the fixed E5 coefficient from completed E4 scores."""
import argparse
import csv
from pathlib import Path
import tempfile
import time

import numpy as np

from common import SOURCES, environment, identity, read_json, save_json, sha
from data import inspect_cache, mapped_image
from e4_reference import verify_results
from metrics import metrics, select_threshold
from reporting import prediction_row, source_plots, write_csv
from result_checks import inspect_seed

ALPHA = 3 / 7
LEGACY = 0.42988142371177673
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


def calibration_scores(base, e4, rows):
    directory = e4 / 'score_chunks' / 'calibration'
    if (directory / 'index.json').is_file():
        index = read_json(directory / 'index.json')
        context = index['context']
        required = {'rows_sha256': identity(rows), 'input_index_sha256': sha(base / 'features/calibration/index.json'),
                    'head_sha256': sha(base / 'best.pth'), 'keys_sha256': sha(e4 / 'cache_keys.npy'),
                    'labels_sha256': sha(e4 / 'cache_labels.npy'), 'code': read_json(e4 / 'identity.json')['code']}
        if (any(context.get(k) != v for k, v in required.items())
                or index['columns'] != list(COLUMNS) or index['n'] != len(rows)):
            raise ValueError('E4 calibration chunks refer to different inputs.')
        cursor, blocks = 0, []
        for block in index['chunks']:
            name = block['file']
            if Path(name).name != name or block['start'] != cursor or sha(directory / name) != block['sha256']:
                raise ValueError('Invalid E4 calibration chunk.')
            a = np.load(directory / name, allow_pickle=False)
            if block['end'] <= cursor or a.shape != (block['end']-cursor, len(COLUMNS)) or a.dtype != np.float64:
                raise ValueError('Invalid E4 calibration chunk shape or dtype.')
            blocks.append(a)
            cursor = block['end']
        if cursor != len(rows):
            raise ValueError('Incomplete E4 calibration score chunks.')
        scores, route = np.concatenate(blocks), 'verified_e4_chunks'
    else:
        import torch
        from engine import load_head, load_keys, score_block
        torch.set_num_threads(4)
        head = load_head(base)
        keys, labels = load_keys(e4, 'cpu')
        x, _ = inspect_cache(base, 'calibration', rows, load=True)
        scores = np.concatenate([score_block(head, x[i:i+1024], keys, labels) for i in range(0, len(x), 1024)])
        route = 'cpu_recomputed_calibration'
    validate_scores(scores)
    errors = {}
    for name, root, column in [('E0', base, 1), ('E4', e4, 6)]:
        ref = read_csv(root / 'calibration_predictions.csv')
        require_alignment(rows, ref)
        p = np.asarray([float(r['p_ai']) for r in ref])
        if not np.allclose(scores[:, column], p, atol=1e-6, rtol=1e-5):
            raise ValueError(f'Calibration scores do not reproduce {name}.')
        errors[name] = float(np.max(np.abs(scores[:, column] - p)))
    return scores, route, errors


def flip_counts(source, reference, candidate, old, new, y):
    flipped = old != new
    corrected = int(np.count_nonzero(flipped & (new == y)))
    broken = int(np.count_nonzero(flipped & (old == y)))
    return {'source': source, 'reference': reference, 'candidate': candidate, 'n': len(y),
            'flips': int(flipped.sum()), 'corrected': corrected, 'broken': broken,
            'net_correct': corrected-broken}


def summarize(table, modes):
    return {mode: {k: {name: float(np.mean([r[k] for r in table if r['threshold_type'] == mode and r['source'] in sources]))
                         for name, sources in groups().items() if name != 'target3'}
                   for k in ('accuracy','auroc','ap')} for mode in modes}


def groups():
    return {'avg8': SOURCES, 'unseen7': [s for s in SOURCES if s != 'SD_v1.4'],
            'sd14': ['SD_v1.4'], 'target3': ['ADM','VQDM','BigGAN']}


def run(base, e4, images, output):
    started = time.perf_counter()
    base, e4, images, output = (Path(p).expanduser().resolve() for p in (base,e4,images,output))
    if output.exists() or output.is_relative_to(base) or output.is_relative_to(e4):
        raise ValueError('Choose a new output directory outside E0 and E4.')
    manifest = read_json(base / 'manifest.json')
    tests = read_json(base / 'test_manifest.json')['rows']
    examples = read_json(base / 'example_manifest.json')
    original, adapted = validate_inputs(base, e4, manifest, tests)
    image_config = {'baseline_dir': str(base), 'image_root': str(images)}
    for source in SOURCES:
        for example in examples[source]:
            if sha(mapped_image(image_config, example['path'])) != example['sha256']:
                raise ValueError('Fixed panel image does not match the original.')
    rows = manifest['calibration']
    scores, route, errors = calibration_scores(base,e4,rows)
    y = np.array([r['label'] for r in rows],np.float32)
    _, p = fuse(scores)
    threshold = select_threshold(y,p)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.e5-', dir=output.parent) as temporary:
        out = Path(temporary) / 'result'
        out.mkdir()
        save_json(out/'config.json', {**image_config, 'e4_dir':str(e4), 'output_dir':str(output)})
        save_json(out/'experiment.json', {'experiment':'E5','alpha':ALPHA,'alpha_fraction':'3/7','beta':5.5,'seed':42,
                                          'shots_per_class':16,'training':False})
        save_json(out/'environment.json', environment())
        save_json(out/'threshold.json', {'threshold':threshold,'comparison':'>=','criterion':'accuracy',
                  'source':'independent SD_v1.4 calibration split for E5 fused score',
                  'checkpoint_sha256':sha(base/'best.pth'),'manifest_sha256':sha(base/'manifest.json'),
                  'calibration_cache_sha256':sha(base/'features/calibration/index.json'),
                  'calibration_accuracy':float(np.mean((p>=threshold)==y)),'legacy_threshold':LEGACY,
                  'note':'Decision threshold selection is not probability calibration.'})
        write_csv(out/'calibration_predictions.csv', ({'image_path':r['path'],'true_label':r['label'],'p_ai':float(v)}
                                                      for r,v in zip(rows,p)))
        save_json(out/'identity.json', {'baseline_manifest_sha256':sha(base/'manifest.json'),
                  'test_manifest_sha256':sha(base/'test_manifest.json'),'e4_lock_sha256':sha(e4/'models_locked.json'),
                  'e4_branch_scores_sha256':sha(e4/'branch_scores.csv'),'calibration_route':route,
                  'calibration_reference_max_absolute_error':errors})
        table, legacy, predictions, sidecar, flips, reversals, ordered = [], [], [], [], [], [], []
        e0_rows, e4_rows = read_csv(base/'predictions.csv'), read_csv(e4/'predictions.csv')
        saved = read_csv(e4/'branch_scores.csv')
        offset = 0
        for source in SOURCES:
            rows = tests[source]
            end = offset + len(rows)
            group = saved[offset:end]
            ref0, ref4 = e0_rows[offset:end], e4_rows[offset:end]
            for records in (group,ref0,ref4):
                require_alignment(rows,records,source)
            scores = np.array([[float(r[k]) for k in COLUMNS] for r in group])
            validate_scores(scores)
            p0 = np.array([float(r['p_ai']) for r in ref0])
            p4 = np.array([float(r['p_ai']) for r in ref4])
            if not np.allclose(scores[:,1],p0,atol=1e-6,rtol=1e-5) or not np.allclose(scores[:,6],p4,atol=1e-12,rtol=1e-10):
                raise ValueError('E4 sidecar scores differ from the recorded E0 or E4 predictions.')
            z5,p5 = fuse(scores)
            y = np.array([r['label'] for r in rows],np.float32)
            predictions.extend(prediction_row(source,r,v,threshold) for r,v in zip(rows,p5))
            ordered.extend((source,r['path'],r['label']) for r in rows)
            for r, z, v in zip(group,z5,p5):
                sidecar.append({**r,'z_e5':float(z),'p_e5':float(v)})
            for mode,t in [('default',.5),('calibrated',threshold)]:
                table.append({'source':source,'threshold_type':mode,'threshold':t,**metrics(y,p5,t)})
            legacy.append({'source':source,'threshold_type':'legacy_transfer','threshold':LEGACY,**metrics(y,p5,LEGACY)})
            d0,d4,d5 = p0>=.5,p4>=.5,p5>=.5
            for a,b,old,new in [('E0','E4',d0,d4),('E0','E5',d0,d5),('E4','E5',d4,d5)]:
                flips.append(flip_counts(source,a,b,old,new,y))
            reverted = (d0 != d4) & (d0 == d5)
            reversals.append({'source':source,'n':len(y),
                              'e4_errors_reverted':int(np.count_nonzero(reverted & (d0==y))),
                              'e4_corrections_lost':int(np.count_nonzero(reverted & (d4==y))),
                              'new_flips_outside_e4':int(np.count_nonzero((d0==d4) & (d0!=d5)))})
            source_plots(out,source,rows,y,p5,threshold,examples[source],
                         image_map=lambda path: mapped_image(image_config,path))
            offset = end
            print(f'E5 {source}: {len(rows)} reused E4 test rows',flush=True)
        if offset != len(saved):
            raise ValueError('Extra E4 branch rows.')
        write_csv(out/'predictions.csv',predictions)
        write_csv(out/'branch_scores.csv',sidecar)
        write_csv(out/'metrics_by_source.csv',table)
        save_json(out/'summary.json',summarize(table,('default','calibrated')))
        write_csv(out/'legacy_threshold_metrics_by_source.csv',legacy)
        save_json(out/'legacy_threshold_summary.json',summarize(legacy,('legacy_transfer',)))
        write_csv(out/'decision_flips_by_source.csv',flips)
        write_csv(out/'e4_reversals_by_source.csv',reversals)
        flip_summary, reversal_summary = [], []
        for name,sources in groups().items():
            for a,b in [('E0','E4'),('E0','E5'),('E4','E5')]:
                subset = [r for r in flips if r['source'] in sources and r['reference']==a and r['candidate']==b]
                flip_summary.append({'group':name,'reference':a,'candidate':b,
                                     **{k:sum(r[k] for r in subset) for k in ('n','flips','corrected','broken','net_correct')}})
            subset = [r for r in reversals if r['source'] in sources]
            reversal_summary.append({'group':name,**{k:sum(r[k] for r in subset) for k in reversals[0] if k!='source'}})
        write_csv(out/'decision_flips_summary.csv',flip_summary)
        write_csv(out/'e4_reversals_summary.csv',reversal_summary)
        summary = write_comparison(out,original,adapted,table)
        write_report(out,summary,reversal_summary,threshold,route)
        save_json(out/'timing.json',{'elapsed_seconds':time.perf_counter()-started})
        artifacts = {p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        save_json(out/'completed.json',{'status':'passed','experiment':'E5','seed':42,'test_images':len(predictions),
                  'example_panels':8,'training_performed':False,'predictions_sha256':artifacts['predictions.csv'],
                  'metrics_sha256':artifacts['metrics_by_source.csv'],'summary_sha256':artifacts['summary.json'],
                  'threshold_sha256':artifacts['threshold.json'],'prediction_identity_sha256':identity(ordered),
                  'artifacts_sha256':artifacts})
        inspect_seed(out,'E5',42)
        if output.exists():
            raise FileExistsError(output)
        out.rename(output)
    print(f'Completed E5 with calibration threshold {threshold:.8g}: {output}')


def write_comparison(out, original, adapted, table):
    fields = ('accuracy','precision','recall','f1','auroc','ap','false_positive_rate')
    fused = [{**r,'false_positive_rate':r['FP']/(r['FP']+r['TN'])} for r in table]
    rows, summary = [], []
    for method, records in [('E0',original),('E4',adapted),('E5',fused)]:
        for r in records:
            rows.append({'experiment':method,'source':r['source'],'threshold_type':r['threshold_type'],
                         **{k:r[k] for k in fields}})
        for mode in ('default','calibrated'):
            for name,sources in groups().items():
                subset = [r for r in records if r['source'] in sources and r['threshold_type']==mode]
                summary.append({'experiment':method,'threshold_type':mode,'group':name,
                                **{k:float(np.mean([r[k] for r in subset])) for k in fields}})
    write_csv(out/'comparison_by_source.csv',rows)
    write_csv(out/'comparison_summary.csv',summary)
    return summary


def write_report(out, summary, reversals, threshold, route):
    lines = ['# E5 cache coefficient ablation', '',
             'E5 uses sigmoid(z_original + (3/7) * (u_ai - u_real)). '
             'E4 uses alpha=1. Both use the same 32 cache items and beta=5.5.', '',
             f'Calibration used {route.replace("_", " ")}. The E5 calibration threshold is {threshold:.10g}. '
             f'The legacy transfer threshold is {LEGACY:.17g}. Scores are uncalibrated model probabilities.', '',
             'The default rows use a common threshold of 0.5. The calibrated rows use each method’s '
             'threshold from independent SD v1.4 calibration.', '',
             '| Experiment | Threshold type | Group | Accuracy | AI recall | AUROC | False positive rate |',
             '|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["experiment"]} | {r["threshold_type"]} | {r["group"]} | {r["accuracy"]:.4f} | '
                     f'{r["recall"]:.4f} | {r["auroc"]:.4f} | {r["false_positive_rate"]:.4f} |')
    lines += ['', '## E4 reversals at threshold 0.5', '',
              '| Group | E4 errors reverted | E4 corrections lost | New flips outside E4 |',
              '|---|---:|---:|---:|']
    for r in reversals:
        lines.append(f'| {r["group"]} | {r["e4_errors_reverted"]} | {r["e4_corrections_lost"]} | {r["new_flips_outside_e4"]} |')
    lines += ['', 'This is an exploratory comparison using the previously inspected first-round tests. '
              'The cache coefficient and membership were fixed before E5 scoring.', '']
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('e0','e4','image-root','output'):
        parser.add_argument('--'+arg, required=True)
    args = parser.parse_args()
    run(args.e0,args.e4,args.image_root,args.output)


if __name__ == '__main__':
    main()
