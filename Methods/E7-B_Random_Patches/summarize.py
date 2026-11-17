"""Recompute and pair E0, E7 and the four E7 ablations on the original test images."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import tempfile

import numpy as np

from common import SOURCES, identity, read_json, save_json, sha
from comparison import groups, read_csv, recall_at_fpr
from prepare_cache import TRAIN_COUNT, baseline_files, check_inputs
from reporting import write_csv
from result_checks import inspect_seed

METHODS = ('E0', 'E7', 'E7-A', 'E7-B', 'E7-C', 'E7-D')
MAIN = ('accuracy','precision','recall','f1','auroc','ap','false_positive_rate')
ROC = ('auroc','ai_recall_at_5pct_fpr','actual_real_fpr')


def verified_rows(path, method, fingerprint, expected):
    main, observed = inspect_seed(path, method, 42)
    if observed != fingerprint:
        raise ValueError(f'{method} test source, path, label or order differs from E0.')
    if method != 'E0':
        run_identity = read_json(path/'identity.json')
        record = read_json(path/'training_complete.json')
        if (run_identity['experiment'] != method or run_identity['baseline'] != expected
                or record['status'] != 'passed' or record['epochs'] != 50
                or record['context']['train_count'] != TRAIN_COUNT
                or record['context']['binding_sha256'] != identity(run_identity)):
            raise ValueError(f'{method} lacks a matching full-data training record.')
    by_source = defaultdict(list)
    for row in read_csv(path/'predictions.csv'):
        by_source[row['source']].append(row)
    auc = {r['source']:r['auroc'] for r in main if r['threshold_type'] == 'default'}
    diagnostic = []
    for source in SOURCES:
        rows = by_source[source]
        y = np.array([int(r['true_label']) for r in rows])
        p = np.array([float(r['p_ai']) for r in rows])
        diagnostic.append({'experiment':method, 'source':source, 'auroc':auc[source],
                           **recall_at_fpr(y,p)})
    actual_threshold = read_json(path/'threshold.json')['threshold']
    for row in main:
        row['threshold'] = .5 if row['threshold_type'] == 'default' else actual_threshold
    return main, diagnostic


def aggregate(main, diagnostics):
    named_groups = {**groups(), 'ADM': ('ADM',)}
    main_summary, roc_summary = [], []
    for method in METHODS:
        for name, sources in named_groups.items():
            for mode in ('default','calibrated'):
                rows = [r for r in main if r['experiment'] == method and r['source'] in sources
                        and r['threshold_type'] == mode]
                main_summary.append({'experiment':method, 'group':name, 'threshold_type':mode,
                                     **{k:mean(r[k] for r in rows) for k in MAIN}})
            rows = [r for r in diagnostics if r['experiment'] == method and r['source'] in sources]
            roc_summary.append({'experiment':method, 'group':name,
                                **{k:mean(r[k] for r in rows) for k in ROC}})
    return main_summary, roc_summary


def deltas(rows, keys, fields):
    baseline = {tuple(r[k] for k in keys):r for r in rows if r['experiment'] == 'E7'}
    for row in rows:
        if row['experiment'] in ('E0','E7'):
            continue
        ref = baseline[tuple(row[k] for k in keys)]
        yield {'experiment':row['experiment'], 'reference':'E7', **{k:row[k] for k in keys},
               **{f'delta_{k}':row[k]-ref[k] for k in fields}}


def summarize(paths, out, rows):
    expected = baseline_files()
    fingerprint = identity([(s,r['path'],r['label']) for s in SOURCES for r in rows[f'test_{s}']])
    main, diagnostics = [], []
    for method in METHODS:
        scores, roc = verified_rows(paths[method], method, fingerprint, expected)
        main.extend(scores)
        diagnostics.extend(roc)
    main_summary, roc_summary = aggregate(main, diagnostics)
    with tempfile.TemporaryDirectory(prefix='.e7-ablation-', dir=out.parent) as temporary:
        stage = Path(temporary)/'summary'
        stage.mkdir()
        for stem, by_source, summary, source_keys, group_keys, fields in (
            ('comparison', main, main_summary, ('source','threshold_type'), ('group','threshold_type'), MAIN),
            ('roc_diagnostics', diagnostics, roc_summary, ('source',), ('group',), ROC),
        ):
            write_csv(stage/f'{stem}_by_source.csv', by_source)
            write_csv(stage/f'{stem}_summary.csv', summary)
            write_csv(stage/f'{stem}_deltas_by_source.csv', deltas(by_source, source_keys, fields))
            write_csv(stage/f'{stem}_deltas_summary.csv', deltas(summary, group_keys, fields))
        parameters = []
        for method in METHODS[2:]:
            ctx = read_json(paths[method]/'training_complete.json')['context']
            parameters.append({'experiment':method, 'trainable_parameters':ctx['trainable_parameters'],
                               'full_e7_trainable_parameters':ctx['full_e7_trainable_parameters']})
        write_csv(stage/'trainable_parameters.csv', parameters)
        lines = ['# E7 ablation results', '',
                 'The four ablation deltas are relative to the full E7 run. '
                 'All methods use the same test images in the same order.', '',
                 'Group results average source-level metrics. The ROC operating point maximizes '
                 'attainable AI recall at a real-image false positive rate of at most 5%.', '',
                 '| Experiment | Group | AUROC | AI recall at FPR ≤ 5% | Actual real FPR |',
                 '|---|---|---:|---:|---:|']
        for r in roc_summary:
            lines.append(f'| {r["experiment"]} | {r["group"]} | {r["auroc"]:.4f} | '
                         f'{r["ai_recall_at_5pct_fpr"]:.4f} | {r["actual_real_fpr"]:.4f} |')
        shared = parameters[-1]
        lines += ['', f'E7-D has {shared["trainable_parameters"]:,} trainable parameters. '
                   f'Full E7 has {shared["full_e7_trainable_parameters"]:,}. '
                   'The comparison includes the capacity change from sharing an encoder.', '']
        (stage/'experiment_report.md').write_text('\n'.join(lines), encoding='utf-8')
        save_json(stage/'completed.json', {'status':'passed', 'prediction_identity_sha256':fingerprint,
                  'input_results':{method:sha(path/'completed.json') for method,path in paths.items()},
                  'artifacts_sha256':{p.name:sha(p) for p in sorted(stage.iterdir())}})
        stage.rename(out)
    print(f'Completed verified six-way comparison: {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('e0','e7','e7-a','e7-b','e7-c','e7-d','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    paths = {m:getattr(args, m.lower().replace('-','_')).expanduser().resolve() for m in METHODS}
    out = args.output.expanduser().resolve()
    if out.exists() or any(out.is_relative_to(path) for path in paths.values()):
        raise ValueError('Choose a new summary output directory outside the input results.')
    rows = check_inputs(paths['E0'])
    out.parent.mkdir(parents=True, exist_ok=True)
    summarize(paths, out, rows)


if __name__ == '__main__':
    main()
