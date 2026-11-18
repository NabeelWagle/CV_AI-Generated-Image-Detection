"""First-round compatible E0/E7 comparisons and ROC diagnostics."""
import csv
import numpy as np
from sklearn.metrics import roc_curve
from common import SOURCES
from reporting import write_csv

FPR_CAP = .05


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


def groups():
    return {'avg8': SOURCES, 'unseen7': [s for s in SOURCES if s != 'SD_v1.4'],
            'sd14': ['SD_v1.4'], 'target3': ['ADM','VQDM','BigGAN']}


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


def summary_for(table):
    return {mode: {metric: {name: float(np.mean([r[metric] for r in table if r['threshold_type'] == mode
                                               and r['source'] in sources]))
                           for name, sources in groups().items() if name != 'target3'}
                   for metric in ('accuracy', 'auroc', 'ap')} for mode in ('default', 'calibrated')}


def write_comparisons(out, e0, e7, diagnostics):
    fields = ('accuracy', 'precision', 'recall', 'f1', 'auroc', 'ap', 'false_positive_rate')
    by_source, summaries, roc_summary = [], [], []
    for method, rows in [('E0', e0), ('E7', e7)]:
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
