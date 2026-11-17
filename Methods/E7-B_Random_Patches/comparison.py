"""First-round summaries and attainable ROC operating points."""
import csv
import numpy as np
from sklearn.metrics import roc_curve
from common import SOURCES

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


