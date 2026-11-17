"""First-round metric definitions and exact threshold selection, unchanged."""
import numpy as np

def metrics(y, probability, threshold=.5):
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                                f1_score, precision_score, recall_score, roc_auc_score)
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), n_real=int(sum(y == 0)), n_fake=int(sum(y == 1)),
                correct=int(sum(pred == y)), accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                auroc=float(roc_auc_score(y, probability)), ap=float(average_precision_score(y, probability)),
                TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
                notes='Precision denominator is zero; recorded as 0.' if not tp + fp else '')

def select_threshold(y, scores):
    """O(n log n) exact accuracy search, grouping ties and including endpoints."""
    import itertools
    pairs = sorted(zip(scores.tolist(), y.tolist()), reverse=True)
    correct = int(sum(y == 0))
    candidates = [(correct, float(np.nextafter(float(max(scores)), np.inf)))]
    for score, group in itertools.groupby(pairs, key=lambda p: p[0]):
        correct += sum(1 if label else -1 for _, label in group)
        candidates.append((correct, float(score)))
    candidates.append((int(sum((scores >= .5) == y)), .5))
    _, threshold = max(candidates, key=lambda p: (p[0], -abs(p[1] - .5), -p[1]))
    return threshold
