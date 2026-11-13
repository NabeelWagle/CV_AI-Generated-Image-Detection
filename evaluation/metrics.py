"""Fixed-threshold binary metrics; AI-generated is positive (1)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score)

def metrics(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all() or ((scores < 0)|(scores > 1)).any():
        raise ValueError('Non-finite or invalid probability scores')
    if set(np.unique(labels)) != {0,1}:
        raise ValueError('Both classes are required')
    predictions = scores > 0.5
    precision,recall,f1,_ = precision_recall_fscore_support(labels,predictions,average='binary',zero_division=0)
    tn,fp,fn,tp = confusion_matrix(labels,predictions,labels=[0,1]).ravel()
    confidence = np.maximum(scores,1-scores)
    correct = predictions == labels
    ece = 0.0
    for left,right in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask = (confidence >= left) & ((confidence < right) if right < 1 else (confidence <= right))
        if mask.any():
            ece += mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    return dict(n=len(labels),n_real=int((labels==0).sum()),n_fake=int((labels==1).sum()),
                accuracy=float(accuracy_score(labels,predictions)),precision=float(precision),recall=float(recall),f1=float(f1),
                auroc=float(roc_auc_score(labels,scores)),ap=float(average_precision_score(labels,scores)),
                real_accuracy=float(tn/(tn+fp)),fake_accuracy=float(tp/(tp+fn)),
                brier=float(brier_score_loss(labels,scores)),ece15=float(ece),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),threshold=0.5)
