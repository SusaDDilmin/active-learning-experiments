"""The scores recorded after every round (on the test set).

PR-AUC and ROC-AUC use the probabilities and need no cut-off.
F1, precision, recall and MCC need a cut-off: a function is called "vulnerable"
when its probability is at least the cut-off.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def pr_auc(y_true, prob):
    """Area under the precision-recall curve (average precision). Headline metric."""
    return float(average_precision_score(y_true, prob))


def best_f1_threshold(y_true, prob):
    """The cut-off that gives the best F1 on these functions (used on the validation set)."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    f1 = f1[:-1]  # the last point of the curve has no cut-off
    return float(thresholds[int(np.argmax(f1))])


def choose_threshold(mode, y_val, prob_val):
    if mode == "fixed_0.5":
        return 0.5
    if mode == "validation_best_f1":
        return best_f1_threshold(y_val, prob_val)
    raise ValueError(f"unknown threshold mode {mode}")


def compute_metrics(y_true, prob, threshold):
    """All scores for one set of functions. Returns a dict."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "pr_auc": pr_auc(y_true, prob),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "threshold": float(threshold),
    }
