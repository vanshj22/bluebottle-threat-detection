"""Recall- & False-Negative-focused evaluation and validation threshold tuning."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def tune_threshold_fbeta(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    beta: float = 2.0,
) -> Tuple[float, float]:
    """Select probability threshold on validation set maximizing F-beta (default F2 for recall)."""
    best_thr, best_score = 0.5, -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        preds = (y_val_prob >= thr).astype(int)
        score = float(fbeta_score(y_val, preds, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr, best_score


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute binary classification metrics with explicit TP/FP/TN/FN breakdown."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) > 1

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
