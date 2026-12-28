"""Metrics shared by every model. The DeBERTa notebook contains a copy of this file's code."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def score(labels, probs) -> dict:
    """Score predicted probabilities of "search". 0.5 or higher counts as predicting a search."""
    preds = (np.asarray(probs) >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
    }


def summarize(predictions) -> dict:
    """Metrics per test fold, their mean and spread, and one confusion matrix over all prompts.

    `predictions` has one row per prompt with columns fold, label and prob_search.
    """
    folds = {int(k): score(g["label"], g["prob_search"]) for k, g in predictions.groupby("fold")}
    names = next(iter(folds.values())).keys()
    tn, fp, fn, tp = confusion_matrix(predictions["label"], predictions["prob_search"] >= 0.5).ravel()
    return {
        "prompts": len(predictions),
        "mean": {m: float(np.mean([f[m] for f in folds.values()])) for m in names},
        "std": {m: float(np.std([f[m] for f in folds.values()], ddof=1)) for m in names},
        "per_fold": folds,
        "confusion_matrix": {"true_search": int(tp), "missed_search": int(fn),
                             "false_search": int(fp), "true_no_search": int(tn)},
    }
