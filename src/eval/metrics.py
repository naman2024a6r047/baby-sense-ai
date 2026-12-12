"""Evaluation metrics for imbalanced multi-class and binary cry classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, object]:
    """Compute Macro-F1, Balanced Accuracy, Macro PR-AUC, and per-class metrics."""
    n_classes = len(class_names)
    labels = list(range(n_classes))

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    accuracy = float(np.mean(y_true == y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    if n_classes == 2:
        pr_auc = float(average_precision_score(y_true, y_prob[:, 1]))
        roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        per_class_pr_auc = {
            class_names[0]: float(average_precision_score(1 - y_true, y_prob[:, 0])),
            class_names[1]: pr_auc,
        }
    else:
        y_bin = label_binarize(y_true, classes=labels)
        per_class_pr_auc = {}
        pr_scores = []
        for idx, cname in enumerate(class_names):
            if y_bin[:, idx].sum() > 0:
                score = float(average_precision_score(y_bin[:, idx], y_prob[:, idx]))
                per_class_pr_auc[cname] = score
                pr_scores.append(score)
        pr_auc = float(np.mean(pr_scores)) if pr_scores else 0.0
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            roc_auc = float("nan")

    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "accuracy": round(accuracy, 4),
        "macro_pr_auc": round(pr_auc, 4),
        "macro_roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "per_class_pr_auc": {k: round(v, 4) for k, v in per_class_pr_auc.items()},
        "per_class": {
            cname: {
                "precision": round(float(per_class_report[cname]["precision"]), 4),
                "recall": round(float(per_class_report[cname]["recall"]), 4),
                "f1": round(float(per_class_report[cname]["f1-score"]), 4),
                "support": int(per_class_report[cname]["support"]),
            }
            for cname in class_names
        },
        "confusion_matrix": cm.tolist(),
    }


def tune_binary_threshold(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    min_thresh: float = 0.2,
    max_thresh: float = 0.85,
    step: float = 0.025,
) -> tuple[float, float]:
    """Find probability threshold maximizing Macro-F1 for binary classification."""
    best_t = 0.5
    best_f1 = -1.0
    t = min_thresh
    while t <= max_thresh + 1e-9:
        pred = (prob_pos >= t).astype(int)
        score = float(f1_score(y_true, pred, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = round(t, 4)
        t += step
    return best_t, round(best_f1, 4)
