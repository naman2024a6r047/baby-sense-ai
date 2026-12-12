"""Confound and signal-quality audits (iOS vs. Android platform bias, silence, confidence)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


def run_confound_audit(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: tuple[str, ...],
    confidence_threshold: float = 0.55,
) -> dict[str, object]:
    """Evaluate model behavior segmented by platform, silence flag, and confidence."""
    audit: dict[str, object] = {}
    max_conf = np.max(y_prob, axis=1)
    labels = list(range(len(class_names)))

    # 1. Platform split (iOS vs Android)
    platform_metrics: dict[str, object] = {}
    for plat in sorted(df["platform"].unique()):
        mask = (df["platform"] == plat).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        platform_metrics[plat] = {
            "count": int(mask.sum()),
            "macro_f1": round(float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 4),
            "accuracy": round(float(np.mean(yt == yp)), 4),
        }
    audit["by_platform"] = platform_metrics

    # 2. High silence vs normal clips
    silence_metrics: dict[str, object] = {}
    for flag_val, name in [(0, "normal_silence"), (1, "high_silence_gt70pct")]:
        mask = (df["high_silence_flag"] == flag_val).to_numpy()
        if mask.sum() > 0:
            yt = y_true[mask]
            yp = y_pred[mask]
            silence_metrics[name] = {
                "count": int(mask.sum()),
                "accuracy": round(float(np.mean(yt == yp)), 4),
                "mean_confidence": round(float(np.mean(max_conf[mask])), 4),
            }
    audit["by_silence"] = silence_metrics

    # 3. Confidence rejection / abstention curve
    confident_mask = max_conf >= confidence_threshold
    coverage = float(np.mean(confident_mask))
    if confident_mask.sum() > 0:
        conf_acc = float(np.mean(y_true[confident_mask] == y_pred[confident_mask]))
        conf_macro_f1 = float(
            f1_score(
                y_true[confident_mask],
                y_pred[confident_mask],
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
    else:
        conf_acc = 0.0
        conf_macro_f1 = 0.0

    audit["confidence_gating"] = {
        "threshold": confidence_threshold,
        "coverage": round(coverage, 4),
        "abstained_count": int((~confident_mask).sum()),
        "accepted_accuracy": round(conf_acc, 4),
        "accepted_macro_f1": round(conf_macro_f1, 4),
    }

    return audit
