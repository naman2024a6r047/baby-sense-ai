"""Comprehensive bias & fairness audit across class, platform, gender, age, and audio artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from src.config import ARTIFACTS_DIR
from src.models.train import TASK_SPEC, build_estimator


def get_oof_predictions(
    df: pd.DataFrame,
    feat_set: str,
    task: str,
    model_name: str,
    use_aug: bool,
    tuned_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute out-of-fold predictions strictly respecting UUID groups."""
    npz = np.load(ARTIFACTS_DIR / "features" / f"{feat_set}.npz")
    X_clean = npz["X_clean"]
    X_aug = npz["X_aug"]
    aug_parent = npz["aug_parent_idx"]

    label_col, class_names = TASK_SPEC[task]
    lmap = {c: i for i, c in enumerate(class_names)}
    y_all = df[label_col].map(lmap).to_numpy(dtype=np.int64)

    oof_probs = np.zeros((len(df), len(class_names)), dtype=np.float32)
    for fold in sorted(df["fold"].unique()):
        val_mask = (df["fold"] == fold).to_numpy()
        train_mask = ~val_mask
        train_idx = np.flatnonzero(train_mask)

        X_tr, y_tr = X_clean[train_mask], y_all[train_mask]
        if use_aug and len(aug_parent) > 0:
            amask = np.isin(aug_parent, train_idx)
            if amask.any():
                X_tr = np.vstack([X_tr, X_aug[amask]])
                y_tr = np.concatenate([y_tr, y_all[aug_parent[amask]]])

        pipe = build_estimator(model_name, random_state=42)
        if model_name == "mlp":
            sw = compute_sample_weight("balanced", y=y_tr)
            X_tr_s = pipe.named_steps["scaler"].fit_transform(X_tr)
            pipe.named_steps["clf"].fit(X_tr_s, y_tr, sample_weight=sw)
        else:
            pipe.fit(X_tr, y_tr)

        oof_probs[val_mask] = pipe.predict_proba(X_clean[val_mask]).astype(np.float32)

    if task == "binary":
        oof_preds = (oof_probs[:, 1] >= tuned_threshold).astype(np.int64)
    else:
        oof_preds = np.argmax(oof_probs, axis=1).astype(np.int64)

    return y_all, oof_preds, oof_probs


def subgroup_stats(
    df: pd.DataFrame,
    col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Compute subgroup accuracy, balanced accuracy, Macro-F1, and hungry prediction rate."""
    labels = list(range(len(class_names)))
    hungry_idx = class_names.index("hungry")
    out: dict[str, Any] = {}
    for val in sorted(df[col].astype(str).unique()):
        mask = (df[col].astype(str) == val).to_numpy()
        yt, yp = y_true[mask], y_pred[mask]
        out[val] = {
            "n": int(mask.sum()),
            "true_hungry_pct": round(float(np.mean(yt == hungry_idx) * 100), 1),
            "pred_hungry_pct": round(float(np.mean(yp == hungry_idx) * 100), 1),
            "accuracy": round(float(np.mean(yt == yp)), 4),
            "balanced_acc": round(float(balanced_accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)), 4),
        }
    return out


def main() -> None:
    df = pd.read_csv(ARTIFACTS_DIR / "splits.csv")
    with open(ARTIFACTS_DIR / "benchmark_details.json", encoding="utf-8") as fp:
        best = json.load(fp)["best_per_task"]

    report: dict[str, Any] = {}
    for task in ("binary", "4class", "5class"):
        b = best[task]
        _, class_names = TASK_SPEC[task]
        y_true, y_pred, y_prob = get_oof_predictions(
            df=df,
            feat_set=b["feature_set"],
            task=task,
            model_name=b["model"],
            use_aug=b["use_aug"],
            tuned_threshold=float(b["tuned_threshold"]),
        )

        true_dist = {c: int(np.sum(y_true == i)) for i, c in enumerate(class_names)}
        pred_dist = {c: int(np.sum(y_pred == i)) for i, c in enumerate(class_names)}
        recalls = {
            c: round(float(np.mean(y_pred[y_true == i] == i)) if np.any(y_true == i) else 0.0, 4)
            for i, c in enumerate(class_names)
        }

        # Correlation of P(hungry) with signal artifacts
        hungry_idx = class_names.index("hungry")
        p_hungry = y_prob[:, hungry_idx]
        corr_rms = float(np.corrcoef(p_hungry, df["rms"].to_numpy())[0, 1])
        corr_sil = float(np.corrcoef(p_hungry, df["silence_pct"].to_numpy())[0, 1])

        report[task] = {
            "model": f"{b['feature_set']} + {b['model']} (aug={b['use_aug']})",
            "true_counts": true_dist,
            "pred_counts": pred_dist,
            "per_class_recall": recalls,
            "platform": subgroup_stats(df, "platform", y_true, y_pred, class_names),
            "gender": subgroup_stats(df, "gender", y_true, y_pred, class_names),
            "age": subgroup_stats(df, "age", y_true, y_pred, class_names),
            "artifact_corr_with_p_hungry": {
                "raw_rms": round(corr_rms, 4),
                "silence_pct": round(corr_sil, 4),
            },
        }

    out_path = ARTIFACTS_DIR / "bias_audit_before.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
