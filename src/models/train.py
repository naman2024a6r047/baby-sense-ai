"""Train, benchmark, and save cross-validated models across Binary, 4-Class, and 5-Class tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from src.config import ARTIFACTS_DIR, CLASSES_4, CLASSES_5, CLASSES_BINARY
from src.data.splits import verify_no_group_leakage
from src.eval.audit import run_confound_audit
from src.eval.metrics import compute_classification_metrics, tune_binary_threshold

TASK_SPEC: dict[str, tuple[str, tuple[str, ...]]] = {
    "binary": ("label_binary", CLASSES_BINARY),
    "4class": ("label_4class", CLASSES_4),
    "5class": ("label_5class", CLASSES_5),
}


def build_estimator(model_name: str, random_state: int = 42) -> Pipeline:
    """Create a scikit-learn Pipeline with standard scaling and classifier head."""
    if model_name == "logreg":
        clf = LogisticRegression(
            C=0.2,
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        )
    elif model_name == "svm_rbf":
        clf = CalibratedClassifierCV(
            SVC(
                C=1.0,
                kernel="rbf",
                class_weight="balanced",
                random_state=random_state,
            ),
            cv=3,
            ensemble=False,
        )
    elif model_name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(128,),
            alpha=0.5,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=random_state,
        )
    elif model_name == "lightgbm":
        clf = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model_name={model_name}")

    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def evaluate_cv(
    df: pd.DataFrame,
    X_clean: np.ndarray,
    X_aug: np.ndarray,
    aug_parent_idx: np.ndarray,
    task: str,
    model_name: str,
    use_aug: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run strict UUID-grouped 5-fold CV and return out-of-fold metrics and confound audits."""
    verify_no_group_leakage(df)
    label_col, class_names = TASK_SPEC[task]
    label_to_id = {name: idx for idx, name in enumerate(class_names)}
    y_all = df[label_col].map(label_to_id).to_numpy(dtype=np.int64)

    n_samples = len(df)
    n_classes = len(class_names)
    oof_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    oof_preds = np.zeros(n_samples, dtype=np.int64)
    fold_macro_f1: list[float] = []

    folds = sorted(df["fold"].unique())
    for fold in folds:
        val_mask = (df["fold"] == fold).to_numpy()
        train_mask = ~val_mask
        train_indices = np.flatnonzero(train_mask)

        X_tr = X_clean[train_mask]
        y_tr = y_all[train_mask]

        if use_aug and len(aug_parent_idx) > 0:
            aug_mask = np.isin(aug_parent_idx, train_indices)
            if aug_mask.any():
                X_tr = np.vstack([X_tr, X_aug[aug_mask]])
                y_tr = np.concatenate([y_tr, y_all[aug_parent_idx[aug_mask]]])

        pipe = build_estimator(model_name, random_state=random_state)
        if model_name == "mlp":
            sw = compute_sample_weight(class_weight="balanced", y=y_tr)
            # StandardScaler then sample_weight passed to MLPClassifier
            scaler = pipe.named_steps["scaler"]
            clf = pipe.named_steps["clf"]
            X_tr_scaled = scaler.fit_transform(X_tr)
            clf.fit(X_tr_scaled, y_tr, sample_weight=sw)
        else:
            pipe.fit(X_tr, y_tr)

        probs = pipe.predict_proba(X_clean[val_mask]).astype(np.float32)
        preds = np.argmax(probs, axis=1)

        oof_probs[val_mask] = probs
        oof_preds[val_mask] = preds

        fold_metrics = compute_classification_metrics(y_all[val_mask], preds, probs, class_names)
        fold_macro_f1.append(float(fold_metrics["macro_f1"]))

    tuned_threshold = 0.5
    if task == "binary":
        tuned_threshold, _ = tune_binary_threshold(y_all, oof_probs[:, 1])
        oof_preds_tuned = (oof_probs[:, 1] >= tuned_threshold).astype(np.int64)
        overall_metrics = compute_classification_metrics(y_all, oof_preds_tuned, oof_probs, class_names)
        audit = run_confound_audit(df, y_all, oof_preds_tuned, oof_probs, class_names)
    else:
        overall_metrics = compute_classification_metrics(y_all, oof_preds, oof_probs, class_names)
        audit = run_confound_audit(df, y_all, oof_preds, oof_probs, class_names)

    return {
        "task": task,
        "model": model_name,
        "use_aug": use_aug,
        "tuned_threshold": tuned_threshold,
        "fold_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "fold_macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
        "overall": overall_metrics,
        "audit": audit,
    }


def fit_final_model(
    df: pd.DataFrame,
    X_clean: np.ndarray,
    X_aug: np.ndarray,
    aug_parent_idx: np.ndarray,
    task: str,
    model_name: str,
    use_aug: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Fit final production model on all available cleaned + augmented data."""
    label_col, class_names = TASK_SPEC[task]
    label_to_id = {name: idx for idx, name in enumerate(class_names)}
    y_all = df[label_col].map(label_to_id).to_numpy(dtype=np.int64)

    X_tr = X_clean
    y_tr = y_all
    if use_aug and len(aug_parent_idx) > 0:
        X_tr = np.vstack([X_clean, X_aug])
        y_tr = np.concatenate([y_all, y_all[aug_parent_idx]])

    pipe = build_estimator(model_name, random_state=random_state)
    if model_name == "mlp":
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        X_tr_scaled = pipe.named_steps["scaler"].fit_transform(X_tr)
        pipe.named_steps["clf"].fit(X_tr_scaled, y_tr, sample_weight=sw)
    else:
        pipe.fit(X_tr, y_tr)
    return pipe


def run_benchmark(
    splits_path: Path,
    features_dir: Path,
    out_dir: Path,
    feature_sets: list[str],
    models: list[str],
    tasks: list[str],
) -> None:
    """Benchmark all combinations, rank by Macro-F1, and save best models per task."""
    df = pd.read_csv(splits_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    best_per_task: dict[str, dict[str, Any]] = {}

    for feat_name in feature_sets:
        npz_path = features_dir / f"{feat_name}.npz"
        if not npz_path.exists():
            print(f"Skipping missing feature cache: {npz_path}")
            continue
        data = np.load(npz_path)
        X_clean = data["X_clean"]
        X_aug = data["X_aug"]
        aug_parent_idx = data["aug_parent_idx"]

        for task in tasks:
            for model_name in models:
                for use_aug in (True, False):
                    res = evaluate_cv(
                        df=df,
                        X_clean=X_clean,
                        X_aug=X_aug,
                        aug_parent_idx=aug_parent_idx,
                        task=task,
                        model_name=model_name,
                        use_aug=use_aug,
                    )
                    res["feature_set"] = feat_name
                    results.append(res)

                    score = float(res["overall"]["macro_f1"])
                    prev = best_per_task.get(task)
                    if prev is None or score > float(prev["overall"]["macro_f1"]):
                        best_per_task[task] = res

    # Save summary table
    summary_rows = [
        {
            "task": r["task"],
            "feature_set": r["feature_set"],
            "model": r["model"],
            "use_aug": r["use_aug"],
            "macro_f1": r["overall"]["macro_f1"],
            "balanced_accuracy": r["overall"]["balanced_accuracy"],
            "macro_pr_auc": r["overall"]["macro_pr_auc"],
            "accuracy": r["overall"]["accuracy"],
            "fold_f1_mean_std": f"{r['fold_macro_f1_mean']} +/- {r['fold_macro_f1_std']}",
            "ios_f1": r["audit"]["by_platform"].get("iOS", {}).get("macro_f1"),
            "android_f1": r["audit"]["by_platform"].get("Android", {}).get("macro_f1"),
        }
        for r in results
    ]
    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["task", "macro_f1", "macro_pr_auc"], ascending=[True, False, False]
    )
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)

    with open(out_dir / "benchmark_details.json", "w", encoding="utf-8") as fp:
        json.dump({"results": results, "best_per_task": best_per_task}, fp, indent=2)

    # Fit & save final best model for each task
    for task, best in best_per_task.items():
        feat_name = best["feature_set"]
        data = np.load(features_dir / f"{feat_name}.npz")
        pipe = fit_final_model(
            df=df,
            X_clean=data["X_clean"],
            X_aug=data["X_aug"],
            aug_parent_idx=data["aug_parent_idx"],
            task=task,
            model_name=best["model"],
            use_aug=best["use_aug"],
        )
        bundle = {
            "pipeline": pipe,
            "task": task,
            "class_names": list(TASK_SPEC[task][1]),
            "feature_set": feat_name,
            "model_name": best["model"],
            "use_aug": best["use_aug"],
            "tuned_threshold": best["tuned_threshold"],
            "cv_metrics": best["overall"],
            "confound_audit": best["audit"],
        }
        joblib.dump(bundle, models_dir / f"best_{task}.joblib")

    print("\n=== BENCHMARK SUMMARY (Top per task) ===")
    print(summary_df.groupby("task").head(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark and train cry classifiers.")
    parser.add_argument("--splits", type=Path, default=ARTIFACTS_DIR / "splits.csv")
    parser.add_argument("--features-dir", type=Path, default=ARTIFACTS_DIR / "features")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--feature-sets", nargs="+", default=["classical", "ast", "wav2vec2"])
    parser.add_argument("--models", nargs="+", default=["logreg", "svm_rbf", "mlp", "lightgbm"])
    parser.add_argument("--tasks", nargs="+", default=["binary", "4class", "5class"])
    args = parser.parse_args()

    run_benchmark(
        splits_path=args.splits,
        features_dir=args.features_dir,
        out_dir=args.out_dir,
        feature_sets=args.feature_sets,
        models=args.models,
        tasks=args.tasks,
    )


if __name__ == "__main__":
    main()
