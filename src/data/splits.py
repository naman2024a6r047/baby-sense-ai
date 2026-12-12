"""Leakage-safe StratifiedGroupKFold splitting by infant/app-instance UUID."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import ARTIFACTS_DIR


def assign_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    stratify_col: str = "label_5class",
    group_col: str = "uuid",
) -> pd.DataFrame:
    """Assign deterministic cross-validation folds without UUID overlap across folds."""
    out = df.copy()
    out["fold"] = -1

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    for fold_idx, (_, val_idx) in enumerate(
        splitter.split(out, out[stratify_col], groups=out[group_col])
    ):
        out.iloc[val_idx, out.columns.get_loc("fold")] = fold_idx

    if (out["fold"] < 0).any():
        raise RuntimeError("Some samples were not assigned to any fold.")

    verify_no_group_leakage(out, group_col=group_col, fold_col="fold")
    return out


def verify_no_group_leakage(
    df: pd.DataFrame,
    group_col: str = "uuid",
    fold_col: str = "fold",
) -> None:
    """Raise ValueError if any group spans more than one CV fold."""
    folds_per_group = df.groupby(group_col)[fold_col].nunique()
    leaking = folds_per_group[folds_per_group > 1]
    if not leaking.empty:
        raise ValueError(f"Group leakage detected for {len(leaking)} groups: {leaking.index.tolist()[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign UUID-grouped CV folds to manifest.")
    parser.add_argument("--manifest", type=Path, default=ARTIFACTS_DIR / "manifest.csv")
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "splits.csv")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    splits_df = assign_group_folds(df, n_splits=args.n_splits, random_state=args.seed)
    splits_df.to_csv(args.out, index=False)
    print(f"Saved {args.n_splits}-fold UUID-grouped splits -> {args.out}")
    print(splits_df.groupby(["fold", "label_5class"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
