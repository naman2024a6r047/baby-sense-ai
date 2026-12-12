"""Generate a structured markdown evaluation & confound audit report from benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import ARTIFACTS_DIR


def generate_report(
    details_path: Path = ARTIFACTS_DIR / "benchmark_details.json",
    summary_path: Path = ARTIFACTS_DIR / "benchmark_summary.csv",
    out_path: Path = ARTIFACTS_DIR / "evaluation_report.md",
) -> None:
    with open(details_path, encoding="utf-8") as fp:
        details = json.load(fp)
    summary_df = pd.read_csv(summary_path)
    best_per_task = details["best_per_task"]

    lines: list[str] = [
        "# Baby Sense AI — Cross-Validated Evaluation & Confound Audit Report",
        "",
        "Evaluation protocol: **5-Fold `StratifiedGroupKFold` grouped strictly by `uuid`** (zero speaker/device overlap between train and validation folds).",
        "",
        "## 1. Top Models per Task Formulation",
        "",
        "| Task | Feature Set | Model | Minority Aug | Macro-F1 | Balanced Acc | Macro PR-AUC | Raw Acc | Fold F1 (Mean ± Std) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for task in ("binary", "4class", "5class"):
        b = best_per_task[task]
        ov = b["overall"]
        lines.append(
            f"| `{task}` | `{b['feature_set']}` | `{b['model']}` | `{b['use_aug']}` | "
            f"**{ov['macro_f1']:.4f}** | {ov['balanced_accuracy']:.4f} | {ov['macro_pr_auc']:.4f} | "
            f"{ov['accuracy']:.4f} | {b['fold_macro_f1_mean']:.4f} ± {b['fold_macro_f1_std']:.4f} |"
        )

    lines.extend(["", "## 2. Feature Set Comparison (Best per Feature Set & Task)", ""])
    best_feat = (
        summary_df.sort_values(by=["task", "macro_f1"], ascending=[True, False])
        .groupby(["task", "feature_set"], as_index=False)
        .first()
    )
    lines.append("| Task | Feature Set | Best Model | Macro-F1 | Balanced Acc | Macro PR-AUC |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: |")
    for _, row in best_feat.iterrows():
        lines.append(
            f"| `{row['task']}` | `{row['feature_set']}` | `{row['model']}` | "
            f"{row['macro_f1']:.4f} | {row['balanced_accuracy']:.4f} | {row['macro_pr_auc']:.4f} |"
        )

    for task in ("binary", "4class", "5class"):
        b = best_per_task[task]
        ov = b["overall"]
        audit = b["audit"]
        lines.extend(
            [
                "",
                f"## 3.{['binary', '4class', '5class'].index(task) + 1} Detailed Breakdown — `{task}` (`{b['feature_set']}` + `{b['model']}`)",
                "",
                "### Per-Class Metrics",
                "| Class | Precision | Recall | F1 | PR-AUC | Support |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cname, stats in ov["per_class"].items():
            prauc = ov["per_class_pr_auc"].get(cname, 0.0)
            lines.append(
                f"| `{cname}` | {stats['precision']:.4f} | {stats['recall']:.4f} | "
                f"{stats['f1']:.4f} | {prauc:.4f} | {stats['support']} |"
            )

        lines.extend(["", "### Confusion Matrix (rows=true, cols=pred)", "```json"])
        lines.append(json.dumps({"classes": list(ov["per_class"].keys()), "matrix": ov["confusion_matrix"]}))
        lines.append("```")

        lines.extend(["", "### Confound & Signal Audits"])
        plat = audit["by_platform"]
        sil = audit["by_silence"]
        cg = audit["confidence_gating"]
        lines.append(
            f"- **Platform audit**: iOS (n={plat['iOS']['count']}) Macro-F1={plat['iOS']['macro_f1']:.4f}, BalAcc={plat['iOS']['balanced_accuracy']:.4f}; "
            f"Android (n={plat['Android']['count']}) Macro-F1={plat['Android']['macro_f1']:.4f}, BalAcc={plat['Android']['balanced_accuracy']:.4f}"
        )
        if "high_silence_gt70pct" in sil:
            lines.append(
                f"- **Silence audit**: Normal clips (n={sil['normal_silence']['count']}) Acc={sil['normal_silence']['accuracy']:.4f} (mean conf {sil['normal_silence']['mean_confidence']:.4f}); "
                f"High-silence >70% (n={sil['high_silence_gt70pct']['count']}) Acc={sil['high_silence_gt70pct']['accuracy']:.4f} (mean conf {sil['high_silence_gt70pct']['mean_confidence']:.4f})"
            )
        lines.append(
            f"- **Confidence gating (thresh={cg['threshold']})**: Coverage={cg['coverage']*100:.1f}% "
            f"(abstained={cg['abstained_count']}), Accepted Acc={cg['accepted_accuracy']:.4f}, Accepted Macro-F1={cg['accepted_macro_f1']:.4f}"
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved evaluation report -> {out_path}")


if __name__ == "__main__":
    generate_report()
