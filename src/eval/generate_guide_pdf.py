"""Generate a comprehensive, beginner-friendly technical PDF guide with real project charts and diagrams."""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import librosa.display
import matplotlib
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ARTIFACTS_DIR, DATA_ROOT, PROJECT_ROOT
from src.data.audio import condition_audio

DOCS_DIR = ARTIFACTS_DIR / "docs"
PDF_OUT = PROJECT_ROOT / "Baby_Sense_AI_Complete_Guide.pdf"


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out = DOCS_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_architecture_diagram() -> Path:
    """Figure 1: End-to-End System Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(
        5.25,
        3.9,
        "Baby Sense AI — End-to-End System Architecture",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )

    boxes = [
        (0.25, 2.15, 1.85, 1.25, "#e0f2fe", "#0284c7", "1. React Web UI\n(Phone & Desktop)", "Mic / File Upload\nClient WAV (16 kHz)"),
        (2.35, 2.15, 1.85, 1.25, "#ede9fe", "#6366f1", "2. FastAPI Server\n(/predict)", "Receives WAV\nRuns diagnostics"),
        (4.45, 2.15, 1.85, 1.25, "#fef3c7", "#d97706", "3. Audio Cleaning\n(audio.py)", "DC removal, 4.5s\nactive cry & RMS norm"),
        (6.55, 2.15, 1.85, 1.25, "#dcfce7", "#16a34a", "4. Wav2Vec2\n(ONNX Backbone)", "Extracts 1,536-d\nacoustic fingerprint"),
        (8.65, 2.15, 1.65, 1.25, "#fee2e2", "#dc2626", "5. Debiased MLP\n(ONNX Head)", "Outputs calibrated\nprobabilities"),
    ]

    for x, y, w, h, fc, ec, title, desc in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.25, desc, ha="center", va="center", fontsize=7.5, color="#334155")

    for x1, x2 in [(2.12, 2.33), (4.22, 4.43), (6.32, 6.53), (8.42, 8.63)]:
        arr = FancyArrowPatch((x1, 2.77), (x2, 2.77), arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color="#475569")
        ax.add_patch(arr)

    # Training / Debiasing loop underneath
    train_box = FancyBboxPatch(
        (1.3, 0.3),
        8.8,
        1.25,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor="#f8fafc",
        edgecolor="#64748b",
        linewidth=1.4,
        linestyle="--",
    )
    ax.add_patch(train_box)
    ax.text(
        5.25,
        1.22,
        "Offline GPU Training & Debiasing Pipeline (RTX 3050)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1e293b",
    )
    ax.text(
        5.25,
        0.72,
        "UUID-Grouped 5-Fold CV  |  Pitch & Codec Augmentation  |  Subgroup-Balanced Sampling\n"
        "Logit-Adjusted Loss (fixes Hungry bias)  +  Gradient Reversal Heads (unlearns iPhone/Android & Gender cues)",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
    )

    up_arr = FancyArrowPatch((7.48, 1.58), (7.48, 2.12), arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color="#64748b", linestyle="--")
    ax.add_patch(up_arr)
    up_arr2 = FancyArrowPatch((9.45, 1.58), (9.45, 2.12), arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color="#64748b", linestyle="--")
    ax.add_patch(up_arr2)

    return _save_fig(fig, "fig1_architecture.png")


def make_dataset_charts(df: pd.DataFrame) -> Path:
    """Figure 2: Class Distribution, Unique Babies (UUIDs), and Platform Skew."""
    classes = ["hungry", "discomfort", "tired", "belly_pain", "burping"]
    counts = [int((df["label_5class"] == c).sum()) for c in classes]
    uniq_uuids = [int(df.loc[df["label_5class"] == c, "uuid"].nunique()) for c in classes]
    ios_counts = [int(((df["label_5class"] == c) & (df["platform"] == "iOS")).sum()) for c in classes]
    and_counts = [int(((df["label_5class"] == c) & (df["platform"] == "Android")).sum()) for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Panel A: Clips vs Unique Babies
    x = np.arange(len(classes))
    w = 0.38
    b1 = axes[0].bar(x - w / 2, counts, width=w, label="Audio Clips (Total=457)", color="#0284c7")
    b2 = axes[0].bar(x + w / 2, uniq_uuids, width=w, label="Unique Babies / UUIDs (Total=221)", color="#f59e0b")
    axes[0].set_title("A. Severe Class Imbalance & Baby Concentration", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=15, fontsize=8.5)
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 4, str(int(h)), ha="center", va="bottom", fontsize=7.5)

    # Panel B: Platform % Split per Class
    ios_pct = [i / max(1, i + a) * 100 for i, a in zip(ios_counts, and_counts)]
    and_pct = [a / max(1, i + a) * 100 for i, a in zip(ios_counts, and_counts)]
    axes[1].bar(x, and_pct, label="Android (.3gp)", color="#22c55e")
    axes[1].bar(x, ios_pct, bottom=and_pct, label="iOS (.caf)", color="#6366f1")
    axes[1].axhline(50, color="#334155", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[1].set_title("B. Phone Platform Skew per Class (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes, rotation=15, fontsize=8.5)
    axes[1].set_ylabel("Share of Class (%)")
    axes[1].set_ylim(0, 108)
    axes[1].legend(fontsize=8, loc="upper right")
    for idx, (ap, ip) in enumerate(zip(and_pct, ios_pct)):
        axes[1].text(idx, ap / 2, f"{ap:.0f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        axes[1].text(idx, ap + ip / 2, f"{ip:.0f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")

    fig.tight_layout()
    return _save_fig(fig, "fig2_dataset_analysis.png")


def make_audio_signal_chart() -> Path:
    """Figure 3: Real Baby Cry Waveform Before/After Conditioning + Log-Mel Spectrogram."""
    sample_wav = sorted((DATA_ROOT / "hungry").glob("*.wav"))[2]
    raw_wave, raw_sr = sf.read(str(sample_wav), dtype="float32")
    cond = condition_audio(sample_wav, active_window_s=4.5)

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 5.4))

    t_raw = np.arange(len(raw_wave)) / float(raw_sr)
    axes[0].plot(t_raw, raw_wave, color="#64748b", linewidth=0.6)
    axes[0].set_title(f"A. Raw Dataset Recording (8 kHz, ~{t_raw[-1]:.1f}s) — {sample_wav.name[:18]}...", fontsize=9.8, fontweight="bold")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, t_raw[-1])
    axes[0].grid(alpha=0.25)

    t_cond = np.arange(len(cond.waveform_16k)) / 16000.0
    axes[1].plot(t_cond, cond.waveform_16k, color="#0284c7", linewidth=0.6)
    axes[1].set_title("B. After Audio Conditioning (Active 4.5s Cry Window + Soft RMS Normalization + 16 kHz Resample)", fontsize=9.8, fontweight="bold")
    axes[1].set_ylabel("Normalized Amp")
    axes[1].set_xlim(0, t_cond[-1])
    axes[1].grid(alpha=0.25)

    mel = librosa.feature.melspectrogram(y=cond.waveform_16k, sr=16000, n_mels=64, fmax=8000)
    mel_db = librosa.power_to_db(mel + 1e-9, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=16000, x_axis="time", y_axis="mel", fmax=8000, ax=axes[2], cmap="magma")
    axes[2].axhline(4000, color="#38bdf8", linestyle="--", linewidth=1.2)
    axes[2].text(0.1, 4400, "4 kHz Nyquist Ceiling (no info above 4 kHz from 8 kHz source)", color="#38bdf8", fontsize=8, fontweight="bold")
    axes[2].set_title("C. Log-Mel Spectrogram (Frequencies Over Time)", fontsize=9.8, fontweight="bold")
    fig.colorbar(img, ax=axes[2], format="%+2.0f dB", pad=0.01)

    fig.tight_layout()
    return _save_fig(fig, "fig3_audio_processing.png")


def make_benchmark_chart(summary_df: pd.DataFrame, after: dict) -> Path:
    """Figure 4: Classical vs. AST vs. Wav2Vec2 vs. Debiased GPU Model."""
    tasks = ["binary", "4class", "5class"]
    best_by_feat = (
        summary_df.sort_values(by=["task", "macro_f1"], ascending=[True, False])
        .groupby(["task", "feature_set"], as_index=False)
        .first()
    )

    def get_score(task: str, fset: str, col: str) -> float:
        row = best_by_feat[(best_by_feat["task"] == task) & (best_by_feat["feature_set"] == fset)]
        return float(row.iloc[0][col]) if not row.empty else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(tasks))
    w = 0.2

    series = [
        ("Classical (170 features)", [get_score(t, "classical", "macro_f1") for t in tasks], [get_score(t, "classical", "macro_pr_auc") for t in tasks], "#94a3b8"),
        ("AST (1536-d)", [get_score(t, "ast", "macro_f1") for t in tasks], [get_score(t, "ast", "macro_pr_auc") for t in tasks], "#f59e0b"),
        ("Wav2Vec2 (1536-d)", [get_score(t, "wav2vec2", "macro_f1") for t in tasks], [get_score(t, "wav2vec2", "macro_pr_auc") for t in tasks], "#0284c7"),
        ("Debiased GPU (Ours)", [after[t]["metrics"]["macro_f1"] for t in tasks], [after[t]["metrics"]["macro_pr_auc"] for t in tasks], "#16a34a"),
    ]

    for idx, (label, f1_vals, pr_vals, col) in enumerate(series):
        offset = (idx - 1.5) * w
        b1 = axes[0].bar(x + offset, f1_vals, width=w, label=label, color=col)
        b2 = axes[1].bar(x + offset, pr_vals, width=w, label=label, color=col)
        for bar in b1:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.5)
        for bar in b2:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.5)

    axes[0].set_title("A. Macro-F1 Across Task Formulations (Higher = Better)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Binary\n(Hungry vs Other)", "4-Class\n(Grouped)", "5-Class\n(All Labels)"], fontsize=8.5)
    axes[0].set_ylim(0, 0.72)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_title("B. Macro PR-AUC Across Task Formulations", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Binary\n(Hungry vs Other)", "4-Class\n(Grouped)", "5-Class\n(All Labels)"], fontsize=8.5)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    return _save_fig(fig, "fig4_benchmark_comparison.png")


def make_debiasing_chart(before: dict, after: dict) -> Path:
    """Figure 5: Before vs. After Debiasing Impact (4 Panels)."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2))
    tasks = ["binary", "4class", "5class"]
    x = np.arange(len(tasks))
    w = 0.34

    # Panel A: Predicted Hungry % vs True (83.6%)
    b_hun = [before[t]["pred_counts"]["hungry"] / 457 * 100 for t in tasks]
    a_hun = [after[t]["pred_counts"]["hungry"] / 457 * 100 for t in tasks]
    axes[0, 0].bar(x - w / 2, b_hun, width=w, label="Before Debiasing", color="#ef4444")
    axes[0, 0].bar(x + w / 2, a_hun, width=w, label="After Debiasing (GPU)", color="#16a34a")
    axes[0, 0].axhline(83.6, color="#0f172a", linestyle="--", linewidth=1.1, label="True Dataset Share (83.6%)")
    axes[0, 0].set_title("A. Fixing Majority Collapse (% Predicted Hungry)", fontsize=9.8, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(tasks)
    axes[0, 0].set_ylim(60, 106)
    axes[0, 0].legend(fontsize=7.2, loc="upper left", ncol=2)
    axes[0, 0].grid(axis="y", alpha=0.25)
    for idx in range(len(tasks)):
        axes[0, 0].text(idx - w / 2, b_hun[idx] + 0.6, f"{b_hun[idx]:.1f}%", ha="center", fontsize=7.5)
        axes[0, 0].text(idx + w / 2, a_hun[idx] + 0.6, f"{a_hun[idx]:.1f}%", ha="center", fontsize=7.5)

    # Panel B: Loudness & Silence Correlation with P(hungry)
    metrics_b = ["Binary\nRaw RMS Corr", "Binary\nSilence % Corr", "4-Class\nRaw RMS Corr", "5-Class\nRaw RMS Corr"]
    xb = np.arange(len(metrics_b))
    b_corr = [
        abs(before["binary"]["artifact_corr_with_p_hungry"]["raw_rms"]),
        abs(before["binary"]["artifact_corr_with_p_hungry"]["silence_pct"]),
        abs(before["4class"]["artifact_corr_with_p_hungry"]["raw_rms"]),
        abs(before["5class"]["artifact_corr_with_p_hungry"]["raw_rms"]),
    ]
    a_corr = [
        abs(after["binary"]["artifact_corr_with_p_hungry"]["raw_rms"]),
        abs(after["binary"]["artifact_corr_with_p_hungry"]["silence_pct"]),
        abs(after["4class"]["artifact_corr_with_p_hungry"]["raw_rms"]),
        abs(after["5class"]["artifact_corr_with_p_hungry"]["raw_rms"]),
    ]
    axes[0, 1].bar(xb - w / 2, b_corr, width=w, label="Before", color="#ef4444")
    axes[0, 1].bar(xb + w / 2, a_corr, width=w, label="After", color="#16a34a")
    axes[0, 1].set_title("B. Signal Artifact Leakage |r| (Lower = Better)", fontsize=9.8, fontweight="bold")
    axes[0, 1].set_xticks(xb)
    axes[0, 1].set_xticklabels(metrics_b, fontsize=7.8)
    axes[0, 1].set_ylim(0, 0.34)
    axes[0, 1].legend(fontsize=7.5)
    axes[0, 1].grid(axis="y", alpha=0.25)
    for idx in range(len(xb)):
        axes[0, 1].text(idx - w / 2, b_corr[idx] + 0.006, f"{b_corr[idx]:.3f}", ha="center", fontsize=7)
        axes[0, 1].text(idx + w / 2, a_corr[idx] + 0.006, f"{a_corr[idx]:.3f}", ha="center", fontsize=7)

    # Panel C: Gender Macro-F1 Gap |Male - Female| (points)
    b_ggap = [abs(before[t]["gender"]["m"]["macro_f1"] - before[t]["gender"]["f"]["macro_f1"]) * 100 for t in tasks]
    a_ggap = [abs(after[t]["gender"]["m"]["macro_f1"] - after[t]["gender"]["f"]["macro_f1"]) * 100 for t in tasks]
    axes[1, 0].bar(x - w / 2, b_ggap, width=w, label="Before", color="#ef4444")
    axes[1, 0].bar(x + w / 2, a_ggap, width=w, label="After", color="#16a34a")
    axes[1, 0].set_title("C. Gender Gap |Male - Female F1| (Pts, Lower = Fairer)", fontsize=9.8, fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(tasks)
    axes[1, 0].set_ylim(0, 8.5)
    axes[1, 0].legend(fontsize=7.5)
    axes[1, 0].grid(axis="y", alpha=0.25)
    for idx in range(len(tasks)):
        axes[1, 0].text(idx - w / 2, b_ggap[idx] + 0.15, f"{b_ggap[idx]:.2f}", ha="center", fontsize=7.5)
        axes[1, 0].text(idx + w / 2, a_ggap[idx] + 0.15, f"{a_ggap[idx]:.2f}", ha="center", fontsize=7.5)

    # Panel D: Platform Macro-F1 Gap |iOS - Android| (points)
    b_pgap = [abs(before[t]["platform"]["iOS"]["macro_f1"] - before[t]["platform"]["Android"]["macro_f1"]) * 100 for t in tasks]
    a_pgap = [abs(after[t]["platform"]["iOS"]["macro_f1"] - after[t]["platform"]["Android"]["macro_f1"]) * 100 for t in tasks]
    axes[1, 1].bar(x - w / 2, b_pgap, width=w, label="Before", color="#ef4444")
    axes[1, 1].bar(x + w / 2, a_pgap, width=w, label="After", color="#16a34a")
    axes[1, 1].set_title("D. Phone Gap |iOS - Android F1| (Pts, Lower = Fairer)", fontsize=9.8, fontweight="bold")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(tasks)
    axes[1, 1].set_ylim(0, 8.2)
    axes[1, 1].legend(fontsize=7.5)
    axes[1, 1].grid(axis="y", alpha=0.25)
    for idx in range(len(tasks)):
        axes[1, 1].text(idx - w / 2, b_pgap[idx] + 0.15, f"{b_pgap[idx]:.2f}", ha="center", fontsize=7.5)
        axes[1, 1].text(idx + w / 2, a_pgap[idx] + 0.15, f"{a_pgap[idx]:.2f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    return _save_fig(fig, "fig5_debiasing_before_after.png")


def make_confusion_matrices(after: dict) -> Path:
    """Figure 6: Confusion Matrices for Debiased 4-Class and 5-Class Models."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    configs = [
        ("4class", ["hungry", "phys_distress", "tired", "burping"], "A. 4-Class Confusion Matrix (Debiased)"),
        ("5class", ["hungry", "discomfort", "tired", "belly_pain", "burping"], "B. 5-Class Confusion Matrix (Debiased)"),
    ]
    for ax, (tkey, labels, title) in zip(axes, configs):
        cm = np.array(after[tkey]["metrics"]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=20, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted Label", fontsize=8.5)
        ax.set_ylabel("True Label", fontsize=8.5)
        thresh = cm.max() * 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#0f172a",
                    fontsize=8.5,
                    fontweight="bold",
                )

    fig.tight_layout()
    return _save_fig(fig, "fig6_confusion_matrices.png")


def build_pdf() -> None:
    df = pd.read_csv(ARTIFACTS_DIR / "manifest.csv")
    summary_df = pd.read_csv(ARTIFACTS_DIR / "benchmark_summary.csv")
    before = json.loads((ARTIFACTS_DIR / "bias_audit_before.json").read_text(encoding="utf-8"))
    after = json.loads((ARTIFACTS_DIR / "bias_audit_after.json").read_text(encoding="utf-8"))

    fig1 = make_architecture_diagram()
    fig2 = make_dataset_charts(df)
    fig3 = make_audio_signal_chart()
    fig4 = make_benchmark_chart(summary_df, after)
    fig5 = make_debiasing_chart(before, after)
    fig6 = make_confusion_matrices(after)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#0f172a"),
        alignment=TA_LEFT,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontSize=14.5,
        leading=18,
        textColor=colors.HexColor("#0284c7"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=9.8,
        leading=14.2,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6,
    )
    caption_style = ParagraphStyle(
        "CaptionCustom",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    callout_style = ParagraphStyle(
        "CalloutCustom",
        parent=styles["Normal"],
        fontSize=9.3,
        leading=13.5,
        textColor=colors.HexColor("#0f172a"),
    )

    def callout(text: str, bg: str = "#f0f9ff", border: str = "#0284c7") -> Table:
        tbl = Table([[Paragraph(text, callout_style)]], colWidths=[6.9 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor(border)),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        return tbl

    def styled_table(data: list[list[str]], col_widths: list[float]) -> Table:
        th_style = ParagraphStyle(
            "THCustom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white,
        )
        td_style = ParagraphStyle(
            "TDCustom",
            parent=styles["Normal"],
            fontSize=8.3,
            leading=11.5,
            textColor=colors.HexColor("#1e293b"),
        )
        wrapped = []
        for r_idx, row in enumerate(data):
            st = th_style if r_idx == 0 else td_style
            wrapped.append([Paragraph(cell.replace("\n", "<br/>"), st) for cell in row])
        tbl = Table(wrapped, colWidths=col_widths)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return tbl

    def add_page_number(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawRightString(letter[0] - 0.65 * inch, 0.45 * inch, f"Baby Sense AI — Technical Learning Guide | Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Baby Sense AI — Complete Technical Guide",
    )

    story = []

    # --- PAGE 1: Title + Big Picture + Architecture ---
    story.append(Paragraph("Baby Sense AI: Complete Technical Guide", title_style))
    story.append(
        Paragraph(
            "A plain-English walkthrough of the entire machine learning, audio signal processing, "
            "bias-removal, ONNX deployment, and React web app pipeline.",
            subtitle_style,
        )
    )

    summary_cards = styled_table(
        [
            ["Dataset", "Model Backbone", "Training Hardware", "Deployment Stack"],
            ["457 Cleaned WAV Clips\n(221 Babies, 8 kHz)", "Wav2Vec2 + Debiased\nAdversarial MLP", "NVIDIA RTX 3050\n(6 GB CUDA GPU)", "ONNX Runtime + FastAPI\n+ React (Mobile/Desktop)"],
        ],
        [1.7 * inch, 1.75 * inch, 1.65 * inch, 1.8 * inch],
    )
    story.append(summary_cards)
    story.append(Spacer(1, 12))

    story.append(Paragraph("1. The Big Picture: How Baby Sense AI Works", h1_style))
    story.append(
        Paragraph(
            "When a baby cries, parents want a quick clue about why—whether the baby is <b>hungry</b>, "
            "<b>tired</b>, <b>needs burping</b>, or is experiencing <b>discomfort / belly pain</b>. "
            "Baby Sense AI listens to a short 3–8 second audio clip from a phone or computer, cleans up the sound "
            "so volume and background silence do not fool the AI, extracts an acoustic fingerprint using a pretrained "
            "speech/audio neural network (<b>Wav2Vec2</b>), and outputs probabilities for each possible cry reason.",
            body_style,
        )
    )
    story.append(Image(str(fig1), width=6.9 * inch, height=2.76 * inch))
    story.append(Paragraph("Figure 1: End-to-end audio flow from your browser to ONNX Runtime predictions, plus the offline GPU debiasing loop.", caption_style))
    story.append(
        callout(
            "<b>Why build three model modes (Binary, 4-Class, 5-Class)?</b> Because some cry reasons in the dataset have very few examples "
            "(for example, only 8 clips for <i>burping</i>). Offering <b>Binary</b> (Hungry vs. Other), <b>4-Class</b> (merging Discomfort + Belly Pain into "
            "Physical Distress), and <b>5-Class</b> lets us measure honestly how accuracy changes as categories get harder."
        )
    )

    story.append(PageBreak())

    # --- PAGE 2: Dataset & Leakage-Free Splitting ---
    story.append(Paragraph("2. Understanding the Dataset (Donate-a-Cry Corpus)", h1_style))
    story.append(
        Paragraph(
            "The project starts with the <b>Donate-a-Cry</b> dataset, collected from parents using Android and iOS mobile apps. "
            "While the raw folders contain 1,128 unverified uploads (712 Android <code>.3gp</code> and 416 iOS <code>.caf</code>), roughly half were noisy or non-cries. "
            "We trained on the manually cleaned subset (<b>457 mono <code>.wav</code> files</b>, ~52.7 minutes total, 6.5–7.1 seconds each).",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "Every filename stores hidden metadata separated by hyphens: "
            "<code>&lt;baby-app-uuid&gt;-&lt;timestamp&gt;-&lt;app-version&gt;-&lt;gender&gt;-&lt;age&gt;-&lt;reason&gt;.wav</code>. "
            "An uppercase UUID tells us the clip came from an <b>iPhone (iOS)</b>, while a lowercase UUID came from an <b>Android</b> phone. "
            "We parsed all 457 filenames into <code>artifacts/manifest.csv</code>.",
            body_style,
        )
    )
    story.append(Image(str(fig2), width=6.9 * inch, height=2.5 * inch))
    story.append(Paragraph("Figure 2: (A) Hungry makes up 83.6% of clips while Burping has only 8 clips; (B) Minority classes lean heavily toward iOS.", caption_style))

    story.append(Paragraph("Three Hidden Traps Discovered in the Data", h2_style))
    story.append(
        Paragraph(
            "<b>1. Severe Imbalance:</b> 382 of 457 clips (83.6%) are <i>hungry</i>. A lazy model that always guesses 'hungry' gets 83.6% raw accuracy without learning anything.<br/>"
            "<b>2. Same-Baby Leakage Risk:</b> 457 clips come from only 221 unique app installations (UUIDs). Half of all <i>belly_pain</i> clips (8 out of 16) come from a single baby! "
            "If you split data randomly, the same baby's voice appears in both training and testing—making test scores look artificially high.<br/>"
            "<b>3. 8 kHz Bandwidth Ceiling (Nyquist Limit):</b> The cleaned WAV files store 8,000 samples per second (8 kHz). By the Nyquist rule, audio at 8 kHz can only capture "
            "frequencies up to half that rate—<b>4,000 Hz (4 kHz)</b>. High-frequency details above 4 kHz are permanently gone.",
            body_style,
        )
    )

    story.append(Paragraph("3. Honest Testing: UUID-Grouped 5-Fold Cross-Validation", h1_style))
    story.append(
        Paragraph(
            "To prevent 'cheating' by memorizing a baby's voice, we used <b>StratifiedGroupKFold</b> grouped strictly by <code>uuid</code> (saved in <code>artifacts/splits.csv</code>). "
            "Think of it like testing a doctor on <b>brand-new patients</b> they have never met: all recordings from Baby A stay together in either the study set or the exam set, never both. "
            "We repeated this across 5 folds so every single clip was evaluated as an unseen baby.",
            body_style,
        )
    )

    story.append(PageBreak())

    # --- PAGE 3: Audio Signal Conditioning ---
    story.append(Paragraph("4. Audio Signal Processing: Cleaning Sound Before AI Listens", h1_style))
    story.append(
        Paragraph(
            "Raw phone recordings vary wildly: 33 clips in the dataset were over 70% silence, 13 clips were whisper-quiet, and 76 clips clipped at maximum speaker volume. "
            "In <code>src/data/audio.py</code>, both training and live API uploads pass through the exact same deterministic cleaning steps:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>DC Offset Removal:</b> Subtracts the average signal value so the wave is centered cleanly at zero.<br/>"
            "• <b>Silence Edge Trimming &amp; Active 4.5s Cry Windowing:</b> Finds the loudest 4.5-second burst of actual crying so trailing pauses don't dilute the features.<br/>"
            "• <b>Soft Peak Limiting &amp; Two-Pass RMS Normalization:</b> Scales every clip to a uniform loudness (<code>target_rms = 0.08</code>) so the model cannot cheat by judging volume.<br/>"
            "• <b>Polyphase Resampling (8 kHz → 16 kHz):</b> Smoothly converts audio to 16,000 samples/sec required by pretrained neural audio models.",
            body_style,
        )
    )
    story.append(Image(str(fig3), width=6.9 * inch, height=3.65 * inch))
    story.append(Paragraph("Figure 3: Real dataset clip showing (A) raw 8 kHz wave, (B) normalized 4.5s active cry window at 16 kHz, and (C) its Mel spectrogram below 4 kHz.", caption_style))

    story.append(Paragraph("5. Feature Extraction: Classical vs. Pretrained Deep Audio Models", h1_style))
    story.append(
        Paragraph(
            "Computers cannot read raw sound waves directly without either hand-crafted audio math or a neural network that converts sound into a numeric summary (an <b>embedding</b>). We benchmarked three approaches:",
            body_style,
        )
    )
    story.append(
        styled_table(
            [
                ["Approach", "What It Measures", "Vector Size", "Why We Tested It"],
                ["Classical Acoustic\n(librosa)", "MFCCs, deltas, 40 Mel bands,\nspectral centroid/rolloff/flatness, ZCR", "170 numbers", "Fast traditional baseline\nwithout deep neural nets"],
                ["AST\n(MIT AudioSet ViT)", "Vision Transformer reading\n128-band Mel spectrograms", "1,536 numbers\n(mean + std)", "Pretrained on 2M+ general\naudio events (cries, speech, etc.)"],
                ["Wav2Vec2\n(Facebook Base)", "1D CNN + 12 Transformer layers\non raw 16 kHz waveforms", "1,536 numbers\n(mean + std)", "Strong vocal pitch & cadence\nfeatures; easy ONNX export"],
            ],
            [1.35 * inch, 2.2 * inch, 1.15 * inch, 2.2 * inch],
        )
    )

    story.append(PageBreak())

    # --- PAGE 4: Benchmark Results & What Metrics Mean ---
    story.append(Paragraph("6. Model Benchmark & Reading the Metrics Properly", h1_style))
    story.append(
        Paragraph(
            "When 84% of examples belong to one class, <b>Raw Accuracy is a trap</b>. Instead, we judge models with three honest metrics:<br/>"
            "• <b>Macro-F1:</b> Computes the F1 score (balance of precision and recall) for each class separately, then averages them equally—so <i>burping</i> counts just as much as <i>hungry</i>.<br/>"
            "• <b>Balanced Accuracy:</b> The average recall across all classes (random guessing on 4 classes = 0.25; on 5 classes = 0.20).<br/>"
            "• <b>Macro PR-AUC:</b> Measures how well probability scores rank true positives above false alarms across thresholds.",
            body_style,
        )
    )
    story.append(Image(str(fig4), width=6.9 * inch, height=2.5 * inch))
    story.append(Paragraph("Figure 4: Pretrained neural embeddings (AST & Wav2Vec2) consistently beat hand-crafted classical features across all task modes.", caption_style))

    story.append(Paragraph("7. Bias Audit & How We Fixed It on Your RTX 3050 GPU", h1_style))
    story.append(
        Paragraph(
            "After our first benchmark, we ran a strict bias audit (<code>src/eval/bias_audit.py</code>) and found <b>four concrete biases</b>: "
            "(1) models collapsed to predicting <b>Hungry 89%–92% of the time</b>; "
            "(2) the binary AST model correlated strongly with clip loudness (<code>r = +0.276</code>) and dropped 16.8% in accuracy on quiet clips; "
            "(3) binary AST favored male infants by <b>7.0 Macro-F1 points</b>; and "
            "(4) 4-class and 5-class models performed ~5.4 points higher on iPhones than Android phones.",
            body_style,
        )
    )
    story.append(
        callout(
            "<b>Four Technical Fixes Trained on Your RTX 3050 GPU:</b><br/>"
            "<b>1. Subgroup-Balanced Sampling:</b> Every GPU batch oversamples rare cry types and underrepresented (phone, gender) pairs.<br/>"
            "<b>2. Logit-Adjusted Cross-Entropy Loss:</b> Adds <code>0.85 * log(class_prior)</code> during training so the neural head learns fair, prior-free boundaries instead of defaulting to Hungry.<br/>"
            "<b>3. Domain-Adversarial Gradient Reversal (GRL):</b> Two side-branches try to guess <i>iPhone vs. Android</i> and <i>Boy vs. Girl</i> from the model's hidden layer—and a gradient reversal layer flips their feedback so the model actively <b>forgets</b> phone and gender shortcuts.<br/>"
            "<b>4. Pitch &amp; Codec Invariance Augmentation:</b> Randomly shifts pitch (±1.5 semitones), applies 3.1–3.9 kHz low-pass filters, and tilts frequency response on training folds only.",
            bg="#f0fdf4",
            border="#16a34a",
        )
    )

    story.append(PageBreak())

    # --- PAGE 5: Before vs After Charts & Confusion Matrices ---
    story.append(Paragraph("8. Before vs. After Debiasing Results", h1_style))
    story.append(Image(str(fig5), width=6.9 * inch, height=4.05 * inch))
    story.append(Paragraph("Figure 5: (A) Majority collapse fixed; (B) Loudness/silence correlation reduced near zero; (C) Binary gender gap dropped from 7.02 to 0.38 pts; (D) 5-class phone gap cut from 5.48 to 1.51 pts.", caption_style))

    story.append(Image(str(fig6), width=6.9 * inch, height=2.65 * inch))
    story.append(Paragraph("Figure 6: Out-of-fold confusion matrices for the debiased 4-class and 5-class models. Diagonal cells show correct unseen-baby predictions.", caption_style))

    story.append(PageBreak())

    # --- PAGE 6: ONNX Export, FastAPI, React App & Future Roadmap ---
    story.append(Paragraph("9. Production Serving: ONNX Runtime, FastAPI & React App", h1_style))
    story.append(
        Paragraph(
            "Once GPU training finished, we stripped away the adversarial training branches and exported the models into <b>ONNX (Open Neural Network Exchange)</b> format "
            "(<code>backbone_wav2vec2.onnx</code> + <code>classifier_binary.onnx</code>, <code>classifier_4class.onnx</code>, <code>classifier_5class.onnx</code>). "
            "ONNX lets the server run fast predictions without needing heavy training code, with verified output matching PyTorch within <code>2e-7</code>.",
            body_style,
        )
    )
    story.append(
        styled_table(
            [
                ["Component", "Key File(s)", "What It Does"],
                ["Backend API", "<code>api/app.py</code>", "Loads ONNX models, cleans uploaded audio, serves /health, /predict, /samples, and the React UI."],
                ["Client WAV Encoder", "<code>frontend/src/utils/<br/>wavEncoder.js</code>", "Converts phone mic recordings (.webm / .m4a) into 16 kHz mono WAV right inside the browser."],
                ["Responsive UI", "<code>frontend/src/App.jsx</code><br/>&amp; <code>App.css</code>", "Mobile-friendly single-column recorder + desktop 2-column dashboard with waveform &amp; warnings."],
                ["Automated Tests", "<code>tests/test_pipeline.py</code>", "Verifies zero baby-UUID leakage, deterministic audio cleaning, ONNX runtime, and API responses."],
            ],
            [1.35 * inch, 2.0 * inch, 3.55 * inch],
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("10. Honest Limitations & How to Make This Even Stronger", h1_style))
    story.append(
        Paragraph(
            "<b>Why aren't 4-Class and 5-Class Macro-F1 scores 80%+ yet?</b> No training trick or GPU can invent acoustic variety when a class only has <b>8 recordings (Burping)</b> "
            "or <b>16 recordings from 7 babies (Belly Pain)</b>. Removing bias fixed unfair shortcuts and boosted minority recall above zero, "
            "making the <b>Binary</b> (Hungry vs. Other, <code>0.8627 PR-AUC</code>) and <b>4-Class</b> models clean, honest baselines.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Recommended Next Steps to Level Up Accuracy:</b><br/>"
            "1. <b>Collect or merge more minority cry clips</b> (target at least 100+ distinct babies for Tired, Burping, and Belly Pain).<br/>"
            "2. <b>Record at 16 kHz+ natively</b> in future data collection so frequencies above 4 kHz are preserved.<br/>"
            "3. <b>Serve over HTTPS</b> (e.g., via reverse proxy or local SSL) if you want live browser microphone streaming directly over Wi-Fi on iOS/Android phones.",
            body_style,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        callout(
            "<b>Quick Command to Run the App Anytime:</b><br/>"
            "<code>.venv\\Scripts\\uvicorn.exe api.app:app --host 0.0.0.0 --port 8000</code><br/>"
            "Open <b>http://127.0.0.1:8000</b> on desktop, or <b>http://&lt;your-pc-ip&gt;:8000</b> on your mobile phone over the same Wi-Fi.",
            bg="#f8fafc",
            border="#475569",
        )
    )

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Successfully generated PDF guide -> {PDF_OUT}", flush=True)


if __name__ == "__main__":
    build_pdf()
