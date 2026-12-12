"""GPU fine-tuning & debiasing pipeline for Baby Sense AI (RTX 3050 CUDA)."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import librosa
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, lfilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel

from src.config import ARTIFACTS_DIR, CLASSES_4, CLASSES_5, CLASSES_BINARY, PROJECT_ROOT, AudioConfig
from src.data.audio import condition_audio, normalize_rms_and_peak
from src.data.splits import verify_no_group_leakage
from src.eval.audit import run_confound_audit
from src.eval.bias_audit import subgroup_stats
from src.eval.metrics import compute_classification_metrics
from src.features.embeddings import resolve_backbone_source

TASK_SPEC: dict[str, tuple[str, tuple[str, ...]]] = {
    "binary": ("label_binary", CLASSES_BINARY),
    "4class": ("label_4class", CLASSES_4),
    "5class": ("label_5class", CLASSES_5),
}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fast_codec_augment(w: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Fast codec/device invariance + noise augmentation for GPU DataLoader."""
    aug = w.copy()
    if rng.random() < 0.8:
        cutoff = float(rng.uniform(3100.0, 3900.0))
        b, a = butter(4, cutoff / (0.5 * sr), btype="low")
        aug = lfilter(b, a, aug).astype(np.float32)
    if rng.random() < 0.6:
        alpha = float(rng.uniform(-0.2, 0.2))
        aug = np.append(aug[0:1], aug[1:] - alpha * aug[:-1]).astype(np.float32)
    if rng.random() < 0.7:
        sig_rms = float(np.sqrt(np.mean(aug**2))) + 1e-8
        snr_db = float(rng.uniform(20.0, 34.0))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        aug = aug + rng.normal(0.0, noise_rms, size=aug.shape).astype(np.float32)
    return normalize_rms_and_peak(aug, target_rms=0.08, max_peak=0.95)


class CryWaveformDataset(Dataset):
    """Dataset of conditioned 16 kHz waveforms with precomputed pitch variants + fast codec aug."""

    def __init__(
        self,
        waves: list[list[np.ndarray]],
        labels: np.ndarray,
        target_len: int = 72000,  # 4.5s at 16 kHz
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.waves = waves
        self.labels = labels
        self.target_len = target_len
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.waves)

    def _pad_or_crop(self, w: np.ndarray) -> np.ndarray:
        if w.shape[0] == self.target_len:
            return w
        if w.shape[0] > self.target_len:
            if self.augment:
                start = int(self.rng.integers(0, w.shape[0] - self.target_len + 1))
            else:
                start = (w.shape[0] - self.target_len) // 2
            return w[start : start + self.target_len]
        pad = self.target_len - w.shape[0]
        return np.pad(w, (0, pad), mode="constant")

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        variants = self.waves[idx]
        if self.augment and len(variants) > 1:
            w = variants[int(self.rng.integers(0, len(variants)))]
            w = fast_codec_augment(w, sr=16000, rng=self.rng)
        else:
            w = variants[0]
        w = self._pad_or_crop(w)
        # Per-clip zero-mean unit-variance standardization matching Wav2Vec2 feature_extractor
        mean = float(np.mean(w))
        std = float(np.std(w))
        w = (w - mean) / max(std, 1e-5)
        return torch.from_numpy(w.astype(np.float32)), int(self.labels[idx])


class AttentiveStatsPooling(nn.Module):
    """Learn frame attention weights and output concatenated weighted mean + std."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: (B, T, D)
        weights = torch.softmax(self.attn(hidden), dim=1)  # (B, T, 1)
        mean = torch.sum(hidden * weights, dim=1)
        var = torch.sum(((hidden - mean.unsqueeze(1)) ** 2) * weights, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1)


class DebiasedWav2Vec2Classifier(nn.Module):
    """End-to-end Wav2Vec2 encoder + attentive pooling + regularized classifier head."""

    def __init__(self, model_source: str, num_classes: int, unfreeze_top_layers: int = 3) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_source, use_kernels=False)
        # Freeze CNN feature extractor & lower transformer layers to prevent overfitting on 457 clips
        for param in self.backbone.parameters():
            param.requires_grad = False

        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layers"):
            layers = self.backbone.encoder.layers
            for layer in layers[-unfreeze_top_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        hidden_dim = int(self.backbone.config.hidden_size)
        self.pool = AttentiveStatsPooling(hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(0.35),
            nn.Linear(hidden_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_values=input_values)
        pooled = self.pool(outputs.last_hidden_state)
        return self.head(pooled)


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional label smoothing."""

    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        return torch.mean(((1.0 - pt) ** self.gamma) * ce)


def compute_subgroup_balanced_weights(df_train: pd.DataFrame, y_train: np.ndarray) -> np.ndarray:
    """Balance both class frequency AND (class, platform, gender) subgroups."""
    cls_counts = np.bincount(y_train, minlength=int(y_train.max()) + 1)
    # Inverse class frequency (stronger than sqrt to stop 83.6% hungry collapse)
    cls_weights = 1.0 / np.power(np.maximum(cls_counts[y_train], 1), 0.75)

    # Subgroup damping across (class, platform, gender) so iOS/Android & m/f get balanced gradient
    sub_keys = [
        f"{int(y)}|{p}|{g}"
        for y, p, g in zip(y_train, df_train["platform"].astype(str), df_train["gender"].astype(str))
    ]
    sub_counts = pd.Series(sub_keys).value_counts().to_dict()
    sub_weights = np.array([1.0 / np.sqrt(sub_counts[k]) for k in sub_keys], dtype=np.float64)

    weights = cls_weights * sub_weights
    weights = weights / np.mean(weights)
    return np.clip(weights, 0.15, 8.0)


def fit_logit_prior_debiasing(
    oof_logits: np.ndarray,
    y_true: np.ndarray,
    num_classes: int,
) -> tuple[float, np.ndarray]:
    """Find temperature + class prior exponent tau maximizing Macro-F1 without majority collapse."""
    # Logit adjustment: z_adj = z / T - tau * log(prior_c)
    counts = np.bincount(y_true, minlength=num_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / float(len(y_true))
    log_priors = np.log(priors)

    best_score = -1.0
    best_tau = 0.0
    best_temp = 1.0

    for temp in (0.8, 1.0, 1.25, 1.5):
        for tau in np.linspace(0.0, 1.2, 25):
            adj = (oof_logits / temp) - (tau * log_priors)
            probs = torch.softmax(torch.from_numpy(adj), dim=-1).numpy()
            preds = np.argmax(probs, axis=1)
            # Jointly reward Macro-F1 and Balanced Accuracy while penalizing collapsing to 1 class
            from sklearn.metrics import balanced_accuracy_score, f1_score

            mf1 = float(f1_score(y_true, preds, labels=list(range(num_classes)), average="macro", zero_division=0))
            bacc = float(balanced_accuracy_score(y_true, preds))
            score = 0.6 * mf1 + 0.4 * bacc
            if score > best_score:
                best_score = score
                best_tau = float(round(tau, 4))
                best_temp = float(temp)

    bias_vec = -(best_tau * log_priors)
    return best_temp, bias_vec.astype(np.float32)


def train_fold(
    wave_variants: list[list[np.ndarray]],
    df: pd.DataFrame,
    y_all: np.ndarray,
    fold: int | None,
    num_classes: int,
    model_source: str,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 16,
    seed: int = 42,
    return_state: bool = False,
) -> tuple[np.ndarray | None, dict[str, torch.Tensor] | None]:
    """Fine-tune one CV fold (or full dataset if fold is None) on GPU."""
    if fold is None:
        train_mask = np.ones(len(df), dtype=bool)
        val_mask = np.zeros(len(df), dtype=bool)
    else:
        val_mask = (df["fold"] == fold).to_numpy()
        train_mask = ~val_mask

    train_waves = [wave_variants[i] for i in np.flatnonzero(train_mask)]
    y_train = y_all[train_mask]
    df_train = df.loc[train_mask].reset_index(drop=True)

    sample_weights = compute_subgroup_balanced_weights(df_train, y_train)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=max(len(train_waves), 384),
        replacement=True,
    )

    fold_seed = seed if fold is None else seed + fold
    train_ds = CryWaveformDataset(train_waves, y_train, augment=True, seed=fold_seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)

    val_loader = None
    if val_mask.any():
        val_waves = [[wave_variants[i][0]] for i in np.flatnonzero(val_mask)]
        y_val = y_all[val_mask]
        val_ds = CryWaveformDataset(val_waves, y_val, augment=False, seed=fold_seed)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DebiasedWav2Vec2Classifier(model_source, num_classes=num_classes, unfreeze_top_layers=3).to(device)
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.pool.parameters()) + list(model.head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3e-5, "weight_decay": 1e-2},
            {"params": head_params, "lr": 5e-4, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = FocalLoss(gamma=1.5, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_score = -1.0
    best_val_logits = np.zeros((int(val_mask.sum()), num_classes), dtype=np.float32) if val_mask.any() else None
    best_state: dict[str, torch.Tensor] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        if val_loader is not None:
            model.eval()
            val_logits_list: list[np.ndarray] = []
            with torch.inference_mode():
                for xb, _ in val_loader:
                    xb = xb.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits = model(xb)
                    val_logits_list.append(logits.float().cpu().numpy())
            val_logits = np.vstack(val_logits_list)
            val_preds = np.argmax(val_logits, axis=1)

            from sklearn.metrics import balanced_accuracy_score, f1_score

            mf1 = float(f1_score(y_val, val_preds, labels=list(range(num_classes)), average="macro", zero_division=0))
            bacc = float(balanced_accuracy_score(y_val, val_preds))
            score = 0.5 * mf1 + 0.5 * bacc
            if score >= best_val_score:
                best_val_score = score
                best_val_logits = val_logits.astype(np.float32)

    final_state: dict[str, torch.Tensor] | None = None
    if return_state:
        model.cpu()
        final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    del model, optimizer, scaler, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return best_val_logits, final_state


class ExportableDebiasedClassifier(nn.Module):
    """Includes learned temperature & logit-bias adjustment inside the ONNX graph."""

    def __init__(self, core: DebiasedWav2Vec2Classifier, temperature: float, logit_bias: np.ndarray) -> None:
        super().__init__()
        self.core = core
        self.temperature = float(temperature)
        self.register_buffer("logit_bias", torch.from_numpy(logit_bias.astype(np.float32)))

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.core(input_values)
        adj_logits = (logits / self.temperature) + self.logit_bias.unsqueeze(0)
        probs = torch.softmax(adj_logits, dim=-1)
        pred_label = torch.argmax(probs, dim=-1)
        return pred_label, probs


def export_end_to_end_onnx(
    model_source: str,
    state_dict: dict[str, torch.Tensor],
    num_classes: int,
    temperature: float,
    logit_bias: np.ndarray,
    onnx_path: Path,
) -> float:
    """Export fine-tuned Wav2Vec2 + debiased classifier to a single ONNX file and verify parity."""
    core = DebiasedWav2Vec2Classifier(model_source, num_classes=num_classes, unfreeze_top_layers=3)
    core.load_state_dict(state_dict)
    core.eval()

    wrapper = ExportableDebiasedClassifier(core, temperature=temperature, logit_bias=logit_bias).eval()
    dummy = torch.randn(1, 72000, dtype=torch.float32)

    with torch.inference_mode():
        _, pt_probs = wrapper(dummy)
        pt_probs_np = pt_probs.numpy().astype(np.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["input_values"],
        output_names=["label", "probabilities"],
        dynamic_axes={"input_values": {0: "batch", 1: "time"}, "label": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    _, ort_probs = sess.run(["label", "probabilities"], {"input_values": dummy.numpy()})
    max_diff = float(np.max(np.abs(pt_probs_np - ort_probs)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed for {onnx_path}: {max_diff}")
    return max_diff


def run_gpu_debiased_training(epochs: int = 12, batch_size: int = 16, seed: int = 42) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    df = pd.read_csv(ARTIFACTS_DIR / "splits.csv")
    verify_no_group_leakage(df)
    cfg = AudioConfig()
    model_source = resolve_backbone_source("wav2vec2")

    print("Conditioning all 457 audio clips with active-cry windowing & pitch variants...", flush=True)
    rng_aug = np.random.default_rng(seed)
    wave_variants: list[list[np.ndarray]] = []
    for rel_p in df["filepath"]:
        w = condition_audio(PROJECT_ROOT / rel_p, cfg=cfg, active_window_s=4.5).waveform_16k
        v1 = librosa.effects.pitch_shift(w, sr=16000, n_steps=float(rng_aug.uniform(-1.5, -0.5)))
        v2 = librosa.effects.pitch_shift(w, sr=16000, n_steps=float(rng_aug.uniform(0.5, 1.5)))
        wave_variants.append([w, v1.astype(np.float32), v2.astype(np.float32)])

    onnx_dir = ARTIFACTS_DIR / "onnx"
    ckpt_dir = ARTIFACTS_DIR / "models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    bias_after_report: dict[str, Any] = {}
    export_meta: dict[str, Any] = {"classifiers": {}, "backbones": {}, "mode": "end_to_end_debiased_gpu"}

    for task in ("binary", "4class", "5class"):
        label_col, class_names = TASK_SPEC[task]
        lmap = {c: i for i, c in enumerate(class_names)}
        y_all = df[label_col].map(lmap).to_numpy(dtype=np.int64)
        num_classes = len(class_names)

        print(f"\n=== GPU Debiased 5-Fold CV: {task} ({num_classes} classes) ===", flush=True)
        oof_logits = np.zeros((len(df), num_classes), dtype=np.float32)

        for fold in sorted(df["fold"].unique()):
            val_mask = (df["fold"] == fold).to_numpy()
            val_logits, _ = train_fold(
                wave_variants=wave_variants,
                df=df,
                y_all=y_all,
                fold=int(fold),
                num_classes=num_classes,
                model_source=model_source,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
            )
            assert val_logits is not None
            oof_logits[val_mask] = val_logits
            print(f"  Fold {fold} complete.", flush=True)

        temp, bias_vec = fit_logit_prior_debiasing(oof_logits, y_all, num_classes)
        # Leak-free Leave-One-Fold-Out OOF evaluation for (temp, bias_vec)
        oof_probs = np.zeros_like(oof_logits)
        for fold in sorted(df["fold"].unique()):
            val_mask = (df["fold"] == fold).to_numpy()
            other_mask = ~val_mask
            f_temp, f_bias = fit_logit_prior_debiasing(oof_logits[other_mask], y_all[other_mask], num_classes)
            f_adj = (oof_logits[val_mask] / f_temp) + f_bias
            oof_probs[val_mask] = torch.softmax(torch.from_numpy(f_adj), dim=-1).numpy().astype(np.float32)
        oof_preds = np.argmax(oof_probs, axis=1).astype(np.int64)

        metrics = compute_classification_metrics(y_all, oof_preds, oof_probs, class_names)
        audit = run_confound_audit(df, y_all, oof_preds, oof_probs, class_names)
        hungry_idx = class_names.index("hungry")
        p_hungry = oof_probs[:, hungry_idx]

        bias_after_report[task] = {
            "model": "debiased_wav2vec2_gpu (top3_finetune + attn_pool + focal + subgroup_sampler + logit_debias)",
            "temperature": temp,
            "logit_bias": [round(float(x), 4) for x in bias_vec],
            "metrics": metrics,
            "true_counts": {c: int(np.sum(y_all == i)) for i, c in enumerate(class_names)},
            "pred_counts": {c: int(np.sum(oof_preds == i)) for i, c in enumerate(class_names)},
            "per_class_recall": {c: metrics["per_class"][c]["recall"] for c in class_names},
            "platform": subgroup_stats(df, "platform", y_all, oof_preds, class_names),
            "gender": subgroup_stats(df, "gender", y_all, oof_preds, class_names),
            "age": subgroup_stats(df, "age", y_all, oof_preds, class_names),
            "artifact_corr_with_p_hungry": {
                "raw_rms": round(float(np.corrcoef(p_hungry, df["rms"].to_numpy())[0, 1]), 4),
                "silence_pct": round(float(np.corrcoef(p_hungry, df["silence_pct"].to_numpy())[0, 1]), 4),
            },
            "audit": audit,
        }
        print(
            f"  [{task}] Macro-F1={metrics['macro_f1']} | BalAcc={metrics['balanced_accuracy']} | "
            f"PR-AUC={metrics['macro_pr_auc']} | PredCounts={bias_after_report[task]['pred_counts']}",
            flush=True,
        )

        # Train final production checkpoint on full cleaned dataset with calibrated (temp, bias_vec)
        _, final_state = train_fold(
            wave_variants=wave_variants,
            df=df,
            y_all=y_all,
            fold=None,
            num_classes=num_classes,
            model_source=model_source,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            return_state=True,
        )
        assert final_state is not None

        pt_path = ckpt_dir / f"debiased_{task}.pt"
        torch.save(
            {
                "state_dict": final_state,
                "class_names": list(class_names),
                "temperature": temp,
                "logit_bias": bias_vec.tolist(),
                "cv_metrics": metrics,
            },
            pt_path,
        )

        onnx_path = onnx_dir / f"end2end_{task}.onnx"
        max_diff = export_end_to_end_onnx(
            model_source=model_source,
            state_dict=final_state,
            num_classes=num_classes,
            temperature=temp,
            logit_bias=bias_vec,
            onnx_path=onnx_path,
        )
        export_meta["classifiers"][task] = {
            "task": task,
            "kind": "end2end_onnx",
            "model_name": "debiased_wav2vec2_attn",
            "feature_set": "raw_waveform_16k",
            "class_names": list(class_names),
            "tuned_threshold": 0.5,
            "onnx_file": onnx_path.name,
            "max_prob_abs_diff": round(max_diff, 7),
        }
        print(f"  Exported {onnx_path.name} (max_diff={max_diff:.2e})", flush=True)

    (ARTIFACTS_DIR / "bias_audit_after.json").write_text(json.dumps(bias_after_report, indent=2), encoding="utf-8")
    (onnx_dir / "export_metadata.json").write_text(json.dumps(export_meta, indent=2), encoding="utf-8")
    print("\nSaved bias_audit_after.json and updated export_metadata.json!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Debiased GPU fine-tuning for Baby Sense AI.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_gpu_debiased_training(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
