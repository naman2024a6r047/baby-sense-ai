"""Train domain-adversarial, logit-adjusted debiased cry classifiers on GPU and export to ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.autograd import Function
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.config import ARTIFACTS_DIR, CLASSES_4, CLASSES_5, CLASSES_BINARY
from src.data.splits import verify_no_group_leakage
from src.eval.audit import run_confound_audit
from src.eval.bias_audit import subgroup_stats
from src.eval.metrics import compute_classification_metrics

TASK_SPEC: dict[str, tuple[str, tuple[str, ...]]] = {
    "binary": ("label_binary", CLASSES_BINARY),
    "4class": ("label_4class", CLASSES_4),
    "5class": ("label_5class", CLASSES_5),
}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class DebiasedAdversarialMLP(nn.Module):
    """Feature scaler + debiased bottleneck + cry head + adversarial platform/gender heads."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        mean: np.ndarray,
        scale: np.ndarray,
    ) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.from_numpy(mean.astype(np.float32)))
        self.register_buffer("feat_scale", torch.from_numpy(np.maximum(scale, 1e-5).astype(np.float32)))

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.cry_head = nn.Linear(128, num_classes)
        self.platform_head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 2))
        self.gender_head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 2))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feat_mean) / self.feat_scale
        return self.encoder(x_norm)

    def forward(
        self,
        x: torch.Tensor,
        adv_lambda: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        cry_logits = self.cry_head(h)
        h_rev = grad_reverse(h, adv_lambda)
        plat_logits = self.platform_head(h_rev)
        gen_logits = self.gender_head(h_rev)
        return cry_logits, plat_logits, gen_logits


class ExportableCryClassifier(nn.Module):
    """Inference-only ONNX wrapper stripping adversarial heads and applying calibrated bias."""

    def __init__(
        self,
        core: DebiasedAdversarialMLP,
        temperature: float,
        logit_bias: np.ndarray,
    ) -> None:
        super().__init__()
        self.feat_mean = core.feat_mean
        self.feat_scale = core.feat_scale
        self.encoder = core.encoder
        self.cry_head = core.cry_head
        self.temperature = float(temperature)
        self.register_buffer("logit_bias", torch.from_numpy(logit_bias.astype(np.float32)))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = (features - self.feat_mean) / self.feat_scale
        h = self.encoder(x_norm)
        logits = self.cry_head(h)
        adj = (logits / self.temperature) + self.logit_bias.unsqueeze(0)
        probs = torch.softmax(adj, dim=-1)
        labels = torch.argmax(probs, dim=-1)
        return labels, probs


def build_subgroup_weights(
    y: np.ndarray,
    plat: np.ndarray,
    gen: np.ndarray,
) -> np.ndarray:
    """Jointly balance cry class, platform (iOS/Android), and gender (m/f)."""
    n_classes = int(y.max()) + 1
    cls_counts = np.bincount(y, minlength=n_classes)
    cls_w = 1.0 / np.power(np.maximum(cls_counts[y], 1), 0.75)

    keys = [f"{int(yi)}|{int(pi)}|{int(gi)}" for yi, pi, gi in zip(y, plat, gen)]
    counts = pd.Series(keys).value_counts().to_dict()
    sub_w = np.array([1.0 / np.sqrt(counts[k]) for k in keys], dtype=np.float64)
    w = cls_w * sub_w
    w = w / np.mean(w)
    return np.clip(w, 0.2, 8.0)


def fit_fairness_calibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    plat: np.ndarray,
    gen: np.ndarray,
    num_classes: int,
) -> tuple[float, np.ndarray]:
    """Tune (temperature, prior_tau) for Macro-F1 + Balanced Acc + Subgroup Parity."""
    counts = np.bincount(y_true, minlength=num_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / float(len(y_true))
    log_priors = np.log(priors)
    labels = list(range(num_classes))

    best_score = -1e9
    best_temp = 1.0
    best_tau = 0.0

    for temp in (0.8, 1.0, 1.25, 1.5):
        for tau in np.linspace(-0.5, 0.8, 27):
            adj = (logits / temp) - (tau * log_priors)
            preds = np.argmax(adj, axis=1)

            mf1 = float(f1_score(y_true, preds, labels=labels, average="macro", zero_division=0))
            bacc = float(balanced_accuracy_score(y_true, preds))

            # Penalize platform gap and gender gap + majority collapse
            bacc_ios = float(balanced_accuracy_score(y_true[plat == 1], preds[plat == 1]))
            bacc_and = float(balanced_accuracy_score(y_true[plat == 0], preds[plat == 0]))
            bacc_f = float(balanced_accuracy_score(y_true[gen == 0], preds[gen == 0]))
            bacc_m = float(balanced_accuracy_score(y_true[gen == 1], preds[gen == 1]))
            plat_gap = abs(bacc_ios - bacc_and)
            gen_gap = abs(bacc_f - bacc_m)

            hungry_idx = 0 if num_classes > 2 else 1
            hungry_pred_share = float(np.mean(preds == hungry_idx))
            collapse_penalty = max(0.0, hungry_pred_share - 0.84) * 1.5

            # Prevent tiny minority classes (e.g. burping=1.8%) from exploding to 20%+ of predictions
            pred_shares = np.bincount(preds, minlength=num_classes).astype(np.float64) / float(len(preds))
            overpred_penalty = float(np.sum(np.maximum(0.0, pred_shares - np.maximum(0.08, 3.0 * priors)))) * 1.2

            score = (
                (0.55 * mf1)
                + (0.45 * bacc)
                - (0.20 * plat_gap)
                - (0.15 * gen_gap)
                - collapse_penalty
                - overpred_penalty
            )
            if score > best_score:
                best_score = score
                best_temp = float(temp)
                best_tau = float(tau)

    bias_vec = -(best_tau * log_priors)
    return best_temp, bias_vec.astype(np.float32)


def train_one_split(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    plat_tr: np.ndarray,
    gen_tr: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    num_classes: int,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
    adv_weight: float = 0.25,
    tau_train: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray | None, DebiasedAdversarialMLP]:
    set_seed(seed)
    mean = np.mean(X_tr, axis=0)
    scale = np.std(X_tr, axis=0)

    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / float(len(y_tr))
    log_priors_t = torch.from_numpy((tau_train * np.log(priors)).astype(np.float32)).to(device)

    sw = build_subgroup_weights(y_tr, plat_tr, gen_tr)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sw).double(),
        num_samples=max(len(X_tr), 512),
        replacement=True,
    )

    ds_tr = TensorDataset(
        torch.from_numpy(X_tr.astype(np.float32)),
        torch.from_numpy(y_tr.astype(np.int64)),
        torch.from_numpy(plat_tr.astype(np.int64)),
        torch.from_numpy(gen_tr.astype(np.int64)),
    )
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, sampler=sampler)

    model = DebiasedAdversarialMLP(X_tr.shape[1], num_classes, mean=mean, scale=scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_logits: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        # Smoothly ramp GRL strength from 0 -> 1
        p = float(epoch) / float(epochs)
        adv_lambda = float(2.0 / (1.0 + np.exp(-6.0 * p)) - 1.0)

        for xb, yb, pb, gb in loader_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            pb = pb.to(device)
            gb = gb.to(device)

            optimizer.zero_grad(set_to_none=True)
            cry_logits, plat_logits, gen_logits = model(xb, adv_lambda=adv_lambda)

            # Logit-adjusted cross-entropy removes majority class bias in cry_head
            loss_cry = F.cross_entropy(cry_logits + log_priors_t.unsqueeze(0), yb, label_smoothing=0.05)
            loss_plat = F.cross_entropy(plat_logits, pb)
            loss_gen = F.cross_entropy(gen_logits, gb)
            loss = loss_cry + adv_weight * (loss_plat + loss_gen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if X_val is not None and y_val is not None and epoch >= 10:
            model.eval()
            with torch.inference_mode():
                xv = torch.from_numpy(X_val.astype(np.float32)).to(device)
                v_logits, _, _ = model(xv, adv_lambda=0.0)
                v_np = v_logits.cpu().numpy().astype(np.float32)
            v_preds = np.argmax(v_np, axis=1)
            mf1 = float(f1_score(y_val, v_preds, labels=list(range(num_classes)), average="macro", zero_division=0))
            bacc = float(balanced_accuracy_score(y_val, v_preds))
            score = 0.5 * mf1 + 0.5 * bacc
            if score >= best_score:
                best_score = score
                best_logits = v_np
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()
    return best_logits, model


def export_onnx_classifier(
    model: DebiasedAdversarialMLP,
    temperature: float,
    logit_bias: np.ndarray,
    in_dim: int,
    onnx_path: Path,
) -> float:
    wrapper = ExportableCryClassifier(model, temperature=temperature, logit_bias=logit_bias).eval()
    rng = np.random.default_rng(99)
    dummy = torch.from_numpy(rng.normal(0.0, 1.0, size=(8, in_dim)).astype(np.float32))
    with torch.inference_mode():
        _, pt_probs = wrapper(dummy)
        pt_np = pt_probs.numpy().astype(np.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["features"],
        output_names=["label", "probabilities"],
        dynamic_axes={"features": {0: "batch"}, "label": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    _, ort_probs = sess.run(["label", "probabilities"], {"features": dummy.numpy()})
    max_diff = float(np.max(np.abs(pt_np - ort_probs)))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity error for {onnx_path}: {max_diff}")
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Train debiased adversarial models on GPU.")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--adv-weight", type=float, default=0.35)
    parser.add_argument("--tau-train", type=float, default=0.85)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training debiased adversarial models on: {device}", flush=True)

    df = pd.read_csv(ARTIFACTS_DIR / "splits.csv")
    verify_no_group_leakage(df)
    npz = np.load(ARTIFACTS_DIR / "features" / "wav2vec2_debiased.npz")
    X_clean = npz["X_clean"]
    X_aug = npz["X_aug"]
    aug_parent = npz["aug_parent_idx"]

    plat_all = (df["platform"] == "iOS").to_numpy(dtype=np.int64)
    gen_all = (df["gender"] == "m").to_numpy(dtype=np.int64)

    onnx_dir = ARTIFACTS_DIR / "onnx"
    ckpt_dir = ARTIFACTS_DIR / "models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta_path = onnx_dir / "export_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"classifiers": {}, "backbones": {}}

    bias_after: dict[str, Any] = {}

    for task in ("binary", "4class", "5class"):
        label_col, class_names = TASK_SPEC[task]
        lmap = {c: i for i, c in enumerate(class_names)}
        y_all = df[label_col].map(lmap).to_numpy(dtype=np.int64)
        num_classes = len(class_names)

        oof_logits = np.zeros((len(df), num_classes), dtype=np.float32)
        for fold in sorted(df["fold"].unique()):
            val_mask = (df["fold"] == fold).to_numpy()
            train_mask = ~val_mask
            train_idx = np.flatnonzero(train_mask)

            amask = np.isin(aug_parent, train_idx)
            p_idx = aug_parent[amask]

            X_tr = np.vstack([X_clean[train_mask], X_aug[amask]]) if amask.any() else X_clean[train_mask]
            y_tr = np.concatenate([y_all[train_mask], y_all[p_idx]]) if amask.any() else y_all[train_mask]
            pl_tr = np.concatenate([plat_all[train_mask], plat_all[p_idx]]) if amask.any() else plat_all[train_mask]
            ge_tr = np.concatenate([gen_all[train_mask], gen_all[p_idx]]) if amask.any() else gen_all[train_mask]

            v_logits, _ = train_one_split(
                X_tr=X_tr,
                y_tr=y_tr,
                plat_tr=pl_tr,
                gen_tr=ge_tr,
                X_val=X_clean[val_mask],
                y_val=y_all[val_mask],
                num_classes=num_classes,
                device=device,
                epochs=args.epochs,
                adv_weight=args.adv_weight,
                tau_train=args.tau_train,
                seed=42 + int(fold),
            )
            assert v_logits is not None
            oof_logits[val_mask] = v_logits

        # Leak-free LOFO calibration
        oof_probs = np.zeros_like(oof_logits)
        for fold in sorted(df["fold"].unique()):
            val_mask = (df["fold"] == fold).to_numpy()
            other_mask = ~val_mask
            f_temp, f_bias = fit_fairness_calibration(
                oof_logits[other_mask],
                y_all[other_mask],
                plat_all[other_mask],
                gen_all[other_mask],
                num_classes,
            )
            adj = (oof_logits[val_mask] / f_temp) + f_bias
            oof_probs[val_mask] = torch.softmax(torch.from_numpy(adj), dim=-1).numpy().astype(np.float32)

        oof_preds = np.argmax(oof_probs, axis=1).astype(np.int64)
        metrics = compute_classification_metrics(y_all, oof_preds, oof_probs, class_names)
        audit = run_confound_audit(df, y_all, oof_preds, oof_probs, class_names)
        hungry_idx = class_names.index("hungry")
        p_hungry = oof_probs[:, hungry_idx]

        bias_after[task] = {
            "model": "debiased_adv_wav2vec2_mlp (active_window + codec_aug + GRL_platform_gender + logit_adj)",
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
            f"[{task}] Macro-F1={metrics['macro_f1']} | BalAcc={metrics['balanced_accuracy']} | "
            f"PR-AUC={metrics['macro_pr_auc']} | Pred={bias_after[task]['pred_counts']}",
            flush=True,
        )

        # Fit final production head on all cleaned + augmented data + global LOFO-averaged calibration
        global_temp, global_bias = fit_fairness_calibration(oof_logits, y_all, plat_all, gen_all, num_classes)
        X_full = np.vstack([X_clean, X_aug])
        y_full = np.concatenate([y_all, y_all[aug_parent]])
        pl_full = np.concatenate([plat_all, plat_all[aug_parent]])
        ge_full = np.concatenate([gen_all, gen_all[aug_parent]])

        _, final_model = train_one_split(
            X_tr=X_full,
            y_tr=y_full,
            plat_tr=pl_full,
            gen_tr=ge_full,
            X_val=None,
            y_val=None,
            num_classes=num_classes,
            device=device,
            epochs=args.epochs,
            adv_weight=args.adv_weight,
            tau_train=args.tau_train,
            seed=42,
        )

        onnx_path = onnx_dir / f"classifier_{task}.onnx"
        max_diff = export_onnx_classifier(
            model=final_model,
            temperature=global_temp,
            logit_bias=global_bias,
            in_dim=X_clean.shape[1],
            onnx_path=onnx_path,
        )
        torch.save(
            {
                "state_dict": final_model.state_dict(),
                "class_names": list(class_names),
                "temperature": global_temp,
                "logit_bias": global_bias.tolist(),
                "cv_metrics": metrics,
            },
            ckpt_dir / f"debiased_{task}.pt",
        )

        meta["classifiers"][task] = {
            "task": task,
            "model_name": "debiased_adv_mlp",
            "feature_set": "wav2vec2",
            "class_names": list(class_names),
            "tuned_threshold": 0.5,
            "feature_dim": int(X_clean.shape[1]),
            "onnx_file": onnx_path.name,
            "max_prob_abs_diff": round(max_diff, 7),
        }
        print(f"  Exported {onnx_path.name} (max_diff={max_diff:.2e})", flush=True)

    meta.setdefault("backbones", {})
    meta["backbones"] = {k: v for k, v in meta["backbones"].items() if k == "wav2vec2"}
    meta["mode"] = "debiased_adversarial_gpu"
    (ARTIFACTS_DIR / "bias_audit_after.json").write_text(json.dumps(bias_after, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nSaved bias_audit_after.json and updated export_metadata.json!", flush=True)


if __name__ == "__main__":
    main()
