"""Extract active-window, codec-normalized Wav2Vec2 embeddings on CUDA GPU."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import librosa
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, lfilter
from transformers import AutoFeatureExtractor, AutoModel

from src.config import ARTIFACTS_DIR, PROJECT_ROOT, AudioConfig
from src.data.audio import condition_audio, normalize_rms_and_peak
from src.features.embeddings import resolve_backbone_source


def make_codec_pitch_variant(w: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Create a pitch + codec-filtered + spectral-tilted + noisy variant for invariance training."""
    aug = w.copy()
    if rng.random() < 0.75:
        n_steps = float(rng.uniform(-1.5, 1.5))
        aug = librosa.effects.pitch_shift(aug, sr=sr, n_steps=n_steps)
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


@torch.inference_mode()
def embed_waves_gpu(
    waves: list[np.ndarray],
    fe: Any,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    out: list[np.ndarray] = []
    for start in range(0, len(waves), batch_size):
        batch = [w.astype(np.float32, copy=False) for w in waves[start : start + batch_size]]
        inputs = fe(batch, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs["input_values"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            hidden = model(input_values=input_values).last_hidden_state
            mean_pool = hidden.mean(dim=1)
            var_pool = ((hidden - mean_pool.unsqueeze(1)) ** 2).mean(dim=1)
            std_pool = torch.sqrt(var_pool.clamp(min=1e-8))
            pooled = torch.cat([mean_pool, std_pool], dim=-1)
        out.append(pooled.float().cpu().numpy().astype(np.float32))
    return np.vstack(out)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting debiased embeddings on: {device}", flush=True)

    df = pd.read_csv(ARTIFACTS_DIR / "splits.csv")
    cfg = AudioConfig()
    rng = np.random.default_rng(42)

    clean_waves: list[np.ndarray] = []
    aug_waves: list[np.ndarray] = []
    aug_parent_idx: list[int] = []

    for idx, rel_p in enumerate(df["filepath"]):
        w = condition_audio(PROJECT_ROOT / rel_p, cfg=cfg, active_window_s=4.5).waveform_16k
        clean_waves.append(w)
        # Generate 3 codec/pitch/tilt variants per sample (filtered strictly by train fold during CV!)
        n_aug = 4 if df.loc[idx, "label_5class"] != "hungry" else 2
        for _ in range(n_aug):
            aug_waves.append(make_codec_pitch_variant(w, sr=16000, rng=rng))
            aug_parent_idx.append(int(idx))

    model_src = resolve_backbone_source("wav2vec2")
    fe = AutoFeatureExtractor.from_pretrained(model_src)
    model = AutoModel.from_pretrained(model_src, use_kernels=False).eval().to(device)

    print(f"Embedding {len(clean_waves)} clean + {len(aug_waves)} augmented clips on {device}...", flush=True)
    X_clean = embed_waves_gpu(clean_waves, fe, model, device, batch_size=16)
    X_aug = embed_waves_gpu(aug_waves, fe, model, device, batch_size=16)

    out_path = ARTIFACTS_DIR / "features" / "wav2vec2_debiased.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X_clean=X_clean,
        X_aug=X_aug,
        aug_parent_idx=np.array(aug_parent_idx, dtype=np.int64),
    )
    print(f"Saved {out_path}: clean={X_clean.shape}, aug={X_aug.shape}", flush=True)


if __name__ == "__main__":
    main()
