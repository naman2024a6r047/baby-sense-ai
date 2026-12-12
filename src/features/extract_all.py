"""Extract and cache classical features and pretrained embeddings (plus minority augmentations)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, PROJECT_ROOT, AudioConfig
from src.data.audio import augment_waveform, condition_audio, resample_audio
from src.features.classical import extract_classical_features
from src.features.embeddings import BackboneKind, PretrainedAudioEmbedder


def extract_for_dataset(
    splits_path: Path,
    out_dir: Path,
    backbones: list[str],
    n_minority_aug: int = 3,
    seed: int = 42,
) -> None:
    """Compute and cache clean + fold-safe minority-augmented features for each feature set."""
    df = pd.read_csv(splits_path)
    cfg = AudioConfig()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Conditioning {len(df)} audio files...")
    waves_16k: list[np.ndarray] = []
    waves_8k: list[np.ndarray] = []
    for rel_path in df["filepath"]:
        cond = condition_audio(PROJECT_ROOT / rel_path, cfg=cfg)
        waves_16k.append(cond.waveform_16k)
        waves_8k.append(cond.waveform_8k)

    # Pre-generate deterministic minority augmentations per sample index (filtered per fold during training)
    rng = np.random.default_rng(seed)
    aug_indices: list[int] = []
    aug_waves_16k: list[np.ndarray] = []
    aug_waves_8k: list[np.ndarray] = []
    if n_minority_aug > 0:
        for idx, row in df.iterrows():
            if row["label_5class"] != "hungry":
                for _ in range(n_minority_aug):
                    w16 = augment_waveform(waves_16k[idx], sr=cfg.target_sample_rate, rng=rng)
                    w8 = resample_audio(w16, cfg.target_sample_rate, cfg.raw_sample_rate)
                    aug_indices.append(int(idx))
                    aug_waves_16k.append(w16)
                    aug_waves_8k.append(w8)
    print(f"Prepared {len(aug_indices)} minority augmented clips (from {sum(df['label_5class'] != 'hungry')} minority files).")

    if "classical" in backbones:
        print("Extracting classical acoustic features (8 kHz)...")
        x_clean = np.vstack([extract_classical_features(w, sr=cfg.raw_sample_rate) for w in waves_8k])
        x_aug = (
            np.vstack([extract_classical_features(w, sr=cfg.raw_sample_rate) for w in aug_waves_8k])
            if aug_waves_8k
            else np.empty((0, x_clean.shape[1]), dtype=np.float32)
        )
        np.savez_compressed(
            out_dir / "classical.npz",
            X_clean=x_clean,
            X_aug=x_aug,
            aug_parent_idx=np.array(aug_indices, dtype=np.int64),
        )
        print(f"Saved classical features: clean={x_clean.shape}, aug={x_aug.shape}")

    for bname in backbones:
        if bname == "classical":
            continue
        kind: BackboneKind = bname  # type: ignore[assignment]
        print(f"Loading pretrained backbone '{kind}'...")
        embedder = PretrainedAudioEmbedder(backbone=kind)
        x_clean = embedder.extract(waves_16k, batch_size=2)
        x_aug = (
            embedder.extract(aug_waves_16k, batch_size=2)
            if aug_waves_16k
            else np.empty((0, x_clean.shape[1]), dtype=np.float32)
        )
        np.savez_compressed(
            out_dir / f"{kind}.npz",
            X_clean=x_clean,
            X_aug=x_aug,
            aug_parent_idx=np.array(aug_indices, dtype=np.int64),
        )
        print(f"Saved {kind} embeddings: clean={x_clean.shape}, aug={x_aug.shape}")
        del embedder
        import gc
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache features/embeddings.")
    parser.add_argument("--splits", type=Path, default=ARTIFACTS_DIR / "splits.csv")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "features")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["classical", "ast", "wav2vec2"],
        choices=["classical", "ast", "wav2vec2"],
    )
    parser.add_argument("--n-minority-aug", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    extract_for_dataset(
        splits_path=args.splits,
        out_dir=args.out_dir,
        backbones=args.backbones,
        n_minority_aug=args.n_minority_aug,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
