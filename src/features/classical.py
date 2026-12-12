"""Track B: Classical acoustic feature extractor (MFCC, spectral, ZCR, log-mel stats)."""

from __future__ import annotations

import librosa
import numpy as np


def extract_classical_features(waveform_8k: np.ndarray, sr: int = 8000) -> np.ndarray:
    """Extract fixed-length statistical summary of cry-relevant acoustic features at 8 kHz."""
    y = waveform_8k.astype(np.float32, copy=False)
    n_fft = 512
    hop_length = 160

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=n_fft, hop_length=hop_length)
    delta_mfcc = librosa.feature.delta(mfcc)
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40, n_fft=n_fft, hop_length=hop_length)
        + 1e-9
    )
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)

    blocks = [mfcc, delta_mfcc, mel, centroid, bandwidth, rolloff, flatness, zcr]
    feats = []
    for block in blocks:
        feats.append(np.mean(block, axis=1))
        feats.append(np.std(block, axis=1))

    # 2*(20 + 20 + 40 + 1 + 1 + 1 + 1 + 1) = 170 features
    return np.concatenate(feats, axis=0).astype(np.float32)
