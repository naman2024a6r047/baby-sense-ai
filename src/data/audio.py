"""Deterministic audio loading, active-cry windowing, codec-invariant augmentation."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly

from src.config import AudioConfig


@dataclass(frozen=True)
class ConditionedAudio:
    """Processed audio waveform plus signal quality diagnostics."""

    waveform_16k: np.ndarray
    waveform_8k: np.ndarray
    sample_rate_16k: int
    raw_duration_s: float
    active_duration_s: float
    raw_rms: float
    silence_pct: float
    clipped_samples: int
    warnings: tuple[str, ...]


def load_audio_bytes_or_path(source: Path | bytes) -> tuple[np.ndarray, int]:
    """Load audio from a file path or raw bytes into mono float32 waveform."""
    if isinstance(source, (bytes, bytearray)):
        data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=False)
    else:
        data, sr = sf.read(str(source), dtype="float32", always_2d=False)

    waveform = np.asarray(data, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1, dtype=np.float32)
    return waveform, int(sr)


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resample audio from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return waveform.astype(np.float32, copy=False)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(waveform, up, down).astype(np.float32)


def trim_silence_edges(
    waveform: np.ndarray,
    sr: int,
    cfg: AudioConfig,
) -> tuple[np.ndarray, float]:
    """Trim leading and trailing low-energy frames; return (trimmed, silence_pct)."""
    if waveform.size == 0:
        return waveform, 100.0

    win = max(1, int(cfg.silence_frame_ms * sr / 1000))
    n_wins = waveform.size // win
    if n_wins == 0:
        return waveform, 0.0

    frames = waveform[: n_wins * win].reshape(n_wins, win)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    active_mask = frame_rms >= cfg.silence_rms_threshold
    silence_pct = float(np.mean(~active_mask) * 100.0)

    active_indices = np.flatnonzero(active_mask)
    if active_indices.size == 0:
        return waveform, silence_pct

    start_idx = max(0, int(active_indices[0]) * win)
    end_idx = min(waveform.size, int(active_indices[-1] + 1) * win)
    trimmed = waveform[start_idx:end_idx]

    if trimmed.size < int(cfg.min_active_seconds * sr):
        return waveform, silence_pct
    return trimmed, silence_pct


def extract_highest_energy_window(
    waveform: np.ndarray,
    sr: int,
    window_seconds: float = 4.5,
) -> np.ndarray:
    """Select the most active contiguous cry window to minimize silence-ratio leakage."""
    win_len = int(window_seconds * sr)
    if waveform.size <= win_len or win_len <= 0:
        return waveform

    hop = max(1, int(0.1 * sr))
    energy = waveform.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    starts = np.arange(0, waveform.size - win_len + 1, hop)
    win_energies = csum[starts + win_len] - csum[starts]
    best_start = int(starts[int(np.argmax(win_energies))])
    return waveform[best_start : best_start + win_len]


def normalize_rms_and_peak(
    waveform: np.ndarray,
    target_rms: float = 0.08,
    max_peak: float = 0.95,
) -> np.ndarray:
    """Standardize loudness and apply soft limiting so device volume cannot leak."""
    cur_rms = float(np.sqrt(np.mean(waveform**2))) if waveform.size else 0.0
    if cur_rms > 1e-6:
        norm = waveform * (target_rms / cur_rms)
    else:
        norm = waveform.copy()

    # Soft compress extreme transients so clipped devices don't stand out
    norm = np.tanh(norm / max_peak) * max_peak
    # Second-pass exact RMS match after soft compression
    cur_rms_2 = float(np.sqrt(np.mean(norm**2))) if norm.size else 0.0
    if cur_rms_2 > 1e-6:
        norm = norm * (target_rms / cur_rms_2)

    peak = float(np.max(np.abs(norm))) if norm.size else 0.0
    if peak > max_peak:
        norm = norm * (max_peak / peak)
    return norm.astype(np.float32)


def condition_audio(
    source: Path | bytes,
    cfg: AudioConfig | None = None,
    active_window_s: float = 4.5,
) -> ConditionedAudio:
    """Apply DC removal, silence trimming, active-cry windowing, RMS norm, and resampling."""
    audio_cfg = cfg or AudioConfig()
    raw_wave, orig_sr = load_audio_bytes_or_path(source)
    if raw_wave.size == 0:
        raise ValueError("Empty audio input.")

    raw_duration_s = float(raw_wave.size) / float(orig_sr)
    clipped_samples = int(np.sum(np.abs(raw_wave) >= 0.999))

    centered = raw_wave - np.mean(raw_wave, dtype=np.float32)
    raw_rms = float(np.sqrt(np.mean(centered**2)))

    trimmed, silence_pct = trim_silence_edges(centered, orig_sr, audio_cfg)
    max_samples = int(audio_cfg.max_duration_seconds * orig_sr)
    if trimmed.size > max_samples:
        trimmed = trimmed[:max_samples]

    active_clip = extract_highest_energy_window(trimmed, orig_sr, window_seconds=active_window_s)
    normalized = normalize_rms_and_peak(
        active_clip,
        target_rms=audio_cfg.target_rms,
        max_peak=audio_cfg.max_peak,
    )

    wave_8k = resample_audio(normalized, orig_sr, audio_cfg.raw_sample_rate)
    wave_16k = resample_audio(normalized, orig_sr, audio_cfg.target_sample_rate)

    warnings: list[str] = []
    if raw_rms < audio_cfg.low_volume_rms_warn:
        warnings.append("low_volume")
    if silence_pct > audio_cfg.high_silence_pct_warn:
        warnings.append("high_silence")
    if clipped_samples > 0:
        warnings.append("input_clipping")

    return ConditionedAudio(
        waveform_16k=wave_16k.astype(np.float32),
        waveform_8k=wave_8k.astype(np.float32),
        sample_rate_16k=audio_cfg.target_sample_rate,
        raw_duration_s=raw_duration_s,
        active_duration_s=float(trimmed.size) / float(orig_sr),
        raw_rms=raw_rms,
        silence_pct=silence_pct,
        clipped_samples=clipped_samples,
        warnings=tuple(warnings),
    )


def validate_conditioned_audio(
    cond: ConditionedAudio,
    cfg: AudioConfig | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Verify conditioned audio has enough usable signal level and duration before inference."""
    audio_cfg = cfg or AudioConfig()
    reasons: list[str] = []

    if not np.isfinite(cond.raw_rms) or not np.isfinite(cond.silence_pct):
        reasons.append("non_finite_signal")
    if cond.raw_duration_s < audio_cfg.min_usable_duration_s:
        reasons.append("audio_too_short")
    if cond.raw_rms < audio_cfg.min_usable_rms:
        reasons.append("low_volume")
    if cond.silence_pct >= audio_cfg.max_usable_silence_pct:
        reasons.append("mostly_silent")
    if cond.active_duration_s < audio_cfg.min_usable_duration_s:
        reasons.append("insufficient_active_audio")

    return (len(reasons) == 0), tuple(reasons)


def augment_waveform(
    waveform_16k: np.ndarray,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply cry-preserving & platform/codec-invariant augmentation (train folds only)."""
    import librosa

    aug = waveform_16k.copy()

    # 1. Pitch shift (-1.5 to +1.5 semitones) reduces gender/age pitch memorization
    if rng.random() < 0.7:
        n_steps = float(rng.uniform(-1.5, 1.5))
        aug = librosa.effects.pitch_shift(aug, sr=sr, n_steps=n_steps)

    # 2. Mild time stretch (0.93x to 1.07x)
    if rng.random() < 0.7:
        rate = float(rng.uniform(0.93, 1.07))
        aug = librosa.effects.time_stretch(aug, rate=rate)

    # 3. Codec/device invariance: random low-pass cutoff (3100-3900 Hz) + mild spectral tilt
    if rng.random() < 0.8:
        cutoff = float(rng.uniform(3100.0, 3900.0))
        b, a = butter(4, cutoff / (0.5 * sr), btype="low")
        aug = lfilter(b, a, aug).astype(np.float32)

    if rng.random() < 0.6:
        alpha = float(rng.uniform(-0.2, 0.2))
        aug = np.append(aug[0:1], aug[1:] - alpha * aug[:-1]).astype(np.float32)

    # 4. Mild room/sensor noise (20-34 dB SNR)
    if rng.random() < 0.7:
        sig_rms = float(np.sqrt(np.mean(aug**2))) + 1e-8
        snr_db = float(rng.uniform(20.0, 34.0))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        aug = aug + rng.normal(0.0, noise_rms, size=aug.shape).astype(np.float32)

    return normalize_rms_and_peak(aug, target_rms=0.08, max_peak=0.95)
