"""Build dataset manifest with parsed metadata and audio quality diagnostics."""

from __future__ import annotations

import argparse
import re
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DATA_ROOT, MAP_4CLASS, MAP_BINARY, AudioConfig

FILENAME_PATTERN = re.compile(
    r"^([0-9a-fA-F-]{36})-(\d+)-([^-]+)-([^-]+)-([^-]+)-([^.]+)\.wav$"
)


def inspect_wav_metrics(filepath: Path, audio_cfg: AudioConfig) -> dict[str, float | int]:
    """Compute basic signal quality stats directly from a PCM WAV file."""
    with wave.open(str(filepath), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth} in {filepath}")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    duration_s = float(nframes) / float(sr)
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    clipped_samples = int(np.sum(np.abs(samples) >= 32767.0 / 32768.0))

    win = max(1, int(audio_cfg.silence_frame_ms * sr / 1000))
    n_wins = samples.size // win
    if n_wins > 0:
        frames = samples[: n_wins * win].reshape(n_wins, win)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        silence_pct = float(np.mean(frame_rms < audio_cfg.silence_rms_threshold) * 100.0)
    else:
        silence_pct = 100.0

    return {
        "sample_rate": sr,
        "channels": channels,
        "duration_s": round(duration_s, 4),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "clipped_samples": clipped_samples,
        "silence_pct": round(silence_pct, 2),
        "low_volume_flag": int(rms < audio_cfg.low_volume_rms_warn),
        "high_silence_flag": int(silence_pct > audio_cfg.high_silence_pct_warn),
    }


def build_manifest(data_root: Path = DATA_ROOT, audio_cfg: AudioConfig | None = None) -> pd.DataFrame:
    """Scan cleaned dataset directories and return a structured metadata DataFrame."""
    cfg = audio_cfg or AudioConfig()
    rows: list[dict[str, object]] = []

    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        label_5 = class_dir.name
        for wav_path in sorted(class_dir.glob("*.wav")):
            match = FILENAME_PATTERN.match(wav_path.name)
            if not match:
                raise ValueError(f"Unexpected filename format: {wav_path}")

            raw_uuid, timestamp, app_version, gender, age, reason_tag = match.groups()
            platform = "iOS" if raw_uuid.isupper() else "Android"
            metrics = inspect_wav_metrics(wav_path, cfg)

            rows.append(
                {
                    "sample_id": wav_path.stem,
                    "filepath": str(wav_path.relative_to(data_root.parent.parent)),
                    "filename": wav_path.name,
                    "label_5class": label_5,
                    "label_4class": MAP_4CLASS[label_5],
                    "label_binary": MAP_BINARY[label_5],
                    "uuid": raw_uuid.lower(),
                    "platform": platform,
                    "timestamp": timestamp,
                    "app_version": app_version,
                    "gender": gender,
                    "age": age,
                    "reason_tag": reason_tag,
                    **metrics,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No .wav files found under {data_root}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Baby Sense AI dataset manifest.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "manifest.csv")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = build_manifest(data_root=args.data_root)
    df.to_csv(args.out, index=False)
    print(f"Saved manifest with {len(df)} rows and {df['uuid'].nunique()} unique UUIDs -> {args.out}")


if __name__ == "__main__":
    main()
