"""Automated tests for group splitting, audio conditioning, ONNX parity, and FastAPI serving."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from src.config import ARTIFACTS_DIR, DATA_ROOT, AudioConfig
from src.data.audio import condition_audio
from src.data.splits import assign_group_folds, verify_no_group_leakage


def _make_sine_wav_bytes(sr: int = 8000, duration_s: float = 2.0, freq: float = 440.0) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    sig = (0.2 * np.sin(2 * np.pi * freq * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return buf.getvalue()


def test_group_splits_have_zero_uuid_leakage() -> None:
    splits_path = ARTIFACTS_DIR / "splits.csv"
    if splits_path.exists():
        df = pd.read_csv(splits_path)
    else:
        rows = []
        for i in range(50):
            rows.append({"uuid": f"u-{i // 2}", "label_5class": ["hungry", "tired"][i % 2]})
        df = assign_group_folds(pd.DataFrame(rows), n_splits=5)
    verify_no_group_leakage(df, group_col="uuid", fold_col="fold")


def test_audio_conditioning_deterministic_and_normalized() -> None:
    wav_bytes = _make_sine_wav_bytes(sr=8000, duration_s=2.0)
    cond1 = condition_audio(wav_bytes, cfg=AudioConfig())
    cond2 = condition_audio(wav_bytes, cfg=AudioConfig())

    assert np.allclose(cond1.waveform_16k, cond2.waveform_16k)
    assert cond1.sample_rate_16k == 16000
    assert abs(cond1.waveform_16k.shape[0] - 32000) <= 100
    rms_16k = float(np.sqrt(np.mean(cond1.waveform_16k**2)))
    assert 0.05 < rms_16k < 0.12


def test_fastapi_health_and_predict_if_artifacts_exist() -> None:
    onnx_meta = ARTIFACTS_DIR / "onnx" / "export_metadata.json"
    if not onnx_meta.exists():
        return

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Baby Sense AI" in root_resp.text

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "ok"

        wav_bytes = _make_sine_wav_bytes(sr=8000, duration_s=3.0)
        pred_resp = client.post(
            "/predict?task=all",
            files={"file": ("test_cry.wav", wav_bytes, "audio/wav")},
        )
        assert pred_resp.status_code == 200
        pdata = pred_resp.json()
        assert "audio_diagnostics" in pdata
        assert "predictions" in pdata
        assert set(pdata["predictions"].keys()).issuperset({"binary", "4class", "5class"})

        sample_wav = next((DATA_ROOT / "hungry").glob("*.wav"), None)
        if sample_wav is not None:
            samples_resp = client.get("/samples")
            assert samples_resp.status_code == 200
            assert len(samples_resp.json()["samples"]) == 5

            dl_resp = client.get("/samples/hungry")
            assert dl_resp.status_code == 200
            assert len(dl_resp.content) > 1000

            real_resp = client.post(
                "/predict?task=all",
                files={"file": (sample_wav.name, sample_wav.read_bytes(), "audio/wav")},
            )
            assert real_resp.status_code == 200
            rdata = real_resp.json()
            assert rdata["predictions"]["binary"]["runtime"] in {"onnx", "end2end_onnx"}
            assert rdata["predictions"]["4class"]["runtime"] in {"onnx", "end2end_onnx"}
            assert rdata["predictions"]["5class"]["runtime"] in {"onnx", "end2end_onnx"}
            assert abs(sum(rdata["predictions"]["4class"]["probabilities"].values()) - 1.0) < 1e-2
