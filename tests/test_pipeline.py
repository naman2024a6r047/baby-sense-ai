"""Automated tests for group splitting, audio conditioning, ONNX parity, and FastAPI serving."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app, registry
from src.config import ARTIFACTS_DIR, DATA_ROOT, AudioConfig
from src.data.audio import condition_audio, validate_conditioned_audio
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


def _make_silent_wav_bytes(sr: int = 16000, duration_s: float = 4.0) -> bytes:
    sig = np.zeros(int(sr * duration_s), dtype="<i2")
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


def test_validate_conditioned_audio_rejects_silence_and_accepts_signal() -> None:
    silent_cond = condition_audio(_make_silent_wav_bytes(sr=16000, duration_s=4.0), cfg=AudioConfig())
    ok_silent, reasons_silent = validate_conditioned_audio(silent_cond, cfg=AudioConfig())
    assert not ok_silent
    assert "low_volume" in reasons_silent
    assert "mostly_silent" in reasons_silent

    sine_cond = condition_audio(_make_sine_wav_bytes(sr=8000, duration_s=2.0), cfg=AudioConfig())
    ok_sine, reasons_sine = validate_conditioned_audio(sine_cond, cfg=AudioConfig())
    assert ok_sine
    assert reasons_sine == ()


def test_predict_rejects_silent_wav_without_running_inference(monkeypatch) -> None:
    silent_bytes = _make_silent_wav_bytes(sr=16000, duration_s=4.0)

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("Inference must not run on rejected silent audio")

    with TestClient(app) as client:
        monkeypatch.setattr(registry, "extract_feature_vector", _fail_if_called)
        monkeypatch.setattr(registry, "predict_task", _fail_if_called)

        for task_mode in ("all", "binary", "4class", "5class"):
            resp = client.post(
                f"/predict?task={task_mode}",
                files={"file": ("silent_4s_16k.wav", silent_bytes, "audio/wav")},
            )
            assert resp.status_code == 422
            data = resp.json()
            assert data["status"] == "rejected"
            assert data["error_code"] == "unusable_audio"
            assert data["predictions"] is None
            assert data["audio_diagnostics"]["raw_rms"] == 0.0
            assert data["audio_diagnostics"]["silence_pct"] == 100.0
            assert "No usable audio detected" in data["detail"]


def test_predict_rejects_empty_invalid_and_short_uploads_without_inference(monkeypatch) -> None:
    short_wav = _make_sine_wav_bytes(sr=16000, duration_s=0.2)

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("Inference must not run on empty, invalid, or short audio")

    with TestClient(app) as client:
        monkeypatch.setattr(registry, "extract_feature_vector", _fail_if_called)
        monkeypatch.setattr(registry, "predict_task", _fail_if_called)

        empty_resp = client.post("/predict?task=all", files={"file": ("empty.wav", b"", "audio/wav")})
        assert empty_resp.status_code == 400
        assert "predictions" not in empty_resp.json()

        invalid_resp = client.post(
            "/predict?task=all",
            files={"file": ("corrupt.wav", b"not-a-valid-audio-file", "audio/wav")},
        )
        assert invalid_resp.status_code == 400
        assert "predictions" not in invalid_resp.json()

        short_resp = client.post(
            "/predict?task=all",
            files={"file": ("short.wav", short_wav, "audio/wav")},
        )
        assert short_resp.status_code == 422
        short_data = short_resp.json()
        assert short_data["status"] == "rejected"
        assert short_data["predictions"] is None
        assert "audio_too_short" in short_data["reasons"]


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
        for mode in ("binary", "4class", "5class"):
            single_resp = client.post(
                f"/predict?task={mode}",
                files={"file": ("test_cry.wav", wav_bytes, "audio/wav")},
            )
            assert single_resp.status_code == 200
            sdata = single_resp.json()
            assert sdata["status"] == "ok"
            assert sdata["predictions"]["task"] == mode

        pred_resp = client.post(
            "/predict?task=all",
            files={"file": ("test_cry.wav", wav_bytes, "audio/wav")},
        )
        assert pred_resp.status_code == 200
        pdata = pred_resp.json()
        assert pdata["status"] == "ok"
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
                files={"file": ("sample_hungry.wav", dl_resp.content, "audio/wav")},
            )
            assert real_resp.status_code == 200
            rdata = real_resp.json()
            assert rdata["status"] == "ok"
            assert rdata["predictions"]["binary"]["runtime"] in {"onnx", "end2end_onnx"}
            assert rdata["predictions"]["4class"]["runtime"] in {"onnx", "end2end_onnx"}
            assert rdata["predictions"]["5class"]["runtime"] in {"onnx", "end2end_onnx"}
            assert abs(sum(rdata["predictions"]["4class"]["probabilities"].values()) - 1.0) < 1e-2
