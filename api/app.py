"""FastAPI REST service for infant cry classification using ONNX Runtime."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import ARTIFACTS_DIR, CLASSES_5, DATA_ROOT, PROJECT_ROOT, AudioConfig, ExperimentConfig
from src.data.audio import ConditionedAudio, condition_audio, validate_conditioned_audio
from src.features.classical import extract_classical_features


class ModelRegistry:
    """Holds loaded ONNX Runtime sessions (and optional joblib/PyTorch fallbacks)."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.onnx_dir = artifacts_dir / "onnx"
        self.models_dir = artifacts_dir / "models"
        self.audio_cfg = AudioConfig()
        self.exp_cfg = ExperimentConfig()

        self.classifiers: dict[str, dict[str, Any]] = {}
        self.backbone_sessions: dict[str, dict[str, Any]] = {}
        self.pt_embedders: dict[str, Any] = {}

    def load(self) -> None:
        meta_path = self.onnx_dir / "export_metadata.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as fp:
                meta = json.load(fp)

        for task in ("binary", "4class", "5class"):
            cmeta = meta.get("classifiers", {}).get(task, {})
            end2end_file = self.onnx_dir / cmeta.get("onnx_file", f"end2end_{task}.onnx")
            onnx_file = self.onnx_dir / f"classifier_{task}.onnx"
            bundle_file = self.models_dir / f"best_{task}.joblib"

            if cmeta.get("kind") == "end2end_onnx" and end2end_file.exists():
                sess = ort.InferenceSession(str(end2end_file), providers=["CPUExecutionProvider"])
                self.classifiers[task] = {
                    "kind": "end2end_onnx",
                    "session": sess,
                    "feature_set": "raw_waveform_16k",
                    "class_names": cmeta["class_names"],
                    "tuned_threshold": float(cmeta.get("tuned_threshold", 0.5)),
                    "model_name": cmeta["model_name"],
                }
            elif onnx_file.exists() and task in meta.get("classifiers", {}):
                sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
                self.classifiers[task] = {
                    "kind": "onnx",
                    "session": sess,
                    "feature_set": cmeta["feature_set"],
                    "class_names": cmeta["class_names"],
                    "tuned_threshold": float(cmeta.get("tuned_threshold", 0.5)),
                    "model_name": cmeta["model_name"],
                }
            elif bundle_file.exists():
                bundle = joblib.load(bundle_file)
                self.classifiers[task] = {
                    "kind": "joblib",
                    "pipeline": bundle["pipeline"],
                    "feature_set": bundle["feature_set"],
                    "class_names": bundle["class_names"],
                    "tuned_threshold": float(bundle.get("tuned_threshold", 0.5)),
                    "model_name": bundle["model_name"],
                }

        needed_sets = {cfg["feature_set"] for cfg in self.classifiers.values()}
        for feat_set in needed_sets:
            if feat_set in {"classical", "raw_waveform_16k"}:
                continue
            onnx_backbone = self.onnx_dir / f"backbone_{feat_set}.onnx"
            local_fe_dir = self.onnx_dir / f"feature_extractor_{feat_set}"
            if onnx_backbone.exists():
                sess = ort.InferenceSession(str(onnx_backbone), providers=["CPUExecutionProvider"])
                if feat_set == "wav2vec2":
                    # Pure numpy Wav2Vec2FeatureExtractor avoids importing torch/transformers at serving time
                    self.backbone_sessions[feat_set] = {"session": sess, "feature_extractor": None}
                else:
                    from transformers import AutoFeatureExtractor
                    from src.features.embeddings import resolve_backbone_source

                    fe_source = str(local_fe_dir) if local_fe_dir.exists() else resolve_backbone_source(feat_set)
                    fe = AutoFeatureExtractor.from_pretrained(fe_source)
                    self.backbone_sessions[feat_set] = {"session": sess, "feature_extractor": fe}
            else:
                from src.features.embeddings import PretrainedAudioEmbedder

                self.pt_embedders[feat_set] = PretrainedAudioEmbedder(backbone=feat_set, device="cpu")

    def extract_feature_vector(self, feat_set: str, cond_audio: Any) -> np.ndarray:
        if feat_set == "raw_waveform_16k":
            w = cond_audio.waveform_16k.astype(np.float32, copy=False)
            if w.shape[0] < 16000:
                w = np.pad(w, (0, 16000 - w.shape[0]), mode="constant")
            mean = float(np.mean(w))
            std = float(np.std(w))
            w = (w - mean) / max(std, 1e-5)
            return w.reshape(1, -1).astype(np.float32)

        if feat_set == "classical":
            vec = extract_classical_features(cond_audio.waveform_8k, sr=self.audio_cfg.raw_sample_rate)
            return vec.reshape(1, -1).astype(np.float32)

        if feat_set in self.backbone_sessions:
            entry = self.backbone_sessions[feat_set]
            if entry["feature_extractor"] is None:
                w = cond_audio.waveform_16k.astype(np.float32, copy=False)
                if w.shape[0] < 16000:
                    w = np.pad(w, (0, 16000 - w.shape[0]), mode="constant")
                mean = float(np.mean(w))
                std = float(np.sqrt(np.var(w) + 1e-7))
                arr = ((w - mean) / std).reshape(1, -1).astype(np.float32)
            else:
                inputs = entry["feature_extractor"](
                    [cond_audio.waveform_16k],
                    sampling_rate=16000,
                    return_tensors="np",
                    padding=True,
                )
                arr = inputs["input_values"].astype(np.float32)
            emb = entry["session"].run(["embedding"], {"input_values": arr})[0]
            return np.asarray(emb, dtype=np.float32)

        emb = self.pt_embedders[feat_set].extract([cond_audio.waveform_16k], batch_size=1)
        return emb.astype(np.float32)

    def predict_task(self, task: str, feature_vec: np.ndarray) -> dict[str, Any]:
        entry = self.classifiers[task]
        class_names: list[str] = entry["class_names"]

        if entry["kind"] == "end2end_onnx":
            ort_out = entry["session"].run(["label", "probabilities"], {"input_values": feature_vec})
            probs = np.asarray(ort_out[1], dtype=np.float32)[0]
        elif entry["kind"] == "onnx":
            ort_out = entry["session"].run(None, {"features": feature_vec})
            probs = np.asarray(ort_out[1], dtype=np.float32)[0]
        else:
            probs = entry["pipeline"].predict_proba(feature_vec)[0].astype(np.float32)

        if task == "binary":
            thresh = entry["tuned_threshold"]
            pred_idx = 1 if float(probs[1]) >= thresh else 0
        else:
            pred_idx = int(np.argmax(probs))

        max_prob = float(np.max(probs))
        pred_label = class_names[pred_idx]
        low_conf = max_prob < self.exp_cfg.confidence_threshold

        return {
            "task": task,
            "runtime": entry["kind"],
            "model_name": entry["model_name"],
            "feature_set": entry["feature_set"],
            "predicted_label": pred_label,
            "confidence": round(max_prob, 4),
            "is_low_confidence": low_conf,
            "probabilities": {cname: round(float(p), 4) for cname, p in zip(class_names, probs)},
        }


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(
    title="Baby Sense AI — Infant Cry Classifier",
    version="1.0.0",
    description="ONNX-backed infant cry classification API supporting binary, 4-class, and 5-class predictions.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if registry.classifiers else "no_models_loaded",
        "loaded_tasks": sorted(registry.classifiers.keys()),
        "onnx_backbones": sorted(registry.backbone_sessions.keys()),
    }


def _diagnostics_payload(cond: ConditionedAudio) -> dict[str, Any]:
    """Serialize audio signal diagnostics consistently for accepted and rejected responses."""
    return {
        "raw_duration_s": round(cond.raw_duration_s, 3),
        "active_duration_s": round(cond.active_duration_s, 3),
        "raw_rms": round(cond.raw_rms, 5),
        "silence_pct": round(cond.silence_pct, 2),
        "clipped_samples": cond.clipped_samples,
        "warnings": list(cond.warnings),
    }


def _select_demo_sample(class_dir: Path, cfg: AudioConfig) -> Path | None:
    """Pick a representative WAV clip that passes usability validation when available."""
    wavs = sorted(class_dir.glob("*.wav"))
    if not wavs:
        return None
    fallback_usable: Path | None = None
    for wav_path in wavs[:10]:
        try:
            cond = condition_audio(wav_path, cfg=cfg)
        except Exception:
            continue
        is_usable, _ = validate_conditioned_audio(cond, cfg=cfg)
        if not is_usable:
            continue
        if "low_volume" not in cond.warnings and "high_silence" not in cond.warnings:
            return wav_path
        if fallback_usable is None:
            fallback_usable = wav_path
    return fallback_usable or wavs[0]


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    task: Literal["binary", "4class", "5class", "all"] = Query("4class"),
) -> Any:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded audio exceeds 10 MB limit.")

    try:
        cond = condition_audio(raw_bytes, cfg=registry.audio_cfg)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

    diagnostics = _diagnostics_payload(cond)
    is_usable, rejection_reasons = validate_conditioned_audio(cond, cfg=registry.audio_cfg)
    if not is_usable:
        return JSONResponse(
            status_code=422,
            content={
                "status": "rejected",
                "error_code": "unusable_audio",
                "detail": "No usable audio detected. Try another recording.",
                "reasons": list(rejection_reasons),
                "filename": file.filename,
                "audio_diagnostics": diagnostics,
                "predictions": None,
            },
        )

    if not registry.classifiers:
        raise HTTPException(status_code=503, detail="No trained models are loaded.")

    requested_tasks = sorted(registry.classifiers.keys()) if task == "all" else [task]
    for t in requested_tasks:
        if t not in registry.classifiers:
            raise HTTPException(status_code=404, detail=f"Task '{t}' model is not available.")

    # Cache extracted features per feature_set in case task='all' shares the same backbone
    feat_cache: dict[str, np.ndarray] = {}
    predictions: dict[str, Any] = {}
    for t in requested_tasks:
        fset = registry.classifiers[t]["feature_set"]
        if fset not in feat_cache:
            feat_cache[fset] = registry.extract_feature_vector(fset, cond)
        predictions[t] = registry.predict_task(t, feat_cache[fset])

    return {
        "status": "ok",
        "filename": file.filename,
        "audio_diagnostics": diagnostics,
        "predictions": predictions if task == "all" else predictions[task],
    }


@app.get("/samples")
def list_demo_samples() -> dict[str, Any]:
    """Return one representative WAV sample per class for quick testing."""
    samples = []
    for cname in CLASSES_5:
        cdir = DATA_ROOT / cname
        if cdir.is_dir():
            sample_wav = _select_demo_sample(cdir, registry.audio_cfg)
            if sample_wav is not None:
                samples.append({"class_name": cname, "filename": sample_wav.name})
    return {"samples": samples}


@app.get("/samples/{class_name}")
def get_demo_sample(class_name: str) -> FileResponse:
    """Download a demo WAV clip for a valid class folder."""
    if class_name not in CLASSES_5:
        raise HTTPException(status_code=404, detail="Unknown sample class.")
    cdir = DATA_ROOT / class_name
    sample_wav = _select_demo_sample(cdir, registry.audio_cfg)
    if sample_wav is None:
        raise HTTPException(status_code=404, detail="Sample not found.")
    return FileResponse(path=sample_wav, media_type="audio/wav", filename=sample_wav.name)


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
