# Baby Sense AI — Infant Cry Classification Pipeline

End-to-end ML training, evaluation, ONNX export, and FastAPI inference service built on the Donate-a-cry cleaned corpus (`457` `.wav` files, `221` unique app-instance UUIDs).

## Project Layout
- [src/config.py](src/config.py) — Task label mappings (`binary`, `4class`, `5class`) and deterministic audio conditioning config.
- [src/data/manifest.py](src/data/manifest.py) — Parses metadata (`uuid`, `platform`, `gender`, `age`) and signal diagnostics (`rms`, `silence_pct`, `clipped_samples`).
- [src/data/splits.py](src/data/splits.py) — 5-fold `StratifiedGroupKFold` grouped strictly by `uuid` to prevent speaker leakage.
- [src/data/audio.py](src/data/audio.py) — DC offset removal, silence edge trimming, RMS normalization, 8 kHz ↔ 16 kHz resampling, and fold-safe training augmentation.
- [src/features/classical.py](src/features/classical.py) — 170-d classical acoustic feature extractor (MFCCs, deltas, log-Mel, spectral stats, ZCR).
- [src/features/embeddings.py](src/features/embeddings.py) — Mean+std pooled embeddings from pretrained `AST` (`MIT/ast-finetuned-audioset-10-10-0.4593`) and `Wav2Vec2` (`facebook/wav2vec2-base`).
- [src/models/train.py](src/models/train.py) — Benchmarks `logreg`, `svm_rbf`, `mlp`, and `lightgbm` across `classical`, `ast`, and `wav2vec2` features for `binary`, `4class`, and `5class`.
- [src/eval/report.py](src/eval/report.py) — Generates [artifacts/evaluation_report.md](artifacts/evaluation_report.md) with per-class metrics, confusion matrices, and platform/silence/confidence audits.
- [src/export/export_onnx.py](src/export/export_onnx.py) — Exports classifier heads and audio backbones to ONNX with numerical parity verification.
- [api/app.py](api/app.py) — FastAPI REST server (`GET /health`, `POST /predict`) running on ONNX Runtime.
- [tests/test_pipeline.py](tests/test_pipeline.py) — Automated tests for group splitting, audio conditioning, ONNX runtime, and FastAPI endpoints.

## Quickstart

```powershell
# 1. Build manifest and UUID-grouped splits
.venv\Scripts\python.exe -m src.data.manifest
.venv\Scripts\python.exe -m src.data.splits

# 2. Extract cached features & embeddings
.venv\Scripts\python.exe -m src.features.extract_all --backbones classical ast wav2vec2

# 3. Train & benchmark all task modes
.venv\Scripts\python.exe -m src.models.train --feature-sets classical ast wav2vec2
.venv\Scripts\python.exe -m src.eval.report

# 4. Export ONNX models & run tests
.venv\Scripts\python.exe -m src.export.export_onnx
.venv\Scripts\pytest.exe -v tests/test_pipeline.py

# 5. Start the FastAPI server (serves both API + built React app on port 8000)
.venv\Scripts\uvicorn.exe api.app:app --host 0.0.0.0 --port 8000

# Optional: run React Vite dev server separately with hot reload
npm run dev --prefix frontend -- --host
```

