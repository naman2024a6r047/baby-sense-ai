"""Export trained classifier heads and audio backbone to ONNX with parity verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import torch
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from src.config import ARTIFACTS_DIR
from src.features.embeddings import BACKBONE_IDS, BackboneKind, PretrainedAudioEmbedder


class PooledBackboneWrapper(torch.nn.Module):
    """Wrap HuggingFace audio model with mean+std temporal pooling for ONNX export."""

    def __init__(self, hf_model: torch.nn.Module) -> None:
        super().__init__()
        self.model = hf_model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_values=input_values)
        hidden = outputs.last_hidden_state
        mean_pool = hidden.mean(dim=1)
        std_pool = torch.sqrt(torch.var(hidden, dim=1, unbiased=False).clamp(min=1e-8))
        return torch.cat([mean_pool, std_pool], dim=-1)


def export_classifier_onnx(
    bundle_path: Path,
    onnx_out_path: Path,
    feature_dim: int,
) -> dict[str, Any]:
    """Export a scikit-learn classifier pipeline to ONNX and verify output parity."""
    bundle = joblib.load(bundle_path)
    pipe = bundle["pipeline"]

    # LightGBM requires onnxmltools/hummingbird if not registered in skl2onnx;
    # for logreg / svm_rbf / mlp, skl2onnx converts natively with zipmap=False.
    initial_type = [("features", FloatTensorType([None, feature_dim]))]
    options = {id(pipe.named_steps["clf"]): {"zipmap": False}}
    onnx_model = convert_sklearn(
        pipe,
        initial_types=initial_type,
        options=options,
        target_opset=17,
    )
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(onnx_out_path, "wb") as fp:
        fp.write(onnx_model.SerializeToString())

    # Numerical parity verification
    rng = np.random.default_rng(123)
    test_x = rng.normal(0.0, 1.0, size=(8, feature_dim)).astype(np.float32)
    sk_probs = pipe.predict_proba(test_x).astype(np.float32)

    sess = ort.InferenceSession(str(onnx_out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"features": test_x})
    ort_probs = np.asarray(ort_out[1], dtype=np.float32)

    max_abs_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    if max_abs_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed for {onnx_out_path}: max_diff={max_abs_diff}")

    return {
        "task": bundle["task"],
        "model_name": bundle["model_name"],
        "feature_set": bundle["feature_set"],
        "class_names": bundle["class_names"],
        "tuned_threshold": bundle["tuned_threshold"],
        "feature_dim": feature_dim,
        "onnx_file": onnx_out_path.name,
        "max_prob_abs_diff": round(max_abs_diff, 7),
    }


def export_backbone_onnx(
    backbone: BackboneKind,
    onnx_out_path: Path,
) -> dict[str, Any]:
    """Export frozen PyTorch audio embedding backbone to ONNX and verify parity."""
    embedder = PretrainedAudioEmbedder(backbone=backbone, device="cpu")
    wrapper = PooledBackboneWrapper(embedder.model).eval()

    dummy_wave = [np.zeros(16000 * 3, dtype=np.float32)]
    inputs = embedder.feature_extractor(
        dummy_wave,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    )
    input_tensor = inputs["input_values"]

    with torch.inference_mode():
        pt_emb = wrapper(input_tensor).numpy().astype(np.float32)

    dynamic_axes = (
        {"input_values": {0: "batch", 1: "time"}, "embedding": {0: "batch"}}
        if backbone == "wav2vec2"
        else {"input_values": {0: "batch"}, "embedding": {0: "batch"}}
    )

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    embedder.feature_extractor.save_pretrained(onnx_out_path.parent / f"feature_extractor_{backbone}")
    torch.onnx.export(
        wrapper,
        (input_tensor,),
        str(onnx_out_path),
        input_names=["input_values"],
        output_names=["embedding"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_out_path), providers=["CPUExecutionProvider"])
    ort_emb = sess.run(["embedding"], {"input_values": input_tensor.numpy().astype(np.float32)})[0]
    max_abs_diff = float(np.max(np.abs(pt_emb - ort_emb)))

    return {
        "backbone": backbone,
        "model_id": BACKBONE_IDS[backbone],
        "onnx_file": onnx_out_path.name,
        "embedding_dim": int(pt_emb.shape[1]),
        "max_emb_abs_diff": round(max_abs_diff, 7),
    }


def export_all(
    models_dir: Path = ARTIFACTS_DIR / "models",
    features_dir: Path = ARTIFACTS_DIR / "features",
    export_dir: Path = ARTIFACTS_DIR / "onnx",
) -> None:
    """Export all saved best models (plus required pretrained backbones) to ONNX."""
    export_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {"classifiers": {}, "backbones": {}}
    needed_backbones: set[str] = set()

    for bundle_path in sorted(models_dir.glob("best_*.joblib")):
        bundle = joblib.load(bundle_path)
        task = bundle["task"]
        feat_set = bundle["feature_set"]
        npz = np.load(features_dir / f"{feat_set}.npz")
        feat_dim = int(npz["X_clean"].shape[1])

        if feat_set in BACKBONE_IDS:
            needed_backbones.add(feat_set)

        try:
            meta = export_classifier_onnx(
                bundle_path=bundle_path,
                onnx_out_path=export_dir / f"classifier_{task}.onnx",
                feature_dim=feat_dim,
            )
            metadata["classifiers"][task] = meta
            print(f"Exported classifier_{task}.onnx (max_diff={meta['max_prob_abs_diff']})")
        except Exception as exc:
            print(f"Warning: could not export {bundle_path.name} to ONNX ({exc}); API will use joblib fallback.")

    for bname in sorted(needed_backbones):
        kind: BackboneKind = bname  # type: ignore[assignment]
        bmeta = export_backbone_onnx(kind, export_dir / f"backbone_{kind}.onnx")
        metadata["backbones"][kind] = bmeta
        print(f"Exported backbone_{kind}.onnx (max_diff={bmeta['max_emb_abs_diff']})")

    with open(export_dir / "export_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained models and backbones to ONNX.")
    parser.add_argument("--models-dir", type=Path, default=ARTIFACTS_DIR / "models")
    parser.add_argument("--features-dir", type=Path, default=ARTIFACTS_DIR / "features")
    parser.add_argument("--export-dir", type=Path, default=ARTIFACTS_DIR / "onnx")
    args = parser.parse_args()
    export_all(args.models_dir, args.features_dir, args.export_dir)


if __name__ == "__main__":
    main()
