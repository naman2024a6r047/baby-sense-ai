"""Track A: Pretrained audio embedding extractors (AST & Wav2Vec2)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

from src.config import ARTIFACTS_DIR

BackboneKind = Literal["ast", "wav2vec2"]

BACKBONE_IDS: dict[BackboneKind, str] = {
    "ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
    "wav2vec2": "facebook/wav2vec2-base",
}


def resolve_backbone_source(backbone: BackboneKind, model_id: str | None = None) -> str:
    """Return local saved model path if present, otherwise HuggingFace model ID."""
    if model_id:
        return model_id
    local_dir = ARTIFACTS_DIR / "hf_models" / backbone
    if local_dir.exists():
        return str(local_dir)
    return BACKBONE_IDS[backbone]


class PretrainedAudioEmbedder:
    """Extract fixed-length mean+std pooled embeddings from a frozen audio backbone."""

    def __init__(
        self,
        backbone: BackboneKind = "ast",
        model_id: str | None = None,
        device: str | None = None,
    ) -> None:
        self.backbone = backbone
        self.model_id = resolve_backbone_source(backbone, model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id)
        self.model.eval()
        self.model.to(self.device)

    @property
    def embedding_dim(self) -> int:
        hidden = int(self.model.config.hidden_size)
        return hidden * 2  # mean + std pooling

    @torch.inference_mode()
    def extract(self, waveforms_16k: list[np.ndarray], batch_size: int = 2) -> np.ndarray:
        """Compute L2-unnormalized mean+std embeddings for a list of 16 kHz mono waveforms."""
        all_embeddings: list[np.ndarray] = []

        for start in range(0, len(waveforms_16k), batch_size):
            if start % 40 == 0:
                print(f"  [{self.backbone}] {start}/{len(waveforms_16k)}...", flush=True)
            batch_waves = [w.astype(np.float32, copy=False) for w in waveforms_16k[start : start + batch_size]]
            inputs = self.feature_extractor(
                batch_waves,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            hidden = outputs.last_hidden_state  # (B, T, D)

            if "attention_mask" in inputs and hidden.shape[1] == inputs["attention_mask"].shape[1]:
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                denom = mask.sum(dim=1).clamp(min=1.0)
                mean_pool = (hidden * mask).sum(dim=1) / denom
                var_pool = (((hidden - mean_pool.unsqueeze(1)) ** 2) * mask).sum(dim=1) / denom
                std_pool = torch.sqrt(var_pool.clamp(min=1e-8))
            else:
                mean_pool = hidden.mean(dim=1)
                std_pool = hidden.std(dim=1, unbiased=False)

            pooled = torch.cat([mean_pool, std_pool], dim=-1).cpu().numpy().astype(np.float32)
            all_embeddings.append(pooled)

        return np.vstack(all_embeddings) if all_embeddings else np.empty((0, self.embedding_dim), dtype=np.float32)
