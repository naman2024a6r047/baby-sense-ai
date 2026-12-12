"""Central configuration for Baby Sense AI training, evaluation, and serving."""

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "donateacry-corpus-master" / "donateacry_corpus_cleaned_and_updated_data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Task label mappings
CLASSES_5 = ("hungry", "discomfort", "tired", "belly_pain", "burping")
CLASSES_4 = ("hungry", "physical_distress", "tired", "burping")
CLASSES_BINARY = ("other", "hungry")

MAP_4CLASS = {
    "hungry": "hungry",
    "discomfort": "physical_distress",
    "belly_pain": "physical_distress",
    "tired": "tired",
    "burping": "burping",
}

MAP_BINARY = {
    "hungry": "hungry",
    "discomfort": "other",
    "belly_pain": "other",
    "tired": "other",
    "burping": "other",
}


@dataclass(frozen=True)
class AudioConfig:
    """Deterministic audio conditioning parameters shared by train and inference."""

    raw_sample_rate: int = 8000
    target_sample_rate: int = 16000
    target_rms: float = 0.08
    max_peak: float = 0.95
    silence_frame_ms: int = 25
    silence_rms_threshold: float = 0.008
    min_active_seconds: float = 0.5
    max_duration_seconds: float = 7.5
    low_volume_rms_warn: float = 0.006
    high_silence_pct_warn: float = 70.0
    min_usable_duration_s: float = 0.5
    min_usable_rms: float = 0.002
    max_usable_silence_pct: float = 98.0


@dataclass(frozen=True)
class ExperimentConfig:
    """Cross-validation and training settings."""

    n_splits: int = 5
    random_state: int = 42
    embedding_model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fallback_embedding_model_id: str = "facebook/wav2vec2-base"
    confidence_threshold: float = 0.55
    task_modes: tuple[str, ...] = ("binary", "4class", "5class")
    audio: AudioConfig = field(default_factory=AudioConfig)
