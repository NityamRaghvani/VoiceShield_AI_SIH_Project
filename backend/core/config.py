"""Environment-backed configuration for VoiceShield runtime components."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_WAVLM_MODEL_DIR = PROJECT_ROOT / "model_assets" / "wavlm-base-plus"

# A commit, rather than a mutable branch name, is required for reproducible builds.
WAVLM_MODEL_ID = "microsoft/wavlm-base-plus"
WAVLM_MODEL_REVISION = "b21194173c0af7e94822c1776d162e2659fd4761"
DEFAULT_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_AUDIO_DURATION_SECONDS = 300.0
DEFAULT_MAX_DECODED_SAMPLES = int(DEFAULT_MAX_AUDIO_DURATION_SECONDS * 16_000)
DEFAULT_MAX_SOURCE_SAMPLES = DEFAULT_MAX_DECODED_SAMPLES * 2
DEFAULT_MAX_AUDIO_CHANNELS = 2
DEFAULT_MAX_AUDIO_SAMPLE_RATE = 96_000
DEFAULT_MAX_PROCESSING_WINDOWS = 150


@dataclass(frozen=True)
class Settings:
    project_root: Path
    model_dir: Path
    classifier_path: Path
    wavlm_model_id: str
    wavlm_model_revision: str
    wavlm_model_path: Path
    enable_text_analysis: bool
    enable_pretrained_anti_spoof: bool
    max_upload_bytes: int
    max_audio_duration_seconds: float
    max_decoded_samples: int
    max_source_samples: int
    max_audio_channels: int
    max_audio_sample_rate: int
    max_processing_windows: int


def _env_path(name: str, default: Path) -> Path:
    """Resolve a configured path without coupling runtime to one machine."""
    configured = os.getenv(name)
    return Path(configured).expanduser().resolve() if configured else default.resolve()


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def _env_positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def _env_positive_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number.") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return parsed


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    model_dir = _env_path("VOICESHIELD_MODEL_DIR", DEFAULT_MODEL_DIR)
    classifier_path = _env_path(
        "VOICESHIELD_CLASSIFIER_PATH", model_dir / "weights" / "production_model.joblib"
    )
    return Settings(
        project_root=_env_path("VOICESHIELD_PROJECT_ROOT", PROJECT_ROOT),
        model_dir=model_dir,
        classifier_path=classifier_path,
        wavlm_model_id=os.getenv("VOICESHIELD_WAVLM_MODEL_ID", WAVLM_MODEL_ID),
        wavlm_model_revision=os.getenv("VOICESHIELD_WAVLM_REVISION", WAVLM_MODEL_REVISION),
        wavlm_model_path=_env_path("VOICESHIELD_WAVLM_MODEL_PATH", DEFAULT_WAVLM_MODEL_DIR),
        enable_text_analysis=_env_flag("VOICESHIELD_ENABLE_TEXT_ANALYSIS"),
        enable_pretrained_anti_spoof=_env_flag("VOICESHIELD_ENABLE_PRETRAINED_ANTI_SPOOF"),
        max_upload_bytes=_env_positive_int("VOICESHIELD_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES),
        max_audio_duration_seconds=_env_positive_float(
            "VOICESHIELD_MAX_AUDIO_DURATION_SECONDS", DEFAULT_MAX_AUDIO_DURATION_SECONDS
        ),
        max_decoded_samples=_env_positive_int("VOICESHIELD_MAX_DECODED_SAMPLES", DEFAULT_MAX_DECODED_SAMPLES),
        max_source_samples=_env_positive_int("VOICESHIELD_MAX_SOURCE_SAMPLES", DEFAULT_MAX_SOURCE_SAMPLES),
        max_audio_channels=_env_positive_int("VOICESHIELD_MAX_AUDIO_CHANNELS", DEFAULT_MAX_AUDIO_CHANNELS),
        max_audio_sample_rate=_env_positive_int(
            "VOICESHIELD_MAX_AUDIO_SAMPLE_RATE", DEFAULT_MAX_AUDIO_SAMPLE_RATE
        ),
        max_processing_windows=_env_positive_int(
            "VOICESHIELD_MAX_PROCESSING_WINDOWS", DEFAULT_MAX_PROCESSING_WINDOWS
        ),
    )
