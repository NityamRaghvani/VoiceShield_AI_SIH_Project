"""Coordinates the existing audio decoding and preparation contract."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.core.exceptions import AudioValidationError
from audio_processing import (
    AudioDecodingError,
    AudioLimitError,
    CorruptedAudioError,
    InvalidAudioMetadataError,
    TARGET_SAMPLE_RATE,
    UnsupportedAudioFormatError,
    decode_audio_bytes,
    prepare_audio,
)
from core.config import get_settings


@dataclass(frozen=True)
class PreparedAudio:
    decoded: np.ndarray
    samples: np.ndarray
    sample_rate: int
    raw_duration_seconds: float
    voiced_seconds: float


MINIMUM_RAW_DURATION_SECONDS = 5.0
WINDOW_SECONDS = 4.0
HOP_SECONDS = 2.0


def decode_and_prepare(audio_bytes: bytes, filename: str) -> PreparedAudio:
    """Reuse the established decoder and preprocessing functions unchanged."""
    settings = get_settings()
    try:
        decoded = decode_audio_bytes(
            audio_bytes,
            filename=filename,
            max_duration_seconds=settings.max_audio_duration_seconds,
            max_decoded_samples=settings.max_decoded_samples,
            max_source_samples=settings.max_source_samples,
            max_channels=settings.max_audio_channels,
            max_sample_rate=settings.max_audio_sample_rate,
        )
    except AudioLimitError as error:
        raise AudioValidationError(str(error), status_code=413) from error
    except UnsupportedAudioFormatError as error:
        raise AudioValidationError("Unsupported audio format.") from error
    except CorruptedAudioError as error:
        raise AudioValidationError(str(error)) from error
    except InvalidAudioMetadataError as error:
        raise AudioValidationError(str(error)) from error
    except AudioDecodingError as error:
        raise AudioValidationError("The audio file could not be decoded.") from error
    raw_duration_seconds = len(decoded) / TARGET_SAMPLE_RATE
    if raw_duration_seconds < MINIMUM_RAW_DURATION_SECONDS:
        raise AudioValidationError(
            f"Audio is too short ({raw_duration_seconds:.2f}s). Record at least 5 seconds of speech."
        )
    samples, voiced_seconds = prepare_audio(decoded, TARGET_SAMPLE_RATE)
    if len(samples) < 2 * TARGET_SAMPLE_RATE or voiced_seconds < 1.5:
        raise AudioValidationError(
            "Not enough audible speech after silence removal. Please speak clearly for at least 5 seconds."
        )
    expected_windows = _processing_window_count(len(samples), TARGET_SAMPLE_RATE)
    if expected_windows > settings.max_processing_windows:
        raise AudioValidationError(
            f"Audio requires too many processing windows. Maximum allowed is {settings.max_processing_windows}.",
            status_code=413,
        )
    return PreparedAudio(
        decoded=decoded,
        samples=samples,
        sample_rate=TARGET_SAMPLE_RATE,
        raw_duration_seconds=raw_duration_seconds,
        voiced_seconds=voiced_seconds,
    )


def _processing_window_count(sample_count: int, sample_rate: int) -> int:
    """Mirror the unchanged 4 s / 2 s inference window layout for a resource bound."""
    window_length = int(WINDOW_SECONDS * sample_rate)
    hop_length = int(HOP_SECONDS * sample_rate)
    if sample_count <= window_length:
        return 1
    return int(np.ceil((sample_count - window_length) / hop_length)) + 1
