"""Shared, deterministic audio preparation used by inference and calibration."""
from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

TARGET_SAMPLE_RATE = 16_000
TARGET_RMS_DBFS = -23.0


class AudioDecodingError(ValueError):
    """Base error for decoded-audio validation failures."""


class UnsupportedAudioFormatError(AudioDecodingError):
    """No installed decoder recognized the uploaded media content."""


class CorruptedAudioError(AudioDecodingError):
    """A recognized audio container could not be decoded safely."""


class InvalidAudioMetadataError(AudioDecodingError):
    """The media metadata is missing or outside supported bounds."""


class AudioLimitError(AudioDecodingError):
    """Decoded media would exceed a configured resource limit."""


def decode_audio_bytes(
    audio_bytes: bytes,
    filename: str = "upload.wav",
    *,
    max_duration_seconds: float | None = None,
    max_decoded_samples: int | None = None,
    max_source_samples: int | None = None,
    max_channels: int | None = None,
    max_sample_rate: int | None = None,
) -> np.ndarray:
    """Decode common upload containers to mono 16 kHz PCM without retaining a file."""
    if not audio_bytes:
        raise CorruptedAudioError("The uploaded audio file is empty.")

    soundfile_recognized = False
    try:
        source = io.BytesIO(audio_bytes)
        info = sf.info(source)
        soundfile_recognized = True
        _validate_source_metadata(
            frames=info.frames,
            sample_rate=info.samplerate,
            channels=info.channels,
            max_duration_seconds=max_duration_seconds,
            max_source_samples=max_source_samples,
            max_channels=max_channels,
            max_sample_rate=max_sample_rate,
        )
        source.seek(0)
        samples, sample_rate = sf.read(source, always_2d=True)
        return _validate_decoded_samples(_to_mono_16k(samples, sample_rate), max_decoded_samples)
    except AudioDecodingError:
        raise
    except Exception as error:
        if soundfile_recognized:
            raise CorruptedAudioError("The audio file is corrupted or could not be decoded.") from error

    # A malformed WAV should never be handed to slower fallback decoders. Other
    # recognized containers (notably WebM/Ogg) may legitimately require PyAV.
    if _looks_like_wav(audio_bytes):
        raise CorruptedAudioError("The audio file is corrupted or could not be decoded.")
    if not _looks_like_audio_container(audio_bytes):
        raise UnsupportedAudioFormatError("Unsupported audio format.")

    av_recognized = False
    container = None
    try:
        import av  # PyAV supports browser WebM/Opus where soundfile often cannot.
        container = av.open(io.BytesIO(audio_bytes))
        stream = next(s for s in container.streams if s.type == "audio")
        av_recognized = True
        sample_rate = int(stream.codec_context.sample_rate or 0)
        channels = int(stream.codec_context.channels or 0)
        duration = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else None
        _validate_source_metadata(
            frames=None,
            sample_rate=sample_rate,
            channels=channels,
            duration_seconds=duration,
            max_duration_seconds=max_duration_seconds,
            max_source_samples=max_source_samples,
            max_channels=max_channels,
            max_sample_rate=max_sample_rate,
        )
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SAMPLE_RATE)
        chunks = []
        source_samples = 0
        source_frames = 0
        decoded_samples = 0
        for frame in container.decode(stream):
            source_frames += frame.samples
            source_samples += frame.samples * max(channels, 1)
            _validate_source_sample_count(source_samples, max_source_samples)
            _validate_observed_duration(source_frames, sample_rate, max_duration_seconds)
            for decoded in resampler.resample(frame):
                samples = decoded.to_ndarray().reshape(-1)
                decoded_samples += len(samples)
                _validate_decoded_sample_count(decoded_samples, max_decoded_samples)
                chunks.append(samples)
        for decoded in resampler.resample(None):
            samples = decoded.to_ndarray().reshape(-1)
            decoded_samples += len(samples)
            _validate_decoded_sample_count(decoded_samples, max_decoded_samples)
            chunks.append(samples)
        if chunks:
            return np.concatenate(chunks).astype(np.float32)
        raise CorruptedAudioError("The audio file contains no decodable samples.")
    except AudioDecodingError:
        raise
    except Exception as error:
        if av_recognized:
            raise CorruptedAudioError("The audio file is corrupted or could not be decoded.") from error
    finally:
        if container is not None:
            container.close()

    # Last-resort decoder for installations with ffmpeg available to librosa.
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(audio_bytes)
        temp_path = handle.name
    try:
        duration = float(librosa.get_duration(path=temp_path))
        if duration <= 0:
            raise CorruptedAudioError("The audio file contains no decodable samples.")
        if max_duration_seconds is not None and duration > max_duration_seconds:
            raise AudioLimitError(
                f"Audio is too long. Maximum allowed duration is {max_duration_seconds:g} seconds."
            )
        samples, _ = librosa.load(temp_path, sr=TARGET_SAMPLE_RATE, mono=True)
        return _validate_decoded_samples(samples.astype(np.float32), max_decoded_samples)
    except AudioDecodingError:
        raise
    except Exception as error:
        if _looks_like_audio_container(audio_bytes):
            raise CorruptedAudioError("The audio file is corrupted or could not be decoded.") from error
        raise UnsupportedAudioFormatError("Unsupported audio format or corrupted audio content.") from error
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _validate_source_metadata(
    *,
    frames: int | None,
    sample_rate: int,
    channels: int,
    max_duration_seconds: float | None,
    max_source_samples: int | None,
    max_channels: int | None,
    max_sample_rate: int | None,
    duration_seconds: float | None = None,
) -> None:
    if sample_rate <= 0 or channels <= 0:
        raise InvalidAudioMetadataError("Audio metadata has an invalid sample rate or channel count.")
    if max_channels is not None and channels > max_channels:
        raise InvalidAudioMetadataError(f"Audio has too many channels. Maximum supported is {max_channels}.")
    if max_sample_rate is not None and sample_rate > max_sample_rate:
        raise InvalidAudioMetadataError(
            f"Audio sample rate is too high. Maximum supported is {max_sample_rate} Hz."
        )
    if duration_seconds is None and frames is not None:
        duration_seconds = frames / sample_rate
    if duration_seconds is not None:
        if duration_seconds <= 0:
            raise CorruptedAudioError("The audio file contains no decodable samples.")
        if max_duration_seconds is not None and duration_seconds > max_duration_seconds:
            raise AudioLimitError(
                f"Audio is too long. Maximum allowed duration is {max_duration_seconds:g} seconds."
            )
    if frames is not None:
        _validate_source_sample_count(frames * channels, max_source_samples)


def _validate_source_sample_count(sample_count: int, maximum: int | None) -> None:
    if maximum is not None and sample_count > maximum:
        raise AudioLimitError(f"Decoded audio is too large. Maximum allowed samples: {maximum}.")


def _validate_observed_duration(
    frame_count: int, sample_rate: int, maximum: float | None
) -> None:
    if maximum is not None and frame_count / sample_rate > maximum:
        raise AudioLimitError(f"Audio is too long. Maximum allowed duration is {maximum:g} seconds.")


def _validate_decoded_sample_count(sample_count: int, maximum: int | None) -> None:
    if maximum is not None and sample_count > maximum:
        raise AudioLimitError(f"Decoded audio is too large. Maximum allowed samples: {maximum}.")


def _validate_decoded_samples(samples: np.ndarray, maximum: int | None) -> np.ndarray:
    _validate_decoded_sample_count(len(samples), maximum)
    if not len(samples):
        raise CorruptedAudioError("The audio file contains no decodable samples.")
    if not np.all(np.isfinite(samples)):
        raise InvalidAudioMetadataError("Decoded audio contains invalid sample values.")
    return samples


def _looks_like_audio_container(data: bytes) -> bool:
    """Recognize common container signatures so malformed media is not reported as a format mismatch."""
    return (
        _looks_like_wav(data)
    ) or data.startswith((b"fLaC", b"OggS", b"ID3", b"\x1a\x45\xdf\xa3")) or data[4:8] == b"ftyp" or data[:2] in {
        b"\xff\xfb",
        b"\xff\xf3",
        b"\xff\xf2",
    }


def _looks_like_wav(data: bytes) -> bool:
    return data.startswith(b"RIFF") and data[8:12] == b"WAVE"


def normalize_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono, 16 kHz standard RMS normalization preserving full acoustic frequencies down to 50 Hz."""
    y = _to_mono_16k(samples, sample_rate)
    if not len(y):
        return y
    # Remove DC bias without distorting fundamental frequencies
    y = y - np.mean(y)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    target_rms = 10 ** (TARGET_RMS_DBFS / 20)
    if rms > 1e-5:
        y = y * min(target_rms / rms, 8.0)  # never amplify near-silence aggressively
    return np.clip(y, -0.999, 0.999).astype(np.float32)


def trim_to_speech(y: np.ndarray, aggressiveness: int = 2) -> Tuple[np.ndarray, float]:
    """Trim only leading/trailing non-speech, retaining natural pauses inside speech."""
    if not len(y):
        return y, 0.0
    try:
        import webrtcvad
        vad = webrtcvad.Vad(aggressiveness)
        frame_len = int(TARGET_SAMPLE_RATE * 0.03)
        voiced = []
        pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
        for start in range(0, len(y) - frame_len + 1, frame_len):
            voiced.append(vad.is_speech(pcm[start * 2:(start + frame_len) * 2], TARGET_SAMPLE_RATE))
        active = np.flatnonzero(voiced)
        if len(active):
            # 300 ms padding avoids deleting inhalations and word boundaries.
            pad = 10
            first, last = max(0, active[0] - pad), min(len(voiced) - 1, active[-1] + pad)
            return y[first * frame_len:min(len(y), (last + 1) * frame_len)], float(len(active) * 0.03)
    except ImportError:
        pass
    # Deterministic energy fallback if WebRTC VAD is not installed.
    frame = int(TARGET_SAMPLE_RATE * 0.03)
    energy = np.array([np.sqrt(np.mean(y[i:i + frame] ** 2) + 1e-12) for i in range(0, len(y), frame)])
    active = np.flatnonzero(energy > max(0.003, np.median(energy) * 1.8))
    if len(active):
        first, last = max(0, active[0] - 10), min(len(energy) - 1, active[-1] + 10)
        return y[first * frame:min(len(y), (last + 1) * frame)], float(len(active) * 0.03)
    return y, 0.0


def prepare_audio(samples: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, float]:
    """The single preprocessing contract for live analysis and model calibration."""
    normalized = normalize_audio(samples, sample_rate)
    return trim_to_speech(normalized)


def _to_mono_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    y = np.asarray(samples, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)
    return np.nan_to_num(y).astype(np.float32)
