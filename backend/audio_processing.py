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


def decode_audio_bytes(audio_bytes: bytes, filename: str = "upload.wav") -> np.ndarray:
    """Decode common upload containers to mono 16 kHz PCM without retaining a file."""
    try:
        samples, sample_rate = sf.read(io.BytesIO(audio_bytes), always_2d=True)
        return _to_mono_16k(samples, sample_rate)
    except Exception:
        pass
    try:
        import av  # PyAV supports browser WebM/Opus where soundfile often cannot.
        container = av.open(io.BytesIO(audio_bytes))
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SAMPLE_RATE)
        chunks = []
        for frame in container.decode(stream):
            chunks.extend(frame.to_ndarray().reshape(-1) for frame in resampler.resample(frame))
        chunks.extend(frame.to_ndarray().reshape(-1) for frame in resampler.resample(None))
        container.close()
        if chunks:
            return np.concatenate(chunks).astype(np.float32)
    except Exception:
        pass
    # Last-resort decoder for installations with ffmpeg available to librosa.
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(audio_bytes)
        temp_path = handle.name
    try:
        samples, _ = librosa.load(temp_path, sr=TARGET_SAMPLE_RATE, mono=True)
        return samples.astype(np.float32)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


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
