"""Lazy speech transcription and English speech-style analysis for VoiceShield."""
from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np

WHISPER_MODEL = os.getenv("VOICESHIELD_WHISPER_MODEL", "base")
STYLE_MODEL = os.getenv("VOICESHIELD_STYLE_MODEL", "openai-community/roberta-base-openai-detector")


class SpeechTextAnalyzer:
    """Loads large NLP models only on the first analysis request, not at startup."""
    def __init__(self) -> None:
        self._whisper = None
        self._style_classifier = None

    def _transcriber(self):
        if self._whisper is None:
            from faster_whisper import WhisperModel
            self._whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        return self._whisper

    def _classifier(self):
        if self._style_classifier is None:
            from transformers import pipeline
            self._style_classifier = pipeline("text-classification", model=STYLE_MODEL, device=-1)
        return self._style_classifier

    def analyze(self, audio: np.ndarray) -> Dict[str, Any]:
        """Return transcript plus conservative style evidence.

        The selected detector is English/GPT-2-era only, so it is never applied
        to Hindi or Gujarati speech and never treated as standalone proof.
        """
        try:
            segments, info = self._transcriber().transcribe(
                audio, beam_size=1, vad_filter=False, condition_on_previous_text=False
            )
            transcript = " ".join(segment.text.strip() for segment in segments).strip()
            language = info.language or "unknown"
        except Exception as exc:
            return {
                "transcription": "", "transcription_language": "unknown",
                "speech_style_risk": None, "speech_style_status": "unavailable",
                "speech_style_note": "Speech-to-text model is unavailable; acoustic result only."
            }

        word_count = len(transcript.split())
        if language != "en" or word_count < 4:
            reason = "Speech-style detector is calibrated for English only." if language != "en" else "Too little transcribed speech for a reliable style score."
            return {
                "transcription": transcript, "transcription_language": language,
                "speech_style_risk": None, "speech_style_status": "not_applicable",
                "speech_style_note": reason
            }

        try:
            result = self._classifier()(transcript, truncation=True, max_length=512)[0]
            # Model labels are Fake / Real. Convert either label safely.
            probability = float(result["score"])
            fake_probability = probability if result["label"].lower() == "fake" else 1.0 - probability
            return {
                "transcription": transcript, "transcription_language": language,
                "speech_style_risk": round(100 * fake_probability, 1),
                "speech_style_status": "available",
                "speech_style_note": "English text-style signal; supporting evidence only."
            }
        except Exception:
            return {
                "transcription": transcript, "transcription_language": language,
                "speech_style_risk": None, "speech_style_status": "unavailable",
                "speech_style_note": "Speech-style model is unavailable; acoustic result only."
            }


_analyzer: SpeechTextAnalyzer | None = None


def get_text_analyzer() -> SpeechTextAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = SpeechTextAnalyzer()
    return _analyzer
