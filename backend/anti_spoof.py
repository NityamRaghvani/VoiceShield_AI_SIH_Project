"""Pretrained waveform anti-spoofing inference, loaded only when first needed."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

MODEL_ID = os.getenv("VOICESHIELD_ANTISPOOF_MODEL", "0xmola/wavlm-deepfake-audio-forensics")
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 4 * SAMPLE_RATE


class PretrainedAntiSpoof:
    def __init__(self) -> None:
        self.extractor = None
        self.model = None

    def _load(self) -> None:
        if self.model is None:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            self.extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
            self.model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
            self.model.eval()

    def predict_risk(self, audio: np.ndarray) -> Optional[float]:
        """Return p75 spoof probability over 4-second waveform windows."""
        try:
            import torch
            self._load()
            windows = []
            for start in range(0, len(audio), WINDOW_SAMPLES // 2):
                chunk = audio[start:start + WINDOW_SAMPLES]
                if len(chunk) < SAMPLE_RATE:  # avoid very short trailing fragments
                    continue
                if len(chunk) < WINDOW_SAMPLES:
                    chunk = np.pad(chunk, (0, WINDOW_SAMPLES - len(chunk)))
                windows.append(chunk)
                if start + WINDOW_SAMPLES >= len(audio):
                    break
            if not windows:
                return None
            scores = []
            spoof_index = self.model.config.label2id.get("spoof")
            if spoof_index is None:
                spoof_index = next((int(key) for key, label in self.model.config.id2label.items()
                                    if str(label).lower() == "spoof"), None)
            if spoof_index is None:
                return None
            for chunk in windows:
                inputs = self.extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
                with torch.no_grad():
                    probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0]
                scores.append(float(probabilities[int(spoof_index)].item()) * 100)
            return round(float(np.percentile(scores, 75)), 1)
        except Exception:
            # The existing calibrated model remains usable when an offline host
            # has not downloaded the optional pretrained checkpoint.
            return None


_detector: PretrainedAntiSpoof | None = None


def get_pretrained_anti_spoof() -> PretrainedAntiSpoof:
    global _detector
    if _detector is None:
        _detector = PretrainedAntiSpoof()
    return _detector
