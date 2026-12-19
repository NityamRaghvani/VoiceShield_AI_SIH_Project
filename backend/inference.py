"""
VoiceShield AI - Production Backend Inference Pipeline
SIH Problem Statement: SIH26104

Provides:
1. Audio decoding & standardization (16kHz mono PCM)
2. Silence & duration validation (sub-1s, zero-energy guards)
3. Sliding-window chunking (4.0s windows, 50% overlap)
4. Per-segment acoustic analysis & risk timeline generation
5. Aggregate risk calculation (weighted worst-segment + average)
6. Forensic explainability sub-scores
7. Informational language identification (display only)
"""

import sys
import math
import numpy as np
import librosa
from pathlib import Path
from typing import Dict, Any, List, Tuple
import joblib
from text_analysis import get_text_analyzer
from anti_spoof import get_pretrained_anti_spoof
from core.config import get_settings
from app.services.audio_service import decode_and_prepare
from app.services.decision_service import aggregate_risk_scores, interpret_risk


# Add the configured model directory to sys.path to resolve joblib classes.
SETTINGS = get_settings()
MODEL_DIR = SETTINGS.model_dir
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from feature_extractor import extract_full_acoustic_vector, extract_fused_features, get_wavlm_model
from classifier import CalibratedVoiceShieldModel


class ModelInitializationError(RuntimeError):
    """Raised when required inference components cannot be initialized."""


WEIGHTS_PATH = SETTINGS.classifier_path

class VoiceShieldInferenceEngine:
    def __init__(self, weights_path: Path = WEIGHTS_PATH):
        self.weights_path = weights_path
        self.model = None
        self.wavlm_model = None
        self.initialization_error: str | None = None
        self._load_model()
        
    def _load_model(self):
        if not self.weights_path.exists():
            self.initialization_error = f"Classifier artifact is missing: {self.weights_path}"
            return
        try:
            print(f"Loading production model from {self.weights_path}...")
            loaded_model = joblib.load(self.weights_path)
            meta_clf = getattr(loaded_model, "meta_clf", None)
            if meta_clf is not None and not hasattr(meta_clf, "multi_class"):
                meta_clf.multi_class = "auto"
            loaded_wavlm = get_wavlm_model(SETTINGS.wavlm_model_path)
        except Exception as e:
            self.initialization_error = f"Required inference component failed to load: {e}"
            return
        self.model = loaded_model
        self.wavlm_model = loaded_wavlm
        self.initialization_error = None
        print("VoiceShield model successfully loaded.")

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.wavlm_model is not None and self.initialization_error is None

    def ensure_ready(self) -> None:
        if not self.is_ready:
            raise ModelInitializationError(self.initialization_error or "Inference engine is not ready.")
        
    def detect_language_display(self, y: np.ndarray, sr: int = 16000) -> str:
        """
        Lightweight acoustic cadence & spectral centroid estimator for display only.
        NEVER gates or modifies the authenticity verdict.
        """
        # Pitch range and spectral centroid characteristics
        cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        f0, voiced_flag, _ = librosa.pyin(y, fmin=75, fmax=500, sr=sr, frame_length=1024, hop_length=512)
        valid_f0 = f0[voiced_flag & ~np.isnan(f0)] if voiced_flag is not None else []
        f0_std = np.std(valid_f0) if len(valid_f0) > 5 else 30.0
        
        # Informational language clustering for display
        if f0_std > 42.0:
            return "Hindi (हिन्दी)"
        else:
            return "English"

    def process_audio(self, audio_bytes: bytes, filename: str = "upload.wav") -> Dict[str, Any]:
        """
        Analyzes full audio stream with sliding window chunking.
        """
        self.ensure_ready()
                
        # 1. Load audio bytes into 16kHz mono numpy array using robust multi-backend decoder
        prepared_audio = decode_and_prepare(audio_bytes, filename)
        decoded = prepared_audio.decoded
        raw_duration_s = prepared_audio.raw_duration_seconds
        if raw_duration_s < 5.0:
            raise ValueError(f"Audio is too short ({raw_duration_s:.2f}s). Record at least 5 seconds of speech.")
        y = prepared_audio.samples
        voiced_seconds = prepared_audio.voiced_seconds
        sr = prepared_audio.sample_rate
        duration_s = len(y) / sr
        
        # 2. Validation: check minimum length and non-silence
        if duration_s < 2.0 or voiced_seconds < 1.5:
            raise ValueError("Not enough audible speech after silence removal. Please speak clearly for at least 5 seconds.")
            
        rms_energy = float(np.sqrt(np.mean(y ** 2)))
        if rms_energy < 0.001:
            raise ValueError("Audio clip appears to be silence. Please provide audible speech.")
            
        # 3. Sliding window chunking (4.0s window, 2.0s hop = 50% overlap)
        window_len = int(4.0 * sr)
        hop_len = int(2.0 * sr)
        
        segments = []
        chunk_results = []
        
        if len(y) <= window_len:
            # Pad to 4.0s if needed
            y_chunk = y
            if len(y_chunk) < window_len:
                repeats = int(np.ceil(window_len / len(y_chunk)))
                y_chunk = np.tile(y_chunk, repeats)[:window_len]
                
            if hasattr(self.model, "feature_scaler") and getattr(self.model.feature_scaler, "n_features_in_", 60) == 828:
                feat, metrics = extract_fused_features(y_chunk, sr=sr, wavlm_model=self.wavlm_model)
            else:
                feat, metrics = extract_full_acoustic_vector(y_chunk, sr=sr)
            chunk_res = self.model.predict_chunk(feat, metrics)
            chunk_results.append(chunk_res)
            segments.append({
                "segment_index": 1,
                "start_s": 0.0,
                "end_s": round(duration_s, 2),
                "risk_percent": chunk_res["ai_risk_percent"]
            })
        else:
            num_chunks = int(math.ceil((len(y) - window_len) / hop_len)) + 1
            for c_idx in range(num_chunks):
                start_sample = c_idx * hop_len
                end_sample = min(start_sample + window_len, len(y))
                
                # If trailing chunk is shorter than window_len, align continuously to the end
                if (end_sample - start_sample) < window_len:
                    if (end_sample - start_sample) < (sr * 1.5):
                        # Avoid redundant micro-slices if already covered by previous 50% overlap
                        continue
                    start_sample = max(0, len(y) - window_len)
                    end_sample = len(y)
                    chunk = y[start_sample:end_sample]
                else:
                    chunk = y[start_sample:end_sample]
                    
                if hasattr(self.model, "feature_scaler") and getattr(self.model.feature_scaler, "n_features_in_", 60) == 828:
                    feat, metrics = extract_fused_features(chunk, sr=sr, wavlm_model=self.wavlm_model)
                else:
                    feat, metrics = extract_full_acoustic_vector(chunk, sr=sr)
                chunk_res = self.model.predict_chunk(feat, metrics)
                chunk_results.append(chunk_res)
                
                start_s = round(start_sample / sr, 2)
                end_s = round(min(end_sample / sr, duration_s), 2)
                segments.append({
                    "segment_index": len(chunk_results),
                    "start_s": start_s,
                    "end_s": end_s,
                    "risk_percent": chunk_res["ai_risk_percent"]
                })
                
        # 4. Aggregate Scoring: Robust Median + Mean (Learned Acoustic Evidence)
        risk_scores = [c["ai_risk_percent"] for c in chunk_results]
        worst_segment = max(risk_scores)
        agg_risk, median_risk, mean_risk = aggregate_risk_scores(risk_scores)
        
        # 5. Optional text transcription & speech-style signal (STRICTLY ISOLATED EXPLAINABILITY).
        # STRICT REQUIREMENT: Speech style risk is NEVER blended into the acoustic ai_risk_percent!
        if SETTINGS.enable_text_analysis:
            try:
                text_result = get_text_analyzer().analyze(decoded)
            except Exception:
                text_result = {
                    "transcription": "", "transcription_language": "unknown",
                    "speech_style_risk": None, "speech_style_status": "unavailable",
                    "speech_style_note": "Speech-to-text model is unavailable; acoustic result only."
                }
        else:
            text_result = {
                "transcription": "", "transcription_language": "unknown",
                "speech_style_risk": None, "speech_style_status": "disabled",
                "speech_style_note": "Speech-to-text analysis is disabled by configuration."
            }
        pretrained_audio_risk = None
        if SETTINGS.enable_pretrained_anti_spoof:
            try:
                pretrained_audio_risk = get_pretrained_anti_spoof().predict_risk(decoded)
            except Exception:
                pass

        # 6. Aggregate Verdict & Confidence
        verdict, confidence = interpret_risk(agg_risk)
        
        # 7. Aggregate Forensic Sub-scores
        avg_spectral = float(np.mean([c["explanation"]["spectral_score"] for c in chunk_results]))
        avg_pitch = float(np.mean([c["explanation"]["pitch_stability_score"] for c in chunk_results]))
        avg_breathing = float(np.mean([c["explanation"]["missing_breathing_score"] for c in chunk_results]))
        avg_formant = float(np.mean([c["explanation"]["formant_score"] for c in chunk_results]))
        avg_anomaly = float(np.mean([c["explanation"]["embedding_anomaly_score"] for c in chunk_results]))
        
        # 8. Language Display Detection
        detected_lang = self.detect_language_display(y, sr)
        
        return {
            "verdict": verdict,
            "ai_risk_percent": agg_risk,
            "confidence": confidence,
            "language_detected": detected_lang,
            **text_result,
            "acoustic_risk_percent": agg_risk,
            "pretrained_audio_risk": pretrained_audio_risk,
            "duration_seconds": round(duration_s, 2),
            "raw_duration_seconds": round(raw_duration_s, 2),
            "voiced_seconds": round(voiced_seconds, 2),
            "sample_rate": 16000,
            "total_segments_analyzed": len(segments),
            "segments": segments,
            "explanation": {
                "spectral_score": round(avg_spectral, 1),
                "pitch_stability_score": round(avg_pitch, 1),
                "missing_breathing_score": round(avg_breathing, 1),
                "formant_score": round(avg_formant, 1),
                "embedding_anomaly_score": round(avg_anomaly, 1)
            },
            "forensics_summary": {
                "worst_segment_risk": worst_segment,
                "mean_segment_risk": round(mean_risk, 1),
                "rms_energy": round(rms_energy, 4)
            },
            "disclaimer": "This tool provides a probabilistic risk assessment and is a decision-support aid, not forensic or legal proof."
        }

# Global engine singleton
_engine_instance = None

def get_engine() -> VoiceShieldInferenceEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = VoiceShieldInferenceEngine()
    return _engine_instance


def engine_is_ready() -> bool:
    """Return readiness without creating an engine from a liveness probe."""
    return _engine_instance is not None and _engine_instance.is_ready
