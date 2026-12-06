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

import os
import sys
import math
import numpy as np
import librosa
from pathlib import Path
from typing import Dict, Any, List, Tuple
import joblib
from audio_processing import TARGET_SAMPLE_RATE, decode_audio_bytes, prepare_audio
from text_analysis import get_text_analyzer
from anti_spoof import get_pretrained_anti_spoof


# Add model directory to sys.path to resolve unpickling dependencies
MODEL_DIR = Path("C:/Users/nvr92/Desktop/SIH/model")
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from feature_extractor import extract_full_acoustic_vector, extract_fused_features, get_wavlm_model
from classifier import CalibratedVoiceShieldModel

WEIGHTS_PATH = MODEL_DIR / "weights" / "production_model.joblib"

class VoiceShieldInferenceEngine:
    def __init__(self, weights_path: Path = WEIGHTS_PATH):
        self.weights_path = weights_path
        self.model = None
        self._load_model()
        
    def _load_model(self):
        if not self.weights_path.exists():
            print(f"Notice: Model checkpoint not yet at {self.weights_path}. Will load on demand.")
            return
        print(f"Loading production model from {self.weights_path}...")
        self.model = joblib.load(self.weights_path)
        meta_clf = getattr(self.model, "meta_clf", None)
        if meta_clf is not None and not hasattr(meta_clf, "multi_class"):
            meta_clf.multi_class = "auto"
        try:
            self.wavlm_model = get_wavlm_model()
        except Exception as e:
            print(f"Notice: WavLM model loading deferred: {e}")
            self.wavlm_model = None
        print("VoiceShield model successfully loaded.")
        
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
        if self.model is None:
            self._load_model()
            if self.model is None:
                raise RuntimeError("Production model weights are not yet initialized.")
                
        # 1. Load audio bytes into 16kHz mono numpy array using robust multi-backend decoder
        decoded = decode_audio_bytes(audio_bytes, filename=filename)
        raw_duration_s = len(decoded) / TARGET_SAMPLE_RATE
        if raw_duration_s < 5.0:
            raise ValueError(f"Audio is too short ({raw_duration_s:.2f}s). Record at least 5 seconds of speech.")
        y, voiced_seconds = prepare_audio(decoded, TARGET_SAMPLE_RATE)
        sr = TARGET_SAMPLE_RATE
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
        median_risk = float(np.median(risk_scores))
        mean_risk = float(np.mean(risk_scores))
        
        # 50% weight on median, 50% on mean for robust aggregate risk
        agg_risk = int(np.round(0.50 * median_risk + 0.50 * mean_risk))
        agg_risk = max(1, min(99, agg_risk))
        
        # 5. Optional text transcription & speech-style signal (STRICTLY ISOLATED EXPLAINABILITY).
        # STRICT REQUIREMENT: Speech style risk is NEVER blended into the acoustic ai_risk_percent!
        try:
            text_result = get_text_analyzer().analyze(decoded)
        except Exception:
            text_result = {
                "transcription": "", "transcription_language": "unknown",
                "speech_style_risk": None, "speech_style_status": "unavailable",
                "speech_style_note": "Speech-to-text analyzer not active."
            }
        pretrained_audio_risk = None
        try:
            pretrained_audio_risk = get_pretrained_anti_spoof().predict_risk(decoded)
        except Exception:
            pass

        # 6. Aggregate Verdict & Confidence
        if agg_risk >= 62:
            verdict = "Likely AI-Generated"
        elif agg_risk <= 38:
            verdict = "Likely Human"
        else:
            verdict = "Uncertain / Inconclusive"
            
        dist_from_mid = abs(agg_risk - 50.0) / 50.0
        confidence = int(np.round(55 + dist_from_mid * 43))
        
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
