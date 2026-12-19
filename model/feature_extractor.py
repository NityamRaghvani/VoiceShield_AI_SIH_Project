"""
VoiceShield AI - Acoustic Feature Extractor (Phase 2)
Language-Agnostic Forensic Voice Authenticity Feature Extraction
SIH Problem Statement: SIH26104

Extracts physical and statistical acoustic properties of human vs AI speech:
1. Pitch Micro-tremor, Jitter & Shimmer (Prosodic & physiological continuity)
2. Spectral Discontinuity, Roll-off & Vocoder Comb-filtering Artifacts
3. Micro-breathing & Silence Dynamics (Pause air-flow vs synthetic silence)
4. Formant Dynamics & Vocal Tract Bandwidths (LPC modeling)
5. LFCC (Linear Frequency Cepstral Coefficients) capturing high-frequency vocoder artifacts
"""

import numpy as np
import scipy.signal as signal
import librosa
import torch
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

from core.config import get_settings

_WAVLM_MODEL = None

def get_wavlm_model(model_path: Optional[Path] = None):
    """Load the provisioned WavLM snapshot without allowing network access."""
    global _WAVLM_MODEL
    if _WAVLM_MODEL is None:
        from transformers import WavLMModel
        resolved_path = Path(model_path or get_settings().wavlm_model_path)
        if not resolved_path.is_dir():
            raise FileNotFoundError(
                f"Provisioned WavLM model directory is missing: {resolved_path}. "
                "Set VOICESHIELD_WAVLM_MODEL_PATH to a local model snapshot."
            )
        _WAVLM_MODEL = WavLMModel.from_pretrained(
            str(resolved_path), local_files_only=True
        )
        _WAVLM_MODEL.eval()
    return _WAVLM_MODEL

def extract_wavlm_embedding(y: np.ndarray, sr: int = 16000, model=None) -> np.ndarray:
    """Extract 768-dim temporal mean-pooled representation from pretrained WavLM backbone."""
    if model is None:
        model = get_wavlm_model()
    if sr != 16000:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    
    # Ensure min length
    if len(y) < 1600:
        y = np.pad(y, (0, 1600 - len(y)))
    
    with torch.no_grad():
        t_y = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
        out = model(t_y)
        emb = out.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()
    return emb.astype(np.float32)

def extract_pitch_features(y: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """
    Analyzes fundamental frequency (F0), local pitch perturbation (jitter),
    and amplitude perturbation (shimmer).
    Tracks deep male voices accurately by setting fmin=50.0 Hz (preventing deep voices from
    falsely dropping into unvoiced noise) and fmax=450.0 Hz.
    Uses short-hold interpolation for NaN/unvoiced gaps to prevent extreme false jitter spikes.
    """
    # 1. Track fundamental frequency down to 50 Hz with 450 Hz ceiling
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=50.0,
        fmax=450.0,
        sr=sr,
        frame_length=1024,
        hop_length=256
    )
    
    if voiced_flag is None or len(voiced_flag) == 0 or np.sum(voiced_flag) == 0:
        return {
            "f0_mean": 150.0,
            "f0_std": 0.0,
            "pitch_jitter": 0.0,
            "pitch_shimmer": 0.0,
            "voicing_fraction": 0.0,
            "pitch_smoothness": 1.0
        }
        
    # 2. Short-hold interpolation fallback for unvoiced / NaN gaps
    interpolated_f0 = f0.copy()
    first_valid = 150.0
    for val in interpolated_f0:
        if not np.isnan(val) and val > 0:
            first_valid = float(val)
            break
            
    last_valid = first_valid
    for i in range(len(interpolated_f0)):
        if np.isnan(interpolated_f0[i]) or interpolated_f0[i] <= 0:
            interpolated_f0[i] = last_valid
        else:
            last_valid = float(interpolated_f0[i])
            
    valid_f0 = interpolated_f0
    if len(valid_f0) < 5:
        return {
            "f0_mean": float(first_valid),
            "f0_std": 0.0,
            "pitch_jitter": 0.0,
            "pitch_shimmer": 0.0,
            "voicing_fraction": 0.0,
            "pitch_smoothness": 1.0
        }
        
    f0_mean = float(np.mean(valid_f0))
    f0_std = float(np.std(valid_f0))
    voicing_fraction = float(np.sum(voiced_flag) / len(voiced_flag))
    
    # Jitter: relative mean absolute difference between consecutive pitch periods
    diffs = np.abs(np.diff(valid_f0))
    jitter = float(np.mean(diffs) / (f0_mean + 1e-8))
    
    # Shimmer: local amplitude variation across voiced frames
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    valid_rms = rms[:len(voiced_flag)][voiced_flag]
    if len(valid_rms) > 3:
        amp_diffs = np.abs(np.diff(valid_rms))
        shimmer = float(np.mean(amp_diffs) / (np.mean(valid_rms) + 1e-8))
    else:
        shimmer = 0.0
        
    # Pitch smoothness: curvature of F0 trajectory
    if len(valid_f0) > 4:
        f0_curvature = np.mean(np.abs(np.diff(valid_f0, n=2)))
        pitch_smoothness = float(1.0 / (1.0 + f0_curvature / 10.0))
    else:
        pitch_smoothness = 0.5
        
    return {
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "pitch_jitter": jitter,
        "pitch_shimmer": shimmer,
        "voicing_fraction": voicing_fraction,
        "pitch_smoothness": pitch_smoothness
    }

def extract_spectral_artifacts(y: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """
    Analyzes spectral continuity, vocoder comb-filtering, and high-frequency roll-off.
    Vocoders (HiFi-GAN, MelGAN, WaveGlow) typically exhibit:
    - Anomalous energy dips or sharp cutoffs above 6-8kHz
    - High spectral flux variance across frame hops
    - Spectral flatness irregularities
    """
    # 1. Spectral Centroid and Bandwidth
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    
    # 2. Spectral Rolloff (85% and 95%)
    rolloff_85 = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85, n_fft=1024, hop_length=256)[0]
    rolloff_95 = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.95, n_fft=1024, hop_length=256)[0]
    
    # 3. Spectral Flatness
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    
    # 4. High-frequency Energy Ratio (>6kHz vs <6kHz)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hf_mask = freqs >= 6000
    lf_mask = (freqs >= 300) & (freqs < 4000)
    
    hf_energy = np.sum(S[hf_mask, :]) + 1e-10
    lf_energy = np.sum(S[lf_mask, :]) + 1e-10
    hf_ratio = float(hf_energy / lf_energy)
    
    # 5. Spectral Flux (frame-to-frame change)
    flux = np.sqrt(np.mean(np.diff(S, axis=1) ** 2)) if S.shape[1] > 1 else 0.0
    
    # 6. Periodic Comb Ripple (correlation of spectral envelope)
    mean_spectrum = np.mean(S, axis=1)
    if len(mean_spectrum) > 20:
        spec_diff = np.diff(mean_spectrum)
        comb_ripple = float(np.std(spec_diff) / (np.mean(np.abs(spec_diff)) + 1e-8))
    else:
        comb_ripple = 0.0
        
    return {
        "spectral_centroid_mean": float(np.mean(spec_cent)),
        "spectral_bandwidth_mean": float(np.mean(spec_bw)),
        "spectral_rolloff_85": float(np.mean(rolloff_85)),
        "spectral_rolloff_95": float(np.mean(rolloff_95)),
        "spectral_flatness_mean": float(np.mean(flatness)),
        "high_freq_ratio": hf_ratio,
        "spectral_flux": float(flux),
        "comb_ripple": comb_ripple
    }

def extract_silence_micro_breathing(y: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """
    Examines unvoiced frames and pause segments.
    Natural human speech contains micro-inhalations, glottal release air, and ambient acoustic floor.
    Synthetic TTS models frequently zero out pause intervals or insert sterile comfort noise.
    """
    frame_len = 512
    hop_len = 256
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len)[0]
    
    mean_rms = np.mean(rms) + 1e-10
    silence_thresh = mean_rms * 0.12
    pause_frames = rms < silence_thresh
    
    pause_fraction = float(np.sum(pause_frames) / len(pause_frames))
    
    if np.sum(pause_frames) > 3:
        pause_energies = rms[pause_frames]
        # In digital black/truncated synthetic pauses, variance is extremely low
        pause_energy_std = float(np.std(pause_energies) / (np.mean(pause_energies) + 1e-8))
        pause_energy_min = float(np.min(pause_energies))
    else:
        pause_energy_std = 0.0
        pause_energy_min = float(np.min(rms))
        
    # Zero-crossing rate in low-energy regions (airflow creates low-frequency turbulent ZCR)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_len, hop_length=hop_len)[0]
    pause_zcr = zcr[:len(pause_frames)][pause_frames]
    pause_zcr_mean = float(np.mean(pause_zcr)) if len(pause_zcr) > 0 else float(np.mean(zcr))
    
    return {
        "pause_fraction": pause_fraction,
        "pause_energy_std": pause_energy_std,
        "pause_energy_min": pause_energy_min,
        "pause_zcr_mean": pause_zcr_mean
    }

def extract_formant_dynamics(y: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """
    Estimates Linear Predictive Coding (LPC) vocal tract resonances (Formants F1-F4).
    Natural human formants follow organic articulatory trajectories.
    Synthetic speech often exhibits static formant bandwidths or unnatural transitions.
    """
    # Downsample to 8kHz to focus on human speech formant range (0 - 4000 Hz)
    y_8k = librosa.resample(y, orig_sr=sr, target_sr=8000)
    
    # Pre-emphasis
    y_pre = signal.lfilter([1, -0.97], [1], y_8k)
    
    # 10th-order LPC on active speech
    window_len = int(0.025 * 8000) # 25ms
    hop = int(0.010 * 8000) # 10ms
    formant_tracks = []
    
    for i in range(0, len(y_pre) - window_len, hop * 4): # Sample every 40ms
        frame = y_pre[i:i+window_len] * np.hamming(window_len)
        if np.std(frame) < 0.005:
            continue
        try:
            a = librosa.lpc(frame, order=10)
            roots = np.roots(a)
            roots = [r for r in roots if np.imag(r) >= 0]
            angz = np.arctan2(np.imag(roots), np.real(roots))
            freqs = sorted(angz * (8000.0 / (2 * np.pi)))
            # Formants are typically in [200, 3800]
            valid_f = [f for f in freqs if 200 < f < 3800]
            if len(valid_f) >= 3:
                formant_tracks.append(valid_f[:3])
        except Exception:
            continue
            
    if len(formant_tracks) >= 3:
        arr = np.array(formant_tracks)
        f1_mean = float(np.mean(arr[:, 0]))
        f2_mean = float(np.mean(arr[:, 1]))
        f1_std = float(np.std(arr[:, 0]))
        f2_std = float(np.std(arr[:, 1]))
        f1_f2_ratio = float(f2_mean / (f1_mean + 1e-6))
    else:
        f1_mean, f2_mean = 500.0, 1500.0
        f1_std, f2_std = 50.0, 150.0
        f1_f2_ratio = 3.0
        
    return {
        "formant_f1_mean": f1_mean,
        "formant_f2_mean": f2_mean,
        "formant_f1_std": f1_std,
        "formant_f2_std": f2_std,
        "formant_f1_f2_ratio": f1_f2_ratio
    }

def extract_lfcc_features(y: np.ndarray, sr: int = 16000, n_lfcc: int = 20) -> np.ndarray:
    """
    Linear Frequency Cepstral Coefficients (LFCC) - ASVspoof standard.
    Unlike MFCCs which compress high frequencies via Mel scale, LFCC uses linear filterbanks,
    preserving high-frequency vocoder phase and harmonic artifacts.
    """
    n_fft = 1024
    hop_length = 256
    # Compute linear spectrogram
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    
    # Linear filterbank
    n_filters = 40
    linear_filters = np.zeros((n_filters, n_fft // 2 + 1))
    f_min, f_max = 0, sr / 2
    filter_freqs = np.linspace(f_min, f_max, n_filters + 2)
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    
    for i in range(n_filters):
        f_left = filter_freqs[i]
        f_center = filter_freqs[i+1]
        f_right = filter_freqs[i+2]
        
        # Up-slope
        up = (fft_freqs - f_left) / (f_center - f_left + 1e-8)
        # Down-slope
        down = (f_right - fft_freqs) / (f_right - f_center + 1e-8)
        
        tri = np.maximum(0, np.minimum(up, down))
        linear_filters[i] = tri
        
    # Filter energy
    filtered_energy = np.dot(linear_filters, S)
    log_energy = np.log(filtered_energy + 1e-10)
    
    # Discrete Cosine Transform (DCT Type II)
    from scipy.fftpack import dct
    lfcc = dct(log_energy, type=2, axis=0, norm='ortho')[:n_lfcc, :]
    
    # Compute mean, standard deviation, delta, and delta-delta
    lfcc_mean = np.mean(lfcc, axis=1)
    lfcc_std = np.std(lfcc, axis=1)
    
    delta = librosa.feature.delta(lfcc) if lfcc.shape[1] > 3 else np.zeros_like(lfcc)
    delta_mean = np.mean(delta, axis=1)
    
    combined = np.concatenate([lfcc_mean, lfcc_std, delta_mean])
    return combined.astype(np.float32)

def extract_full_acoustic_vector(y: np.ndarray, sr: int = 16000) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extracts complete unified feature vector and explainability sub-scores.
    Returns:
    - feature_vector: 1D numpy array of normalized acoustic features
    - sub_metrics: Dict of raw interpretable forensic metrics
    """
    pitch = extract_pitch_features(y, sr)
    spectral = extract_spectral_artifacts(y, sr)
    silence = extract_silence_micro_breathing(y, sr)
    formants = extract_formant_dynamics(y, sr)
    lfcc = extract_lfcc_features(y, sr, n_lfcc=14) # 14 * 3 = 42 features
    
    # Classical acoustic scalars (18 features)
    classical = np.array([
        pitch["f0_mean"] / 300.0,
        pitch["f0_std"] / 80.0,
        pitch["pitch_jitter"] * 50.0,
        pitch["pitch_shimmer"] * 20.0,
        pitch["voicing_fraction"],
        pitch["pitch_smoothness"],
        
        spectral["spectral_centroid_mean"] / 4000.0,
        spectral["spectral_bandwidth_mean"] / 3000.0,
        spectral["spectral_rolloff_85"] / 5000.0,
        spectral["spectral_flatness_mean"] * 100.0,
        spectral["high_freq_ratio"] * 10.0,
        spectral["spectral_flux"] / 10.0,
        spectral["comb_ripple"],
        
        silence["pause_fraction"],
        silence["pause_energy_std"],
        silence["pause_zcr_mean"] * 10.0,
        
        formants["formant_f1_std"] / 100.0,
        formants["formant_f2_std"] / 200.0
    ], dtype=np.float32)
    
    # Combined vector: 18 classical + 42 LFCC = 60 dimensions
    feature_vector = np.concatenate([classical, lfcc])
    
    sub_metrics = {
        **pitch,
        **spectral,
        **silence,
        **formants
    }
    
    return feature_vector, sub_metrics

def extract_fused_features(y: np.ndarray, sr: int = 16000, wavlm_model=None) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extracts 828-dimensional fused feature representation:
    - 768-dim WavLM self-supervised speech representation
    - 60-dim Classical forensic physical features (LFCC, jitter, shimmer, breathing, formants)
    Returns:
    - fused_vector: (828,) float32 numpy array
    - sub_metrics: Dict of interpretable DSP explainability metrics
    """
    dsp_feat, sub_metrics = extract_full_acoustic_vector(y, sr=sr)
    wavlm_emb = extract_wavlm_embedding(y, sr=sr, model=wavlm_model)
    fused_vector = np.concatenate([wavlm_emb, dsp_feat]).astype(np.float32)
    return fused_vector, sub_metrics

def apply_audio_augmentations(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    On-the-fly multi-condition audio augmentation for training:
    1. Additive environmental noise (café/street/office simulation with varying SNR).
    2. Telephony simulation: 300-3400 Hz bandpass + G.711 mu-law companding.
    3. Codec compression: simulated lossy MP3/Opus MDCT quantization and cutoff.
    """
    aug_y = y.copy().astype(np.float32)
    choice = np.random.choice(["noise", "telephony", "compression", "clean"], p=[0.35, 0.30, 0.20, 0.15])
    
    if choice == "noise":
        # Simulate cafe / office / street noise via colored & ambient Gaussian profiles
        noise_type = np.random.choice(["office", "cafe", "street"])
        snr_db = np.random.uniform(8.0, 22.0)
        signal_power = np.mean(aug_y ** 2) + 1e-12
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        raw_noise = np.random.normal(0, 1.0, size=len(aug_y)).astype(np.float32)
        
        if noise_type == "office":
            # Low-frequency HVAC rumble + diffuse hiss (lowpass 500 Hz + highpass 2000 Hz blend)
            b_low, a_low = signal.butter(2, 500.0 / (sr / 2.0), btype='low')
            filtered_noise = signal.lfilter(b_low, a_low, raw_noise) * 0.8
        elif noise_type == "cafe":
            # Mid-frequency babble contour (bandpass 300-3000 Hz)
            b_mid, a_mid = signal.butter(2, [300.0 / (sr / 2.0), 3000.0 / (sr / 2.0)], btype='band')
            filtered_noise = signal.lfilter(b_mid, a_mid, raw_noise)
        else: # street
            # Broader spectrum with low-frequency rumble
            b_rumble, a_rumble = signal.butter(3, 800.0 / (sr / 2.0), btype='low')
            filtered_noise = signal.lfilter(b_rumble, a_rumble, raw_noise) * 0.9
            
        cur_pow = np.mean(filtered_noise ** 2) + 1e-12
        scaled_noise = filtered_noise * np.sqrt(noise_power / cur_pow)
        aug_y = aug_y + scaled_noise
        
    elif choice == "telephony":
        # 1. 300-3400 Hz PSTN/Cellular bandpass
        nyq = sr / 2.0
        low = 300.0 / nyq
        high = 3400.0 / nyq
        b, a = signal.butter(4, [low, high], btype='band')
        filtered = signal.lfilter(b, a, aug_y)
        
        # 2. Downsample to 8 kHz and upsample back (sampling rate decimation artifact)
        num_8k = int(len(filtered) * 8000 / sr)
        if num_8k > 10:
            downsampled = signal.resample(filtered, num_8k)
            upsampled = signal.resample(downsampled, len(aug_y))
        else:
            upsampled = filtered
            
        # 3. G.711 mu-law companding & 8-bit quantization
        mu = 255.0
        peak = np.max(np.abs(upsampled)) + 1e-8
        y_norm = np.clip(upsampled / peak, -1.0, 1.0)
        y_comp = np.sign(y_norm) * np.log(1.0 + mu * np.abs(y_norm)) / np.log(1.0 + mu)
        quantized = np.round(y_comp * 128.0) / 128.0
        y_exp = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
        aug_y = (y_exp * peak).astype(np.float32)
        
    elif choice == "compression":
        # Simulated MP3 / Opus cutoff (5.5 kHz to 7.5 kHz) + high-frequency MDCT quantization
        cutoff = np.random.uniform(5500.0, 7500.0)
        low = min(cutoff / (sr / 2.0), 0.95)
        b, a = signal.butter(4, low, btype='low')
        filtered = signal.lfilter(b, a, aug_y)
        
        # Light STFT-domain frequency masking / quantization
        f, t, Zxx = signal.stft(filtered, fs=sr, nperseg=512, noverlap=256)
        quant_factor = np.random.uniform(1.5, 4.0)
        Zxx_quant = np.round(Zxx / quant_factor) * quant_factor
        _, reconstructed = signal.istft(Zxx_quant, fs=sr, nperseg=512, noverlap=256)
        if len(reconstructed) < len(aug_y):
            aug_y = np.pad(reconstructed, (0, len(aug_y) - len(reconstructed))).astype(np.float32)
        else:
            aug_y = reconstructed[:len(aug_y)].astype(np.float32)
            
    # Normalize peak amplitude
    max_val = np.max(np.abs(aug_y)) + 1e-8
    if max_val > 0.01:
        aug_y = aug_y / max_val * 0.95
    return aug_y.astype(np.float32)
