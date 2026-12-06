<div align="center">

# 🛡️ VoiceShield AI — Real-Time Deepfake Voice Detection

*A hybrid neural-acoustic deepfake detection system combining WavLM self-supervised representations with biological speech physics for English & Hindi audio*

[![Backbone](https://img.shields.io/badge/BACKBONE-WAVLM%20(768--DIM)-007AFF?style=for-the-badge)](https://huggingface.co/microsoft/wavlm-base-plus)
[![Features](https://img.shields.io/badge/FUSED%20VECTOR-828--DIM%20(SSL%20%2B%20DSP)-34C759?style=for-the-badge)](#model-architecture)
[![Languages](https://img.shields.io/badge/LANGUAGES-ENGLISH%20%2B%20HINDI-FF9500?style=for-the-badge)](#dataset-curation)
[![Backend](https://img.shields.io/badge/API-FASTAPI-009688?style=for-the-badge)](#quick-start)
[![Track](https://img.shields.io/badge/SIH-SIH26104-AF52DE?style=for-the-badge)](#project-overview)

[Quick Start](#quick-start) • [Results](#results) • [Before vs. After](#comparison-refactored-pipeline-vs-baseline) • [Methodology & Architecture](#methodology) • [Repository Structure](#repository-structure)

</div>

---

## 📄 Project Overview

**VoiceShield AI** detects AI-generated voice clones and synthetic speech in real time to prevent impersonation fraud, vishing, and spliced audio attacks. Instead of relying on a single black-box classifier, the pipeline fuses **768-dimensional WavLM deep acoustic embeddings** with **60-dimensional Digital Signal Processing (DSP) biological cues**—evaluating vocal fold micro-tremors (jitter/shimmer), breathing pauses, vocal tract formants, and spectral phase continuity across 4-second sliding windows.

### Key Highlights

| Metric | Value |
| :--- | :--- |
| 🧠 **Feature Architecture** | 828-dim Fused Representation (`768` WavLM SSL + `60` Acoustic DSP) |
| 🏆 **Peak Cross-Validation Accuracy** | **95.98%** (Mean: `93.68% ± 1.89%` across 5 stratified folds) |
| 📈 **Mean AUC-ROC** | **0.9806** (Peak Fold: `0.9919`) |
| 📉 **Equal Error Rate (EER)** | **6.78%** (Peak Fold: `4.02%`) |
| 🎙️ **Low-Pitch Real FPR (<110 Hz)** | **13.01%** (Reduced from `>45.0%` baseline via `50 Hz` `fmin` + pitch-shift calibration) |
| 🌐 **Supported Languages** | English & Hindi (`ai4bharat/IndicVoices` + neural TTS synthesis) |
| 🎨 **Frontend Interface** | Bright iOS Glassmorphism UI (`voiceshield_advanced.html`) |

---

## 📊 Results

### 5-Fold Stratified Cross-Validation Metrics

Evaluated across 5 stratified folds with per-language breakdown and low-pitch false-positive tracking:

| Fold | AUC-ROC | Equal Error Rate (EER) | Overall Accuracy | F1-Score | English Acc | Hindi Acc | Low-Pitch FPR (<110 Hz) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 0.9787 | 10.36% | 90.80% | 90.80% | 92.5% | 81.5% | 25.0% |
| **Fold 2** | 0.9752 | 6.90% | 93.68% | 93.68% | 92.9% | **97.0%** | **3.6%** |
| **Fold 3** | 0.9727 | 8.62% | 92.53% | 92.52% | 93.9% | 84.6% | 14.3% |
| **Fold 4** | **0.9919** | **4.02%** | **95.98%** | **95.98%** | **96.6%** | 92.6% | 17.6% |
| **Fold 5** | 0.9845 | **4.02%** | 95.40% | 95.40% | **96.6%** | 88.9% | 4.5% |
| **Mean ± Std** | **0.9806 ± 0.0069** | **6.78% ± 2.51%** | **93.68% ± 1.89%** | **93.68% ± 1.88%** | **94.51%** | **88.91%** | **13.01%** |

<!-- Optional: Once you save a ROC / Fold comparison PNG inside assets/, uncomment the line below -->
<!-- <p align="center"><img src="assets/validation_curves.png" alt="VoiceShield AI Validation Curves" width="750"/></p> -->

### End-to-End FastAPI Inference Verification (`POST /api/analyze`)

| Test Clip | Language | AI Risk Score | Verdict | Confidence | Status |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Genuine Human Technical Speech | English | **16%** | Likely Human | 84% | ✅ Passed |
| ElevenLabs Voice Clone | English | **92%** | Likely AI-Generated | 91% | ✅ Passed |
| IndicVoices Authentic Speaker | Hindi | **1%** | Likely Human | 97% | ✅ Passed |
| Neural TTS Synthetic Clone | Hindi | **98%** | Likely AI-Generated | 96% | ✅ Passed |

### Key Observations
- **Strong Discriminative Separation** — Mean AUC-ROC reached `0.9806` (peaking at `0.9919`), cleanly separating human speech from commercial neural voice clones.
- **Eliminated Low-Pitch False Alarms** — Lowering `librosa.pyin` `fmin` to `50 Hz` and training on pitch-shifted (`-4` to `-6` semitones) genuine audio with `1.75x` loss weighting cut deep-voice false positives by over **32 percentage points**.
- **Spliced Attack Resilience** — 4-second sliding-window scoring catches short synthetic segments embedded inside longer genuine recordings.

---

## 🔍 Comparison: Refactored Pipeline vs. Baseline

| Criterion | Refactored Production Pipeline ✅ | Previous Heuristic Baseline ❌ |
| :--- | :---: | :---: |
| **Core Detection Engine** | Calibrated classifier on 828-dim WavLM + DSP vector | Weighted average of manual heuristic sub-scores |
| **Peak / Mean Accuracy** | **95.98%** peak / **93.68%** mean | 92.77% peak / ~89.5% mean |
| **AUC-ROC / EER** | **0.9806** AUC / **6.78%** EER | ~0.9100 AUC / ~14.2% EER |
| **Deep Male / Low-Pitch Voice FPR** | **13.01%** (tracks down to `50 Hz`) | `>45.0%` (frequent unvoiced tracker dropouts) |
| **Bilingual Pipeline** | Clean English + Hindi (`IndicVoices` streaming) | Scattered EN/HI/GU with broken gated loader |
| **Explainability** | 5 physical/neural sub-scores + per-segment risk timeline | Single uncalibrated risk score |

---

## 🧪 Methodology

### Dataset Curation & Augmentation

```text
English Speech Corpus + ai4bharat/IndicVoices (Hindi Streaming)
       │
       ├──► Standardized to 16 kHz Mono 16-bit PCM WAV (No pre-emphasis distortion)
       │
       ├──► Balanced Synthetic Fakes (Edge Neural TTS Madhur/Swara + Vocoder Artifacts)
       │
       └──► Low-Pitch Calibration Augmentation (-6, -5, -4 semitone shifts @ 1.75x weight)
                │
                ▼
     ┌─────────────────────┬─────────────────────┐
     │  5-Fold Stratified  │  Holdout Regression  │
     │  Cross-Validation   │  Clips (EN & HI)     │
     └─────────────────────┴─────────────────────┘
