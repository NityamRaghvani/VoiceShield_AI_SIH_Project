<div align="center">

# 🛡️ VoiceShield AI — Real-Time Deepfake Voice Detection

*A hybrid neural-acoustic deepfake detection system combining WavLM deep audio features with biological speech physics for English & Hindi*

[![Backbone](https://img.shields.io/badge/BACKBONE-WAVLM%20(768--DIM)-007AFF?style=for-the-badge)](https://huggingface.co/microsoft/wavlm-base-plus)
[![Features](https://img.shields.io/badge/FUSED%20VECTOR-828--DIM%20(SSL%20%2B%20DSP)-34C759?style=for-the-badge)](#architecture)
[![Languages](https://img.shields.io/badge/LANGUAGES-ENGLISH%20%2B%20HINDI-FF9500?style=for-the-badge)](#architecture)
[![Backend](https://img.shields.io/badge/API-FASTAPI-009688?style=for-the-badge)](#quick-start)

[Overview](#project-overview) • [Live UI Preview](#live-ui-preview) • [Results](#results) • [Architecture](#architecture) • [Quick Start](#quick-start)

</div>

---

## Project Overview

**VoiceShield AI** detects AI-generated voice clones and synthetic speech in real time to prevent voice impersonation and fraud. Rather than acting as a black box, it checks audio across **4-second sliding windows** using an **828-dimensional fused representation** (`768` WavLM neural embeddings + `60` physical voice features such as vocal micro-tremors, micro-breathing, and formant regularity).

| Metric | Result |
| :--- | :--- |
| **Peak Validation Accuracy** | **95.98%** (Mean: `93.68%` across 5 stratified folds) |
| **Mean AUC-ROC / EER** | **0.9806** AUC / **6.78%** Equal Error Rate |
| **Low-Pitch Voice False Alarms (<110 Hz)** | **13.01%** (Cut from `>45%` baseline via `50 Hz` pitch tracking) |
| **Supported Languages** | English & Hindi (`ai4bharat/IndicVoices` + Neural TTS) |

---

## Live UI Preview

| AI Clone Detected (91% Risk) | Authentic Human Voice (11% Risk) |
| :---: | :---: |
| <img src="assets/ai_detected.png" alt="AI Clone Detection" width="420"/> | <img src="assets/human_verified.png" alt="Authentic Human Detection" width="420"/> |

<p align="center">
  <b>Bilingual Hindi Interface Support</b><br/>
  <img src="assets/hindi_UI.png" alt="Hindi Interface" width="600"/>
</p>

---

## Results

### End-to-End API Verification (`POST /api/analyze`)

| Sample Type | Language | AI Risk Score | Verdict | Confidence |
| :--- | :---: | :---: | :--- | :---: |
| Genuine Human Technical Speech | English | **16%** | Likely Human | 84% |
| ElevenLabs Voice Clone | English | **92%** | Likely AI-Generated | 91% |
| IndicVoices Authentic Speaker | Hindi | **1%** | Likely Human | 97% |
| Neural TTS Synthetic Clone | Hindi | **98%** | Likely AI-Generated | 96% |

### Refactored Pipeline vs. Previous Baseline

| Metric | Current Pipeline | Previous Baseline |
| :--- | :---: | :---: |
| **Peak Accuracy** | **95.98%** | 92.77% |
| **Mean AUC-ROC** | **0.9806** | ~0.9100 |
| **Low-Pitch Real FPR (<110 Hz)** | **13.01%** | >45.0% |
| **Languages** | English + Hindi | EN / HI / GU (uncalibrated) |

---

## Architecture

```text
Audio Input (16 kHz Mono WAV)
 ├──► 4.0s Sliding Window Slicer (2.0s stride)
 │     ├──► WavLM SSL Encoder ─────────────► 768-dim Deep Acoustic Features
 │     └──► Acoustic DSP Extractor (50Hz) ──►  60-dim Physical Voice Cues
 │                                                    │
 │                           Concatenate & Scale ◄────┘
 │                                    │
 │                       828-dim Fused Representation
 │                                    │
 └──► Calibrated Classifier ──────────┴──► AI Risk % + 5-Factor Explanation
