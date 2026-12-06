<div align="center">

# 🛡️ VoiceShield AI — Real-Time Deepfake Voice Detection

*Hybrid neural-acoustic voice deepfake detector combining WavLM embeddings with speech physics for English & Hindi*

[![Backbone](https://img.shields.io/badge/BACKBONE-WAVLM%20(768--DIM)-007AFF?style=for-the-badge)](https://huggingface.co/microsoft/wavlm-base-plus)
[![Features](https://img.shields.io/badge/FUSED-828--DIM%20(SSL%20%2B%20DSP)-34C759?style=for-the-badge)](#architecture)
[![Languages](https://img.shields.io/badge/LANG-EN%20%7C%20HI-FF9500?style=for-the-badge)](#results)
[![Backend](https://img.shields.io/badge/API-FASTAPI-009688?style=for-the-badge)](#quick-start)

[Overview](#project-overview) • [UI Preview](#live-ui-preview) • [Results](#results) • [Architecture](#architecture) • [Quick Start](#quick-start)

</div>

---

## Project Overview

**VoiceShield AI** flags synthetic voice clones and spliced fake audio in real time. It analyzes **4-second sliding windows** using an **828-dimensional feature vector** (`768` WavLM neural features + `60` DSP speech/biological cues like vocal micro-tremors, breathing pauses, and formant regularity) so users get both a risk score and clear forensic reasons.

| Highlight | Summary |
| :--- | :--- |
| **Peak / Mean Accuracy** | **95.98%** peak / **93.68%** mean (5-fold stratified CV) |
| **AUC-ROC / EER** | **0.9806** AUC / **6.78%** Equal Error Rate |
| **Low-Pitch Real FPR (<110 Hz)** | **13.01%** (reduced from `>45%` via `50 Hz` pitch floor + calibration) |
| **Languages** | English & Hindi (`ai4bharat/IndicVoices` + neural TTS) |

---

## Live UI Preview

| AI Clone Detected (91% Risk) | Authentic Human Voice (11% Risk) |
| :---: | :---: |
| <img src="assets/ai_detected.png" alt="AI Clone Detection" width="400"/> | <img src="assets/human_verified.png" alt="Authentic Human Detection" width="400"/> |

<p align="center">
  <b>Hindi Interface Localization</b><br/>
  <img src="assets/hindi_ui.png" alt="Hindi Interface" width="520"/>
</p>

---

## Results

### API Verification (`POST /api/analyze`)

| Sample | Language | AI Risk | Verdict | Confidence |
| :--- | :---: | :---: | :--- | :---: |
| Human Technical Speech | EN | **16%** | Likely Human | 84% |
| ElevenLabs Voice Clone | EN | **92%** | Likely AI-Generated | 91% |
| IndicVoices Speaker | HI | **1%** | Likely Human | 97% |
| Neural TTS Clone | HI | **98%** | Likely AI-Generated | 96% |

### Pipeline Upgrade vs. Baseline

| Metric | Current Pipeline | Previous Baseline |
| :--- | :---: | :---: |
| **Peak Accuracy** | **95.98%** | 92.77% |
| **Mean AUC-ROC** | **0.9806** | ~0.9100 |
| **Low-Pitch FPR (<110 Hz)** | **13.01%** | >45.0% |
| **Language Scope** | English + Hindi | EN / HI / GU (uncalibrated) |

---

## Architecture

```text
Audio (16 kHz Mono)
 └──► 4.0s Sliding Windows (2.0s hop)
       ├──► WavLM Encoder ────────► 768-dim Neural Cues
       └──► DSP Extractor (50Hz) ─►  60-dim Physics Cues
                                          │
                              Fuse & Scale ◄┘
                                    │
                            828-dim Vector
                                    │
                       Classifier + 5 Sub-Scores
                                    │
                         Risk % + Verdict + Segments
