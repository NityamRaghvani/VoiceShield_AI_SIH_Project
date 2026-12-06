<div align="center">

# 🛡️ VoiceShield AI — Real-Time Deepfake Voice Detection

*Hybrid neural-acoustic voice deepfake detector combining WavLM embeddings with speech physics for English & Hindi*

[![Backbone](https://img.shields.io/badge/BACKBONE-WAVLM%20(768--DIM)-007AFF?style=for-the-badge)](https://huggingface.co/microsoft/wavlm-base-plus)
[![Features](https://img.shields.io/badge/FUSED-828--DIM%20(SSL%20%2B%20DSP)-34C759?style=for-the-badge)](#architecture)
[![Languages](https://img.shields.io/badge/LANG-EN%20%7C%20HI-FF9500?style=for-the-badge)](#results)
[![Backend](https://img.shields.io/badge/API-FASTAPI-009688?style=for-the-badge)](#quick-start)

[Overview](#project-overview) • [UI Preview](#live-ui-preview) • [Architecture](#architecture) • [Quick Start](#quick-start) • [Results](#results)

</div>

---

## Project Overview

**VoiceShield AI** flags synthetic voice clones and spliced fake audio in real time to prevent voice impersonation and fraud. Rather than acting as a black box, it inspects audio across **4-second sliding windows** using an **828-dimensional fused vector** (`768` WavLM neural features + `60` DSP physical speech cues such as vocal micro-tremors, breathing pauses, and formant regularity).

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
  <img src="assets/hindi_UI.png" alt="Hindi Interface" width="520"/>
</p>

---

## Architecture

```text
+-------------------------------------------------------------------+
|                         Audio Input (16 kHz Mono WAV)             |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|              4.0s Sliding Window Slicer (2.0s Stride)             |
+-------------------------------------------------------------------+
                 |                                   |
                 v                                   v
+---------------------------------+ +-------------------------------+
|     WavLM Neural Encoder        | |    DSP Acoustic Extractor     |
|  768-dim Deep Acoustic Cues     | | 60-dim Physics Cues (50Hz)    |
+---------------------------------+ +-------------------------------+
                 |                                   |
                 +-----------------+-----------------+
                                   |
                                   v
+-------------------------------------------------------------------+
|        Feature Fusion & Scaling (828-dim Fused Vector)            |
+-------------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------+
|      Calibrated Classifier + 5-Factor Forensic Sub-Scores         |
+-------------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------+
|         Output: AI Risk % + Verdict + Per-Segment Timeline        |
+-------------------------------------------------------------------+
