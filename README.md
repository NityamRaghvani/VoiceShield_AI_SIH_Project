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
Audio Input (16 kHz Mono WAV)
 │
 ▼
Sliding Window Slicer (4.0s chunks, 2.0s stride)
 │
 ├──► WavLM SSL Encoder (Frozen) ──────► 768-dim Deep Acoustic Features
 │
 └──► DSP Acoustic Extractor (50 Hz) ──►  60-dim Physical Speech Cues
                                                 │
                                                 ▼
                                  Feature Fusion & Scaling
                                       (828-dim Vector)
                                                 │
                                                 ▼
                            Calibrated Classifier + 5 Forensic Sub-Scores
                                                 │
                                                 ▼
                         Output: AI Risk % • Verdict • Per-Segment Timeline
```

### Folder Guide

* `backend/` — FastAPI server (`app.py`), audio normalization (`audio_processing.py`), and sliding-window inference (`inference.py`)
* `model/` — 828-dim feature extraction, calibrated classifier, and 5-fold training scripts
* `train_pipeline.py` — Streaming `IndicVoices` Hindi ingestion and synthetic fake generator
* `voiceshield_advanced.html` — Frontend dashboard UI
* `assets/` — Dashboard preview screenshots
* `requirements.txt` — Python dependencies for one-command setup
* `LICENSE` — MIT License

---

## Quick Start

### 1. Clone the Repository
```bash
git clone [https://github.com/NityamRaghvani/VoiceShield_AI_SIH_Project.git](https://github.com/NityamRaghvani/VoiceShield_AI_SIH_Project.git)
cd VoiceShield_AI_SIH_Project
```

### 2. Install Dependencies
```bash
pip install fastapi uvicorn python-multipart numpy pandas scipy scikit-learn joblib librosa soundfile torch transformers datasets huggingface_hub edge-tts
```

### 3. Run the FastAPI Server
```bash
uvicorn backend.app:app --reload --port 8000
```

### 4. Open the Dashboard
Open `voiceshield_advanced.html` (or visit `http://localhost:8000`) in your browser to upload an audio clip or record live speech.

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

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
