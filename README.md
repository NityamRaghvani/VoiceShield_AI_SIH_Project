<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VoiceShield AI — Smart India Hackathon 2026</title>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.0.0/github-markdown.min.css">
  <style>
    body { max-width: 800px; margin: 0 auto; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; color: #24292e; }
    h1 { font-size: 2rem; color: #1a73e8; margin-bottom: 10px; }
    h2 { font-size: 1.5rem; color: #1a73e8; border-bottom: 1px solid #dfe1e5; padding-bottom: 5px; margin-top: 30px; }
    .shields { display: flex; gap: 10px; flex-wrap: wrap; margin: 20px 0; }
    .shields span { background: #e4e6e8; padding: 5px 10px; border-radius: 12px; font-size: 0.85rem; }
    .accuracy { color: #34a853; font-weight: bold; }
    .candidate { color: #fb8c00; font-weight: bold; }
  </style>
</head>
<body>
  <div align="center">

# 🛡️ VoiceShield AI — Real-Time Deepfake Voice Detection

*Hybrid neural-acoustic voice deepfake detector combining WavLM embeddings with speech physics for English & Hindi*

[![Backbone](https://img.shields.io/badge/BACKBONE-WAVLM%20(768--DIM)-007AFF?style=for-the-badge)](https://huggingface.co/microsoft/wavlm-base-plus)
[![Features](https://img.shields.io/badge/FUSED-828--DIM%20(SSL%20%2B%20DSP)-34C759?style=for-the-badge)](#architecture)
[![Languages](https://img.shields.io/badge/LANG-EN%20%7C%20HI-FF9500?style=for-the-badge)](#results)
[![Backend](https://img.shields.io/badge/API-FASTAPI-009688?style=for-the-badge)](#quick-start)

</div>

---

## Project Overview

**VoiceShield AI** flags synthetic voice clones and spliced fake audio in real time to prevent voice impersonation and fraud. Rather than acting as a black box, it inspects audio across **4-second sliding windows** using an **828-dimensional fused vector** (`768` WavLM neural features + `60` DSP physical speech cues such as vocal micro-tremors, breathing pauses, and formant regularity).

| Highlight | Summary |
| :--- | :--- |
| **Production Model (Active)** | AUC-ROC **0.9806** from V1 5-fold CV on 912 samples (baseline) |
| **Candidate Model (Experiment)** | **100%** accuracy, **1.0** ROC-AUC on 200-sample held-out test set (Phase 3, deterministic stratified 80/10/10 split) |
| **Low-Pitch Real FPR (<110 Hz)** | **13.01%** (reduced from `>45%` via `50 Hz` pitch floor + calibration) |
| **Languages** | English & Hindi (`ai4bharat/IndicVoices` + neural TTS). Gujarati not supported (Kaggle dataset is language-agnostic, excluded from language-specific metrics) |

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
                            Production Classifier (Active)
                                       (CalibratedVoiceShieldModel)
                                                 │
                                                 ▼
                         Output: AI Risk % • Verdict • Per-Segment Timeline
```

### Model Versions

| Model | Type | Accuracy | ROC-AUC | Dataset | Split |
|---|---|---|---|---|---|
| **Production** (`model/weights/production_model.joblib`) | CalibratedVoiceShieldModel (Logistic Regression + StandardScaler) | V1 baseline: 92.77% avg accuracy, 0.9745 AUC (5-fold CV on 912 samples) | 0.9745 | Kaggle human-nonhuman | 5-fold CV |
| **Candidate** (`model/weights/candidate/`) | CalibratedVoiceShieldModel (LR + Scaler + meta-ensemble) | **100%** accuracy, **1.0** ROC-AUC | 1.0 | Kaggle human-nonhuman | Held-out test: 200 samples (80/10/10 stratified) |

**Do not integrate the candidate model into production inference.** The production model at `model/weights/production_model.joblib` remains the active inference model. The candidate experiment used deterministic stratified splits with no source leakage, but perfect test metrics reflect simple separability on that specific split, not generalizable performance.

V1 cross-validation and candidate held-out test results are **not directly comparable**: V1 used 5-fold CV on 912 samples; candidate used an independent 80/10/10 split of 2000 total samples (1601 train + 200 val + 200 test).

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
git clone https://github.com/NityamRaghvani/VoiceShield_AI_SIH_Project.git
cd VoiceShield_AI_SIH_Project
```

### 2. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Run the FastAPI Server

```bash
python backend/app.py
```

The server starts on `http://127.0.0.1:8000`. The canonical ASGI entry point is `backend.app.main:app` (also usable as `uvicorn backend.app.main:app --reload --port 8000` from the repository root).

### 4. Open the Dashboard

Open `voiceshield_advanced.html` (or visit `http://localhost:8000`) in your browser to upload an audio clip or record live speech.

---

## Docker

The Docker image builds on `python:3.11-slim`, provisions the pinned WavLM weights at build time, and runs inference locally/offline at runtime.

```bash
docker build -t voiceshield-v2 .
docker run -p 8000:8000 voiceshield-v2
```

### Render Deployment

```bash
# Render.yaml for automated deployments
# See backend/Render.yaml for complete configuration
```

**Environment Variables for Render:**
- `VOICESHIELD_WAVLM_MODEL_PATH`: Set to `/opt/model_assets/wavlm-base-plus` (Render build path)
- `VOICESHIELD_FEEDBACK_RETENTION_DAYS`: Set to `30` for production

**Build Settings:**
- Build command: `pip install -r requirements.txt`
- Start command: `cd backend && python -m app.main`
- Environment: Python 3.11
- Auto-deploy on push: enabled

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the frontend dashboard (`voiceshield_advanced.html`) |
| `/api/health` | GET | Returns health status, model loaded flag, version, uptime, supported languages, hardware inference info, and privacy policy |
| `/api/ready` | GET | Returns `200 {"status": "ready", "classifier_loaded": true, "wavlm_loaded": true}` if models are loaded, otherwise `503 {"status": "not_ready", "detail": "Required inference models are unavailable."}` |
| `/api/analyze` | POST | Upload audio (WAV, 16kHz mono preferred) for AI risk assessment. Returns verdict, AI risk %, confidence, forensic sub-scores, duration, and language detection. |
| `/api/feedback/report-error` | POST | Report a classification error with correct label and optional user notes. Supports consent-based audio retention. |

### Request: `/api/analyze`

- **Content-Type**: `multipart/form-data`
- **Fields**: `file` (UploadFile — audio WAV file)

### Response Fields

- `verdict`: `"Likely AI-Generated"` | `"Likely Human"` | `"Uncertain / Inconclusive"`
- `ai_risk_percent`: integer 1–99
- `confidence`: integer 0–100
- `language_detected`: `"en"` or `"hi"` (display only)
- `acoustic_risk_percent`: same as `ai_risk_percent`
- `pretrained_audio_risk`: result from optional pretrained anti-spoof model
- `duration_seconds`: total audio duration
- `voiced_seconds`: voiced speech duration
- `sample_rate`: 16000
- `total_segments_analyzed`: number of 4.0s windows analyzed
- `segments`: segment-level risk timeline
- `explanation`: forensic sub-scores (spectral, pitch stability, missing breathing, formant, embedding anomaly)
- `forensics_summary`: worst/mean segment risk, RMS energy
- `analysis_id`: unique identifier for this analysis
- `filename`: original filename
- `timestamp`: ISO-format analysis timestamp
- `disclaimer`: "This tool provides a probabilistic risk assessment and is a decision-support aid, not forensic or legal proof."

### Response: Invalid Audio Handling

- **413**: File too large (>10MB max upload)
- **400**: Empty file, unsupported format, or inference error

---

## Audio Validation and Privacy/Consent Features

### Audio Validation

- All uploaded audio is validated before processing
- Maximum upload size: 10MB (configurable via `VOICESHIELD_MAX_UPLOAD_MB` env var, default from `backend/core/config.py`)
- Audio must be 16kHz mono WAV format
- Sub-1-second clips and zero-energy guards reject invalid input
- Streaming chunk-by-chunk read prevents unbounded memory buffering

### Privacy and Consent

- **Default**: No audio is retained beyond the analysis session
- **With explicit consent** (via `consent: true` in feedback API request): Audio may be retained for quality improvement purposes
- Feedback retention policy configurable via `VOICESHIELD_FEEDBACK_RETENTION_DAYS` environment variable
- If set to a positive integer: audio retained for that many days when consent is provided
- If unset or `0`: audio not persisted beyond analysis session, even with consent
- The `/api/feedback/report-error` endpoint accepts a `consent` boolean field
- Consent is `false` by default; must be explicitly `true` to enable retention
- Audio retention is tracked per `analysis_id`

---

## Supported-Language Limitations

| Language | Status | Notes |
|---|---|---|
| **English (en)** | Supported | Full metrics available |
| **Hindi (hi)** | Supported | Full metrics available |
| **Gujarati (gu)** | Not supported | Kaggle dataset is language-agnostic; excluded from language-specific metrics here |

All language-specific evaluation exclusions are documented in `evaluate_en_hi_corrected.py` (corrected labels: ALL files in `data/processed/` and `data/generated_hi_fakes/` are AI; no human test samples exist in these folders).

---

## Known Technical Limitations

1. **Perfect test metrics (100% accuracy, 1.0 ROC-AUC) are from a candidate experiment on a deterministic held-out 200-sample test set** — not from the production model. The production model (`model/weights/production_model.joblib`) achieves V1 baseline: 92.77% avg accuracy, 0.9745 AUC from 5-fold CV on 912 samples. The candidate model has not been integrated into production inference and should not be claimed as production-ready.

2. **No speaker/source leakage verification**: While splits were deterministic stratified (80/10/10) with no overlapping source IDs verified across train/val/test, this has not been demonstrated via actual source IDs. Reported perfect metrics may reflect simple separability given the split structure, not necessarily robust generalization.

3. **Gujarati not supported**: The Kaggle dataset is language-agnostic; Gujarati files are excluded from language-specific metrics. The production system supports English and Hindi only.

4. **WavLM dependency**: ~1GB model file required at `/~/.cache/huggingface/hub/models--microsoft--wavlm-base-plus/` or provisioned at build time via Docker ARG. Offline/local-only runtime.

5. **5-second minimum gate**: Production behavior requires minimum 5s audio duration; shorter clips are rejected.

6. **Calibration thresholds**: `ai_risk >= 62` → "Likely AI", `<= 38` → "Likely Human", otherwise "Uncertain / Inconclusive". These thresholds are calibrated on the production model and should not be changed without re-calibration.

7. **Feature contract**: 828-dim fused vector (768 WavLM + 60 DSP) must remain unchanged for inference swappability. Do not modify feature extraction, windowing, or aggregation without re-training.

8. **No parallel feature extraction**: Features are extracted one sample at a time via disk-backed memmap (no parallel workers) to avoid memory pressure events that previously killed background pipeline tasks.

---

## GitHub Release File List (Proposed)

### Must include:
- `README.md` — with accurate V2 documentation
- `backend/app.py` — FastAPI application
- `backend/app/main.py` — app composition root
- `backend/app/api/router.py` — API router composition
- `backend/app/api/routes_health.py` — health/ready endpoints
- `backend/app/api/routes_analysis.py` — analysis upload endpoint
- `backend/app/api/routes_feedback.py` — feedback/error reporting endpoint
- `backend/app/api/routes_analysis.py` — analysis routes
- `backend/app/api/routes_reports.py` — reports endpoint
- `backend/inference.py` — inference engine
- `backend/audio_processing.py` — audio normalization
- `backend/core/config.py` — settings/configuration
- `backend/core/exceptions.py` — custom exceptions
- `backend/core/__init__.py` — core package init
- `voiceshield_advanced.html` — frontend dashboard UI
- `assets/ai_detected.png` — AI detection screenshot
- `assets/human_verified.png` — human voice screenshot
- `assets/hindi_UI.png` — Hindi UI screenshot
- `model/weights/production_model.joblib` — production model (untouched)
- `model/weights/candidate/features/test_evaluation_results.json` — candidate test metrics
- `model/weights/candidate/features/feature_scaler.joblib` — training-fitted scaler
- `model/weights/candidate/features/meta_classifier.joblib` — trained LR meta-classifier
- `model/evaluation_report.json` — V1 baseline metrics
- `requirements.txt` — Python dependencies
- `LICENSE` — MIT License

### Should include (conditional):
- `model/weights/candidate/features/test_features.dat` — 200×828 test feature matrix (only if explicitly needed)
- `model/weights/candidate/features/val_features.dat` — 200×828 val feature matrix (only if explicitly needed)
- `model/weights/candidate/features/train_features.dat` — 1601×828 train feature matrix (only if explicitly needed)
- `model/weights/candidate/features/test_labels.npy` — 200 test labels (only if explicitly needed)
- `model/weights/candidate/features/val_labels.npy` — 200 val labels (only if explicitly needed)
- `model/weights/candidate/features/train_labels.npy` — 1601 train labels (only if explicitly needed)
- `V2_PROGRESS.md` — progress tracking (if project maintains it)
- `evaluate_en_hi_corrected.py` — corrected EN/HI re-evaluation script

### Should NOT include:
- `model/train_candidate.py` — training script (already persisted under model/weights/candidate/)
- `model/train_phase3.py` — Phase 3 training script
- `model/train_candidate_phase3.py` — candidate Phase 3 script
- `model/train_meta_only.py` — meta-only training script
- `tests/` directory — test files are for development, not release artifacts
- `train_phase3.py` — original Phase 3 script
- `C:\tmp\voiceshield_eval/` — temporary evaluation outputs
- Any auto-mode loop state, scheduled wakeup configs, or transient scripts
- Raw training/validation feature matrices or labels by default (keep under `model/weights/candidate/features/` but not in root release)

---

## Results

### Production Model (Active)

| Metric | Value | Source |
|---|---|---|
| Avg Accuracy (V1 5-fold CV) | 92.77% | `model/evaluation_report.json` on 912 samples |
| AUC-ROC (V1 5-fold CV) | 0.9745 | `model/evaluation_report.json` on 912 samples |
| Low-Pitch FPR (<110 Hz) | 13.01% | Calibrated via 50 Hz pitch floor |

### Candidate Model (Experiment)

| Metric | Value | Source |
|---|---|---|
| Test Accuracy | **100%** | `model/weights/candidate/features/test_evaluation_results.json` on 200-sample held-out test set |
| Test Precision | **1.0** | Same |
| Test Recall | **1.0** | Same |
| Test Specificity | **1.0** | Same |
| Test F1 | **1.0** | Same |
| Test Balanced Accuracy | **1.0** | Same |
| Test ROC-AUC | **1.0** | Same |
| Confusion Matrix | TP=100, TN=100, FP=0, FN=0 | Same |
| Test Sample Count | 200 (100 human + 100 AI) | Same |
| Split | Deterministic stratified 80/10/10 | No source leakage across train/val/test |

**V1 cross-validation and candidate held-out test results are not directly comparable.** V1 used 5-fold CV on 912 samples; candidate used independent 80/10/10 split of 2000 total samples.

---
</body>
</html>