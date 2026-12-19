# VoiceShield V2 — Acoustic Voice Authenticity

**Multilingual acoustic forensics and AI-generated voice detection** powered by WavLM embeddings and spectral analysis.

---

## Project Overview

VoiceShield V2 is a production-ready API for detecting AI-generated (synthetic) vs. human (bonafide) speech. It uses a fused acoustic embedding approach: 768-dimensional WavLM-base-plus embeddings combined with 60-dimensional DSP features (pitch, spectral centroid, ZCR, MFCCs, spectral rolloff, bandwidth, flatness) into an 828-dimensional vector, classified by a calibrated Logistic Regression model.

The system supports **English and Hindi** audio. Gujarati and other languages are not supported.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        API Layer (FastAPI)                       │
│  /api/analyze-file  •  /api/analyze-recording  •  /api/health   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Audio Processing Pipeline                   │
│  decode → validate (≥5s, ≥8kHz) → trim silence → normalize      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Feature Extraction                          │
│  WavLM-base-plus (768-d)  +  60-d DSP  →  828-d fused vector   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Classifier (Logistic Regression)            │
│  Calibrated probabilities → risk score (0-100) → label           │
└─────────────────────────────────────────────────────────────────┘
```

**Production model**: `model/weights/production_model.joblib` (Logistic Regression, C=1.0, calibrated via 5-fold CV on 912 samples)

**Embedding model**: WavLM-base-plus (microsoft/wavlm-base-plus, revision `b21194173c0af7e94822c1776d162e2659fd4761`), ~1 GB, provisioned at Docker build time.

---

## Current Active Production Model

| Metric | Value | Notes |
|--------|-------|-------|
| Avg Accuracy (5-fold CV) | 92.77% | On 912 samples (English + Hindi) |
| AUC-ROC (5-fold CV) | 0.9745 | Same |
| Low-Pitch FPR (<110 Hz) | 13.01% | Calibrated via 50 Hz pitch floor |

**Calibration thresholds** (do not change without re-calibration):
- `ai_risk ≥ 62` → "Likely AI"
- `ai_risk ≤ 38` → "Likely Human"
- Otherwise → "Uncertain / Inconclusive"

> **Disclaimer**: These are cross-validation results on the training distribution. Real-world accuracy varies with audio quality, channel effects, language, and speaker characteristics. No performance guarantees are made for production use.

---

## Features

- **File upload analysis**: POST `/api/analyze-file` — multipart form upload (max 25 MB, max 300s)
- **Recording analysis**: POST `/api/analyze-recording` — base64-encoded audio with metadata
- **Health checks**: GET `/api/health` (liveness) and GET `/api/ready` (readiness)
- **Feedback API**: POST `/api/feedback` — collect user corrections for model improvement
- **Report export**: GET `/api/report/{analysis_id}` — download JSON report
- **Error reporting**: POST `/api/report-error` — flag misclassifications
- **Frontend**: Single-file `voiceshield_advanced.html` with drag-drop, recording, theme toggle, visualization

---

## Technology Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI 0.110+, Uvicorn |
| ML | PyTorch 2.1+, torchaudio, transformers 4.45+, scikit-learn 1.4+ |
| Audio | librosa 0.10+, soundfile, webrtcvad, ffmpeg |
| Embedding | WavLM-base-plus (Hugging Face) |
| Frontend | Vanilla HTML/CSS/JS (Inter + JetBrains Mono fonts) |
| Container | Docker (python:3.11-slim) |
| Deploy | Render Blueprint (Docker web service) |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Liveness probe |
| GET | `/api/ready` | Readiness probe (model loaded) |
| POST | `/api/analyze-file` | Analyze uploaded audio file |
| POST | `/api/analyze-recording` | Analyze base64-encoded recording |
| POST | `/api/feedback` | Submit user feedback on result |
| GET | `/api/report/{analysis_id}` | Export analysis report (JSON) |
| POST | `/api/report-error` | Report classification error |

### Request/Response Example

```bash
# Analyze file
curl -X POST "https://voiceshield-api.onrender.com/api/analyze-file" \
  -F "file=@sample.wav"

# Response
{
  "analysis_id": "uuid",
  "label": "Likely AI",
  "ai_risk": 87,
  "confidence": 0.93,
  "processing_time_ms": 1240,
  "details": {...}
}
```

---

## Local Setup

### Prerequisites
- Docker 24+
- 2 GB+ RAM available to Docker
- (Optional) Python 3.11+ for local development without Docker

### With Docker (recommended)

```bash
# Build (context = repo root, Dockerfile = backend/Dockerfile)
docker build -f backend/Dockerfile -t voiceshield-v2 .

# Run
docker run -d -p 8000:8000 \
  -e VOICESHIELD_MAX_UPLOAD_BYTES=26214400 \
  -e VOICESHIELD_MAX_AUDIO_DURATION_SECONDS=300 \
  voiceshield-v2

# Test
curl http://localhost:8000/api/health
```

### Without Docker (development)

```bash
# Install dependencies
pip install -r backend/requirements.txt

# Download WavLM model (first run only, ~1 GB)
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='microsoft/wavlm-base-plus', revision='b21194173c0af7e94822c1776d162e2659fd4761', local_dir='model_assets/wavlm-base-plus')"

# Run
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Environment Variables (copy `.env.example` to `.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `VOICESHIELD_PROJECT_ROOT` | auto | Project root path |
| `VOICESHIELD_MODEL_DIR` | auto | Model directory |
| `VOICESHIELD_CLASSIFIER_PATH` | `model/weights/production_model.joblib` | Classifier artifact |
| `VOICESHIELD_WAVLM_MODEL_PATH` | `model_assets/wavlm-base-plus` | WavLM local path |
| `VOICESHIELD_WAVLM_MODEL_ID` | `microsoft/wavlm-base-plus` | HF model ID |
| `VOICESHIELD_WAVLM_REVISION` | `b21194173c0af7e94822c1776d162e2659fd4761` | Exact revision |
| `VOICESHIELD_FEEDBACK_RETENTION_DAYS` | 30 | Feedback retention |
| `VOICESHIELD_MAX_UPLOAD_BYTES` | 10485760 | Max upload (10 MB default) |
| `VOICESHIELD_MAX_AUDIO_DURATION_SECONDS` | 300 | Max audio length |
| `VOICESHIELD_ENABLE_TEXT_ANALYSIS` | false | Enable text analysis |
| `VOICESHIELD_ENABLE_PRETRAINED_ANTI_SPOOF` | false | Enable anti-spoof |
| `TRANSFORMERS_OFFLINE` | 1 | Offline mode (build) |
| `HF_HUB_OFFLINE` | 1 | Offline mode (build) |

---

## Render Deployment

### Prerequisites
- Render account
- **Starter plan (2 GB RAM) or higher** — Free tier (512 MB) will OOM during model load

### Deploy via Blueprint

1. Push this repo to GitHub
2. In Render dashboard: **New → Blueprint**
3. Connect repository
4. Render detects `render.yaml` at root
5. Review and deploy

### Blueprint Configuration (render.yaml)

- **Service type**: Docker web service (single service)
- **Dockerfile**: `backend/Dockerfile`
- **Build context**: Repository root (`.`)
- **Start command**: `dockerCommand: "uvicorn app.main:app --host 0.0.0.0 --port $PORT"`
- **Health check**: `/api/health`
- **No persistent disk** — WavLM is baked into the image at build time
- **No static site service** — Frontend served by FastAPI or deployed separately

### Required Environment Variables (set in Render dashboard)

All variables from `.env.example` plus:
- `VOICESHIELD_WAVLM_MODEL_PATH=/app/model_assets/wavlm-base-plus`
- `HF_HOME=/app/model_assets`
- `TRANSFORMERS_OFFLINE=1`
- `HF_HUB_OFFLINE=1`
- `PYTHONPATH=/app/model:/app/backend`

---

## Important Limitations

1. **Languages**: English and Hindi only. Gujarati and others unsupported.
2. **Minimum audio**: 5 seconds required; shorter clips rejected.
3. **Sample rate**: 8 kHz minimum; resampled to 16 kHz internally.
4. **WavLM dependency**: ~1 GB model file required. Must be provisioned at Docker build time (offline runtime).
5. **No parallel feature extraction**: Sequential processing to limit memory.
6. **Feature contract**: 828-dim fused vector (768 WavLM + 60 DSP) frozen for inference swappability.
7. **Calibration thresholds**: Fixed at 38/62; changing requires full re-calibration.
8. **No real-time streaming**: Batch inference only.
8. **Resource requirements**: ~900 MiB RAM at runtime; 2 GB instance recommended.

---

## Directory Structure (Release)

```
.
├── backend/
│   ├── app/                 # FastAPI application
│   ├── core/                # Config, exceptions
│   ├── services/            # Audio processing, inference, storage
│   ├── Dockerfile           # Docker build (provisions WavLM)
│   ├── requirements.txt
│   └── render.yaml          # (legacy, use root render.yaml)
├── model/
│   └── weights/
│       └── production_model.joblib   # Production classifier
├── voiceshield_advanced.html         # Canonical frontend
├── render.yaml                       # Render Blueprint (root)
├── .env.example                      # Safe config template
├── .gitignore
├── requirements.txt                  # Root requirements (minimal)
├── LICENSE
└── README.md
```

---

## License

MIT License — see [LICENSE](LICENSE).