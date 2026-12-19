FROM python:3.11-slim

WORKDIR /app

ARG WAVLM_MODEL_ID=microsoft/wavlm-base-plus
ARG WAVLM_MODEL_REVISION=b21194173c0af7e94822c1776d162e2659fd4761

# Install system audio libraries (libsndfile for audio decoding)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Provision the exact WavLM revision at build time. Runtime is offline/local-only.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${WAVLM_MODEL_ID}', revision='${WAVLM_MODEL_REVISION}', local_dir='/app/model_assets/wavlm-base-plus')"

# Copy source code, classifier artifact, and canonical frontend.
COPY backend /app/backend
COPY model /app/model
COPY voiceshield_advanced.html /app/voiceshield_advanced.html

EXPOSE 8000

ENV PYTHONPATH=/app/model:/app/backend \
    VOICESHIELD_MODEL_DIR=/app/model \
    VOICESHIELD_CLASSIFIER_PATH=/app/model/weights/production_model.joblib \
    VOICESHIELD_WAVLM_MODEL_PATH=/app/model_assets/wavlm-base-plus \
    VOICESHIELD_WAVLM_MODEL_ID=${WAVLM_MODEL_ID} \
    VOICESHIELD_WAVLM_REVISION=${WAVLM_MODEL_REVISION} \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
