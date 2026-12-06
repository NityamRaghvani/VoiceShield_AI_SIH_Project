FROM python:3.11-slim

WORKDIR /app

# Install system audio libraries (libsndfile for audio decoding)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy source code and models
COPY backend /app/backend
COPY model /app/model

EXPOSE 8000

ENV PYTHONPATH=/app/model:/app/backend

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
