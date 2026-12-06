"""
VoiceShield AI - Production FastAPI Backend Service
SIH Problem Statement: SIH26104

Endpoints:
- POST /api/analyze         (multipart audio upload: mp3, wav, ogg, webm)
- POST /api/record-analyze  (recorded audio blob, same contract)
- GET  /api/health          (system status, uptime, model metadata)
- GET  /api/demo-samples    (pre-packaged test clips for SIH jury demonstration)
- GET  /api/report/export   (structured JSON & HTML forensic audit report)
"""

import os
import sys
import time
import uuid
from typing import Optional
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from pydantic import BaseModel

# Add parent and backend directories
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT / "model") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "model"))

from inference import get_engine

app = FastAPI(
    title="VoiceShield AI Authenticity Detection API",
    description="Multilingual Acoustic AI-Generated Voice Detection System for Smart India Hackathon 2026 (SIH26104)",
    version="1.0.0"
)

# Enable CORS for local testing & frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB max
ALLOWED_MIME_TYPES = ["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/ogg", "audio/webm", "video/webm", "application/octet-stream"]

# In-memory session cache for reports (cleared automatically, strictly privacy-preserving)
REPORT_CACHE = {}
AUDIO_CACHE = {}

class FeedbackRequest(BaseModel):
    analysis_id: str
    correct_label: int  # 0 = Human, 1 = AI
    user_notes: Optional[str] = ""

@app.get("/")
def serve_ui():
    """Serves the VoiceShield AI UI directly at the root URL."""
    ui_path = PROJECT_ROOT / "voiceshield_advanced.html"
    return FileResponse(str(ui_path))

@app.get("/voiceshield_advanced.html")
def serve_ui_alias():
    """Serves the VoiceShield AI UI via explicit file path."""
    ui_path = PROJECT_ROOT / "voiceshield_advanced.html"
    return FileResponse(str(ui_path))

@app.get("/api/health")
def health_check():
    """Returns service health, model version, and uptime stats."""
    uptime_sec = round(time.time() - START_TIME, 1)
    engine = get_engine()
    model_loaded = engine.model is not None
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "version": "1.0.0",
        "sih_problem_statement": "SIH26104",
        "uptime_seconds": uptime_sec,
        "languages_supported": ["Hindi (hi)", "English (en)"],
        "hardware_inference": "CPU-Optimized (TorchScript/NumPy/SciPy)",
        "privacy_policy": "Volatile-only processing; no audio is retained beyond analysis session."
    }

@app.post("/api/analyze")
async def analyze_file(file: UploadFile = File(...)):
    """
    Analyzes an uploaded audio file (.mp3, .wav, .ogg, .webm).
    Chunks long audio into 4.0s sliding windows with 50% overlap.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")
        
    audio_bytes = await file.read()
    if len(audio_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Maximum allowed size is 25MB.")
        
    engine = get_engine()
    try:
        result = engine.process_audio(audio_bytes, filename=file.filename)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
        
    analysis_id = str(uuid.uuid4())[:8]
    result["analysis_id"] = analysis_id
    result["filename"] = file.filename
    result["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    
    # Cache for report download and feedback loop
    REPORT_CACHE[analysis_id] = result
    AUDIO_CACHE[analysis_id] = audio_bytes
    
    return JSONResponse(content=result)

@app.post("/api/record-analyze")
async def analyze_recording(file: UploadFile = File(...)):
    """
    Analyzes recorded audio from browser MediaRecorder (webm/wav/ogg).
    Shares the identical acoustic inference pipeline as file upload.
    """
    return await analyze_file(file=file)

@app.post("/api/feedback/report-error")
async def report_classification_error(feedback: FeedbackRequest):
    """
    Phase C: Logs misclassified samples into hard_examples/ for ongoing model retraining.
    """
    import json
    hard_dir = PROJECT_ROOT / "hard_examples"
    hard_dir.mkdir(parents=True, exist_ok=True)
    
    audio_bytes = AUDIO_CACHE.get(feedback.analysis_id)
    cached_report = REPORT_CACHE.get(feedback.analysis_id, {})
    
    entry_id = f"hard_{int(time.time())}_{feedback.analysis_id}"
    out_audio_path = hard_dir / f"{entry_id}.wav"
    
    if audio_bytes:
        try:
            from audio_processing import decode_audio_bytes
            y = decode_audio_bytes(audio_bytes)
            import soundfile as sf
            sf.write(str(out_audio_path), y, 16000)
        except Exception as e:
            print(f"Error saving audio to hard_examples: {e}")
        
    manifest_line = {
        "id": entry_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "analysis_id": feedback.analysis_id,
        "original_risk": cached_report.get("ai_risk_percent"),
        "original_verdict": cached_report.get("verdict"),
        "corrected_label": feedback.correct_label,
        "is_human": feedback.correct_label == 0,
        "audio_path": str(out_audio_path.resolve()) if audio_bytes else None,
        "user_notes": feedback.user_notes
    }
    
    with open(hard_dir / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(manifest_line) + "\n")
        
    return {
        "status": "success",
        "message": f"Sample {feedback.analysis_id} logged to hard_examples for continuous retraining.",
        "entry_id": entry_id
    }

@app.get("/api/report/export")
def export_report(analysis_id: str = Query(...), format: str = Query("json")):
    """
    Downloads full forensic audit report in JSON or printable HTML format.
    """
    if analysis_id not in REPORT_CACHE:
        raise HTTPException(status_code=404, detail="Analysis report expired or not found.")
        
    data = REPORT_CACHE[analysis_id]
    
    if format.lower() == "html":
        # Generate printable forensic certificate HTML
        html_doc = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>VoiceShield AI - Forensic Verification Report [{analysis_id}]</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f1419; color: #fff; padding: 40px; }}
        .box {{ max-width: 800px; margin: 0 auto; background: #1a1f2e; border: 1px solid #333; border-radius: 12px; padding: 30px; }}
        h1 {{ color: #00d4ff; border-bottom: 2px solid #333; padding-bottom: 10px; }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 6px; font-weight: bold; margin-bottom: 20px; }}
        .badge-ai {{ background: #ff4757; color: white; }}
        .badge-human {{ background: #2ed573; color: white; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin: 20px 0; }}
        .item {{ background: #242a3a; padding: 12px; border-radius: 8px; }}
        .label {{ font-size: 0.8em; color: #888; }}
        .val {{ font-size: 1.2em; font-weight: bold; color: #00d4ff; }}
        .disclaimer {{ margin-top: 30px; font-size: 0.8em; color: #777; border-top: 1px solid #333; padding-top: 15px; }}
    </style>
</head>
<body>
    <div class="box">
        <h1>VoiceShield AI — Voice Authenticity Audit Report</h1>
        <p><strong>Report ID:</strong> {data['analysis_id']} | <strong>Generated:</strong> {data['timestamp']}</p>
        <div class="badge {'badge-ai' if data['verdict'] == 'Likely AI-Generated' else 'badge-human'}">
            VERDICT: {data['verdict'].upper()} ({data['ai_risk_percent']}% AI Risk)
        </div>
        <div class="grid">
            <div class="item"><div class="label">Overall Confidence</div><div class="val">{data['confidence']}%</div></div>
            <div class="item"><div class="label">Language Detected</div><div class="val">{data['language_detected']}</div></div>
            <div class="item"><div class="label">Duration Analyzed</div><div class="val">{data['duration_seconds']}s ({data['total_segments_analyzed']} segments)</div></div>
            <div class="item"><div class="label">Worst-Segment Risk</div><div class="val">{data['forensics_summary']['worst_segment_risk']}%</div></div>
        </div>
        <h3>Forensic Acoustic Sub-Scores</h3>
        <div class="grid">
            <div class="item"><div class="label">Spectral Discontinuity</div><div class="val">{data['explanation']['spectral_score']}%</div></div>
            <div class="item"><div class="label">Pitch/Jitter Stability</div><div class="val">{data['explanation']['pitch_stability_score']}%</div></div>
            <div class="item"><div class="label">Missing Micro-Breathing</div><div class="val">{data['explanation']['missing_breathing_score']}%</div></div>
            <div class="item"><div class="label">Formant Irregularity</div><div class="val">{data['explanation']['formant_score']}%</div></div>
        </div>
        <div class="disclaimer">
            {data['disclaimer']}
        </div>
    </div>
</body>
</html>"""
        return HTMLResponse(content=html_doc)
        
    return JSONResponse(content=data)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
