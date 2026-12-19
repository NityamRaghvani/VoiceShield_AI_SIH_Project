"""Audio analysis upload routes."""
from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.core.exceptions import AudioValidationError
from app.services.detection_service import analyze_audio
from app.services.report_service import store_analysis
from core.config import get_settings


router = APIRouter(tags=["analysis"])
UPLOAD_READ_CHUNK_BYTES = 1024 * 1024


async def _read_upload_limited(file: UploadFile) -> bytes:
    """Read a multipart upload incrementally, rejecting it before unbounded buffering."""
    maximum = get_settings().max_upload_bytes
    total = 0
    chunks: list[bytes] = []
    while True:
        chunk = await file.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > maximum:
            raise AudioValidationError(
                f"File too large. Maximum allowed size is {maximum / (1024 * 1024):g}MB.", status_code=413
            )
        chunks.append(chunk)
    if not total:
        raise AudioValidationError("The uploaded audio file is empty.")
    return b"".join(chunks)


async def _analyze_upload(file: UploadFile) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")
    try:
        audio_bytes = await _read_upload_limited(file)
        result = analyze_audio(audio_bytes, file.filename)
    except AudioValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="Inference error. Please try again later.") from error
    finally:
        await file.close()
    analysis_id = str(uuid.uuid4())[:8]
    result["analysis_id"] = analysis_id
    result["filename"] = file.filename
    result["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    store_analysis(analysis_id, result, audio_bytes)
    return JSONResponse(content=result)


@router.post("/api/analyze")
async def analyze_file(file: UploadFile = File(...)) -> JSONResponse:
    return await _analyze_upload(file)


@router.post("/api/record-analyze")
async def analyze_recording(file: UploadFile = File(...)) -> JSONResponse:
    return await _analyze_upload(file)
