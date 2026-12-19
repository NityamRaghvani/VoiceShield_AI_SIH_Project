"""Liveness and inference-readiness routes."""
from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from inference import engine_is_ready, get_engine


router = APIRouter(tags=["health"])
START_TIME = time.time()


def _feedback_retention_policy_text() -> str:
    """Return a concise privacy statement matching the actual feedback behaviour."""
    consent_env = os.getenv("VOICESHIELD_FEEDBACK_RETENTION_DAYS")
    if consent_env and consent_env.strip():
        return ("Audio may be retained when explicit consent is provided via the feedback API; "
                "otherwise audio is not persisted beyond the analysis session.")
    return ("No audio is retained beyond the analysis session unless explicit consent is "
            "provided via the feedback API's consent field.")


@router.get("/api/health")
def health_check() -> dict[str, object]:
    return {
        "status": "healthy",
        "model_loaded": engine_is_ready(),
        "version": "1.0.0",
        "sih_problem_statement": "SIH26104",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "languages_supported": ["Hindi (hi)", "English (en)"],
        "hardware_inference": "CPU-Optimized (TorchScript/NumPy/SciPy)",
        "privacy_policy": _feedback_retention_policy_text(),
    }


@router.get("/api/ready", response_model=None)
def readiness_check() -> dict[str, object] | JSONResponse:
    engine = get_engine()
    if not engine.is_ready:
        return JSONResponse(status_code=503, content={"status": "not_ready", "detail": "Required inference models are unavailable."})
    return {"status": "ready", "classifier_loaded": True, "wavlm_loaded": True}
