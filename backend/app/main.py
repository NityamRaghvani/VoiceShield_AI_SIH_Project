"""Minimal VoiceShield FastAPI application composition root."""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
for path in (BACKEND_DIR, PROJECT_ROOT / "model"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.api.router import api_router
from inference import get_engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize required models once per application process."""
    get_engine()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="VoiceShield AI Authenticity Detection API",
        description="Multilingual Acoustic AI-Generated Voice Detection System for Smart India Hackathon 2026 (SIH26104)",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/")
    def serve_ui() -> FileResponse:
        return FileResponse(PROJECT_ROOT / "voiceshield_advanced.html")

    application.include_router(api_router)
    return application


app = create_app()