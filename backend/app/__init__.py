"""VoiceShield FastAPI application package and legacy health helpers."""


def engine_is_ready() -> bool:
    """Compatibility helper; liveness does not initialize models."""
    from inference import engine_is_ready as readiness

    return readiness()


def get_engine():
    """Compatibility helper for callers that used the original module."""
    from inference import get_engine as engine_loader

    return engine_loader()


def health_check() -> dict[str, object]:
    """Compatibility wrapper for the former single-file endpoint function."""
    from app.api.routes_health import START_TIME
    import time

    return {
        "status": "healthy",
        "model_loaded": engine_is_ready(),
        "version": "1.0.0",
        "sih_problem_statement": "SIH26104",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "languages_supported": ["Hindi (hi)", "English (en)"],
        "hardware_inference": "CPU-Optimized (TorchScript/NumPy/SciPy)",
        "privacy_policy": "Volatile-only processing; no audio is retained beyond analysis session.",
    }


def readiness_check():
    """Compatibility wrapper for the former single-file endpoint function."""
    from fastapi.responses import JSONResponse

    engine = get_engine()
    if not engine.is_ready:
        return JSONResponse(status_code=503, content={"status": "not_ready", "detail": "Required inference models are unavailable."})
    return {"status": "ready", "classifier_loaded": True, "wavlm_loaded": True}


def __getattr__(name: str):
    """Keep the former ``backend.app:app`` ASGI import usable lazily."""
    if name in {"app", "create_app"}:
        from app.main import app, create_app

        return {"app": app, "create_app": create_app}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
