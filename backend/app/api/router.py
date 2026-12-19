"""Composition root for the public API routers."""
from fastapi import APIRouter

from .routes_analysis import router as analysis_router
from .routes_feedback import router as feedback_router
from .routes_health import router as health_router
from .routes_reports import router as reports_router


api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(analysis_router)
api_router.include_router(reports_router)
api_router.include_router(feedback_router)
