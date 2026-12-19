"""Schemas for the established audio-analysis response contract."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class AnalysisResponse(BaseModel):
    """Typed core fields returned by the existing analysis endpoint.

    The model permits the established explanatory fields so adding schemas does
    not narrow or alter the frontend contract during this refactor.
    """

    model_config = ConfigDict(extra="allow")

    analysis_id: str
    filename: str
    timestamp: str
    verdict: str
    ai_risk_percent: int
    confidence: int
    language_detected: str
    duration_seconds: float
    total_segments_analyzed: int
    segments: list[dict[str, Any]]

