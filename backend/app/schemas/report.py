"""Schemas for structured report export responses."""
from typing import Any

from pydantic import BaseModel, ConfigDict


class ReportResponse(BaseModel):
    """The JSON report is the saved analysis response without transformation."""

    model_config = ConfigDict(extra="allow")

    analysis_id: str
    verdict: str
    ai_risk_percent: int
    confidence: int
    data: dict[str, Any] | None = None
