"""Explicit feedback routes."""
from fastapi import APIRouter

from app.schemas.feedback import FeedbackRequest, FeedbackResponse
from app.services.report_service import record_feedback


router = APIRouter(tags=["feedback"])


@router.post("/api/feedback/report-error", response_model=FeedbackResponse)
def report_classification_error(feedback: FeedbackRequest) -> dict[str, str]:
    return record_feedback(
        feedback.analysis_id,
        feedback.correct_label,
        feedback.user_notes,
        feedback.consent,
    )
