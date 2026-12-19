"""Feedback request and response schemas."""
from typing import Optional

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    analysis_id: str = Field(min_length=1, max_length=128)
    correct_label: int = Field(ge=0, le=1, description="0 = Human, 1 = AI")
    user_notes: Optional[str] = Field(default="", max_length=4_000)
    consent: bool = Field(
        default=False,
        description="Explicit opt-in to retain audio for hard-example retraining. "
                        "Default False: audio is not persisted. "
                        "Must be True for audio to be stored.",
    )


class FeedbackResponse(BaseModel):
    status: str
    message: str
    entry_id: str
