"""Common public API error schema."""
from pydantic import BaseModel


class APIError(BaseModel):
    detail: str
