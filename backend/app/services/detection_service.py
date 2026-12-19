"""Coordinates requests with the single Phase 1 inference-engine singleton."""
from __future__ import annotations

from typing import Any

from inference import get_engine


def analyze_audio(audio_bytes: bytes, filename: str) -> dict[str, Any]:
    """Run the unchanged inference pipeline through its only engine instance."""
    return get_engine().process_audio(audio_bytes, filename=filename)
