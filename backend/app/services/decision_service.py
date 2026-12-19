"""The established segment-risk aggregation and verdict interpretation."""
from __future__ import annotations

import numpy as np


def aggregate_risk_scores(risk_scores: list[float]) -> tuple[int, float, float]:
    """Preserve the 50% median + 50% mean aggregation used by VoiceShield."""
    median_risk = float(np.median(risk_scores))
    mean_risk = float(np.mean(risk_scores))
    aggregate_risk = int(np.round(0.50 * median_risk + 0.50 * mean_risk))
    return max(1, min(99, aggregate_risk)), median_risk, mean_risk


def interpret_risk(aggregate_risk: int) -> tuple[str, int]:
    """Preserve the existing 62/38 verdict thresholds and confidence formula."""
    if aggregate_risk >= 62:
        verdict = "Likely AI-Generated"
    elif aggregate_risk <= 38:
        verdict = "Likely Human"
    else:
        verdict = "Uncertain / Inconclusive"
    distance_from_midpoint = abs(aggregate_risk - 50.0) / 50.0
    confidence = int(np.round(55 + distance_from_midpoint * 43))
    return verdict, confidence
