"""In-memory analysis report storage and established export rendering."""
from __future__ import annotations

import json
import logging
import os
import time
import re
from pathlib import Path
from typing import Any

import soundfile as sf

from app.core.exceptions import AnalysisNotFoundError
from audio_processing import decode_audio_bytes
from core.config import get_settings

# Retention policy: configurable via VOICESHIELD_FEEDBACK_RETENTION_DAYS
# Default: None means keep indefinitely unless explicitly cleared.
DEFAULT_RETENTION_DAYS: int | None = None

logger = logging.getLogger(__name__)

# In-memory caches for analysis reports and audio bytes.
REPORT_CACHE: dict[str, dict[str, Any]] = {}
AUDIO_CACHE: dict[str, bytes] = {}

# Sanitise filenames: allow only alphanumerics, underscores, hyphens, and dots.
_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_.\-]+$")


def _is_safe_filename(name: str) -> bool:
    """Return True if the filename contains no path traversal or dangerous characters."""
    return bool(_SAFE_FILENAME_RE.match(name))


def _compute_retention_cutoff_days() -> int | None:
    """Read the configured retention period; None means keep indefinitely."""
    val = os.getenv("VOICESHIELD_FEEDBACK_RETENTION_DAYS")
    if val is None or val.strip() == "":
        return DEFAULT_RETENTION_DAYS
    try:
        d = int(val)
        if d < 0:
            return DEFAULT_RETENTION_DAYS
        return d
    except ValueError:
        return DEFAULT_RETENTION_DAYS


def _purge_expired_entries() -> None:
    """Remove audio files and manifest entries older than the retention cutoff.

    This is a manual/safe operation — it does NOT run automatically.
    Call only when explicitly requested, e.g. via a one-off script.

    Manifest entries written by record_feedback() are keyed by ``id`` and
    store no ``audio_path`` (privacy). The audio filename is derived from
    the entry ``id`` as ``{id}.wav`` inside ``hard_examples/``. Deletion
    targets are validated to stay within ``hard_examples/`` so no path
    traversal can escape the directory.
    """
    cutoff_days = _compute_retention_cutoff_days()
    if cutoff_days is None:
        # Nothing to purge: keep everything indefinitely.
        return

    # Use the configured storage directory (consistent with record_feedback)
    # and resolve it once so every candidate is checked against the same dir.
    hard_dir = (get_settings().project_root / "hard_examples").resolve()
    if not hard_dir.is_dir():
        return

    now = time.time()
    cutoff_seconds = cutoff_days * 86400

    manifest_path = hard_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return

    with manifest_path.open("r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    kept_lines: list[str] = []
    for line in lines:
        try:
            entry = json.loads(line)
            entry_id = entry.get("id", "")
            if not entry_id or not _is_safe_filename(entry_id):
                # Malformed / unsafe identifier: keep the line, skip purge.
                kept_lines.append(line)
                continue

            audio_name = f"{entry_id}.wav"
            # Resolve the candidate before any deletion decision; never trust
            # a stored audio_path (legacy entries carry absolute Windows paths).
            audio_path = (hard_dir / audio_name).resolve()

            # Reject anything that resolves outside the storage directory,
            # including symlinks that escape hard_examples/.
            try:
                audio_path.relative_to(hard_dir)
            except ValueError:
                kept_lines.append(line)
                continue

            # Never delete the storage directory itself.
            if audio_path == hard_dir:
                kept_lines.append(line)
                continue

            if audio_path.is_file():
                try:
                    file_mtime = audio_path.stat().st_mtime
                    if now - file_mtime > cutoff_seconds:
                        try:
                            audio_path.unlink()
                        except OSError:
                            pass
                        continue  # drop this manifest line
                except OSError:
                    pass
            kept_lines.append(line)
        except (json.JSONDecodeError, KeyError, OSError):
            kept_lines.append(line)

    if kept_lines != lines:
        with manifest_path.open("w", encoding="utf-8") as out:
            for line in kept_lines:
                out.write(line + "\n")


def store_analysis(analysis_id: str, report: dict[str, Any], audio_bytes: bytes) -> None:
    """Preserve the current report/feedback cache semantics during Phase 2."""
    REPORT_CACHE[analysis_id] = report
    AUDIO_CACHE[analysis_id] = audio_bytes


def get_report(analysis_id: str) -> dict[str, Any]:
    try:
        return REPORT_CACHE[analysis_id]
    except KeyError as error:
        raise AnalysisNotFoundError("Analysis report expired or not found.") from error


def record_feedback(
    analysis_id: str, correct_label: int, user_notes: str | None, consent: bool
) -> dict[str, str]:
    """Record feedback with explicit opt-in for audio retention.

    - If consent is False: audio is NOT persisted to hard_examples.
    - If consent is True: audio is saved, subject to the retention policy.
    """
    settings = get_settings()
    hard_dir = settings.project_root / "hard_examples"
    hard_dir.mkdir(parents=True, exist_ok=True)
    audio_bytes = AUDIO_CACHE.get(analysis_id)
    cached_report = REPORT_CACHE.get(analysis_id, {})
    entry_id = f"hard_{int(time.time())}_{analysis_id}"
    out_audio_path = hard_dir / f"{entry_id}.wav"

    audio_saved = False
    if consent and audio_bytes:
        try:
            # Validate filename safety — entry_id is already structured, but guard anyway.
            if _is_safe_filename(entry_id):
                samples = decode_audio_bytes(audio_bytes)
                sf.write(str(out_audio_path), samples, 16_000)
                audio_saved = True
            else:
                # Should never happen with our entry_id format, but log and skip.
                logger.warning("Unsafe filename rejected for hard_example: %s", entry_id)
        except Exception as error:
            logger.error("Error saving audio to hard_examples: %s", error)

    # Build manifest entry — do NOT store the full absolute audio_path for privacy.
    # Instead, store a relative identifier; the frontend can reference entry_id.
    manifest_line = {
        "id": entry_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "analysis_id": analysis_id,
        "original_risk": cached_report.get("ai_risk_percent"),
        "original_verdict": cached_report.get("verdict"),
        "corrected_label": correct_label,
        "is_human": correct_label == 0,
        "consent": consent,
        "audio_saved": audio_saved,
        "user_notes": user_notes,
    }
    with (hard_dir / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(manifest_line) + "\n")
    return {
        "status": "success",
        "message": (
            f"Sample {analysis_id} logged."
            if not consent
            else f"Sample {analysis_id} logged to hard_examples for continuous retraining."
        ),
        "entry_id": entry_id,
    }


def render_html_report(data: dict[str, Any], analysis_id: str) -> str:
    """Return the pre-existing printable report format without changing fields."""
    return f"""<!DOCTYPE html>
<html><head><meta charset=\"UTF-8\"><title>VoiceShield AI - Forensic Verification Report [{analysis_id}]</title>
<style>body {{ font-family: 'Segoe UI', sans-serif; background: #0f1419; color: #fff; padding: 40px; }} .box {{ max-width: 800px; margin: 0 auto; background: #1a1f2e; border: 1px solid #333; border-radius: 12px; padding: 30px; }} h1 {{ color: #00d4ff; }} .badge {{ display: inline-block; padding: 6px 14px; border-radius: 6px; font-weight: bold; }} .badge-ai {{ background: #ff4757; }} .badge-human {{ background: #2ed573; }} .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin: 20px 0; }} .item {{ background: #242a3a; padding: 12px; border-radius: 8px; }} .label {{ font-size: .8em; color: #888; }} .val {{ font-size: 1.2em; font-weight: bold; color: #00d4ff; }}</style></head>
<body><div class=\"box\"><h1>VoiceShield AI — Voice Authenticity Audit Report</h1>
<p><strong>Report ID:</strong> {data['analysis_id']} | <strong>Generated:</strong> {data['timestamp']}</p>
<div class=\"badge {'badge-ai' if data['verdict'] == 'Likely AI-Generated' else 'badge-human'}\">VERDICT: {data['verdict'].upper()} ({data['ai_risk_percent']}% AI Risk)</div>
<div class=\"grid\"><div class=\"item\"><div class=\"label\">Overall Confidence</div><div class=\"val\">{data['confidence']}%</div></div><div class=\"item\"><div class=\"label\">Language Detected</div><div class=\"val\">{data['language_detected']}</div></div><div class=\"item\"><div class=\"label\">Duration Analyzed</div><div class=\"val\">{data['duration_seconds']}s ({data['total_segments_analyzed']} segments)</div></div><div class=\"item\"><div class=\"label\">Worst-Segment Risk</div><div class=\"val\">{data['forensics_summary']['worst_segment_risk']}%</div></div></div>
<h3>Forensic Acoustic Sub-Scores</h3><div class=\"grid\"><div class=\"item\"><div class=\"label\">Spectral Discontinuity</div><div class=\"val\">{data['explanation']['spectral_score']}%</div></div><div class=\"item\"><div class=\"label\">Pitch/Jitter Stability</div><div class=\"val\">{data['explanation']['pitch_stability_score']}%</div></div><div class=\"item\"><div class=\"label\">Missing Micro-Breathing</div><div class=\"val\">{data['explanation']['missing_breathing_score']}%</div></div><div class=\"item\"><div class=\"label\">Formant Irregularity</div><div class=\"val\">{data['explanation']['formant_score']}%</div></div></div>
<p>{data['disclaimer']}</p></div></body></html>"""
