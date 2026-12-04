"""Lost prompt recovery across recording splits and rollover boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Optional, Sequence

from ..ingest.sources import AudioFile

CONTINUATION_PATTERN = re.compile(
    r"^(and|but|because|then|so|also|which|that|or|nor|yet)\b",
    re.IGNORECASE,
)


@dataclass
class RecoveryClip:
    order: int
    role: str
    source_path: str
    tail_seconds: int
    output_base: str


@dataclass
class PromptRecoveryPlan:
    status: str
    reason: str
    latest_file: str
    predecessor_file: Optional[str]
    rollover_detected: bool
    boundary_gap_seconds: Optional[float]
    starts_mid_thought: bool
    clip_plan: list[RecoveryClip]


def _resolve_local_tz(dt: datetime):
    """Return the host local tzinfo for a naive wall-clock datetime."""
    try:
        return dt.astimezone().tzinfo
    except (OSError, OverflowError, ValueError):
        return datetime.now().astimezone().tzinfo


def _parse_iso_to_utc_candidates(raw_iso: str) -> list[float]:
    """Convert an ISO-8601 timestamp string to candidate UTC epoch seconds.

    Timezone-aware timestamps return a single exact UTC timestamp.
    Naive timestamps (such as hardware wall-clock filenames parsed without an
    offset) evaluate both fold=0 and fold=1 in the host's local timezone so DST
    fall-back and spring-forward transitions preserve both candidate offsets.
    """
    dt = datetime.fromisoformat(raw_iso)
    if dt.tzinfo is not None:
        return [dt.astimezone(timezone.utc).timestamp()]

    candidates: list[float] = []
    for fold in (0, 1):
        folded = dt.replace(fold=fold)
        local_tz = _resolve_local_tz(folded)
        if local_tz is None:
            local_tz = datetime.now().astimezone().tzinfo or timezone.utc
        ts = folded.replace(tzinfo=local_tz).astimezone(timezone.utc).timestamp()
        if ts not in candidates:
            candidates.append(ts)
    return candidates


def _parse_iso_to_utc_timestamp(raw_iso: str) -> float:
    """Convert an ISO-8601 timestamp string to UTC epoch seconds."""
    return _parse_iso_to_utc_candidates(raw_iso)[0]


def _audio_sort_key(audio: AudioFile) -> tuple[int, float, float, str]:
    primary_raw = audio.recording_start_iso or audio.last_modified_iso
    try:
        primary_candidates = _parse_iso_to_utc_candidates(primary_raw)
    except (ValueError, TypeError, OSError, OverflowError):
        return (1, 0.0, 0.0, primary_raw)
    try:
        mtime_ts = _parse_iso_to_utc_timestamp(audio.last_modified_iso)
    except (ValueError, TypeError, OSError, OverflowError):
        mtime_ts = primary_candidates[0]

    if len(primary_candidates) > 1:
        not_after_mtime = [ts for ts in primary_candidates if ts <= mtime_ts]
        if not_after_mtime:
            primary_ts = min(not_after_mtime, key=lambda ts: abs(mtime_ts - ts))
        else:
            primary_ts = min(primary_candidates, key=lambda ts: abs(mtime_ts - ts))
    else:
        primary_ts = primary_candidates[0]

    return (0, primary_ts, mtime_ts, audio.filename)


def analyze_prompt_recovery(
    audio_files: Sequence[AudioFile],
    latest_transcript_text: Optional[str] = None,
    latest_tail_minutes: int = 15,
    predecessor_tail_minutes: int = 5,
    rollover_tolerance_seconds: float = 2.0,
) -> PromptRecoveryPlan:
    """Analyze audio files to determine if thought continuation across a split occurred."""
    if not audio_files:
        raise ValueError("No audio files provided for prompt recovery analysis.")

    # Sort files by UTC-normalized recording start if available, else by last modified
    sorted_files = sorted(audio_files, key=_audio_sort_key)
    latest = sorted_files[-1]
    predecessor = sorted_files[-2] if len(sorted_files) > 1 else None

    rollover_detected = False
    boundary_gap_seconds = None

    if predecessor and latest.recording_start_iso:
        try:
            latest_candidates = _parse_iso_to_utc_candidates(latest.recording_start_iso)
            pred_candidates = _parse_iso_to_utc_candidates(predecessor.last_modified_iso)
            gap = min(
                abs(l_ts - p_ts)
                for l_ts in latest_candidates
                for p_ts in pred_candidates
            )
            boundary_gap_seconds = round(gap, 3)
            rollover_detected = boundary_gap_seconds <= rollover_tolerance_seconds
        except (ValueError, TypeError, OSError, OverflowError):
            boundary_gap_seconds = None
            rollover_detected = False

    starts_mid_thought = False
    if latest_transcript_text:
        cleaned = latest_transcript_text.lstrip("\ufeff").strip()
        starts_mid_thought = bool(CONTINUATION_PATTERN.search(cleaned))

    include_predecessor = predecessor is not None and (rollover_detected or starts_mid_thought)

    safe_latest_tail = max(0, latest_tail_minutes)
    safe_predecessor_tail = max(0, predecessor_tail_minutes)

    clip_plan: list[RecoveryClip] = []
    if include_predecessor and predecessor:
        clip_plan.append(
            RecoveryClip(
                order=1,
                role="predecessor-tail",
                source_path=str(predecessor.path),
                tail_seconds=safe_predecessor_tail * 60,
                output_base=f"previous-tail-{safe_predecessor_tail}min",
            )
        )

    clip_plan.append(
        RecoveryClip(
            order=len(clip_plan) + 1,
            role="latest-tail",
            source_path=str(latest.path),
            tail_seconds=safe_latest_tail * 60,
            output_base=f"tail-{safe_latest_tail}min",
        )
    )

    if rollover_detected:
        reason = "predecessor-close-time-matches-latest-filename-start"
    elif starts_mid_thought and predecessor:
        reason = "latest-exact-asr-starts-with-continuation-cue"
    elif not predecessor:
        reason = "no-predecessor-found"
    else:
        reason = "no-rollover-or-continuation-evidence"

    return PromptRecoveryPlan(
        status="include-predecessor-tail" if include_predecessor else "latest-only",
        reason=reason,
        latest_file=latest.filename,
        predecessor_file=predecessor.filename if predecessor else None,
        rollover_detected=rollover_detected,
        boundary_gap_seconds=boundary_gap_seconds,
        starts_mid_thought=starts_mid_thought,
        clip_plan=clip_plan,
    )
