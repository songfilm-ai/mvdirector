# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model-agnostic beat-timestamped multi-cut shot block planning and formatting.

When a video workflow profile declares ``capabilities.supports_internal_cuts = true``,
long non-singing shots (narrative or B-roll) can carry 2-4 beat-aligned internal sub-cuts
formatted as ``0.0-2.4s: ... [cut] 2.4-5.1s: ...`` so one video generation delivers fast
rhythmic pacing without triggering fast-forward / strobe artifacts.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from mvdirector.models import Manifest, Shot, ShotType, SubCutBlock

MAX_INTERNAL_SEGMENTS = 4
MIN_SUB_CUT_DURATION_SEC = 1.4
DEFAULT_MAX_CUTS_PER_SEC = 0.5
MIN_MULTICUT_CLIP_DURATION_SEC = 3.2
_EMBEDDED_CUT_TOKEN_RE = re.compile(r"\[\s*cut\s*\]", re.IGNORECASE)

_DEFAULT_ANGLE_PROGRESSION: tuple[str, ...] = (
    "establishing angle setting the scene and mood",
    "tighter detail cut emphasizing texture and movement",
    "dynamic side-angle shift tracking motion across frame",
    "wide pull-back resolving the beat transition",
)


def _safe_rate(max_cuts_per_sec: float) -> float:
    if (
        isinstance(max_cuts_per_sec, bool)
        or not isinstance(max_cuts_per_sec, (int, float))
        or not math.isfinite(float(max_cuts_per_sec))
        or float(max_cuts_per_sec) <= 0.0
    ):
        return DEFAULT_MAX_CUTS_PER_SEC
    return min(2.0, max(0.1, float(max_cuts_per_sec)))


def is_multicut_eligible(
    shot: Shot, *, min_clip_duration: float = MIN_MULTICUT_CLIP_DURATION_SEC
) -> bool:
    """Return True if ``shot`` may safely carry beat-timestamped internal sub-cuts.

    Singing / lip-sync shots are excluded so mouth synchronization never fractures mid-phrase.
    """
    if shot.type is ShotType.LIPSYNC or shot.singers:
        return False
    return shot.duration >= max(MIN_SUB_CUT_DURATION_SEC * 2.0, float(min_clip_duration))


def plan_beat_timestamped_sub_cuts(
    shot: Shot,
    beat_times: Sequence[float],
    *,
    max_cuts_per_sec: float = DEFAULT_MAX_CUTS_PER_SEC,
    max_segments: int = MAX_INTERNAL_SEGMENTS,
    min_segment_sec: float = MIN_SUB_CUT_DURATION_SEC,
    segment_prompts: Sequence[str] | None = None,
) -> list[SubCutBlock]:
    """Partition an eligible non-singing shot into 2-4 beat-aligned sub-cut blocks.

    Enforces a strict cut-density ceiling (``max_cuts_per_sec``) and minimum sub-cut dwell
    time (``min_segment_sec``) so generated clips maintain natural motion rather than
    fast-forwarding or strobing.
    """
    if not is_multicut_eligible(shot, min_clip_duration=min_segment_sec * 2.0):
        return []

    duration = round(float(shot.duration), 3)
    rate = _safe_rate(max_cuts_per_sec)
    min_dwell = max(float(min_segment_sec), 1.0 / rate)
    capped_segments = max(1, min(int(max_segments), MAX_INTERNAL_SEGMENTS))
    # Number of internal cuts is bounded by both segment cap and cuts/sec density cap.
    max_internal_cuts = min(capped_segments - 1, int(math.floor(duration * rate)))
    if max_internal_cuts < 1:
        return []

    # Collect musical beat offsets strictly inside (min_dwell, duration - min_dwell).
    candidate_offsets: list[float] = []
    for raw_beat in beat_times:
        if isinstance(raw_beat, bool) or not isinstance(raw_beat, (int, float)):
            continue
        beat = float(raw_beat)
        if not math.isfinite(beat):
            continue
        offset = round(beat - shot.start, 3)
        if min_dwell - 1e-6 <= offset <= (duration - min_dwell) + 1e-6:
            candidate_offsets.append(offset)
    candidate_offsets = sorted(set(candidate_offsets))

    chosen: list[float] = []
    beat_aligned = True
    if candidate_offsets:
        # Target evenly distributed interior split points, snapping each to the nearest
        # available beat that still respects min_dwell spacing.
        target_count = min(max_internal_cuts, len(candidate_offsets))
        ideal_step = duration / (target_count + 1)
        prev = 0.0
        for idx in range(1, target_count + 1):
            ideal = ideal_step * idx
            valid = [
                off
                for off in candidate_offsets
                if off - prev >= min_dwell - 1e-6 and duration - off >= min_dwell - 1e-6
            ]
            if not valid:
                break
            best = min(valid, key=lambda off: abs(off - ideal))
            chosen.append(best)
            prev = best
    else:
        # Fallback to evenly spaced structural splits when no beat timestamps fall inside the clip.
        beat_aligned = False
        target_segments = min(capped_segments, int(math.floor(duration / min_dwell)))
        if target_segments >= 2:
            step = duration / target_segments
            chosen = [round(step * idx, 2) for idx in range(1, target_segments)]

    if not chosen:
        return []

    boundaries = [0.0, *chosen, duration]
    base_cue = (shot.motion_prompt or shot.still_prompt or "").strip()
    blocks: list[SubCutBlock] = []
    for seg_idx in range(len(boundaries) - 1):
        seg_start = round(boundaries[seg_idx], 2)
        seg_end = round(boundaries[seg_idx + 1], 2)
        if seg_end <= seg_start:
            continue
        if segment_prompts and seg_idx < len(segment_prompts) and segment_prompts[seg_idx].strip():
            seg_prompt = segment_prompts[seg_idx].strip()
        elif seg_idx == 0 and base_cue:
            seg_prompt = base_cue
        else:
            seg_prompt = _DEFAULT_ANGLE_PROGRESSION[seg_idx % len(_DEFAULT_ANGLE_PROGRESSION)]
        blocks.append(
            SubCutBlock(
                start_offset=seg_start,
                end_offset=seg_end,
                prompt=seg_prompt,
                beat_aligned=beat_aligned,
            )
        )
    return blocks if len(blocks) >= 2 else []


def sanitize_internal_cuts(
    cuts: Sequence[SubCutBlock],
    *,
    clip_duration: float,
    max_cuts_per_sec: float = DEFAULT_MAX_CUTS_PER_SEC,
    max_segments: int = MAX_INTERNAL_SEGMENTS,
    min_segment_sec: float = MIN_SUB_CUT_DURATION_SEC,
) -> list[SubCutBlock]:
    """Clamp and density-cap ``cuts`` so they fit ``clip_duration`` without rapid strobing."""
    if not cuts or not math.isfinite(clip_duration) or clip_duration <= 0.0:
        return []

    rate = _safe_rate(max_cuts_per_sec)
    min_dwell = max(float(min_segment_sec), 1.0 / rate)
    capped_segments = max(1, min(int(max_segments), MAX_INTERNAL_SEGMENTS))
    max_allowed_segments = min(capped_segments, max(1, int(math.floor(clip_duration * rate)) + 1))
    if max_allowed_segments < 2:
        return []

    ordered = sorted(cuts, key=lambda c: (c.start_offset, c.end_offset))
    clamped: list[SubCutBlock] = []
    for item in ordered:
        start = round(max(0.0, min(clip_duration, float(item.start_offset))), 2)
        end = round(max(0.0, min(clip_duration, float(item.end_offset))), 2)
        if end <= start:
            continue
        clamped.append(
            SubCutBlock(
                start_offset=start,
                end_offset=end,
                prompt=item.prompt.strip()[:500],
                camera_motion=item.camera_motion.strip()[:200],
                beat_aligned=item.beat_aligned,
            )
        )
    if len(clamped) < 2:
        return []

    # Merge neighboring sub-cuts whenever a segment is shorter than min_dwell or exceeds cap.
    merged: list[SubCutBlock] = [clamped[0]]
    for nxt in clamped[1:]:
        prev = merged[-1]
        seg_start = round(max(prev.end_offset, nxt.start_offset), 2)
        if seg_start >= nxt.end_offset:
            continue
        prev_dur = prev.end_offset - prev.start_offset
        nxt_dur = nxt.end_offset - seg_start
        too_short = prev_dur < min_dwell - 1e-6 or nxt_dur < min_dwell - 1e-6
        at_cap = len(merged) >= max_allowed_segments
        if too_short or at_cap:
            combined_prompt = prev.prompt
            if nxt.prompt and nxt.prompt.casefold() not in prev.prompt.casefold():
                combined_prompt = f"{prev.prompt}; {nxt.prompt}".strip("; ")[:500]
            merged[-1] = SubCutBlock(
                start_offset=prev.start_offset,
                end_offset=nxt.end_offset,
                prompt=combined_prompt,
                camera_motion=(prev.camera_motion or nxt.camera_motion)[:200],
                beat_aligned=prev.beat_aligned and nxt.beat_aligned,
            )
        else:
            merged.append(
                SubCutBlock(
                    start_offset=seg_start,
                    end_offset=nxt.end_offset,
                    prompt=nxt.prompt,
                    camera_motion=nxt.camera_motion,
                    beat_aligned=nxt.beat_aligned,
                )
            )
    return merged if len(merged) >= 2 else []


def _clean_segment_text(raw: str) -> str:
    cleaned = _EMBEDDED_CUT_TOKEN_RE.sub(" ", raw or "")
    return " ".join(cleaned.split()).strip().rstrip(".")


def format_multicut_prompt(sub_cuts: Sequence[SubCutBlock], *, base_motion_prompt: str = "") -> str:
    """Format beat-timestamped sub-cuts into a concise ``0.0-2.4s ... [cut] 2.4-5.1s ...`` cue."""
    if len(sub_cuts) < 2:
        return base_motion_prompt.strip()
    segments: list[str] = []
    for idx, cut in enumerate(sub_cuts):
        pieces: list[str] = []
        body = _clean_segment_text(cut.prompt)
        if not body and idx == 0 and base_motion_prompt.strip():
            body = _clean_segment_text(base_motion_prompt)
        if body:
            pieces.append(body)
        cam = _clean_segment_text(cut.camera_motion)
        if cam:
            pieces.append(cam)
        desc = (
            ", ".join(pieces)
            if pieces
            else _DEFAULT_ANGLE_PROGRESSION[idx % len(_DEFAULT_ANGLE_PROGRESSION)]
        )
        segments.append(f"{cut.start_offset:.1f}-{cut.end_offset:.1f}s: {desc}")
    return "Beat-synced multi-cut block: " + " [cut] ".join(segments) + "."


def apply_multicut_blocks_to_manifest(
    manifest: Manifest,
    beat_times: Sequence[float],
    *,
    supports_internal_cuts: bool,
    max_cuts_per_sec: float = DEFAULT_MAX_CUTS_PER_SEC,
) -> int:
    """Populate ``internal_cuts`` and ``allow_cuts`` on eligible shots when workflow supports it."""
    if not supports_internal_cuts:
        return 0
    updated = 0
    for shot in manifest.shots:
        if not is_multicut_eligible(shot):
            continue
        if shot.internal_cuts:
            sanitized = sanitize_internal_cuts(
                shot.internal_cuts,
                clip_duration=shot.duration,
                max_cuts_per_sec=max_cuts_per_sec,
            )
            if sanitized:
                shot.internal_cuts = sanitized
                shot.allow_cuts = True
                updated += 1
            continue
        planned = plan_beat_timestamped_sub_cuts(
            shot,
            beat_times,
            max_cuts_per_sec=max_cuts_per_sec,
        )
        if planned:
            shot.internal_cuts = planned
            shot.allow_cuts = True
            updated += 1
    return updated
