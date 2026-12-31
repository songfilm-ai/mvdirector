# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Multi-take coverage planning for rapid-cut high-energy bursts.

Consolidates contiguous rapid-cut non-lipsync bursts (shots shorter than
``multi_take_burst_threshold_seconds`` in choruses, pre-choruses, drops, or other
high-intensity spans) into 2-3 shared A/B/C coverage takes capped at
``multi_take_max_seconds``. Longer narrative beats (>= ``multi_take_solo_floor_seconds``)
and all solo lip-sync shots remain strictly 1:1.

At assembly time, ``intercut_plans`` slices each coverage group back onto the exact
rapid-cut beat boundaries (0.8s-1.8s) while alternating angles A/B/C without repeating
the same take back-to-back.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from fractions import Fraction

from ..config import VideoConfig
from ..models import (
    Analysis,
    AudioSlice,
    ContinuityMode,
    Framing,
    Shot,
    ShotType,
)
from ..timebase import as_frame_rate, resolve_frame_rate
from .segmenter import frames_for

_HIGH_ENERGY_SECTION_RE = re.compile(
    r"\b(?:chorus|pre[- ]?chorus|post[- ]?chorus|drop|hook|climax|refrain|breakdown)\b",
    re.IGNORECASE,
)

# Distinct angle cycle for A / B / C coverage takes so each take reads as fresh camera coverage.
_COVERAGE_FRAMING_CYCLE: tuple[Framing, ...] = (
    Framing.WIDE,
    Framing.MEDIUM,
    Framing.CLOSE_UP,
)

# Minimum number of rapid-cut shots required to form a multi-take coverage burst.
_MIN_BURST_SHOTS = 3
# Minimum readable slice duration when preserving interior cut timestamps.
_MIN_SLICE_SECONDS = 0.75
# Maximum interior cut timestamps stored on Shot.coverage_cut_times (schema limit).
_MAX_COVERAGE_CUT_TIMES = 32


def _is_high_energy_burst_shot(shot: Shot, *, min_intensity: float) -> bool:
    if shot.intensity >= min_intensity:
        return True
    section = (shot.section or "").strip()
    return bool(section and _HIGH_ENERGY_SECTION_RE.search(section))


def _is_burst_eligible(
    shot: Shot,
    *,
    idx: int,
    last_idx: int,
    next_shot: Shot | None,
    burst_threshold: float,
    solo_floor: float,
    min_intensity: float,
) -> bool:
    if idx == last_idx:
        return False
    if shot.type is ShotType.LIPSYNC:
        return False
    if shot.continuity is not ContinuityMode.CUT:
        return False
    if next_shot is not None and next_shot.continuity is ContinuityMode.CONTINUE:
        return False
    if bool((shot.end_frame_path or "").strip()) or shot.requires_first_last_frame:
        return False
    if shot.composited_surface is not None:
        return False
    dur = shot.duration
    if not math.isfinite(dur) or dur <= 0.0:
        return False
    # Narrative beats at or above the solo floor always remain 1:1.
    if dur >= solo_floor or dur >= burst_threshold:
        return False
    return _is_high_energy_burst_shot(shot, min_intensity=min_intensity)


def _select_interior_cuts(
    burst: Sequence[Shot], burst_start: float, burst_end: float
) -> list[float]:
    """Select readable, schema-bounded interior cut timestamps (>= _MIN_SLICE_SECONDS apart)."""
    cuts: list[float] = []
    last_t = burst_start
    for shot in burst[:-1]:
        cut_t = round(shot.end, 4)
        if (
            cut_t - last_t >= _MIN_SLICE_SECONDS - 1e-6
            and burst_end - cut_t >= _MIN_SLICE_SECONDS - 1e-6
        ):
            cuts.append(cut_t)
            last_t = cut_t
            if len(cuts) >= _MAX_COVERAGE_CUT_TIMES:
                break
    return cuts


def _coverage_take_handles(
    *,
    t_start: float,
    t_end: float,
    effective_cap: float,
    handle_seconds: float,
    song_duration: float,
    needs_head_transition: bool,
    needs_tail_transition: bool,
) -> tuple[float, float]:
    """Budget head/tail handles inside ``effective_cap`` on hard cuts so takes never exceed cap."""
    base = max(0.0, float(handle_seconds))
    max_head = min(base, max(0.0, t_start))
    max_tail = min(base, max(0.0, song_duration - t_end)) if song_duration > 0.0 else base
    req_head = max_head if needs_head_transition else 0.0
    req_tail = max_tail if needs_tail_transition else 0.0
    t_dur = max(0.0, t_end - t_start)
    spare = max(0.0, effective_cap - t_dur - req_head - req_tail)
    extra_tail = 0.0 if needs_tail_transition else min(max_tail, spare)
    spare = max(0.0, spare - extra_tail)
    extra_head = 0.0 if needs_head_transition else min(max_head, spare)
    return (round(req_head + extra_head, 3), round(req_tail + extra_tail, 3))


def _consolidate_burst(
    burst: Sequence[Shot],
    *,
    group_id: str,
    take_cap: float,
    video_cfg: VideoConfig,
    fps_rate: Fraction,
    song_duration: float,
    next_transition: str | None = None,
) -> list[Shot]:
    """Consolidate a rapid-cut burst into 2-3 A/B/C coverage takes covering the exact same span."""
    burst_start = burst[0].start
    burst_end = burst[-1].end
    total_dur = max(0.0, burst_end - burst_start)
    if total_dur <= 0.0 or len(burst) < _MIN_BURST_SHOTS:
        return list(burst)

    # Choose 2 or 3 coverage takes so each take fits within take_cap (when possible) and never
    # exceeds the original shot count (otherwise consolidation would add GPU renders).
    effective_cap = max(1.0, float(take_cap))
    min_takes_for_cap = max(2, math.ceil(total_dur / effective_cap))
    if min_takes_for_cap >= len(burst):
        # Burst already requires as many takes as shots under take_cap; keep original shots.
        return list(burst)
    take_count = min(3, min_takes_for_cap)
    # If 3 takes still exceed effective_cap per take, split into sub-windows of <= 3*effective_cap
    # so every generated coverage take stays strictly <= effective_cap.
    if total_dur / take_count > effective_cap + 1e-6:
        mid = len(burst) // 2
        if mid >= _MIN_BURST_SHOTS and (len(burst) - mid) >= _MIN_BURST_SHOTS:
            split_idx = mid
        else:
            # Find the longest prefix (>= _MIN_BURST_SHOTS) fitting within 3 * effective_cap.
            split_idx = 0
            for cand in range(len(burst) - 1, _MIN_BURST_SHOTS - 1, -1):
                if burst[cand - 1].end - burst_start <= 3.0 * effective_cap + 1e-6:
                    split_idx = cand
                    break
        if split_idx >= _MIN_BURST_SHOTS:
            left = _consolidate_burst(
                burst[:split_idx],
                group_id=f"{group_id}a",
                take_cap=effective_cap,
                video_cfg=video_cfg,
                fps_rate=fps_rate,
                song_duration=song_duration,
                next_transition=burst[split_idx].transition_in,
            )
            right = (
                _consolidate_burst(
                    burst[split_idx:],
                    group_id=f"{group_id}b",
                    take_cap=effective_cap,
                    video_cfg=video_cfg,
                    fps_rate=fps_rate,
                    song_duration=song_duration,
                    next_transition=next_transition,
                )
                if (len(burst) - split_idx) >= _MIN_BURST_SHOTS
                else list(burst[split_idx:])
            )
            return [*left, *right]
        # Otherwise keep shots intact rather than violating the model take-length cap.
        return list(burst)

    # Preserve exact interior beat-locked cut points from the original rapid-cut burst.
    interior_cuts = _select_interior_cuts(burst, burst_start, burst_end)

    # Partition [burst_start, burst_end] into `take_count` equal-ish takes whose boundaries
    # sum identically to total_dur and each stay <= effective_cap.
    take_edges: list[float] = [burst_start]
    for k in range(1, take_count):
        take_edges.append(round(burst_start + (total_dur * k) / take_count, 4))
    take_edges.append(burst_end)

    default_trans = video_cfg.transition
    enter_trans = burst[0].transition_in or default_trans
    exit_trans = next_transition or default_trans

    fps_f = float(fps_rate)
    takes: list[Shot] = []
    # Pick representative seed shots spread across the burst for lyrics/characters/metadata.
    for k in range(take_count):
        rep_idx = min(len(burst) - 1, round(k * (len(burst) - 1) / max(1, take_count - 1)))
        rep = burst[rep_idx]
        t_start = take_edges[k]
        t_end = take_edges[k + 1]
        t_dur = max(0.05, t_end - t_start)

        head_h, tail_h = _coverage_take_handles(
            t_start=t_start,
            t_end=t_end,
            effective_cap=effective_cap,
            handle_seconds=video_cfg.handle_seconds,
            song_duration=song_duration,
            needs_head_transition=(k == 0 and enter_trans != "cut"),
            needs_tail_transition=(k == take_count - 1 and exit_trans != "cut"),
        )
        slice_start = max(0.0, t_start - head_h)
        slice_end = min(song_duration, t_end + tail_h) if song_duration > 0.0 else (t_end + tail_h)
        num_frames = frames_for(
            slice_end - slice_start,
            video_cfg.fps,
            video_cfg.frame_multiple,
            video_cfg.frame_offset,
        )

        # Merge lyrics overlapping this take's span without duplicating identical lines.
        span_lyrics: list[str] = []
        for s in burst:
            if s.end > t_start + 1e-4 and s.start < t_end - 1e-4 and s.lyrics.strip():
                line = s.lyrics.strip()
                if not span_lyrics or span_lyrics[-1] != line:
                    span_lyrics.append(line)

        mean_intensity = sum(s.intensity * s.duration for s in burst) / max(1e-6, total_dur)
        take_framing = _COVERAGE_FRAMING_CYCLE[k % len(_COVERAGE_FRAMING_CYCLE)]

        # Aggregate unique characters & props across the burst so A/B/C coverage stays coherent.
        chars: list[str] = []
        for s in burst:
            for c in s.characters:
                if c not in chars:
                    chars.append(c)
        props: list[str] = []
        for s in burst:
            for p in s.props:
                if p not in props:
                    props.append(p)

        # Clear stale camera_angle if consolidating already-directed shots onto a new framing.
        angle = rep.camera_angle
        if angle and rep.framing is not take_framing:
            angle = ""
        update_fields: dict[str, object] = {
            "start": t_start,
            "end": t_end,
            "audio_slice": AudioSlice(
                path=rep.audio_slice.path,
                start=round(slice_start, 3),
                end=round(slice_end, 3),
                head_handle=round(t_start - slice_start, 3),
            ),
            "num_frames": max(num_frames, int(round(t_dur * fps_f))),
            "camera_angle": angle,
            "continuity": ContinuityMode.CUT,
            "transition_in": burst[0].transition_in if k == 0 else "cut",
            "intensity": round(min(1.0, max(0.0, mean_intensity)), 4),
            "lyrics": " / ".join(span_lyrics) if span_lyrics else rep.lyrics,
            "characters": chars or list(rep.characters),
            "props": props or list(rep.props),
            "coverage_group": group_id,
            "coverage_cut_times": list(interior_cuts) if k == 0 else [],
        }
        from mvdirector.models import update_shot_spec

        take = rep.model_copy(update=update_fields)
        update_shot_spec(take, framing=take_framing)
        takes.append(take)
    return takes


def apply_multi_take_coverage(
    shots: Sequence[Shot],
    video_cfg: VideoConfig,
    *,
    analysis: Analysis | None = None,
    fps_rate: int | Fraction | None = None,
    profile_take_cap: float | None = None,
) -> list[Shot]:
    """Consolidate rapid-cut high-energy bursts into 2-3 shared A/B/C coverage takes.

    Returns a new re-indexed list of shots covering the exact same timeline. When
    ``video_cfg.multi_take_coverage`` is False or no eligible rapid-cut burst exists,
    returns ``list(shots)`` unchanged.
    """
    if not video_cfg.multi_take_coverage or len(shots) < _MIN_BURST_SHOTS:
        return list(shots)

    burst_threshold = float(video_cfg.multi_take_burst_threshold_seconds)
    solo_floor = max(burst_threshold, float(video_cfg.multi_take_solo_floor_seconds))
    max_clip = float(video_cfg.max_clip_seconds)
    raw_take_cap = video_cfg.multi_take_max_seconds
    if raw_take_cap is not None and math.isfinite(float(raw_take_cap)):
        take_cap = min(float(raw_take_cap), max_clip)
    elif (
        profile_take_cap is not None
        and not isinstance(profile_take_cap, bool)
        and math.isfinite(float(profile_take_cap))
        and float(profile_take_cap) > 0.0
    ):
        take_cap = min(float(profile_take_cap), max_clip)
    else:
        take_cap = max_clip
    if take_cap <= 0.0:
        return list(shots)

    rate = (
        as_frame_rate(fps_rate)
        if fps_rate is not None
        else resolve_frame_rate(video_cfg.fps, video_cfg.fps_rational)
    )
    song_duration = (
        float(analysis.duration)
        if analysis is not None and math.isfinite(analysis.duration) and analysis.duration > 0.0
        else (shots[-1].end if shots else 0.0)
    )
    min_intensity = float(video_cfg.assembly_intercut_min_intensity)

    out: list[Shot] = []
    burst: list[Shot] = []
    burst_section = ""
    burst_setting = ""
    group_counter = 0
    changed = False

    def _flush_burst(following_transition: str | None = None) -> None:
        nonlocal burst_section, burst_setting, group_counter, changed
        if not burst:
            return
        if len(burst) >= _MIN_BURST_SHOTS:
            group_counter += 1
            consolidated = _consolidate_burst(
                burst,
                group_id=f"cov_{group_counter:03d}",
                take_cap=take_cap,
                video_cfg=video_cfg,
                fps_rate=rate,
                song_duration=song_duration,
                next_transition=following_transition,
            )
            if len(consolidated) != len(burst):
                changed = True
            out.extend(consolidated)
        else:
            out.extend(burst)
        burst.clear()
        burst_section = ""
        burst_setting = ""

    last_idx = len(shots) - 1
    for idx, shot in enumerate(shots):
        next_shot = shots[idx + 1] if idx + 1 < len(shots) else None
        eligible = _is_burst_eligible(
            shot,
            idx=idx,
            last_idx=last_idx,
            next_shot=next_shot,
            burst_threshold=burst_threshold,
            solo_floor=solo_floor,
            min_intensity=min_intensity,
        )
        if eligible:
            sec = (shot.section or "").strip().casefold()
            setting = (shot.setting or "").strip().casefold()
            if burst and (sec != burst_section or setting != burst_setting):
                _flush_burst(shot.transition_in)
            if not burst:
                burst_section = sec
                burst_setting = setting
            burst.append(shot)
        else:
            _flush_burst(shot.transition_in)
            out.append(shot)
    _flush_burst(None)

    if not changed:
        return list(shots)

    # Re-index shot IDs and indices cleanly while updating audio slice paths for newly formed takes.
    reindexed: list[Shot] = []
    for new_idx, shot in enumerate(out):
        new_id = f"s{new_idx + 1:03d}"
        new_slice = shot.audio_slice.model_copy(
            update={"path": f"assets/audio_slices/{new_id}.wav"}
        )
        reindexed.append(
            shot.model_copy(
                update={
                    "id": new_id,
                    "index": new_idx,
                    "audio_slice": new_slice,
                }
            )
        )
    return reindexed
