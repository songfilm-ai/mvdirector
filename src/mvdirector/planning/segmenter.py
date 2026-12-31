# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic timing: turn the beat grid into a gap-free list of shot time ranges.

Timing is computed in code, not by the language model, so cuts always land on bar
lines and the shots always cover the whole song.
"""

from __future__ import annotations

import bisect
import itertools
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mvdirector import plugins
from mvdirector.audio import genre as genre_mod
from mvdirector.audio.lyrics import section_singers
from mvdirector.comfy.profiles import frames_for as frames_for
from mvdirector.config import VideoConfig
from mvdirector.models import BOTH_VOICES, Analysis, ShotType, TimeSpan, VocalTurn

log = logging.getLogger(__name__)

_VALID_BAR_STEPS = (16, 8, 4, 2, 1)
_HIGH_INTENSITY_THRESHOLD = 0.80
_MEDIUM_INTENSITY_THRESHOLD = 0.55
_MIN_INTENSITY_SPREAD = 0.15
_APERIODIC_GATE_MAX_TRACK_SHARE = 0.85
_APERIODIC_SHOT_MIN_SHARE = 0.60


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    type: ShotType
    lyrics: str
    intensity: float
    section: str | None = None
    voice: str | None = None
    transition: str | None = None  # into this shot; None = video.transition

    @property
    def duration(self) -> float:
        return self.end - self.start


def split_long_span_at_silences(
    start: float,
    end: float,
    vocal_windows: list[TimeSpan],
    fps: int,
    *,
    min_seconds: float,
    max_seconds: float,
) -> list[int]:
    """Split ``[start, end]`` into exact-integer frame counts preferring inter-vocal silence gaps.

    Guarantees ``sum(counts) == round(end * fps) - round(start * fps)`` so chained sub-clips
    never accumulate frame drift.

    Credits & Attribution:
        Silence-midpoint exact-integer sub-clip splitting inspired by ``tsondo/musicvision``
        (https://github.com/tsondo/musicvision — ``src/musicvision/engine_registry.py``).
    """
    total_frames = max(1, round(end * fps) - round(start * fps))
    max_frames = max(1, int(math.floor(max_seconds * fps)))
    min_frames = max(1, min(max_frames, int(math.ceil(min_seconds * fps))))
    if total_frames <= max_frames:
        return [total_frames]

    # Collect silence gap midpoints inside (start, end) between sorted vocal windows.
    clipped = sorted(
        (
            (max(start, w.start), min(end, w.end))
            for w in vocal_windows
            if min(end, w.end) > max(start, w.start)
        ),
        key=lambda pair: pair[0],
    )
    silence_frames: list[int] = []
    for prev_w, next_w in zip(clipped[:-1], clipped[1:]):
        if next_w[0] - prev_w[1] >= 0.15:
            mid = 0.5 * (prev_w[1] + next_w[0])
            f_idx = round((mid - start) * fps)
            if 0 < f_idx < total_frames:
                silence_frames.append(f_idx)

    counts: list[int] = []
    cursor = 0
    while total_frames - cursor > max_frames:
        remaining = total_frames - cursor
        lo = cursor + min_frames
        hi = min(cursor + max_frames, total_frames - min_frames)
        if hi < lo:
            half = remaining // 2
            counts.append(half)
            cursor += half
            continue
        ideal = cursor + remaining / max(2, math.ceil(remaining / max_frames))
        candidates = [f for f in silence_frames if lo <= f <= hi]
        cut = min(candidates, key=lambda f: abs(f - ideal)) if candidates else int(round(ideal))
        cut = max(lo, min(hi, cut))
        counts.append(cut - cursor)
        cursor = cut
    counts.append(total_frames - cursor)
    return counts


def dp_phrase_cuts(
    analysis: Analysis,
    video: VideoConfig,
    candidate_points: list[float],
    *,
    locks: Sequence[TimeSpan] | None = None,
) -> list[float]:
    """Shortest-path DP over ``candidate_points`` minimizing mid-phrase/mid-lyric splits.

    Selects a subset of ``candidate_points`` (keeping ``0.0`` and ``analysis.duration``) such
    that every segment stays within ``[min_clip_seconds, max_clip_seconds]`` when possible and
    avoids slicing through active lyric lines, vocal windows, or editorial locks.

    Credits & Attribution:
        Global shortest-path phrase-aware slicing inspired by ``JavaDerek/music-video-pipeline``
        (https://github.com/JavaDerek/music-video-pipeline — ``slicing.py:phrase_aware_slicing``).
    """
    if analysis.duration <= 0.0:
        return [0.0]
    max_clip = max(0.1, video.max_clip_seconds)
    active_locks = [
        lk
        for lk in (editorial_lock_spans(analysis) if locks is None else locks)
        if lk.duration <= max_clip + 1e-6
    ]
    interior = sorted(
        {round(p, 3) for p in candidate_points if 1e-6 < p < analysis.duration - 1e-6}
    )
    if active_locks:
        filtered = [
            p
            for p in interior
            if not any(lk.start + 1e-3 < p < lk.end - 1e-3 for lk in active_locks)
        ]
        # Add lock edges if filtering interior candidates leaves a span > max_clip_seconds.
        check_pts = [0.0, *filtered, analysis.duration]
        if any(b - a > max_clip - 1e-6 for a, b in zip(check_pts[:-1], check_pts[1:])):
            cand_set = set(filtered)
            for lk in active_locks:
                for edge in (round(lk.start, 3), round(lk.end, 3)):
                    if 1e-6 < edge < analysis.duration - 1e-6:
                        cand_set.add(edge)
            filtered = sorted(cand_set)
        interior = filtered
    pts = [0.0, *[p for p in interior if p < analysis.duration - 1e-6], analysis.duration]
    n = len(pts)
    if n <= 2:
        return pts

    def _split_penalty(cut_time: float) -> float:
        if cut_time <= 0.0 or cut_time >= analysis.duration:
            return 0.0
        if active_locks and any(lk.start + 1e-3 < cut_time < lk.end - 1e-3 for lk in active_locks):
            return float("inf")
        penalty = 0.0
        for line in analysis.lyric_lines:
            if (
                line.start is not None
                and line.end is not None
                and line.start + 0.08 < cut_time < line.end - 0.08
            ):
                penalty += 10.0
        for win in analysis.vocal_windows:
            if win.start + 0.12 < cut_time < win.end - 0.12:
                penalty += 3.0
        return penalty

    penalties = [_split_penalty(p) for p in pts]
    lyric_spans = (
        _effective_aligned_lyric_spans(analysis) if video.broll_min_clip_seconds is not None else []
    )
    aperiodic_spans = (
        _aperiodic_vocal_spans_for_gating(analysis)
        if video.broll_min_clip_seconds is not None
        else []
    )
    intensities = analysis.bar_intensity
    has_contrast = (
        video.dynamic_pacing
        and len(intensities) >= len(analysis.bars)
        and len(analysis.bars) >= 2
        and (max(intensities[: len(analysis.bars)]) - min(intensities[: len(analysis.bars)]))
        >= _MIN_INTENSITY_SPREAD
    )
    inf = float("inf")
    dp = [inf] * n
    prev = [-1] * n
    dp[0] = 0.0

    for j in range(1, n):
        for i in range(j - 1, -1, -1):
            span = pts[j] - pts[i]
            if span > video.max_clip_seconds + 1e-6:
                break
            min_span = _min_clip_for_span(
                analysis, video, pts[i], pts[j], lyric_spans, aperiodic_spans=aperiodic_spans
            )
            if span < min_span - 1e-6:
                continue
            if has_contrast:
                span_intensity = _intensity_between(analysis, pts[i], pts[j])
                if span_intensity >= _HIGH_INTENSITY_THRESHOLD:
                    target_dur = min_span
                elif span_intensity < _MEDIUM_INTENSITY_THRESHOLD:
                    target_dur = video.max_clip_seconds
                else:
                    target_dur = 0.5 * (min_span + video.max_clip_seconds)
            else:
                target_dur = 0.5 * (min_span + video.max_clip_seconds)
            dur_cost = 0.15 * abs(span - target_dur)
            cost = dp[i] + penalties[j] + dur_cost
            if cost < dp[j]:
                dp[j] = cost
                prev[j] = i

    if prev[n - 1] == -1:
        return []  # no feasible constrained tiling; caller falls back cleanly

    chosen: list[float] = []
    cur = n - 1
    while cur >= 0:
        chosen.append(pts[cur])
        cur = prev[cur]
    chosen.reverse()
    return chosen


def shift_to_vocal_onset(
    points: list[float],
    vocal_windows: list[TimeSpan],
    video: VideoConfig,
    *,
    max_shift_seconds: float = 0.45,
    locks: Sequence[TimeSpan] = (),
) -> list[float]:
    """Locally nudge cut boundaries (zero cascade) to trim leading silence before vocal onsets.

    When a vocal phrase begins shortly after a cut (within ``max_shift_seconds``), shifts only
    that single boundary forward to the vocal onset if both neighboring shots remain within
    ``[min_clip_seconds, max_clip_seconds]`` and the previous shot is not actively sung there.

    Credits & Attribution:
        Zero-cascade local vocal-onset shifting inspired by ``JavaDerek/music-video-pipeline``
        (https://github.com/JavaDerek/music-video-pipeline — ``slicing.py:_prefer_vocal_onset``).
    """
    if len(points) < 3 or not vocal_windows:
        return list(points)
    result = list(points)
    for idx in range(1, len(result) - 1):
        cut = result[idx]
        prev_cut = result[idx - 1]
        next_cut = result[idx + 1]
        # Skip if vocals are already active across this boundary.
        if any(w.start <= cut <= w.end for w in vocal_windows):
            continue
        upcoming = [w.start for w in vocal_windows if cut < w.start <= cut + max_shift_seconds]
        if not upcoming:
            continue
        onset = round(min(upcoming), 3)
        if locks and any(lk.start + 1e-3 < onset < lk.end - 1e-3 for lk in locks):
            continue
        if (
            onset - prev_cut <= video.max_clip_seconds + 1e-6
            and next_cut - onset >= video.min_clip_seconds - 1e-6
        ):
            result[idx] = onset
    return result


def shift_cuts_off_words(
    points: list[float],
    analysis: Analysis,
    video: VideoConfig,
    *,
    genre_override: str = "auto",
    locks: Sequence[TimeSpan] = (),
    protected: set[float] | None = None,
    word_spans: Sequence[TimeSpan] | None = None,
    min_clip_override: float | None = None,
) -> list[float]:
    """Locally nudge interior cuts off split sung words using a BPM- and genre-scaled window.

    Uses ``GenreProfile.word_snap_max_beat_fraction`` scaled by ``60 / tempo_bpm`` (capped at
    120 ms) so breath/lyric-driven genres (e.g. hip-hop, ballad) avoid mid-word cuts without
    loosening rigid downbeat quantization on drum-driven genres (e.g. EDM, rock, dance-pop).
    """
    if len(points) < 3 or analysis.tempo_bpm <= 0:
        return list(points)
    genre_name = genre_mod.resolve_genre_name(analysis, genre_override)
    gprof = genre_mod.profile_for(genre_name)
    if gprof.word_snap_max_beat_fraction <= 0.0:
        return list(points)

    spans = (
        list(word_spans)
        if word_spans is not None
        else [
            TimeSpan(start=w.start, end=w.end)
            for w in analysis.alignment_warnings
            if w.kind == "boundary_word_cut"
            and math.isfinite(w.start)
            and math.isfinite(w.end)
            and w.end > w.start
        ]
    )
    if not spans:
        return list(points)

    max_shift = min(0.12, (60.0 / analysis.tempo_bpm) * gprof.word_snap_max_beat_fraction)
    margin = 0.02
    protected_set = protected or set()
    result = list(points)

    min_clip = video.min_clip_seconds if min_clip_override is None else min_clip_override
    for idx in range(1, len(result) - 1):
        cut = result[idx]
        if round(cut, 3) in protected_set:
            continue
        prev_cut = result[idx - 1]
        next_cut = result[idx + 1]
        splitting = [w for w in spans if (w.start + margin) < cut < (w.end - margin)]
        if not splitting:
            continue
        word = splitting[0]
        # Prefer the closer word boundary within the BPM-scaled snap window.
        edge_candidates = sorted(
            (round(word.start, 3), round(word.end, 3)),
            key=lambda edge: abs(edge - cut),
        )
        for cand in edge_candidates:
            if abs(cand - cut) > max_shift + 1e-6:
                continue
            if cand <= prev_cut or cand >= next_cut:
                continue
            if locks and any(lk.start + 1e-3 < cand < lk.end - 1e-3 for lk in locks):
                continue
            if any((other.start + margin) < cand < (other.end - margin) for other in spans):
                continue
            if (
                cand - prev_cut >= min_clip - 1e-6
                and next_cut - cand >= min_clip - 1e-6
                and cand - prev_cut <= video.max_clip_seconds + 1e-6
                and next_cut - cand <= video.max_clip_seconds + 1e-6
            ):
                result[idx] = cand
                break
    return result


def _allowed_bar_steps(
    bar_length: float, video: VideoConfig, *, min_clip_override: float | None = None
) -> list[int]:
    """Bar step sizes (from 16, 8, 4, 2, 1) that fit within [min_clip, max_clip_seconds]."""
    min_clip = video.min_clip_seconds if min_clip_override is None else min_clip_override
    max_bars = next((n for n in _VALID_BAR_STEPS if n * bar_length <= video.max_clip_seconds), 1)
    min_bars = next(
        (n for n in reversed(_VALID_BAR_STEPS) if n * bar_length >= min_clip),
        1,
    )
    steps = [n for n in _VALID_BAR_STEPS if min_bars <= n <= max_bars]
    return steps or [max_bars]


def _merge_time_spans(spans: Sequence[TimeSpan], *, merge_touching: bool = True) -> list[TimeSpan]:
    """Merge overlapping (and optionally adjacent) ``TimeSpan`` intervals into disjoint spans."""
    ordered = sorted((s for s in spans if s.end > s.start), key=lambda s: (s.start, s.end))
    if not ordered:
        return []
    merged: list[TimeSpan] = [ordered[0]]
    for span in ordered[1:]:
        prev = merged[-1]
        overlaps = span.start <= prev.end if merge_touching else span.start < prev.end - 1e-3
        if overlaps:
            merged[-1] = TimeSpan(start=prev.start, end=max(prev.end, span.end))
        else:
            merged.append(span)
    return merged


def _span_overlap_total(spans: Sequence[TimeSpan], start: float, end: float) -> float:
    """Total seconds of ``[start, end]`` covered by the union of ``spans`` (no double-counting)."""
    if end <= start or not spans:
        return 0.0
    clipped = [
        TimeSpan(start=max(start, s.start), end=min(end, s.end))
        for s in spans
        if min(end, s.end) > max(start, s.start)
    ]
    return sum(s.duration for s in _merge_time_spans(clipped))


def editorial_lock_spans(
    analysis: Analysis | None,
    *,
    split_at: Sequence[float] = (),
) -> list[TimeSpan]:
    """Disjoint ``TimeSpan`` intervals from Step 5 ``editorial_lock`` events.

    Splits any lock span at interior ``split_at`` boundaries (e.g., duet singer handoff cuts) so
    hard editorial locks never merge separate singers into one lip-sync shot.
    """
    if analysis is None or analysis.stem_autopsy is None or analysis.duration <= 0.0:
        return []
    dur = round(analysis.duration, 3)
    raw = [
        TimeSpan(
            start=max(0.0, round(ev.audio_start_sec, 3)),
            end=min(dur, round(ev.audio_end_sec, 3)),
        )
        for ev in analysis.stem_autopsy.events
        if ev.editorial_lock and ev.audio_end_sec > ev.audio_start_sec
    ]
    merged = _merge_time_spans(
        [sp for sp in raw if sp.end > sp.start + 1e-6],
        merge_touching=False,
    )
    if not merged or not split_at:
        return merged
    splits = sorted({round(t, 3) for t in split_at})
    out: list[TimeSpan] = []
    for sp in merged:
        cur = sp.start
        for t in splits:
            if cur + 0.05 < t < sp.end - 0.05:
                out.append(TimeSpan(start=cur, end=t))
                cur = t
        if sp.end > cur + 1e-6:
            out.append(TimeSpan(start=cur, end=sp.end))
    return out


def _split_preserving_locks(
    start: float,
    end: float,
    max_clip: float,
    locks: Sequence[TimeSpan],
) -> list[float]:
    """Split ``(start, end]`` into segments ``<= max_clip`` without cutting inside ``locks``."""
    span = end - start
    if span <= max_clip + 1e-6:
        return [end]
    overlapping = [
        lk
        for lk in locks
        if lk.duration <= max_clip + 1e-6 and min(end - 1e-3, lk.end) > max(start + 1e-3, lk.start)
    ]
    if not overlapping:
        parts = max(1, math.ceil(span / max_clip - 1e-9))
        return [start + span * k / parts for k in range(1, parts + 1)]
    lk = overlapping[0]
    end_edge = round(lk.end, 3)
    if end_edge - start <= max_clip + 1e-6 and start + 1e-6 < end_edge < end - 1e-6:
        return [end_edge, *_split_preserving_locks(end_edge, end, max_clip, locks)]
    start_edge = round(lk.start, 3)
    if start + 1e-6 < start_edge < end - 1e-6:
        return [
            *_split_preserving_locks(start, start_edge, max_clip, locks),
            *_split_preserving_locks(start_edge, end, max_clip, locks),
        ]
    parts = max(1, math.ceil(span / max_clip - 1e-9))
    return [start + span * k / parts for k in range(1, parts + 1)]


def _absorb_lock_stubs(
    cuts: list[float],
    analysis: Analysis,
    video: VideoConfig,
    locks: Sequence[TimeSpan],
    protected: set[float],
    lyric_spans: list[TimeSpan],
) -> list[float]:
    """Absorb ``< min_clip`` stubs around lock splits without violating ``max_clip`` or locks."""
    if not locks or len(cuts) < 3:
        return cuts
    max_clip = max(0.1, video.max_clip_seconds)
    bar_set = {round(b, 3) for b in analysis.bars if 0.0 < b < analysis.duration}
    grid_cands = sorted(
        {
            *bar_set,
            *(round(b, 3) for b in analysis.beats if 0.0 < b < analysis.duration),
        }
    )
    out = list(cuts)
    aperiodic_spans = (
        _aperiodic_vocal_spans_for_gating(analysis)
        if video.broll_min_clip_seconds is not None
        else []
    )

    def _is_fixed(idx: int) -> bool:
        return idx <= 0 or idx >= len(out) - 1 or round(out[idx], 3) in protected

    def _is_lock_edge(t: float) -> bool:
        return any(abs(t - lk.start) <= 1e-3 or abs(t - lk.end) <= 1e-3 for lk in locks)

    def _in_lock_int(t: float) -> bool:
        return any(lk.start + 1e-3 < t < lk.end - 1e-3 for lk in locks)

    def _span_ok(lo: float, hi: float) -> bool:
        min_req = _min_clip_for_span(
            analysis, video, lo, hi, lyric_spans, aperiodic_spans=aperiodic_spans
        )
        return min_req - 1e-6 <= hi - lo <= max_clip + 1e-6

    def _best_split_between(lo: float, hi: float) -> float | None:
        cands = [c for c in grid_cands if lo + 1e-3 < c < hi - 1e-3]
        mid = round(0.5 * (lo + hi), 3)
        if lo + 1e-3 < mid < hi - 1e-3:
            cands.append(mid)
        valid = [c for c in cands if not _in_lock_int(c) and _span_ok(lo, c) and _span_ok(c, hi)]
        if not valid:
            return None
        return max(valid, key=lambda c: (1 if c in bar_set else 0, -abs(c - mid)))

    def _valid_shift(idx: int) -> float | None:
        if _is_fixed(idx) or _is_lock_edge(out[idx]):
            return None
        return _best_split_between(out[idx - 1], out[idx + 1])

    def _swap_lock_edge(idx: int) -> bool:
        a, b = out[idx], out[idx + 1]
        if idx >= 1 and not _is_fixed(idx):
            for lk in locks:
                if abs(a - lk.end) > 1e-3:
                    continue
                new_a = round(lk.start, 3)
                if new_a <= out[idx - 1] + 1e-3 or _in_lock_int(new_a) or not _span_ok(new_a, b):
                    continue
                if _span_ok(out[idx - 1], new_a):
                    out[idx] = new_a
                    return True
                if idx >= 2 and not _is_fixed(idx - 1):
                    if _span_ok(out[idx - 2], new_a):
                        out[idx] = new_a
                        out.pop(idx - 1)
                        return True
                    if not _is_lock_edge(out[idx - 1]):
                        shifted = _best_split_between(out[idx - 2], new_a)
                        if shifted is not None:
                            out[idx - 1] = shifted
                            out[idx] = new_a
                            return True
        if idx + 2 < len(out) and not _is_fixed(idx + 1):
            for lk in locks:
                if abs(b - lk.start) > 1e-3:
                    continue
                new_b = round(lk.end, 3)
                if new_b >= out[idx + 2] - 1e-3 or _in_lock_int(new_b) or not _span_ok(a, new_b):
                    continue
                if _span_ok(new_b, out[idx + 2]):
                    out[idx + 1] = new_b
                    return True
                if idx + 3 < len(out) and not _is_fixed(idx + 2):
                    if _span_ok(new_b, out[idx + 3]):
                        out[idx + 1] = new_b
                        out.pop(idx + 2)
                        return True
                    if not _is_lock_edge(out[idx + 2]):
                        shifted = _best_split_between(new_b, out[idx + 3])
                        if shifted is not None:
                            out[idx + 1] = new_b
                            out[idx + 2] = shifted
                            return True
        return False

    changed = True
    while changed and len(out) >= 3:
        changed = False
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            min_req = _min_clip_for_span(
                analysis, video, a, b, lyric_spans, aperiodic_spans=aperiodic_spans
            )
            if b - a >= min_req - 1e-6:
                continue
            options: list[tuple[tuple[int, int, int, float], int]] = []
            for drop_idx in (i, i + 1):
                if _is_fixed(drop_idx):
                    continue
                left, right = out[drop_idx - 1], out[drop_idx + 1]
                merged_span = right - left
                if merged_span <= max_clip + 1e-6:
                    new_min = _min_clip_for_span(
                        analysis, video, left, right, lyric_spans, aperiodic_spans=aperiodic_spans
                    )
                    score = (
                        1 if merged_span >= new_min - 1e-6 else 0,
                        0 if _is_lock_edge(out[drop_idx]) else 1,
                        0 if round(out[drop_idx], 3) in bar_set else 1,
                        -abs(merged_span - max_clip),
                    )
                    options.append((score, drop_idx))
            if options:
                _, drop_idx = max(options, key=lambda item: item[0])
                out.pop(drop_idx)
                changed = True
                break
            for shift_idx in (i + 1, i):
                shifted = _valid_shift(shift_idx)
                if shifted is not None:
                    out[shift_idx] = shifted
                    changed = True
                    break
            if changed:
                break
            if _swap_lock_edge(i):
                changed = True
                break
    return out


def _aligned_lyric_spans(analysis: Analysis) -> list[TimeSpan]:
    """Disjoint timed spans for lines aligned by Whisper/forced alignment."""
    raw = [
        TimeSpan(start=ln.start, end=ln.end)
        for ln in analysis.lyric_lines
        if (
            ln.timing_source in ("aligned", "manual")
            and ln.start is not None
            and ln.end is not None
            and ln.end > ln.start
        )
    ]
    return _merge_time_spans(raw)


def _effective_aligned_lyric_spans(analysis: Analysis) -> list[TimeSpan]:
    """Aligned lyric spans that agree with ``analysis.vocal_windows``.

    If Whisper hallucinated words exclusively in silent sections outside every vocal window,
    or if only a small fraction (<50%) of timed lyric lines were aligned while the remainder
    fell back to ``timing_source == "estimated"``, returns ``[]`` so callers fall back to
    ``vocal_windows`` instead of wiping out estimated lyric shots from lip-sync eligibility.
    """
    aligned = _aligned_lyric_spans(analysis)
    if not aligned:
        return aligned
    timed_lines = [
        ln
        for ln in analysis.lyric_lines
        if ln.start is not None and ln.end is not None and ln.end > ln.start
    ]
    aligned_line_count = sum(1 for ln in timed_lines if ln.timing_source in ("aligned", "manual"))
    estimated_line_count = sum(
        1 for ln in timed_lines if ln.timing_source not in ("aligned", "manual")
    )
    if estimated_line_count > 0 and timed_lines and (aligned_line_count / len(timed_lines)) < 0.50:
        return []
    if not analysis.vocal_windows:
        return aligned
    overlapping = [
        span
        for span in aligned
        if _span_overlap_total(analysis.vocal_windows, span.start, span.end) > 0.0
    ]
    return overlapping


def _aperiodic_vocal_spans_for_gating(analysis: Analysis) -> list[TimeSpan]:
    """Return merged whispered/harsh spans to gate out of lip-sync on mixed-delivery tracks.

    Evaluated against ``analysis.vocal_windows`` (the actual lip-sync-eligible vocal pool).
    When aperiodic delivery covers >=85% of eligible vocal time (e.g., all-screamed metal or
    fully whispered tracks), returns ``[]`` so per-span gating never starves lip-sync to zero
    shots; track-level ``max_lipsync_share`` caps those tracks cleanly.
    """
    if analysis.stem_autopsy is None or not analysis.vocal_windows:
        return []
    harsh_spans, whisper_spans = analysis.stem_autopsy.aperiodic_vocal_spans()
    aperiodic = _merge_time_spans([*harsh_spans, *whisper_spans])
    if not aperiodic:
        return []
    eligible_vocals = _merge_time_spans(analysis.vocal_windows)
    total_eligible = sum(sp.duration for sp in eligible_vocals)
    if total_eligible <= 0.0:
        return []
    max_end = max(sp.end for sp in eligible_vocals)
    aperiodic_eligible = _span_intersection_overlap(eligible_vocals, aperiodic, 0.0, max_end)
    if (aperiodic_eligible / total_eligible) >= _APERIODIC_GATE_MAX_TRACK_SHARE:
        return []
    return aperiodic


def _span_intersection_overlap(
    spans_a: Sequence[TimeSpan],
    spans_b: Sequence[TimeSpan],
    start: float,
    end: float,
) -> float:
    """Total seconds inside ``[start, end]`` covered by both ``spans_a`` and ``spans_b``."""
    if end <= start or not spans_a or not spans_b:
        return 0.0
    a_merged = _merge_time_spans(
        [
            TimeSpan(start=max(start, sp.start), end=min(end, sp.end))
            for sp in spans_a
            if sp.end > start and sp.start < end
        ]
    )
    b_merged = _merge_time_spans(
        [
            TimeSpan(start=max(start, sp.start), end=min(end, sp.end))
            for sp in spans_b
            if sp.end > start and sp.start < end
        ]
    )
    total = 0.0
    i = j = 0
    while i < len(a_merged) and j < len(b_merged):
        lo = max(a_merged[i].start, b_merged[j].start)
        hi = min(a_merged[i].end, b_merged[j].end)
        if hi > lo:
            total += hi - lo
        if a_merged[i].end <= b_merged[j].end:
            i += 1
        else:
            j += 1
    return total


def _is_sung_span(
    analysis: Analysis,
    start: float,
    end: float,
    min_vocal_fraction: float,
    lyric_spans: list[TimeSpan],
    *,
    aperiodic_spans: list[TimeSpan] | None = None,
) -> bool:
    """True when ``[start, end]`` carries genuine singing (guarding against vocal-stem bleed)."""
    duration = end - start
    if duration <= 0.0:
        return False
    sung = _span_overlap_total(analysis.vocal_windows, start, end)
    if sung / duration < min_vocal_fraction:
        return False
    if lyric_spans:
        lyric_overlap = _span_overlap_total(lyric_spans, start, end)
        if lyric_overlap < min(0.25, duration * 0.25):
            return False
    gate_spans = (
        aperiodic_spans
        if aperiodic_spans is not None
        else _aperiodic_vocal_spans_for_gating(analysis)
    )
    if gate_spans and sung > 0.0:
        aperiodic_sung_ov = _span_intersection_overlap(
            analysis.vocal_windows, gate_spans, start, end
        )
        if (aperiodic_sung_ov / sung) >= _APERIODIC_SHOT_MIN_SHARE:
            return False
    return True


def _min_clip_for_span(
    analysis: Analysis,
    video: VideoConfig,
    start: float,
    end: float,
    lyric_spans: list[TimeSpan],
    *,
    aperiodic_spans: list[TimeSpan] | None = None,
) -> float:
    """Minimum clip duration for ``[start, end]``: full floor if sung, else B-roll floor."""
    if video.broll_min_clip_seconds is None:
        return video.min_clip_seconds
    if _is_sung_span(
        analysis,
        start,
        end,
        video.lipsync_min_vocal_fraction,
        lyric_spans,
        aperiodic_spans=aperiodic_spans,
    ):
        return video.min_clip_seconds
    return video.broll_min_clip_seconds


def _step_for_intensity(intensity: float, allowed_steps: list[int]) -> int:
    """Map bar intensity (0-1) to a bar count: calmer bars hold longer, peaks cut faster."""
    max_bars = allowed_steps[0]
    min_bars = allowed_steps[-1]
    if intensity >= _HIGH_INTENSITY_THRESHOLD:
        target = max(min_bars, max_bars // 4)
    elif intensity >= _MEDIUM_INTENSITY_THRESHOLD:
        target = max(min_bars, max_bars // 2)
    else:
        target = max_bars
    return min(allowed_steps, key=lambda n: abs(n - target))


def _singer_handoff_windows(analysis: Analysis) -> list[tuple[float, float]]:
    """Non-bleeding (gap_start, gap_end) handoff windows whenever the active singer changes."""
    duration = analysis.duration
    windows: list[tuple[float, float]] = []
    solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
    if len(solo_voices) >= 2:
        for prev_t, next_t in zip(analysis.vocal_turns[:-1], analysis.vocal_turns[1:]):
            if prev_t.voice == next_t.voice:
                continue
            if next_t.start < prev_t.end - 0.15:
                if 0.0 < next_t.start < duration:
                    windows.append((next_t.start, next_t.start))
                if abs(prev_t.end - next_t.end) > 0.15 and 0.0 < prev_t.end < duration:
                    windows.append((prev_t.end, prev_t.end))
                continue
            gap_s = min(prev_t.end, next_t.start)
            gap_e = max(prev_t.end, next_t.start)
            if 0.0 < 0.5 * (gap_s + gap_e) < duration:
                windows.append((gap_s, gap_e))

    prev_singers: set[str] | None | object = False
    prev_end = 0.0
    timed_lines = sorted(
        (
            ln
            for ln in analysis.lyric_lines
            # Derived singer tags are guesses: only the audio's voice turns place handoffs then.
            if ln.start is not None and ln.end is not None and not analysis.lyric_tags_inferred
        ),
        key=lambda ln: ln.start,  # type: ignore[arg-type, return-value]
    )
    for line in timed_lines:
        curr = section_singers(line.section)
        has_explicit = curr is None or bool(curr)
        if not has_explicit:
            continue
        if prev_singers is not False and curr != prev_singers:
            l_start = float(line.start)  # type: ignore[arg-type]
            gap_s = min(prev_end, l_start)
            gap_e = max(prev_end, l_start)
            mid = 0.5 * (gap_s + gap_e)
            if 0.0 < mid < duration and not any(
                abs(0.5 * (a + b) - mid) <= 1.0 for a, b in windows
            ):
                windows.append((gap_s, gap_e))
        prev_singers = curr
        prev_end = float(line.end)  # type: ignore[arg-type]

    windows.sort(key=lambda pair: 0.5 * (pair[0] + pair[1]))
    return windows


# How far a gapless singer hand-off may move to reach the beat (vocal bleed it accepts).
_HANDOFF_SNAP_SECONDS = 0.35
_GAPLESS_SECONDS = 0.05


def _pick_handoff_cut(
    gap_start: float, gap_end: float, bars: list[float], beats: list[float]
) -> float:
    """Cut inside a singer-handoff gap on a bar or beat it contains, else at its silent midpoint.

    A gapless (overlapping) handoff has no silence to protect, so it snaps to the nearest beat
    within ``_HANDOFF_SNAP_SECONDS`` instead.
    """
    mid = 0.5 * (gap_start + gap_end)
    bars_in_gap = [b for b in bars if gap_start - 0.05 <= b <= gap_end + 0.05]
    if bars_in_gap:
        best_bar = min(bars_in_gap, key=lambda b: abs(b - mid))
        return round(best_bar, 3)
    beats_in_gap = [bt for bt in beats if gap_start - 0.03 <= bt <= gap_end + 0.03]
    if beats_in_gap:
        best_beat = min(beats_in_gap, key=lambda bt: abs(bt - mid))
        return round(best_beat, 3)
    # Overlapping voices leave a zero-width window (where one voice enters or the other stops),
    # and cutting exactly there lands anywhere up to half a beat off the grid. Both singers are
    # audible around it, so the nearest beat costs no clean silence. A real gap keeps its
    # silent midpoint.
    if beats and gap_end - gap_start < _GAPLESS_SECONDS:
        point = gap_end
        nearest = min(beats, key=lambda bt: (abs(bt - point), bt))
        if abs(nearest - point) <= _HANDOFF_SNAP_SECONDS:
            return round(nearest, 3)
    return round(mid, 3)


def _section_bar_indices(
    analysis: Analysis, bars: list[float], *, exclude_near: list[float] | None = None
) -> set[int]:
    """Bar indices where a new song section begins, snapped to the nearest bar line."""
    if not bars:
        return set()
    bar_arr = np.asarray(bars, dtype=np.float64)
    indices: set[int] = set()
    for start_time, _ in section_timeline(analysis):
        if exclude_near and any(abs(start_time - h) <= 1.2 for h in exclude_near):
            continue
        idx = int(np.argmin(np.abs(bar_arr - start_time)))
        if 0 < idx < len(bars):
            indices.add(idx)
    return indices


def _phrase_points(analysis: Analysis, bars: list[float]) -> list[float]:
    """Candidate cut points at vocal-window and lyric-section boundaries, snapped to near bars."""
    duration = analysis.duration
    raw: set[float] = {0.0, duration}
    for window in analysis.vocal_windows:
        if 0.0 < window.start < duration:
            raw.add(window.start)
        if 0.0 < window.end < duration:
            raw.add(window.end)
    for start_time, _ in section_timeline(analysis):
        if 0.0 < start_time < duration:
            raw.add(start_time)
    if len(bars) < 2:
        return sorted(raw)
    bar_arr = np.asarray(bars, dtype=np.float64)
    snap_tolerance = float(np.median(np.diff(bar_arr))) * 0.5
    snapped: set[float] = {0.0, duration}
    for point in raw:
        if point in (0.0, duration):
            continue
        nearest = float(bar_arr[int(np.argmin(np.abs(bar_arr - point)))])
        chosen = nearest if abs(nearest - point) <= snap_tolerance else point
        if 0.0 < chosen < duration:
            snapped.add(round(chosen, 3))
    return sorted(snapped)


def _validate_pacing_cuts(
    candidate: object,
    duration: float,
    video: VideoConfig,
    analysis: Analysis | None = None,
    *,
    floor_override: float | None = None,
) -> list[float] | None:
    """Validate plugin cut points are finite, increasing, cover [0, duration], and obey bounds.

    ``floor_override`` replaces the min-clip settings as the floor (scored mode uses the genre's
    readability floor instead of ``video.min_clip_seconds``).
    """
    if not isinstance(candidate, list) or len(candidate) < 2:
        return None
    pts: list[float] = []
    for raw in candidate:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        val = float(raw)
        if not math.isfinite(val):
            return None
        pts.append(round(val, 3))
    if abs(pts[0] - 0.0) > 1e-3 or abs(pts[-1] - duration) > 1e-2:
        return None
    pts[0] = 0.0
    pts[-1] = round(duration, 3)
    max_clip = max(0.1, video.max_clip_seconds)
    lyric_spans = (
        _effective_aligned_lyric_spans(analysis)
        if analysis is not None and video.broll_min_clip_seconds is not None
        else []
    )
    aperiodic_spans = (
        _aperiodic_vocal_spans_for_gating(analysis)
        if analysis is not None and video.broll_min_clip_seconds is not None
        else []
    )
    fallback_min = (
        video.broll_min_clip_seconds
        if video.broll_min_clip_seconds is not None
        else video.min_clip_seconds
    )
    for prev, nxt in zip(pts[:-1], pts[1:]):
        span = nxt - prev
        if floor_override is not None:
            raw_min = floor_override
        elif analysis is not None:
            raw_min = _min_clip_for_span(
                analysis, video, prev, nxt, lyric_spans, aperiodic_spans=aperiodic_spans
            )
        else:
            raw_min = fallback_min
        min_clip = min(raw_min, duration)
        if span <= 0.0 or span < min_clip - 1e-2 or span > max_clip + 1e-2:
            return None
    return pts


def _handoff_cuts(analysis: Analysis, video: VideoConfig, *, snap_sections: bool) -> list[float]:
    """Cuts inside the silent gap whenever the active singer changes (when handoffs apply)."""
    duration, bars = analysis.duration, analysis.bars
    solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
    use_handoffs = snap_sections or video.cut_mode == "phrases" or len(solo_voices) >= 2
    if not use_handoffs:
        return []
    return [
        cut
        for gs, ge in _singer_handoff_windows(analysis)
        if 0.0 < (cut := _pick_handoff_cut(gs, ge, bars, analysis.beats)) < duration
    ]


def cut_points(
    analysis: Analysis,
    video: VideoConfig,
    *,
    snap_sections: bool = False,
    pacing_plugin: str | None = None,
    genre_override: str = "auto",
    section_target_asl: Mapping[str, float] | None = None,
) -> list[float]:
    """Shot boundaries from 0 to the song's end, on bar lines or phrase boundaries.

    When ``video.cut_mode`` is ``"phrases"``, cuts follow vocal windows and lyric sections
    (snapping to nearby bar lines). Otherwise cuts step along the bar grid—either at a uniform
    bar interval (``video.dynamic_pacing: false``) or scaled by bar intensity and snapped to
    section boundaries (``video.dynamic_pacing: true``, or when ``snap_sections`` is enabled for
    multi-character songs).
    """
    duration, bars = analysis.duration, analysis.bars
    if not math.isfinite(duration) or duration <= 0.0:
        return [0.0]
    max_clip_seconds = max(0.1, video.max_clip_seconds)
    handoff_cuts = _handoff_cuts(analysis, video, snap_sections=snap_sections)
    if video.cut_mode == "scored":
        from mvdirector.planning.scored_cutter import minimum_floor, scored_cut_points

        scored = scored_cut_points(
            analysis,
            video,
            handoff_cuts=handoff_cuts,
            genre_override=genre_override,
            section_target_asl=section_target_asl,
        )
        if scored:
            floor = minimum_floor(analysis, video, genre_override)
            word_spans = (
                list(analysis.cut_features.word_spans)
                if analysis.cut_features is not None and analysis.cut_features.word_spans
                else None
            )
            scored = shift_cuts_off_words(
                scored,
                analysis,
                video,
                genre_override=genre_override,
                locks=editorial_lock_spans(analysis, split_at=handoff_cuts),
                protected={round(h, 3) for h in handoff_cuts},
                word_spans=word_spans,
                min_clip_override=floor,
            )
            return _run_pacing_plugin(
                scored,
                analysis,
                video,
                pacing_plugin,
                floor_override=floor,
            )
        log.warning("Scored cutter needs a beat grid; falling back to bar cuts.")
    points = [0.0]
    if video.cut_mode == "phrases":
        points = _phrase_points(analysis, bars)
    elif len(bars) >= 2:
        bar_length = float(np.median(np.diff(bars)))
        allowed_steps = _allowed_bar_steps(bar_length, video)
        broll_steps = (
            _allowed_bar_steps(bar_length, video, min_clip_override=video.broll_min_clip_seconds)
            if video.broll_min_clip_seconds is not None
            else allowed_steps
        )
        lyric_spans = (
            _effective_aligned_lyric_spans(analysis)
            if video.broll_min_clip_seconds is not None
            else []
        )
        aperiodic_spans = (
            _aperiodic_vocal_spans_for_gating(analysis)
            if video.broll_min_clip_seconds is not None
            else []
        )
        bars_per_shot = allowed_steps[0]

        def _steps_for_bar(bar_idx: int) -> list[int]:
            if broll_steps == allowed_steps:
                return allowed_steps
            b_start = bars[bar_idx]
            b_end = bars[bar_idx + 1] if bar_idx + 1 < len(bars) else duration
            return (
                allowed_steps
                if _is_sung_span(
                    analysis,
                    b_start,
                    b_end,
                    video.lipsync_min_vocal_fraction,
                    lyric_spans,
                    aperiodic_spans=aperiodic_spans,
                )
                else broll_steps
            )

        if not video.dynamic_pacing and not snap_sections and not handoff_cuts:
            points += [b for b in bars[::bars_per_shot] if 0.0 < b < duration]
        else:
            intensities = analysis.bar_intensity
            has_contrast = (
                video.dynamic_pacing
                and len(intensities) >= len(bars)
                and (max(intensities[: len(bars)]) - min(intensities[: len(bars)]))
                >= _MIN_INTENSITY_SPREAD
            )
            section_bars = _section_bar_indices(analysis, bars, exclude_near=handoff_cuts)
            idx = 0
            num_bars = len(bars)
            while idx < num_bars:
                bar_time = bars[idx]
                if 0.0 < bar_time < duration and bar_time != points[-1]:
                    points.append(bar_time)

                bar_allowed = _steps_for_bar(idx)
                step = (
                    _step_for_intensity(float(intensities[idx]), bar_allowed)
                    if has_contrast
                    else bar_allowed[0]
                )

                # Snap early if a new section starts or intensity surges to a faster tier.
                next_idx = idx + step
                for candidate in range(idx + 1, min(num_bars, next_idx)):
                    is_section_start = candidate in section_bars
                    cand_allowed = _steps_for_bar(candidate)
                    is_intensity_surge = (
                        has_contrast
                        and _step_for_intensity(float(intensities[candidate]), cand_allowed) < step
                    )
                    if (is_section_start or is_intensity_surge) and (
                        bars[candidate] - bars[idx]
                        >= _min_clip_for_span(
                            analysis,
                            video,
                            bars[idx],
                            bars[candidate],
                            lyric_spans,
                            aperiodic_spans=aperiodic_spans,
                        )
                    ):
                        next_idx = candidate
                        break
                idx = next_idx
    locks = [
        lk
        for lk in editorial_lock_spans(analysis, split_at=handoff_cuts)
        if lk.duration <= max_clip_seconds + 1e-6
    ]
    if video.phrase_dp_slicing:
        candidates = sorted(
            {
                round(p, 3)
                for p in [*analysis.bars, *points, *_phrase_points(analysis, bars)]
                if 0.0 <= p <= duration
            }
        )
        dp_points = dp_phrase_cuts(analysis, video, candidates, locks=locks)
        if dp_points:
            points = dp_points

    if handoff_cuts:
        points = sorted({round(p, 3) for p in [*points, *handoff_cuts, 0.0, duration]})
    elif points[-1] != duration:
        points.append(duration)

    protected = {round(c, 3) for c in handoff_cuts}
    merge_lyric_spans = (
        _effective_aligned_lyric_spans(analysis) if video.broll_min_clip_seconds is not None else []
    )
    merge_aperiodic_spans = (
        _aperiodic_vocal_spans_for_gating(analysis)
        if video.broll_min_clip_seconds is not None
        else []
    )

    def _span_min_clip(span_start: float, span_end: float) -> float:
        return _min_clip_for_span(
            analysis,
            video,
            span_start,
            span_end,
            merge_lyric_spans,
            aperiodic_spans=merge_aperiodic_spans,
        )

    if locks:

        def _in_lock_interior(t: float) -> bool:
            return any(other.start + 1e-3 < t < other.end - 1e-3 for other in locks)

        points = [
            p
            for p in points
            if p in (0.0, duration) or round(p, 3) in protected or not _in_lock_interior(p)
        ]
        bar_set = {round(b, 3) for b in bars if 0.0 < b < duration}
        grid_set = bar_set | {round(b, 3) for b in analysis.beats if 0.0 < b < duration}
        grid_cands = [c for c in sorted(grid_set) if not _in_lock_interior(c)]
        for lk in locks:
            idx = bisect.bisect_right(points, lk.start + 1e-3) - 1
            if idx < 0 or idx + 1 >= len(points):
                continue
            p_left, p_right = points[idx], points[idx + 1]
            if p_right - p_left <= max_clip_seconds + 1e-6:
                continue
            left_edge = round(lk.start, 3)
            left_cands = [c for c in grid_cands if p_left < c <= lk.start + 1e-6]
            if (
                left_edge > p_left + 1e-6
                and left_edge not in left_cands
                and not _in_lock_interior(left_edge)
            ):
                left_cands.append(left_edge)
            valid_left = [
                c
                for c in left_cands
                if _span_min_clip(p_left, c) - 1e-6 <= c - p_left <= max_clip_seconds + 1e-6
            ]
            right_edge = round(lk.end, 3)
            right_cands = [c for c in grid_cands if lk.end - 1e-6 <= c < p_right]
            if (
                right_edge < p_right - 1e-6
                and right_edge not in right_cands
                and not _in_lock_interior(right_edge)
            ):
                right_cands.append(right_edge)
            valid_right = [
                c
                for c in right_cands
                if _span_min_clip(c, p_right) - 1e-6 <= p_right - c <= max_clip_seconds + 1e-6
            ]
            single_cands = [
                c
                for c in valid_left
                if _span_min_clip(c, p_right) - 1e-6 <= p_right - c <= max_clip_seconds + 1e-6
            ] + [
                c
                for c in valid_right
                if _span_min_clip(p_left, c) - 1e-6 <= c - p_left <= max_clip_seconds + 1e-6
            ]
            added: list[float] = []
            if single_cands:
                chosen = max(
                    single_cands,
                    key=lambda c: (
                        1 if c in bar_set else 0,
                        1 if c in grid_set else 0,
                        -min(abs(c - lk.start), abs(c - lk.end)),
                    ),
                )
                added.append(chosen)
            else:
                if valid_left:
                    added.append(
                        max(
                            valid_left,
                            key=lambda c: (1 if c in bar_set else 0, 1 if c in grid_set else 0, c),
                        )
                    )
                if valid_right:
                    added.append(
                        max(
                            valid_right,
                            key=lambda c: (
                                1 if c in bar_set else 0,
                                1 if c in grid_set else 0,
                                -c,
                            ),
                        )
                    )
            if added:
                points = sorted({*points, *added})

    # Drop boundaries that would leave a sliver; prefer keeping singer-handoff cuts over bar cuts.
    merged = [points[0]]
    for point in points[1:-1]:
        r_point = round(point, 3)
        if point - merged[-1] >= _span_min_clip(merged[-1], point):
            merged.append(point)
        elif (
            r_point in protected
            and len(merged) > 1
            and round(merged[-1], 3) not in protected
            and point - merged[-2] >= _span_min_clip(merged[-2], point)
        ):
            merged[-1] = point
    if len(merged) > 1 and duration - merged[-1] < _span_min_clip(merged[-1], duration):
        merged.pop()
    merged.append(duration)

    # Split anything too long (merged slivers, very slow songs, no beat grid) into equal parts.
    final = [merged[0]]
    for point in merged[1:]:
        if locks:
            final.extend(_split_preserving_locks(final[-1], point, max_clip_seconds, locks))
        else:
            span = point - final[-1]
            parts = max(1, math.ceil(span / max_clip_seconds - 1e-9))
            origin = final[-1]
            final += [origin + span * k / parts for k in range(1, parts + 1)]
    cuts = [round(p, 3) for p in final]
    if locks:
        cuts = _absorb_lock_stubs(cuts, analysis, video, locks, protected, merge_lyric_spans)
    if video.prefer_vocal_onset and analysis.vocal_windows and not handoff_cuts:
        cuts = shift_to_vocal_onset(cuts, analysis.vocal_windows, video, locks=locks)
    cuts = shift_cuts_off_words(
        cuts,
        analysis,
        video,
        genre_override=genre_override,
        locks=locks,
        protected=protected,
    )
    return _run_pacing_plugin(cuts, analysis, video, pacing_plugin)


def _run_pacing_plugin(
    cuts: list[float],
    analysis: Analysis,
    video: VideoConfig,
    pacing_plugin: str | None,
    *,
    floor_override: float | None = None,
) -> list[float]:
    """Let a pacing plugin replace ``cuts``; keep them when it fails or returns invalid points."""
    if not pacing_plugin:
        return cuts
    try:
        fn = plugins.load_plugin(plugins.PACING_GROUP, pacing_plugin)
        proposed = fn(list(cuts), analysis, video)
        validated = _validate_pacing_cuts(
            proposed, analysis.duration, video, analysis=analysis, floor_override=floor_override
        )
        if validated is not None:
            return validated
        log.warning(
            "Pacing plugin %r returned invalid cut points; falling back to default cuts.",
            pacing_plugin,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "Pacing plugin %r failed (%s); falling back to default cuts.", pacing_plugin, exc
        )
    return cuts


def section_timeline(analysis: Analysis) -> list[tuple[float, str]]:
    """(start time, section label) each time the lyrics move into a new section."""
    timeline: list[tuple[float, str]] = []
    for line in sorted(
        (ln for ln in analysis.lyric_lines if ln.start is not None and ln.section),
        key=lambda ln: ln.start,  # type: ignore[arg-type, return-value]
    ):
        if not timeline or timeline[-1][1] != line.section:
            timeline.append((line.start, line.section))  # type: ignore[arg-type]
    return timeline


def section_at(timeline: list[tuple[float, str]], time: float) -> str | None:
    """The section in progress at ``time``; None before the first sung section."""
    current = None
    for start, label in timeline:
        if start <= time:
            current = label
        else:
            break
    return current


def voice_activity_in_span(turns: list[VocalTurn], start: float, end: float) -> dict[str, float]:
    """Seconds of solo ('voice_1', 'voice_2') and duet ('both') singing in ``[start, end]``."""
    clipped = [
        (max(start, t.start), min(end, t.end), t.voice)
        for t in turns
        if min(end, t.end) > max(start, t.start)
    ]
    if not clipped:
        return {}
    edges = sorted({s for s, _, _ in clipped} | {e for _, e, _ in clipped})
    totals: dict[str, float] = {}
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a <= 1e-9:
            continue
        mid = 0.5 * (a + b)
        active = {v for s, e, v in clipped if s <= mid <= e}
        if not active:
            continue
        voice = BOTH_VOICES if (BOTH_VOICES in active or len(active) >= 2) else next(iter(active))
        totals[voice] = totals.get(voice, 0.0) + (b - a)
    return totals


def dominant_voice(turns: list[VocalTurn], start: float, end: float) -> str | None:
    """Dominant vocal state ('voice_1', 'voice_2', or 'both') inside ``[start, end]``."""
    totals = voice_activity_in_span(turns, start, end)
    if not totals:
        return None
    best_voice, best_seconds = max(totals.items(), key=lambda pair: pair[1])
    return best_voice if best_seconds >= 0.05 else None


class _SectionLines:
    """Timed, sectioned lyric lines indexed so each shot visits only the lines it can overlap.

    Scanning every line for every shot is O(shots x lines), and building a ``TimeSpan`` per pair
    made a dense, long song spend seconds there. Lines are ordered by start for a bisect, and a
    running maximum of their ends rules out the prefix that finishes before a shot begins. Hits
    are summed in lyric order, so the totals and the tie-break between equally long sections
    match a full scan exactly.
    """

    def __init__(self, analysis: Analysis) -> None:
        timed = sorted(
            (
                (line.start, line.end, line.section, index)
                for index, line in enumerate(analysis.lyric_lines)
                if line.section and line.start is not None and line.end is not None
            ),
            key=lambda row: row[0],
        )
        self._lines = timed
        self._starts = [row[0] for row in timed]
        self._max_ends = list(itertools.accumulate((row[1] for row in timed), max))

    def between(self, timeline: list[tuple[float, str]], start: float, end: float) -> str | None:
        """Section of the lyric lines sung in ``[start, end]``, else the timeline's at midpoint."""
        lo = bisect.bisect_right(self._max_ends, start)
        hi = bisect.bisect_left(self._starts, end)
        totals: dict[str, float] = {}
        for line_start, line_end, section, _ in sorted(self._lines[lo:hi], key=lambda r: r[3]):
            shared = max(0.0, min(line_end, end) - max(line_start, start))
            if shared > 0:
                totals[section] = totals.get(section, 0.0) + shared
        if totals:
            return max(totals.items(), key=lambda pair: pair[1])[0]
        return section_at(timeline, (start + end) / 2)


def _section_between(
    analysis: Analysis, timeline: list[tuple[float, str]], start: float, end: float
) -> str | None:
    """One-off form of :meth:`_SectionLines.between`; build a ``_SectionLines`` for many spans."""
    totals: dict[str, float] = {}
    for line in analysis.lyric_lines:
        if line.section and line.start is not None and line.end is not None:
            shared = max(0.0, min(line.end, end) - max(line.start, start))
            if shared > 0:
                totals[line.section] = totals.get(line.section, 0.0) + shared
    if totals:
        return max(totals.items(), key=lambda pair: pair[1])[0]
    return section_at(timeline, (start + end) / 2)


def segment(
    analysis: Analysis,
    video: VideoConfig,
    *,
    snap_sections: bool = False,
    pacing_plugin: str | None = None,
    genre_override: str = "auto",
    section_target_asl: Mapping[str, float] | None = None,
) -> list[Segment]:
    points = cut_points(
        analysis,
        video,
        snap_sections=snap_sections,
        pacing_plugin=pacing_plugin,
        genre_override=genre_override,
        section_target_asl=section_target_asl,
    )
    transitions: list[str | None] = [None] * max(0, len(points) - 1)
    if video.cut_mode == "scored" and video.transition_typing == "auto":
        from mvdirector.planning.scored_cutter import scored_transitions

        transitions = list(
            scored_transitions(
                analysis,
                video,
                points,
                handoff_cuts=_handoff_cuts(analysis, video, snap_sections=snap_sections),
                genre_override=genre_override,
            )
        )
    timeline = section_timeline(analysis)
    lyric_spans = _effective_aligned_lyric_spans(analysis)
    aperiodic_spans = _aperiodic_vocal_spans_for_gating(analysis)
    section_lines = _SectionLines(analysis)
    segments = []
    for k, (start, end) in enumerate(zip(points[:-1], points[1:])):
        if end <= start:
            continue
        lyrics = _lyrics_between(analysis, start, end)
        is_lipsync = _is_sung_span(
            analysis,
            start,
            end,
            video.lipsync_min_vocal_fraction,
            lyric_spans,
            aperiodic_spans=aperiodic_spans,
        )
        # When reliable aligned lyrics exist and no lyric line centers in this shot, only keep
        # lip-sync if a sustained sung line spans a substantial portion of the window (avoiding
        # empty-lyric lip-sync shots triggered by brief edge tails or vocal-stem bleed).
        if is_lipsync and lyric_spans and not lyrics.strip():
            duration = end - start
            lyric_overlap = _span_overlap_total(lyric_spans, start, end)
            min_sustained_overlap = max(
                min(0.5, duration * 0.5),
                duration * max(video.lipsync_min_vocal_fraction, 0.45),
            )
            if lyric_overlap < min_sustained_overlap:
                is_lipsync = False
        segments.append(
            Segment(
                start=start,
                end=end,
                type=ShotType.LIPSYNC if is_lipsync else ShotType.PERFORMANCE,
                lyrics=lyrics,
                intensity=_intensity_between(analysis, start, end),
                section=section_lines.between(timeline, start, end),
                voice=dominant_voice(analysis.vocal_turns, start, end),
                transition=transitions[k] if k < len(transitions) else None,
            )
        )
    return segments


def _lyrics_between(analysis: Analysis, start: float, end: float) -> str:
    """Lines whose midpoint falls inside the shot, so each line belongs to one shot."""
    lines = [
        line.text
        for line in analysis.lyric_lines
        if line.start is not None
        and line.end is not None
        and start <= (line.start + line.end) / 2 < end
    ]
    return " / ".join(lines)


def _intensity_between(analysis: Analysis, start: float, end: float) -> float:
    edges = [*analysis.bars, analysis.duration]
    weighted, total = 0.0, 0.0
    for bar_start, bar_end, value in zip(edges[:-1], edges[1:], analysis.bar_intensity):
        shared = max(0.0, min(bar_end, end) - max(bar_start, start))
        weighted += shared * value
        total += shared
    return round(weighted / total, 3) if total > 0 else 0.5
