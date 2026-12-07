# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Driving motion video tempo estimation, phase alignment, and beat-quantized retiming.

Adapts user-supplied driving motion videos to match the target song or chapter BPM and shot
beat boundaries without mutating original input assets.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
import tempfile
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from mvdirector import media
from mvdirector.audio.analysis import (
    ANALYSIS_SR,
    HOP_LENGTH,
    detect_beats,
    grid_onset_lift,
    load_mono,
)
from mvdirector.errors import ConfigError, MediaToolError
from mvdirector.models import Analysis, AnalyzedChapter, Shot
from mvdirector.project import Project, require_safe_id
from mvdirector.store import path_is_file

log = logging.getLogger(__name__)

RETIME_CACHE_VERSION = 1

_MIN_EXPLICIT_BPM = 20.0
_MAX_EXPLICIT_BPM = 300.0
_MIN_AUDIO_DURATION_SEC = 1.0
_MIN_AUDIO_PEAK = 1e-4
_MIN_AUDIO_RMS = 1e-5
_MIN_AUDIO_BPM = 40.0
_MAX_AUDIO_BPM = 240.0
_MIN_AUDIO_ONSET_LIFT = 1.35

_MIN_VISUAL_DURATION_SEC = 0.8
_MIN_VISUAL_FRAMES = 12
_VISUAL_EVAL_WIDTH = 64
_VISUAL_MIN_MEDIAN_MOTION = 0.002
_VISUAL_MIN_STD_MOTION = 1e-4
_VISUAL_MIN_BPM = 45.0
_VISUAL_MAX_BPM = 220.0
_VISUAL_MIN_ACF_PEAK = 0.22
_VISUAL_MIN_ACF_PROMINENCE = 0.10
_VISUAL_PHASE_SIGMA_SEC = 0.08

_SPEED_DEADBAND = 0.005
_SEAM_CYCLIC_MAX_DIFF = 0.08
_MAX_PINGPONG_LOOP_FRAMES = 150
_MAX_PINGPONG_FRAME_AREA = 1920 * 1080
_TPAD_STOP_DURATION_SEC = 0.25
_EVEN_PAD_FILTER = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


class _KeyLock:
    """Weak-referenceable lock wrapper so per-cache-key locks do not accumulate unboundedly."""

    def __init__(self) -> None:
        self.lock = threading.Lock()


_CACHE_LOCKS_GUARD = threading.Lock()
_CACHE_LOCKS: weakref.WeakValueDictionary[str, _KeyLock] = weakref.WeakValueDictionary()


def _lock_for_cache_key(cache_key: str) -> _KeyLock:
    with _CACHE_LOCKS_GUARD:
        holder = _CACHE_LOCKS.get(cache_key)
        if holder is None:
            holder = _KeyLock()
            _CACHE_LOCKS[cache_key] = holder
        return holder


@dataclass(frozen=True)
class DrivingTempoEstimate:
    bpm: float | None
    beat_offset_sec: float
    confidence: float
    source: Literal["explicit", "audio", "visual", "uncertain"]
    duration_sec: float
    fps: float | None


@dataclass(frozen=True)
class DrivingRetimePlan:
    source_bpm: float | None
    effective_source_bpm: float | None
    target_bpm: float | None
    speed_ratio: float
    bpm_source: Literal["explicit", "audio", "visual", "uncertain"]
    strategy: Literal["passthrough", "trim", "loop_forward", "loop_pingpong"]
    source_duration_sec: float
    retimed_duration_sec: float
    target_duration_sec: float
    target_fps: int
    target_frames: int
    start_offset_sec: float
    loop_start_sec: float
    loop_duration_sec: float
    phase_offset_sec: float
    beat_period_sec: float | None
    target_beat_phase_sec: float


def _validate_positive_finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{label} must be a finite number, got {value!r}.")
    if value <= 0.0:
        raise ConfigError(f"{label} must be positive, got {value!r}.")
    return float(value)


def _validate_explicit_bpm(explicit_bpm: float) -> float:
    if (
        isinstance(explicit_bpm, bool)
        or not isinstance(explicit_bpm, (int, float))
        or not math.isfinite(explicit_bpm)
        or explicit_bpm <= _MIN_EXPLICIT_BPM
        or explicit_bpm > _MAX_EXPLICIT_BPM
    ):
        raise ConfigError(
            f"explicit_bpm must be finite and in ({_MIN_EXPLICIT_BPM}, {_MAX_EXPLICIT_BPM}], "
            f"got {explicit_bpm!r}."
        )
    return float(explicit_bpm)


def _validate_explicit_beat_offset(explicit_beat_offset: float) -> float:
    if (
        isinstance(explicit_beat_offset, bool)
        or not isinstance(explicit_beat_offset, (int, float))
        or not math.isfinite(explicit_beat_offset)
        or explicit_beat_offset < 0.0
    ):
        raise ConfigError(
            f"explicit_beat_offset must be finite and >= 0.0, got {explicit_beat_offset!r}."
        )
    return float(explicit_beat_offset)


def _wrap_phase(value: float, period: float) -> float:
    """Wrap ``value`` into ``[0.0, period)`` without negative/float-edge wraparound."""
    wrapped = value % period
    if wrapped >= period - 1e-12 or wrapped < 0.0:
        return 0.0
    return wrapped


def _fold_bpm_to_target(bpm: float, target_bpm: float) -> float:
    """Fold scalar ``bpm`` by powers of 2 (up to 4 octaves) into ``[2/3, 4/3] * target_bpm``."""
    low = target_bpm * (2.0 / 3.0)
    high = target_bpm * (4.0 / 3.0)
    folded = bpm
    for _ in range(4):
        if folded <= high:
            break
        folded *= 0.5
    for _ in range(4):
        if folded >= low:
            break
        folded *= 2.0
    return folded


def _frame_luma_series(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Compute normalized frame-to-frame L1 grayscale difference series."""
    grays = [
        0.299 * f[..., 0].astype(np.float64)
        + 0.587 * f[..., 1].astype(np.float64)
        + 0.114 * f[..., 2].astype(np.float64)
        for f in frames
    ]
    return np.array(
        [float(np.mean(np.abs(grays[i + 1] - grays[i]))) / 255.0 for i in range(len(grays) - 1)],
        dtype=np.float64,
    )


def _moving_average_detrend(series: np.ndarray, window_frames: int) -> np.ndarray:
    """Subtract an edge-padded centered moving average from ``series``."""
    win = max(3, window_frames | 1)
    if win >= series.size:
        return series - float(np.mean(series))
    pad = win // 2
    padded = np.pad(series, pad_width=pad, mode="edge")
    kernel = np.ones(win, dtype=np.float64) / float(win)
    trend = np.convolve(padded, kernel, mode="valid")
    return series - trend[: series.size]


def _pulse_comb_phase(motion: np.ndarray, eval_fps: float, period_sec: float) -> float:
    """Find beat phase in ``[0, period_sec)`` maximizing periodic Gaussian pulse-comb overlap."""
    n = motion.size
    if n == 0 or period_sec <= 0.0 or eval_fps <= 0.0:
        return 0.0
    times = (np.arange(n, dtype=np.float64) + 0.5) / eval_fps
    n_steps = max(12, int(round(period_sec * eval_fps * 4.0)))
    candidates = np.linspace(0.0, period_sec, n_steps, endpoint=False)
    best_phi = 0.0
    best_score = -1.0
    inv_2s2 = 1.0 / (2.0 * _VISUAL_PHASE_SIGMA_SEC**2)
    for phi in candidates:
        dt = np.abs(((times - phi + 0.5 * period_sec) % period_sec) - 0.5 * period_sec)
        comb = np.exp(-(dt**2) * inv_2s2)
        score = float(np.dot(motion, comb))
        if score > best_score:
            best_score = score
            best_phi = float(phi)
    return _wrap_phase(best_phi, period_sec)


def _estimate_audio_tempo(video_path: Path) -> tuple[float, float, float] | None:
    """Attempt beat detection on the driving clip's audio stream."""
    import librosa

    with tempfile.TemporaryDirectory(prefix="mvd_drv_aud_") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        media.transcode_to_wav(video_path, wav_path)
        samples = load_mono(wav_path, sr=ANALYSIS_SR)

    if samples.size == 0:
        return None
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if not (math.isfinite(peak) and math.isfinite(rms)):
        return None
    if peak < _MIN_AUDIO_PEAK or rms < _MIN_AUDIO_RMS:
        return None

    oenv = librosa.onset.onset_strength(y=samples, sr=ANALYSIS_SR, hop_length=HOP_LENGTH)
    if oenv.size < 4 or float(np.max(oenv)) <= 0.0:
        return None
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=oenv, sr=ANALYSIS_SR, hop_length=HOP_LENGTH
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=ANALYSIS_SR, hop_length=HOP_LENGTH)
    raw_bpm, beats = detect_beats(samples, ANALYSIS_SR)
    if (
        len(beats) < 3
        or not math.isfinite(raw_bpm)
        or not (_MIN_AUDIO_BPM <= raw_bpm <= _MAX_AUDIO_BPM)
    ):
        return None
    lift = grid_onset_lift(onset_times, beats)
    if not math.isfinite(lift) or lift < _MIN_AUDIO_ONSET_LIFT:
        return None
    confidence = min(1.0, max(0.0, (lift - 1.0) / 2.0))
    return float(raw_bpm), float(beats[0]), confidence


def _estimate_visual_tempo(
    video_path: Path, source_fps: float, duration_sec: float
) -> tuple[float, float, float] | None:
    """Estimate periodic motion BPM and phase from uniformly resampled frame differences."""
    if duration_sec < _MIN_VISUAL_DURATION_SEC:
        return None
    eval_fps = min(max(source_fps or 24.0, 1.0), 24.0)
    frames = media.extract_frames(video_path, _VISUAL_EVAL_WIDTH, fps=eval_fps)
    if len(frames) < _MIN_VISUAL_FRAMES:
        return None

    motion = _frame_luma_series(frames)
    n_diff = motion.size
    if n_diff < _MIN_VISUAL_FRAMES - 1:
        return None
    if max(float(np.median(motion)), float(np.mean(motion))) < _VISUAL_MIN_MEDIAN_MOTION:
        return None
    if float(np.std(motion)) < _VISUAL_MIN_STD_MOTION:
        return None

    if duration_sec < 2.0:
        detrended = motion - float(np.mean(motion))
    else:
        win = max(3, int(round(1.5 * eval_fps)))
        detrended = _moving_average_detrend(motion, win)

    lag_min = max(2, int(math.floor(60.0 * eval_fps / _VISUAL_MAX_BPM)))
    lag_max = min(int(n_diff * 0.65), int(math.ceil(60.0 * eval_fps / _VISUAL_MIN_BPM)))
    if lag_max < lag_min:
        return None

    lags = list(range(lag_min, lag_max + 1))
    r_vals: list[float] = []
    for lag in lags:
        a = detrended[:-lag]
        b = detrended[lag:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        r_vals.append(float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0)

    r_arr = np.asarray(r_vals, dtype=np.float64)
    best_idx = int(np.argmax(r_arr))
    peak_r = float(r_arr[best_idx])
    prominence = peak_r - float(np.median(r_arr))
    if peak_r < _VISUAL_MIN_ACF_PEAK or prominence < _VISUAL_MIN_ACF_PROMINENCE:
        return None

    # Prefer the fundamental period over 2x/3x sub-harmonics when fractional-frame alignment
    # lets an integer multiple of the period score slightly higher.
    for div in (3, 2):
        sub_approx = int(round(lags[best_idx] / float(div)))
        lo_s = max(lag_min, sub_approx - 1)
        hi_s = min(lags[best_idx] - 1, sub_approx + 1)
        if hi_s < lo_s:
            continue
        sub_indices = [i for i, lag in enumerate(lags) if lo_s <= lag <= hi_s]
        if not sub_indices:
            continue
        sub_best = max(sub_indices, key=lambda i: float(r_arr[i]))
        sub_r = float(r_arr[sub_best])
        if sub_r >= _VISUAL_MIN_ACF_PEAK and sub_r >= 0.80 * peak_r:
            best_idx = sub_best
            peak_r = sub_r
            break

    refined_lag = float(lags[best_idx])
    if 0 < best_idx < len(lags) - 1:
        y0, y1, y2 = float(r_arr[best_idx - 1]), peak_r, float(r_arr[best_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            refined_lag += delta

    if refined_lag <= 0.0:
        return None
    raw_bpm = 60.0 * eval_fps / refined_lag
    if not math.isfinite(raw_bpm) or raw_bpm <= 0.0:
        return None

    period_sec = 60.0 / raw_bpm
    beat_offset = _pulse_comb_phase(motion, eval_fps, period_sec)
    confidence = min(1.0, max(0.0, peak_r))
    return float(raw_bpm), beat_offset, confidence


def _estimate_beat_offset_at_bpm(
    video_path: Path,
    info: media.MediaInfo,
    source_fps: float,
    fixed_bpm: float,
) -> float:
    """Best-effort phase estimate at a fixed explicit BPM, defaulting to 0.0 if uncertain."""
    period_sec = 60.0 / fixed_bpm
    if info.has_audio and info.duration >= _MIN_AUDIO_DURATION_SEC:
        try:
            audio_res = _estimate_audio_tempo(video_path)
            if audio_res is not None:
                return _wrap_phase(audio_res[1], period_sec)
        except MediaToolError:
            pass
    if info.duration >= _MIN_VISUAL_DURATION_SEC:
        try:
            eval_fps = min(max(source_fps or 24.0, 1.0), 24.0)
            frames = media.extract_frames(video_path, _VISUAL_EVAL_WIDTH, fps=eval_fps)
            if len(frames) >= _MIN_VISUAL_FRAMES:
                motion = _frame_luma_series(frames)
                if (
                    max(float(np.median(motion)), float(np.mean(motion)))
                    >= _VISUAL_MIN_MEDIAN_MOTION
                    and float(np.std(motion)) >= _VISUAL_MIN_STD_MOTION
                ):
                    return _pulse_comb_phase(motion, eval_fps, period_sec)
        except MediaToolError:
            pass
    return 0.0


def estimate_driving_video_tempo(
    video_path: Path,
    *,
    explicit_bpm: float | None = None,
    explicit_beat_offset: float | None = None,
) -> DrivingTempoEstimate:
    """Estimate native tempo and beat phase of a driving motion video clip."""
    if not path_is_file(video_path) or video_path.is_symlink():
        raise MediaToolError(f"Driving motion video is missing or not a regular file: {video_path}")

    info = media.probe(video_path)
    if (
        not math.isfinite(info.duration)
        or info.duration <= 0.0
        or info.width is None
        or info.width <= 0
        or info.height is None
        or info.height <= 0
    ):
        raise MediaToolError(f"Invalid driving motion video container: {video_path}")

    source_fps = (
        info.fps if (info.fps is not None and math.isfinite(info.fps) and info.fps > 0.0) else 24.0
    )

    validated_offset = (
        _validate_explicit_beat_offset(explicit_beat_offset)
        if explicit_beat_offset is not None
        else None
    )

    if explicit_bpm is not None:
        bpm_val = _validate_explicit_bpm(explicit_bpm)
        period_sec = 60.0 / bpm_val
        if validated_offset is not None:
            beat_offset = _wrap_phase(validated_offset, period_sec)
        else:
            beat_offset = _estimate_beat_offset_at_bpm(video_path, info, source_fps, bpm_val)
        return DrivingTempoEstimate(
            bpm=bpm_val,
            beat_offset_sec=beat_offset,
            confidence=1.0,
            source="explicit",
            duration_sec=float(info.duration),
            fps=source_fps,
        )

    if info.has_audio and info.duration >= _MIN_AUDIO_DURATION_SEC:
        try:
            audio_res = _estimate_audio_tempo(video_path)
        except MediaToolError:
            audio_res = None
        if audio_res is not None:
            raw_bpm, first_beat, conf = audio_res
            beat_offset = (
                _wrap_phase(validated_offset, 60.0 / raw_bpm)
                if validated_offset is not None
                else first_beat
            )
            return DrivingTempoEstimate(
                bpm=raw_bpm,
                beat_offset_sec=beat_offset,
                confidence=conf,
                source="audio",
                duration_sec=float(info.duration),
                fps=source_fps,
            )

    try:
        visual_res = _estimate_visual_tempo(video_path, source_fps, float(info.duration))
    except MediaToolError:
        visual_res = None
    if visual_res is not None:
        raw_bpm, beat_offset_est, conf = visual_res
        beat_offset = (
            _wrap_phase(validated_offset, 60.0 / raw_bpm)
            if validated_offset is not None
            else beat_offset_est
        )
        return DrivingTempoEstimate(
            bpm=raw_bpm,
            beat_offset_sec=beat_offset,
            confidence=conf,
            source="visual",
            duration_sec=float(info.duration),
            fps=source_fps,
        )

    return DrivingTempoEstimate(
        bpm=None,
        beat_offset_sec=validated_offset if validated_offset is not None else 0.0,
        confidence=0.0,
        source="uncertain",
        duration_sec=float(info.duration),
        fps=source_fps,
    )


def _resolve_shot_chapter(shot: Shot, analysis: Analysis | None) -> AnalyzedChapter | None:
    chapter_id = getattr(shot, "chapter_id", None)
    if not chapter_id or analysis is None:
        return None
    for chapter in analysis.chapters:
        if chapter.id == chapter_id:
            return chapter
    return None


def resolve_shot_target_tempo(
    shot: Shot,
    analysis: Analysis | None,
    *,
    fallback_bpm: float | None = None,
) -> tuple[float | None, list[float]]:
    """Resolve target ``(song_bpm, beat_timestamps)`` for ``shot``, honoring Mix chapter windows."""
    chapter = _resolve_shot_chapter(shot, analysis)
    if chapter is not None and math.isfinite(chapter.bpm) and chapter.bpm > 0.0:
        assert analysis is not None
        lo = chapter.start - 1e-3
        hi = chapter.end + 1e-3
        filtered = [float(b) for b in analysis.beats if math.isfinite(b) and lo <= b <= hi]
        return float(chapter.bpm), filtered

    if analysis is not None and math.isfinite(analysis.tempo_bpm) and analysis.tempo_bpm > 0.0:
        return float(analysis.tempo_bpm), [float(b) for b in analysis.beats if math.isfinite(b)]

    if (
        fallback_bpm is not None
        and not isinstance(fallback_bpm, bool)
        and isinstance(fallback_bpm, (int, float))
        and math.isfinite(fallback_bpm)
        and fallback_bpm > 0.0
    ):
        beats = (
            [float(b) for b in analysis.beats if math.isfinite(b)] if analysis is not None else []
        )
        return float(fallback_bpm), beats

    return None, []


def _select_target_beat_anchor(
    song_beats: Sequence[float],
    shot_start: float,
    clip_start: float,
    target_duration: float,
    beat_period: float,
    fallback_beat_anchor_sec: float | None,
) -> float:
    finite_beats = [float(b) for b in song_beats if math.isfinite(b)]
    if finite_beats:
        near = [
            b
            for b in finite_beats
            if (shot_start - 0.5 * beat_period) <= b <= (shot_start + 0.5 * beat_period)
        ]
        if near:
            return min(near, key=lambda b: abs(b - shot_start))
        in_window = [
            b
            for b in finite_beats
            if (clip_start - beat_period) <= b <= (clip_start + target_duration + beat_period)
        ]
        if in_window:
            return min(in_window, key=lambda b: abs(b - shot_start))

    if (
        fallback_beat_anchor_sec is not None
        and not isinstance(fallback_beat_anchor_sec, bool)
        and math.isfinite(fallback_beat_anchor_sec)
        and fallback_beat_anchor_sec >= 0.0
    ):
        return float(fallback_beat_anchor_sec)
    return float(shot_start)


def _choose_loop_beat_count(max_beats: int, beat_period: float, gen_fps: int) -> int:
    """Choose beat count in ``1..max_beats`` minimizing fractional-frame error."""
    if max_beats <= 1:
        return 1
    errors = {
        n: abs(n * beat_period * gen_fps - round(n * beat_period * gen_fps))
        for n in range(1, max_beats + 1)
    }
    min_err = min(errors.values())
    # Near-tie tolerance of 0.02 frames (< 1 ms at 24 fps) prefers even counts and longer windows.
    near_best = [n for n, err in errors.items() if err <= min_err + 0.02]
    return max(near_best, key=lambda n: (n % 2 == 0, n))


def plan_driving_video_retime(
    estimate: DrivingTempoEstimate,
    *,
    song_bpm: float | None,
    song_beats: Sequence[float],
    shot_start: float,
    clip_start: float,
    gen_fps: int,
    gen_frames: int,
    min_tempo_ratio: float = 0.5,
    max_tempo_ratio: float = 2.0,
    loop_mode: Literal["auto", "forward", "pingpong"] = "auto",
    fallback_beat_anchor_sec: float | None = None,
    seam_diff: float | None = None,
    frame_area: int | None = None,
) -> DrivingRetimePlan:
    """Plan tempo scaling, beat-phase alignment, and trimming or looping for a driving video."""
    if isinstance(gen_fps, bool) or not isinstance(gen_fps, int) or gen_fps < 1:
        raise ConfigError(f"gen_fps must be an integer >= 1, got {gen_fps!r}.")
    if isinstance(gen_frames, bool) or not isinstance(gen_frames, int) or gen_frames < 1:
        raise ConfigError(f"gen_frames must be an integer >= 1, got {gen_frames!r}.")
    min_ratio = _validate_positive_finite(min_tempo_ratio, "min_tempo_ratio")
    max_ratio = _validate_positive_finite(max_tempo_ratio, "max_tempo_ratio")
    if max_ratio < min_ratio:
        raise ConfigError(
            f"max_tempo_ratio ({max_ratio}) must be >= min_tempo_ratio ({min_ratio})."
        )
    if loop_mode not in ("auto", "forward", "pingpong"):
        raise ConfigError(f"loop_mode must be 'auto', 'forward', or 'pingpong', got {loop_mode!r}.")
    if not math.isfinite(estimate.duration_sec) or estimate.duration_sec <= 0.0:
        raise MediaToolError(
            f"Driving video duration must be positive, got {estimate.duration_sec!r}."
        )
    if isinstance(shot_start, bool) or not math.isfinite(shot_start):
        raise ConfigError(f"shot_start must be finite, got {shot_start!r}.")
    if isinstance(clip_start, bool) or not math.isfinite(clip_start):
        raise ConfigError(f"clip_start must be finite, got {clip_start!r}.")

    target_duration = gen_frames / float(gen_fps)
    source_duration = float(estimate.duration_sec)
    frame_eps = 0.5 / float(gen_fps)

    valid_song_bpm = (
        float(song_bpm)
        if (
            song_bpm is not None
            and not isinstance(song_bpm, bool)
            and isinstance(song_bpm, (int, float))
            and math.isfinite(song_bpm)
            and song_bpm > 0.0
        )
        else None
    )

    if estimate.bpm is None or valid_song_bpm is None:
        effective_source_bpm = estimate.bpm
        speed_ratio = 1.0
    else:
        if estimate.source != "explicit":
            effective_source_bpm = _fold_bpm_to_target(estimate.bpm, valid_song_bpm)
        else:
            effective_source_bpm = estimate.bpm
        raw_ratio = valid_song_bpm / effective_source_bpm
        speed_ratio = max(min_ratio, min(max_ratio, raw_ratio))
        if abs(speed_ratio - 1.0) <= _SPEED_DEADBAND:
            speed_ratio = 1.0

    retimed_duration = source_duration / speed_ratio
    beat_period = (60.0 / valid_song_bpm) if valid_song_bpm is not None else None

    if beat_period is not None:
        b_anchor = _select_target_beat_anchor(
            song_beats,
            float(shot_start),
            float(clip_start),
            target_duration,
            beat_period,
            fallback_beat_anchor_sec,
        )
        target_beat_phase_sec = _wrap_phase(b_anchor - float(clip_start), beat_period)
        phi_retimed = _wrap_phase(estimate.beat_offset_sec / speed_ratio, beat_period)
        start_in_retimed = _wrap_phase(phi_retimed - target_beat_phase_sec, beat_period)
        if beat_period - start_in_retimed < frame_eps:
            start_in_retimed = 0.0
    else:
        target_beat_phase_sec = 0.0
        phi_retimed = 0.0
        start_in_retimed = 0.0

    fps_matches = estimate.fps is not None and abs(estimate.fps - float(gen_fps)) <= 0.01
    if (
        speed_ratio == 1.0
        and abs(start_in_retimed) < frame_eps
        and abs(source_duration - target_duration) <= frame_eps
        and fps_matches
    ):
        return DrivingRetimePlan(
            source_bpm=estimate.bpm,
            effective_source_bpm=effective_source_bpm,
            target_bpm=valid_song_bpm,
            speed_ratio=speed_ratio,
            bpm_source=estimate.source,
            strategy="passthrough",
            source_duration_sec=source_duration,
            retimed_duration_sec=retimed_duration,
            target_duration_sec=target_duration,
            target_fps=gen_fps,
            target_frames=gen_frames,
            start_offset_sec=0.0,
            loop_start_sec=0.0,
            loop_duration_sec=0.0,
            phase_offset_sec=0.0,
            beat_period_sec=beat_period,
            target_beat_phase_sec=target_beat_phase_sec,
        )

    if retimed_duration - start_in_retimed >= target_duration - frame_eps:
        return DrivingRetimePlan(
            source_bpm=estimate.bpm,
            effective_source_bpm=effective_source_bpm,
            target_bpm=valid_song_bpm,
            speed_ratio=speed_ratio,
            bpm_source=estimate.source,
            strategy="trim",
            source_duration_sec=source_duration,
            retimed_duration_sec=retimed_duration,
            target_duration_sec=target_duration,
            target_fps=gen_fps,
            target_frames=gen_frames,
            start_offset_sec=start_in_retimed,
            loop_start_sec=0.0,
            loop_duration_sec=0.0,
            phase_offset_sec=0.0,
            beat_period_sec=beat_period,
            target_beat_phase_sec=target_beat_phase_sec,
        )

    # Case B: Clean Beat-Aligned Looping
    if beat_period is not None and retimed_duration >= beat_period - 1e-4:
        loop_start = phi_retimed if (retimed_duration - phi_retimed >= beat_period - 1e-4) else 0.0
        avail = retimed_duration - loop_start
        max_beats = max(1, int(math.floor(avail / beat_period + 1e-6)))
        n_beats = _choose_loop_beat_count(max_beats, beat_period, gen_fps)
        loop_dur = n_beats * beat_period
        loop_frames = max(1, int(round(loop_dur * gen_fps)))
    else:
        loop_start = 0.0
        loop_dur = max(0.1, retimed_duration)
        loop_frames = max(1, int(round(loop_dur * gen_fps)))

    avail_loop = retimed_duration - loop_start
    has_turnaround_frame = avail_loop >= (loop_frames + 0.5) / float(gen_fps)
    if beat_period is None:
        pingpong_invariant_ok = loop_frames >= 2 and has_turnaround_frame
    else:
        half_beat = 0.5 * beat_period
        rem = _wrap_phase(phi_retimed - loop_start, half_beat)
        pingpong_invariant_ok = (
            loop_frames >= 2 and has_turnaround_frame and min(rem, half_beat - rem) <= frame_eps
        )

    if not pingpong_invariant_ok:
        if loop_mode == "pingpong":
            log.warning(
                "Requested 'pingpong' loop mode violates beat-spacing invariant "
                "(loop_frames=%d, loop_start=%.4fs); falling back to 'forward'.",
                loop_frames,
                loop_start,
            )
        chosen_mode: Literal["forward", "pingpong"] = "forward"
    elif loop_mode == "forward":
        chosen_mode = "forward"
    elif loop_mode == "pingpong":
        chosen_mode = "pingpong"
    else:
        oversized = frame_area is not None and frame_area > _MAX_PINGPONG_FRAME_AREA
        cyclic = seam_diff is not None and seam_diff <= _SEAM_CYCLIC_MAX_DIFF
        if cyclic or loop_frames > _MAX_PINGPONG_LOOP_FRAMES or oversized:
            chosen_mode = "forward"
        else:
            chosen_mode = "pingpong"

    cycle_frames = loop_frames if chosen_mode == "forward" else 2 * loop_frames
    actual_cycle_dur = cycle_frames / float(gen_fps)
    if beat_period is not None:
        raw_phase0 = _wrap_phase(phi_retimed - loop_start - target_beat_phase_sec, actual_cycle_dur)
        phase0_frames = int(round(raw_phase0 * gen_fps)) % cycle_frames
        phase0_sec = phase0_frames / float(gen_fps)
    else:
        phase0_sec = 0.0

    strategy: Literal["loop_forward", "loop_pingpong"] = (
        "loop_forward" if chosen_mode == "forward" else "loop_pingpong"
    )
    return DrivingRetimePlan(
        source_bpm=estimate.bpm,
        effective_source_bpm=effective_source_bpm,
        target_bpm=valid_song_bpm,
        speed_ratio=speed_ratio,
        bpm_source=estimate.source,
        strategy=strategy,
        source_duration_sec=source_duration,
        retimed_duration_sec=retimed_duration,
        target_duration_sec=target_duration,
        target_fps=gen_fps,
        target_frames=gen_frames,
        start_offset_sec=0.0,
        loop_start_sec=loop_start,
        loop_duration_sec=loop_dur,
        phase_offset_sec=phase0_sec,
        beat_period_sec=beat_period,
        target_beat_phase_sec=target_beat_phase_sec,
    )


def _compute_seam_diff(
    source_path: Path, t_start_src: float, t_end_src: float, source_duration: float
) -> float | None:
    """Measure normalized grayscale L1 difference between loop boundary frames."""
    safe_end_cap = max(0.0, source_duration - 0.045)
    t0 = max(0.0, min(t_start_src, safe_end_cap))
    t1 = max(0.0, min(t_end_src, safe_end_cap))
    try:
        with tempfile.TemporaryDirectory(prefix="mvd_seam_") as tmp_dir:
            p0 = Path(tmp_dir) / "f0.png"
            p1 = Path(tmp_dir) / "f1.png"
            for ts, out_png in ((t0, p0), (t1, p1)):
                media.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file",
                        "-ss",
                        f"{ts:.6f}",
                        "-i",
                        str(source_path.resolve()),
                        "-vf",
                        f"scale={_VISUAL_EVAL_WIDTH}:-2",
                        "-frames:v",
                        "1",
                        str(out_png.resolve()),
                    ]
                )
            with Image.open(p0) as im0, Image.open(p1) as im1:
                arr0 = np.asarray(im0.convert("RGB"), dtype=np.float64)
                arr1 = np.asarray(im1.convert("RGB"), dtype=np.float64)
        if arr0.shape != arr1.shape or arr0.size == 0:
            return None
        g0 = 0.299 * arr0[..., 0] + 0.587 * arr0[..., 1] + 0.114 * arr0[..., 2]
        g1 = 0.299 * arr1[..., 0] + 0.587 * arr1[..., 1] + 0.114 * arr1[..., 2]
        return float(np.mean(np.abs(g1 - g0))) / 255.0
    except (MediaToolError, OSError, ValueError):
        return None


def _verify_rendered_output(video_path: Path) -> None:
    info = media.probe(video_path)
    if (
        info.width is None
        or info.width <= 0
        or info.height is None
        or info.height <= 0
        or not info.has_audio
        or not math.isfinite(info.duration)
        or info.duration <= 0.0
    ):
        raise MediaToolError(
            f"Retimed driving video failed verification probe ({video_path}): {info}"
        )


def _atomic_copy_with_audio(source_path: Path, dst_path: Path, *, has_audio: bool) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not has_audio:
        media.ensure_audio_track(source_path, dst_path)
        _verify_rendered_output(dst_path)
        return dst_path
    fd, tmp_name = tempfile.mkstemp(prefix=".mvd_drv_copy_", suffix=".mp4", dir=dst_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(source_path, tmp_path)
        _verify_rendered_output(tmp_path)
        os.replace(tmp_path, dst_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def retime_driving_video(
    source_path: Path,
    dst_path: Path,
    plan: DrivingRetimePlan,
) -> Path:
    """Execute ``plan`` on ``source_path`` and write the retimed MP4 atomically to ``dst_path``."""
    if not path_is_file(source_path) or source_path.is_symlink():
        raise MediaToolError(
            f"Driving motion video is missing or not a regular file: {source_path}"
        )
    if plan.target_fps < 1 or plan.target_frames < 1:
        raise ConfigError(
            f"Invalid target dimensions in retime plan: fps={plan.target_fps}, "
            f"frames={plan.target_frames}."
        )
    if not math.isfinite(plan.speed_ratio) or plan.speed_ratio <= 0.0:
        raise ConfigError(f"Invalid speed_ratio in retime plan: {plan.speed_ratio!r}.")

    src_info = media.probe(source_path)
    if (
        src_info.width is None
        or src_info.width <= 0
        or src_info.height is None
        or src_info.height <= 0
    ):
        raise MediaToolError(f"Invalid driving motion video container: {source_path}")

    if plan.strategy == "passthrough":
        return _atomic_copy_with_audio(source_path, dst_path, has_audio=src_info.has_audio)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mvd_drv_out_", suffix=".mp4", dir=dst_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if plan.strategy == "trim":
            src_trim_start = max(0.0, plan.start_offset_sec * plan.speed_ratio)
            vf = (
                f"setpts=(PTS-STARTPTS)/{plan.speed_ratio:.8f},"
                f"fps={plan.target_fps},"
                f"{_EVEN_PAD_FILTER},"
                f"tpad=stop_mode=clone:stop_duration={_TPAD_STOP_DURATION_SEC:.2f}"
            )
            cmd: list[str] = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
            ]
            if src_trim_start > 1e-6:
                cmd.extend(["-ss", f"{src_trim_start:.6f}"])
            cmd.extend(
                [
                    "-i",
                    str(source_path.resolve()),
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=44100",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-vf",
                    vf,
                    "-frames:v",
                    str(plan.target_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(tmp_path.resolve()),
                ]
            )
            media.run(cmd)
        else:
            loop_frames = max(1, int(round(plan.loop_duration_sec * plan.target_fps)))
            src_loop_start = max(0.0, plan.loop_start_sec * plan.speed_ratio)
            is_pingpong = plan.strategy == "loop_pingpong" and loop_frames >= 2
            cycle_frames = 2 * loop_frames if is_pingpong else loop_frames
            phase0_frames = int(round(plan.phase_offset_sec * plan.target_fps)) % cycle_frames

            with tempfile.TemporaryDirectory(prefix="mvd_drv_cyc_") as cyc_dir:
                cycle_path = Path(cyc_dir) / "cycle.mp4"
                base_cmd: list[str] = [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                ]
                if src_loop_start > 1e-6:
                    base_cmd.extend(["-ss", f"{src_loop_start:.6f}"])
                base_cmd.extend(["-i", str(source_path.resolve())])

                if is_pingpong:
                    filter_complex = (
                        f"[0:v]setpts=(PTS-STARTPTS)/{plan.speed_ratio:.8f},"
                        f"fps={plan.target_fps},"
                        f"{_EVEN_PAD_FILTER},"
                        f"tpad=stop_mode=clone:stop_duration={_TPAD_STOP_DURATION_SEC:.2f},"
                        f"split=2[fsrc][bsrc];"
                        f"[fsrc]trim=start_frame=0:end_frame={loop_frames + 1},"
                        f"setpts=PTS-STARTPTS[fwd];"
                        f"[bsrc]trim=start_frame=1:end_frame={loop_frames},"
                        f"setpts=PTS-STARTPTS,reverse[bwd];"
                        f"[fwd][bwd]concat=n=2:v=1:a=0[cycle]"
                    )
                    base_cmd.extend(["-filter_complex", filter_complex, "-map", "[cycle]"])
                else:
                    vf_fwd = (
                        f"setpts=(PTS-STARTPTS)/{plan.speed_ratio:.8f},"
                        f"fps={plan.target_fps},"
                        f"{_EVEN_PAD_FILTER},"
                        f"tpad=stop_mode=clone:stop_duration={_TPAD_STOP_DURATION_SEC:.2f},"
                        f"trim=start_frame=0:end_frame={loop_frames},"
                        f"setpts=PTS-STARTPTS"
                    )
                    base_cmd.extend(["-vf", vf_fwd])

                base_cmd.extend(
                    [
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "12",
                        "-pix_fmt",
                        "yuv420p",
                        str(cycle_path.resolve()),
                    ]
                )
                media.run(base_cmd)

                loop_vf = (
                    f"trim=start_frame={phase0_frames},setpts=PTS-STARTPTS,fps={plan.target_fps}"
                )
                media.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file",
                        "-stream_loop",
                        "-1",
                        "-i",
                        str(cycle_path.resolve()),
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=channel_layout=stereo:sample_rate=44100",
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-vf",
                        loop_vf,
                        "-frames:v",
                        str(plan.target_frames),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        "16",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(tmp_path.resolve()),
                    ]
                )

        _verify_rendered_output(tmp_path)
        os.replace(tmp_path, dst_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return dst_path


def _build_retime_cache_key(
    source_path: Path,
    *,
    song_bpm: float | None,
    target_beat_phase_sec: float,
    gen_fps: int,
    gen_frames: int,
    driving_video_bpm: float | None,
    driving_video_beat_offset: float | None,
    min_tempo_ratio: float,
    max_tempo_ratio: float,
    loop_mode: str,
) -> str:
    st = source_path.stat()
    resolved = str(source_path.resolve())
    norm_song_bpm = f"{float(song_bpm):.6f}" if song_bpm is not None else "none"
    norm_drv_bpm = f"{float(driving_video_bpm):.6f}" if driving_video_bpm is not None else "none"
    norm_drv_off = (
        f"{float(driving_video_beat_offset):.6f}"
        if driving_video_beat_offset is not None
        else "none"
    )
    payload = "|".join(
        [
            f"v={RETIME_CACHE_VERSION}",
            f"src={resolved}",
            f"size={st.st_size}",
            f"mtime={st.st_mtime_ns}",
            f"song_bpm={norm_song_bpm}",
            f"phase={target_beat_phase_sec:.6f}",
            f"fps={gen_fps}",
            f"frames={gen_frames}",
            f"drv_bpm={norm_drv_bpm}",
            f"drv_off={norm_drv_off}",
            f"min_r={min_tempo_ratio:.6f}",
            f"max_r={max_tempo_ratio:.6f}",
            f"loop={loop_mode}",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def retime_driving_video_for_shot(
    project: Project,
    shot: Shot,
    source_path: Path,
    *,
    analysis: Analysis | None,
    gen_fps: int,
    gen_frames: int,
    cache_dir: Path | None = None,
) -> tuple[Path, DrivingRetimePlan]:
    """Estimate tempo, plan alignment, and return a cached retimed driving MP4 for ``shot``."""
    safe_shot_id = require_safe_id(shot.id, "shot id")
    if isinstance(gen_fps, bool) or not isinstance(gen_fps, int) or gen_fps < 1:
        raise ConfigError(f"gen_fps must be an integer >= 1, got {gen_fps!r}.")
    if isinstance(gen_frames, bool) or not isinstance(gen_frames, int) or gen_frames < 1:
        raise ConfigError(f"gen_frames must be an integer >= 1, got {gen_frames!r}.")
    if not path_is_file(source_path) or source_path.is_symlink():
        raise MediaToolError(
            f"Driving motion video is missing or not a regular file: {source_path}"
        )

    video_cfg = getattr(project.config, "video", None)
    music_cfg = getattr(project.config, "music", None)
    min_tempo_ratio = float(getattr(video_cfg, "driving_video_min_tempo_ratio", 0.5))
    max_tempo_ratio = float(getattr(video_cfg, "driving_video_max_tempo_ratio", 2.0))
    loop_mode_raw = getattr(video_cfg, "driving_video_loop_mode", "auto")
    loop_mode: Literal["auto", "forward", "pingpong"]
    if loop_mode_raw == "forward":
        loop_mode = "forward"
    elif loop_mode_raw == "pingpong":
        loop_mode = "pingpong"
    else:
        loop_mode = "auto"

    explicit_bpm: float | None = getattr(shot, "driving_video_bpm", None)
    explicit_beat_offset: float | None = getattr(shot, "driving_video_beat_offset", None)
    fallback_bpm: float | None = getattr(music_cfg, "bpm", None)

    song_bpm, song_beats = resolve_shot_target_tempo(shot, analysis, fallback_bpm=fallback_bpm)
    chapter = _resolve_shot_chapter(shot, analysis)
    fallback_anchor: float | None = None
    if (
        chapter is not None
        and math.isfinite(chapter.downbeat_offset)
        and chapter.downbeat_offset >= 0.0
    ):
        fallback_anchor = float(chapter.downbeat_offset)

    estimate = estimate_driving_video_tempo(
        source_path,
        explicit_bpm=explicit_bpm,
        explicit_beat_offset=explicit_beat_offset,
    )

    shot_start = float(shot.start)
    clip_start = float(shot.audio_slice.start)

    plan = plan_driving_video_retime(
        estimate,
        song_bpm=song_bpm,
        song_beats=song_beats,
        shot_start=shot_start,
        clip_start=clip_start,
        gen_fps=gen_fps,
        gen_frames=gen_frames,
        min_tempo_ratio=min_tempo_ratio,
        max_tempo_ratio=max_tempo_ratio,
        loop_mode=loop_mode,
        fallback_beat_anchor_sec=fallback_anchor,
    )

    if plan.strategy in ("loop_forward", "loop_pingpong") and loop_mode == "auto":
        src_info = media.probe(source_path)
        frame_area = (
            int(src_info.width) * int(src_info.height)
            if (src_info.width is not None and src_info.height is not None)
            else None
        )
        loop_frames = max(1, int(round(plan.loop_duration_sec * gen_fps)))
        oversized = frame_area is not None and frame_area > _MAX_PINGPONG_FRAME_AREA
        seam_diff: float | None = None
        if not oversized and loop_frames <= _MAX_PINGPONG_LOOP_FRAMES:
            t0_src = plan.loop_start_sec * plan.speed_ratio
            t1_src = (plan.loop_start_sec + plan.loop_duration_sec) * plan.speed_ratio
            seam_diff = _compute_seam_diff(source_path, t0_src, t1_src, plan.source_duration_sec)
        plan = plan_driving_video_retime(
            estimate,
            song_bpm=song_bpm,
            song_beats=song_beats,
            shot_start=shot_start,
            clip_start=clip_start,
            gen_fps=gen_fps,
            gen_frames=gen_frames,
            min_tempo_ratio=min_tempo_ratio,
            max_tempo_ratio=max_tempo_ratio,
            loop_mode=loop_mode,
            fallback_beat_anchor_sec=fallback_anchor,
            seam_diff=seam_diff,
            frame_area=frame_area,
        )

    cache_root = cache_dir if cache_dir is not None else project.path("assets/cache/driving")
    cache_key = _build_retime_cache_key(
        source_path,
        song_bpm=plan.target_bpm,
        target_beat_phase_sec=plan.target_beat_phase_sec,
        gen_fps=gen_fps,
        gen_frames=gen_frames,
        driving_video_bpm=explicit_bpm,
        driving_video_beat_offset=explicit_beat_offset,
        min_tempo_ratio=min_tempo_ratio,
        max_tempo_ratio=max_tempo_ratio,
        loop_mode=loop_mode,
    )
    dst_path = cache_root / cache_key / f"{safe_shot_id}_retimed.mp4"
    key_lock = _lock_for_cache_key(cache_key)
    with key_lock.lock:
        if path_is_file(dst_path):
            return dst_path, plan
        retime_driving_video(source_path, dst_path, plan)
    return dst_path, plan
