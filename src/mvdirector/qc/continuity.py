# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Motion continuity and beat-to-visual-motion analysis in pure NumPy.

Measures:
1. Camera-motion continuity across shot joins (duplicate frames, skipped frames, abrupt camera
   velocity jumps, and speed dips) via phase-correlation translation + scale velocity estimation.
2. Beat-to-visual-motion cross-correlation against Gaussian beat pulses, paired with a
   circular-shift permutation baseline for chance-corrected significance scoring.

Credits & Attribution:
    - Camera-motion join continuity checking inspired by ``atomtanstudio/sound-and-vision``
      (https://github.com/atomtanstudio/sound-and-vision — ``server/sv/video/jointool.py``).
    - Beat-vs-motion Gaussian pulse cross-correlation inspired by
      ``multimodal-art-projection/AutoMV``
      (https://github.com/multimodal-art-projection/AutoMV — ``evaluate/objective/beat.py``).
    - Circular-shift permutation significance baseline inspired by
      ``tysonfarrington-cmyk/xenoform``
      (https://github.com/tysonfarrington-cmyk/xenoform — ``src/xenoform/performer.py``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

_FLOW_SIDE = 96


@dataclass(frozen=True)
class JoinContinuityReport:
    """Continuity diagnostics across the boundary between two consecutive clips."""

    duplicate_boundary_frame: bool
    velocity_jump: float
    speed_dip_ratio: float
    pre_speed: float
    join_speed: float
    post_speed: float
    issues: list[str] = field(default_factory=list)

    @property
    def smooth(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class BeatMotionSyncReport:
    """Cross-correlation between visual motion energy and musical beat pulses."""

    correlation: float
    best_lag_seconds: float
    chance_baseline: float
    z_score: float


@dataclass(frozen=True)
class MotionSmoothnessReport:
    """Intra-clip motion smoothness diagnostics (nervous jitter & direction-reversal pacing)."""

    reversal_rate: float
    jerk_ratio: float
    active_steps: int
    mean_speed: float
    issues: list[str] = field(default_factory=list)

    @property
    def smooth(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class ColorExposureDriftReport:
    """Mid-clip luminance and chromaticity drift diagnostics relative to Frame 1."""

    luma_drop: float
    luma_spike: float
    max_chroma_shift: float
    issues: list[str] = field(default_factory=list)

    @property
    def stable(self) -> bool:
        return not self.issues


def _to_luma(frame: np.ndarray, side: int = _FLOW_SIDE) -> np.ndarray:
    img = Image.fromarray(frame).convert("L").resize((side, side), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float64) / 255.0


def estimate_frame_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Estimate ``(dx, dy, mad)`` between two grayscale frames via FFT phase correlation.

    ``dx`` and ``dy`` are expressed in normalized units of the downscaled grid side.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.size == 0:
        return 0.0, 0.0, 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0, 0.0, 0.0
    h, w = a.shape
    mad = float(np.mean(np.abs(b - a)))
    if mad < 1e-6:
        return 0.0, 0.0, mad

    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - float(np.mean(a))) * win)
    fb = np.fft.fft2((b - float(np.mean(b))) * win)
    cross = fa * np.conj(fb)
    denom = np.abs(cross)
    cross = np.where(denom > 1e-12, cross / np.maximum(denom, 1e-12), 0.0)
    corr = np.real(np.fft.ifft2(cross))
    peak_y, peak_x = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = float(peak_y - h if peak_y > h // 2 else peak_y)
    dx = float(peak_x - w if peak_x > w // 2 else peak_x)
    return dx / max(w, 1), dy / max(h, 1), mad


def measure_join_continuity(
    prev_tail_frames: Sequence[np.ndarray],
    next_head_frames: Sequence[np.ndarray],
    *,
    duplicate_mad_max: float = 0.002,
    velocity_jump_max: float = 0.08,
    speed_dip_min_ratio: float = 0.55,
) -> JoinContinuityReport:
    """Audit camera motion smoothness across a boundary between two chained clips.

    Detects duplicated seam frames, abrupt velocity spikes (skipped frames / camera lurches), and
    mid-join speed dips (diffusion clips starting from rest).
    """
    if not prev_tail_frames or not next_head_frames:
        return JoinContinuityReport(
            duplicate_boundary_frame=False,
            velocity_jump=0.0,
            speed_dip_ratio=1.0,
            pre_speed=0.0,
            join_speed=0.0,
            post_speed=0.0,
            issues=[],
        )

    pre = [_to_luma(f) for f in prev_tail_frames[-4:]]
    post = [_to_luma(f) for f in next_head_frames[:4]]

    pre_vecs = [estimate_frame_shift(a, b) for a, b in zip(pre[:-1], pre[1:])]
    join_dx, join_dy, join_mad = estimate_frame_shift(pre[-1], post[0])
    post_vecs = [estimate_frame_shift(a, b) for a, b in zip(post[:-1], post[1:])]

    pre_speeds = [math.hypot(dx, dy) + mad * 0.25 for dx, dy, mad in pre_vecs]
    post_speeds = [math.hypot(dx, dy) + mad * 0.25 for dx, dy, mad in post_vecs]
    pre_speed = float(np.median(pre_speeds)) if pre_speeds else 0.0
    post_speed = float(np.median(post_speeds)) if post_speeds else 0.0
    join_speed = math.hypot(join_dx, join_dy) + join_mad * 0.25
    surround_speed = (
        0.5 * (pre_speed + post_speed)
        if (pre_speeds and post_speeds)
        else max(pre_speed, post_speed)
    )

    dup = join_mad <= duplicate_mad_max and surround_speed > duplicate_mad_max * 2.0
    if pre_vecs and post_vecs:
        mean_pre_dx = float(np.mean([v[0] for v in pre_vecs]))
        mean_pre_dy = float(np.mean([v[1] for v in pre_vecs]))
        mean_post_dx = float(np.mean([v[0] for v in post_vecs]))
        mean_post_dy = float(np.mean([v[1] for v in post_vecs]))
        vel_jump = max(
            math.hypot(join_dx - mean_pre_dx, join_dy - mean_pre_dy),
            math.hypot(mean_post_dx - mean_pre_dx, mean_post_dy - mean_pre_dy),
        )
    else:
        vel_jump = abs(join_speed - surround_speed)

    dip_ratio = join_speed / surround_speed if surround_speed > 1e-4 else 1.0

    issues: list[str] = []
    if dup:
        issues.append("duplicate seam frame at clip join")
    if vel_jump >= velocity_jump_max:
        issues.append(f"camera velocity jump across join ({vel_jump:.3f})")
    if surround_speed > 0.01 and dip_ratio < speed_dip_min_ratio:
        issues.append(f"camera speed dip at join ({dip_ratio:.0%} of surrounding speed)")

    return JoinContinuityReport(
        duplicate_boundary_frame=dup,
        velocity_jump=round(vel_jump, 4),
        speed_dip_ratio=round(dip_ratio, 4),
        pre_speed=round(pre_speed, 4),
        join_speed=round(join_speed, 4),
        post_speed=round(post_speed, 4),
        issues=issues,
    )


def measure_beat_motion_sync(
    frames: Sequence[np.ndarray],
    fps: float,
    beat_times: Sequence[float],
    *,
    sigma_seconds: float | None = None,
    max_lag_seconds: float | None = None,
    tempo_bpm: float | None = None,
    permutations: int = 100,
    seed: int = 0,
) -> BeatMotionSyncReport:
    """Measure normalized cross-correlation between frame motion energy and Gaussian beat pulses.

    Evaluates a circular-shift permutation baseline so periodic/noisy motion does not masquerade as
    true beat lock. When ``tempo_bpm`` is supplied and ``sigma_seconds`` / ``max_lag_seconds`` are
    omitted, both scale with beat duration so fast tempos do not smear pulses or wrap across beats.
    """
    if len(frames) < 4 or not math.isfinite(fps) or fps <= 0.0 or not beat_times:
        return BeatMotionSyncReport(
            correlation=0.0, best_lag_seconds=0.0, chance_baseline=0.0, z_score=0.0
        )

    valid_bpm = (
        float(tempo_bpm)
        if (
            tempo_bpm is not None
            and not isinstance(tempo_bpm, bool)
            and math.isfinite(tempo_bpm)
            and tempo_bpm > 0.0
        )
        else None
    )
    beat_s = 60.0 / valid_bpm if valid_bpm is not None else None
    default_sigma = max(0.04, min(0.12, 0.16 * beat_s)) if beat_s is not None else 0.10
    default_lag = min(0.50, max(0.12, 0.45 * beat_s)) if beat_s is not None else 0.50

    sigma_safe = (
        float(sigma_seconds)
        if (sigma_seconds is not None and math.isfinite(sigma_seconds))
        else default_sigma
    )
    lag_safe = (
        float(max_lag_seconds)
        if (max_lag_seconds is not None and math.isfinite(max_lag_seconds) and max_lag_seconds >= 0)
        else (default_lag if max_lag_seconds is None else 0.0)
    )

    luma = [_to_luma(f, side=64) for f in frames]
    motion = np.array([float(np.mean(np.abs(b - a))) for a, b in zip(luma[:-1], luma[1:])])
    n = motion.size
    if n < 3 or float(np.std(motion)) < 1e-9:
        return BeatMotionSyncReport(
            correlation=0.0, best_lag_seconds=0.0, chance_baseline=0.0, z_score=0.0
        )

    times = (np.arange(n, dtype=np.float64) + 0.5) / fps
    pulses = np.zeros(n, dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * max(sigma_safe, 0.01) ** 2)
    for beat in beat_times:
        if math.isfinite(beat):
            pulses += np.exp(-((times - beat) ** 2) * inv_2s2)
    if float(np.std(pulses)) < 1e-9:
        return BeatMotionSyncReport(
            correlation=0.0, best_lag_seconds=0.0, chance_baseline=0.0, z_score=0.0
        )

    max_lag = min(n // 3, max(1, int(round(lag_safe * fps))))

    def _best_xcorr(series: np.ndarray, ref: np.ndarray) -> tuple[float, int]:
        best_r, best_l = -1.0, 0
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                a, b = series[lag:], ref[: n - lag]
            else:
                a, b = series[: n + lag], ref[-lag:]
            if a.size < 3 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
                continue
            r = float(np.corrcoef(a, b)[0, 1])
            if math.isfinite(r) and r > best_r:
                best_r, best_l = r, lag
        return max(0.0, best_r), best_l

    obs_corr, best_lag = _best_xcorr(motion, pulses)
    if permutations <= 0 or n <= 4:
        return BeatMotionSyncReport(
            correlation=round(obs_corr, 4),
            best_lag_seconds=round(best_lag / fps, 3),
            chance_baseline=0.0,
            z_score=0.0,
        )

    rng = np.random.default_rng(seed)
    shifts = rng.integers(1, n, size=permutations)
    null_scores = np.array([_best_xcorr(np.roll(motion, int(s)), pulses)[0] for s in shifts])
    baseline = float(np.mean(null_scores))
    std = float(np.std(null_scores))
    z = (obs_corr - baseline) / std if std > 1e-6 else 0.0
    return BeatMotionSyncReport(
        correlation=round(obs_corr, 4),
        best_lag_seconds=round(best_lag / fps, 3),
        chance_baseline=round(baseline, 4),
        z_score=round(z, 2),
    )


def _to_rgb_small(frame: np.ndarray, side: int = 64) -> np.ndarray | None:
    arr = np.asarray(frame)
    if arr.size == 0 or arr.ndim not in (2, 3):
        return None
    if arr.dtype != np.uint8:
        if not np.all(np.isfinite(arr)):
            return None
        max_val = float(np.max(arr))
        scaled = arr * 255.0 if max_val <= 1.0 else arr
        arr = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB").resize((side, side), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float64) / 255.0


def _subject_roi(luma: np.ndarray) -> np.ndarray:
    """Central 60% crop isolating subject motion inside the frame."""
    h, w = luma.shape
    y0, y1 = int(round(h * 0.2)), int(round(h * 0.8))
    x0, x1 = int(round(w * 0.2)), int(round(w * 0.8))
    if y1 - y0 < 8 or x1 - x0 < 8:
        return luma
    return luma[y0:y1, x0:x1]


def _motion_metrics_for_vectors(
    vectors: Sequence[tuple[float, float]],
    *,
    min_active_speed: float = 0.008,
) -> tuple[float, float, int, float]:
    """Compute ``(reversal_rate, jerk_ratio, active_steps, mean_speed)`` on motion vectors."""
    active: list[tuple[float, float, float]] = []
    for dx, dy in vectors:
        spd = math.hypot(dx, dy)
        if spd >= min_active_speed:
            active.append((dx, dy, spd))
    if len(active) < 4:
        mean_spd = float(np.mean([s for _, _, s in active])) if active else 0.0
        return 0.0, 0.0, len(active), mean_spd

    reversals = 0
    acc_mags: list[float] = []
    pairs = len(active) - 1
    for idx in range(pairs):
        dx0, dy0, s0 = active[idx]
        dx1, dy1, s1 = active[idx + 1]
        cos_theta = (dx0 * dx1 + dy0 * dy1) / max(s0 * s1, 1e-12)
        if cos_theta < -0.5:
            reversals += 1
        acc_mags.append(math.hypot(dx1 - dx0, dy1 - dy0))
    mean_spd = float(np.mean([s for _, _, s in active]))
    jerk_ratio = float(np.mean(acc_mags)) / max(mean_spd, 1e-9)
    return reversals / pairs, jerk_ratio, len(active), mean_spd


def measure_motion_smoothness(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 24.0,
    reversal_max: float = 0.55,
    jerk_max: float = 1.65,
) -> MotionSmoothnessReport:
    """Detect high-frequency nervous jitter and aimless back-and-forth pacing inside a clip.

    Subsamples frames to ~10 Hz and estimates both global and subject-relative translation vectors
    via FFT phase correlation. Smooth unidirectional camera moves, walks, or gentle arcs have low
    reversal rates and low jerk ratios; erratic twitching or repetitive back-and-forth locomotion
    produces repeated velocity direction reversals (angle > 120 deg) and high acceleration jerk.
    """
    if (
        len(frames) < 8
        or not math.isfinite(fps)
        or fps <= 0.0
        or not math.isfinite(reversal_max)
        or not math.isfinite(jerk_max)
        or reversal_max <= 0.0
        or jerk_max <= 0.0
    ):
        return MotionSmoothnessReport(
            reversal_rate=0.0, jerk_ratio=0.0, active_steps=0, mean_speed=0.0, issues=[]
        )

    # Bound work to <= 60 sampled frames (~10 Hz on normal clips, O(1) on long stress clips).
    step = max(1, int(round(fps / 10.0)), len(frames) // 60)
    sampled = [frames[i] for i in range(0, len(frames), step)]
    if len(sampled) < 6:
        sampled = list(frames[:60])

    global_luma: list[np.ndarray] = []
    for f in sampled:
        arr = np.asarray(f)
        if arr.size == 0 or arr.ndim not in (2, 3):
            continue
        if arr.dtype != np.uint8:
            if not np.all(np.isfinite(arr)):
                continue
            max_val = float(np.max(arr))
            arr = np.clip(arr * 255.0 if max_val <= 1.0 else arr, 0.0, 255.0).astype(np.uint8)
        global_luma.append(_to_luma(arr, side=_FLOW_SIDE))
    if len(global_luma) < 6:
        return MotionSmoothnessReport(
            reversal_rate=0.0, jerk_ratio=0.0, active_steps=0, mean_speed=0.0, issues=[]
        )
    global_vecs: list[tuple[float, float]] = []
    subject_rel_vecs: list[tuple[float, float]] = []
    for a, b in zip(global_luma[:-1], global_luma[1:]):
        gdx, gdy, _ = estimate_frame_shift(a, b)
        sdx, sdy, _ = estimate_frame_shift(_subject_roi(a), _subject_roi(b))
        global_vecs.append((gdx, gdy))
        subject_rel_vecs.append((sdx - gdx, sdy - gdy))

    g_rev, g_jerk, g_steps, g_spd = _motion_metrics_for_vectors(global_vecs)
    s_rev, s_jerk, s_steps, s_spd = _motion_metrics_for_vectors(subject_rel_vecs)

    # Report whichever channel (global camera or subject-relative ROI) exhibits stronger jitter.
    if (s_rev, s_jerk) >= (g_rev, g_jerk) and s_steps >= 4:
        rev, jerk, steps, spd = s_rev, s_jerk, s_steps, s_spd
    else:
        rev, jerk, steps, spd = g_rev, g_jerk, g_steps, g_spd

    issues: list[str] = []
    extreme_rev = min(0.85, reversal_max + 0.20)
    if steps >= 4 and (
        (rev >= reversal_max and jerk >= jerk_max) or (steps >= 5 and rev >= extreme_rev)
    ):
        issues.append(
            f"erratic back-and-forth motion or nervous jitter "
            f"(direction reversals {rev:.0%}, jerk ratio {jerk:.2f})"
        )

    return MotionSmoothnessReport(
        reversal_rate=round(rev, 4),
        jerk_ratio=round(jerk, 4),
        active_steps=steps,
        mean_speed=round(spd, 5),
        issues=issues,
    )


def measure_color_exposure_drift(
    frames: Sequence[np.ndarray],
    *,
    luma_shift_max: float = 0.22,
    chroma_shift_max: float = 0.14,
    allow_darkening: bool = False,
    allow_brightening: bool = False,
    allow_chroma_shift: bool = False,
) -> ColorExposureDriftReport:
    """Detect severe unrequested mid-clip exposure crush/blowout or color-cast drift vs Frame 1."""
    if (
        len(frames) < 4
        or not math.isfinite(luma_shift_max)
        or not math.isfinite(chroma_shift_max)
        or luma_shift_max <= 0.0
        or chroma_shift_max <= 0.0
    ):
        return ColorExposureDriftReport(
            luma_drop=0.0, luma_spike=0.0, max_chroma_shift=0.0, issues=[]
        )

    step = max(1, len(frames) // 16)
    sampled = [frames[i] for i in range(0, len(frames), step)]
    if sampled[-1] is not frames[-1]:
        sampled.append(frames[-1])
    if len(sampled) < 3:
        return ColorExposureDriftReport(
            luma_drop=0.0, luma_spike=0.0, max_chroma_shift=0.0, issues=[]
        )

    lumas: list[float] = []
    rgs: list[float] = []
    bys: list[float] = []
    for frame in sampled:
        rgb = _to_rgb_small(frame, side=64)
        if rgb is None:
            continue
        r = float(np.mean(rgb[:, :, 0]))
        g = float(np.mean(rgb[:, :, 1]))
        b = float(np.mean(rgb[:, :, 2]))
        lumas.append(0.2126 * r + 0.7152 * g + 0.0722 * b)
        rgs.append(r - g)
        bys.append(b - 0.5 * (r + g))
    if len(lumas) < 3:
        return ColorExposureDriftReport(
            luma_drop=0.0, luma_spike=0.0, max_chroma_shift=0.0, issues=[]
        )

    base_luma = lumas[0]
    base_rg = rgs[0]
    base_by = bys[0]

    later_lumas = np.array(lumas[1:], dtype=np.float64)
    p10_luma = float(np.percentile(later_lumas, 10))
    p90_luma = float(np.percentile(later_lumas, 90))
    luma_drop = max(0.0, base_luma - p10_luma)
    luma_spike = max(0.0, p90_luma - base_luma)
    step_luma_jumps = np.abs(np.diff(np.array(lumas, dtype=np.float64)))
    max_step_jump = float(np.max(step_luma_jumps)) if step_luma_jumps.size else 0.0
    chroma_shifts = np.array(
        [math.hypot(rg - base_rg, by - base_by) for rg, by in zip(rgs[1:], bys[1:])],
        dtype=np.float64,
    )
    max_chroma_shift = float(np.percentile(chroma_shifts, 90))
    step_chroma_jumps = [
        math.hypot(rgs[i] - rgs[i - 1], bys[i] - bys[i - 1]) for i in range(1, len(rgs))
    ]
    max_chroma_step = float(max(step_chroma_jumps)) if step_chroma_jumps else 0.0

    issues: list[str] = []
    # Distinguish sudden exposure pops / crush-to-black / highlight blowouts from smooth natural
    # camera pans across varying room illumination. On low-key/night scenes (base_luma ~0.10-0.21),
    # an absolute 0.22 drop is unreachable even on a near-total crush to black, so also catch a
    # >=45% relative collapse into true near-black (p10_luma <= 0.06 with meaningful drop >= 0.09).
    relative_drop = (luma_drop / base_luma) if base_luma >= 0.08 else 0.0
    if not allow_darkening and (
        (luma_drop >= luma_shift_max and (p10_luma <= 0.14 or max_step_jump >= 0.14))
        or (base_luma >= 0.08 and p10_luma <= 0.06 and luma_drop >= 0.09 and relative_drop >= 0.45)
    ):
        issues.append(f"severe mid-clip exposure darkening vs Frame 1 (luma drop {luma_drop:.2f})")
    elif (
        not allow_brightening
        and luma_spike >= luma_shift_max
        and (p90_luma >= 0.88 or max_step_jump >= 0.14)
    ):
        issues.append(f"severe mid-clip exposure blowout vs Frame 1 (luma spike {luma_spike:.2f})")
    # Mirror the luma smooth-pan guard for chroma: allow gradual camera movement across warm/cool
    # practical lighting while still catching sudden color-cast pops or extreme global washes.
    if (
        not allow_chroma_shift
        and max_chroma_shift >= chroma_shift_max
        and (max_chroma_shift >= chroma_shift_max + 0.14 or max_chroma_step >= 0.10)
    ):
        issues.append(
            f"severe mid-clip color cast shift vs Frame 1 (chroma Δ {max_chroma_shift:.2f})"
        )

    return ColorExposureDriftReport(
        luma_drop=round(luma_drop, 4),
        luma_spike=round(luma_spike, 4),
        max_chroma_shift=round(max_chroma_shift, 4),
        issues=issues,
    )
