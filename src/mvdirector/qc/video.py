# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Quality gate for video clips: technical, temporal, lip-sync, identity and vision checks."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import logging
import math
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image

from mvdirector import media, plugins
from mvdirector import tuning as tuning_mod
from mvdirector.config import QCConfig, VideoConfig, VideoQCConfig
from mvdirector.errors import DependencyMissing, MediaToolError
from mvdirector.models import (
    DEFAULT_OPENING_SECONDS,
    MOUTH_HIDDEN_VIDEO_ROLES,
    AssetKind,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    QCReport,
    Shot,
    ShotType,
    VideoRole,
)
from mvdirector.planning.compiled import (
    CompiledAttempt,
    compile_shot_for_qc,
    shot_staging_hides_mouth,
)
from mvdirector.planning.prompts import has_stylized_proportions
from mvdirector.qc import continuity as continuity_mod
from mvdirector.qc import lipsync
from mvdirector.qc.common import (
    SALVAGE_BY_GRADE_CHECK,
    SALVAGE_MIN_SPEC_FRACTION,
    dimensions_check,
    identity_check,
    vision_checks,
    vision_identity_check,
)
from mvdirector.qc.faces import (
    Face,
    FaceAnalyzer,
    IdentityReference,
    InsightFaceAnalyzer,
    MediaPipeFaceAnalyzer,
    MediaPipeMouthTracker,
    MouthTracker,
    derive_mouth_box_from_face_bbox,
)
from mvdirector.qc.image import _characters_text, _has_nonhuman_face
from mvdirector.qc.remote import LocalQCBackends, RemoteLocalQCExecutor, RemoteVideoQCResult
from mvdirector.qc.scoring import aggregate, floor_passing_score, linear_score, skipped
from mvdirector.qc.tiebreaker import vision_kept_after_lipsync_failure
from mvdirector.qc.vision import VisionJudge

log = logging.getLogger(__name__)

_MOTION_SIDE = 64
_STATIC_DETAIL = "clip is almost static"
# Closed-mouth sanity guard for scored lip-sync faces: catches suspiciously high lip-sync
# scores when facial landmarks confirm the scored mouth stayed effectively closed/inactive
# across active vocals, while preserving soft/whisper, held-vowel, and stylized/non-human shots.
_LIPSYNC_CLOSED_MOUTH_STD_MAX = 0.008
_LIPSYNC_CLOSED_MOUTH_DELTA_MAX = 0.025
_LIPSYNC_CLOSED_MOUTH_P95_MAX = 0.045
_LIPSYNC_CLOSED_MOUTH_MIN_FRAMES = 6
_LIPSYNC_CLOSED_MOUTH_MIN_PRESENCE = 0.50
_LIPSYNC_BACKGROUND_FACE_SCALE = 0.60
# Minimal non-dictionary legacy fallbacks used ONLY when ShotSpec typed fields
# (lighting_change, expected_open_mouth, expected_oscillation) are unset or overridden by
# raw prompt_override prose.
_LEGACY_DARKENING_RE = re.compile(
    r"\b(?:fade(?:s|ing)?\s+(?:to\s+black|out)|blackout|darken(?:s|ing|ed)?|"
    r"lights?\s+dim\b|dims|dimming|goes?\s+dark|"
    r"(?:fade(?:s|ing)?|sink(?:s|ing)?|melt(?:s|ing)?|vanish(?:es|ing)?|"
    r"plung(?:e|es|ing)|fall(?:s|ing)?)\s+into\s+(?:darkness|shadows?|black))\b",
    re.IGNORECASE,
)
_LEGACY_BRIGHTENING_RE = re.compile(
    r"\b(?:fade(?:s|ing)?\s+in|brighten(?:s|ing|ed)?|flash(?:es|ing)?|"
    r"strobe(?:s|ing)?|lightning|flicker(?:s|ing)?)\b",
    re.IGNORECASE,
)
_LEGACY_OPEN_MOUTH_RE = re.compile(
    r"\b(?:laugh(?:s|ing)?|scream(?:s|ing)?|shout(?:s|ing)?|yell(?:s|ing)?|"
    r"gasp(?:s|ing)?|yawn(?:s|ing)?|open[\s-]+mouth)\b",
    re.IGNORECASE,
)
_LEGACY_OSCILLATION_RE = re.compile(
    r"\b(?:headbang(?:s|ing)?|pendulum|danc(?:e|es|ing)|choreograph\w*)\b",
    re.IGNORECASE,
)


def _spec_motion_is_current(shot: Shot, compiled: CompiledAttempt | None = None) -> bool:
    """True when ``shot.spec`` exists and motion prose was not overridden or replaced."""
    if shot.spec is None:
        return False
    if shot.raw_override is not None and shot.raw_override.bypass_structured_render:
        return False
    if compiled is not None and (compiled.user_owned or not compiled.motion_matches_spec):
        return False
    spec_motion = (shot.spec.motion_action or "").strip()
    override = (shot.video.prompt_override or "").strip()
    return not (override and override != spec_motion)


def _spec_still_is_current(shot: Shot, compiled: CompiledAttempt | None = None) -> bool:
    """True when ``shot.spec`` exists and still prose was not overridden or replaced."""
    if shot.spec is None:
        return False
    if shot.raw_override is not None and shot.raw_override.bypass_structured_render:
        return False
    if compiled is not None and (compiled.user_owned or not compiled.still_matches_spec):
        return False
    spec_still = (shot.spec.still_scene or "").strip()
    override = (shot.still.prompt_override or "").strip()
    return not (override and override != spec_still)


def _vision_skip_triggers(checks: list[CheckResult]) -> list[str]:
    """Hard-failed check names that let ``skip_vision_on_hard_fail`` short-circuit vision QC.

    A lip-sync failure does not count while a pre-escalation tie-breaker may still rescue the
    clip, so vision/identity QC has run before any rescue promotes it.
    """
    keep_vision = vision_kept_after_lipsync_failure()
    return [
        c.name
        for c in checks
        if c.status is CheckStatus.FAILED and c.hard and not (keep_vision and c.name == "lipsync")
    ]


_UPPER_FACE_SIDE = 32
_UPPER_FACE_DEFAULT_FLOOR = 0.0008


def _to_uint8_frame(raw: Any) -> np.ndarray | None:
    """Safely normalize an image-like frame to a 2D grayscale or 3D RGB uint8 numpy array."""
    try:
        arr = np.asarray(raw)
    except Exception:  # noqa: BLE001
        return None
    if arr.ndim == 3 and arr.shape[2] == 0:
        return None
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.ndim not in (2, 3) or arr.shape[0] < 8 or arr.shape[1] < 8:
        return None
    if arr.dtype == np.uint8:
        return arr
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        return None
    is_float = np.issubdtype(arr.dtype, np.floating)
    f_arr = np.nan_to_num(arr.astype(np.float64, copy=False), nan=0.0, posinf=255.0, neginf=0.0)
    if is_float and f_arr.size and float(np.max(f_arr)) <= 1.0 and float(np.min(f_arr)) >= 0.0:
        f_arr = f_arr * 255.0
    return np.clip(np.rint(f_arr), 0.0, 255.0).astype(np.uint8)


def _valid_face_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return None
    vals: list[float] = []
    for v in bbox:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None
        vals.append(float(v))
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    return (vals[0], vals[1], vals[2], vals[3])


def _cluster_upper_face_boxes(
    frames: list[np.ndarray],
    face_analyzer: FaceAnalyzer | None = None,
    *,
    framing: Framing | None = None,
) -> list[tuple[int, int, int, int]]:
    """Resolve one upper-face ``(x1, y1, x2, y2)`` crop per tracked face (or fallback band).

    Spacially clusters detections across sampled frames so multi-face duets never average
    bboxes across two different singers into empty background wall.
    """
    if not frames:
        return []
    first = _to_uint8_frame(frames[0])
    if first is None:
        return []
    h, w = first.shape[:2]

    if face_analyzer is not None:
        n = len(frames)
        sample_idxs = sorted({n // 4, n // 2, (3 * n) // 4}) if n >= 3 else [0]
        clusters: list[list[tuple[float, float, float, float]]] = []
        for idx in sample_idxs:
            sample_frame = _to_uint8_frame(frames[idx])
            if sample_frame is None:
                continue
            try:
                detected = face_analyzer.faces(sample_frame)
            except Exception:  # noqa: BLE001 - fall back to frame band cleanly
                detected = []
            for face in detected or ():
                box = _valid_face_bbox(getattr(face, "bbox", None))
                if box is None:
                    continue
                bx1, by1, bx2, by2 = box
                bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                bw, bh = bx2 - bx1, by2 - by1
                matched = False
                for cluster in clusters:
                    rx1, ry1, rx2, ry2 = cluster[0]
                    rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
                    rw, rh = rx2 - rx1, ry2 - ry1
                    if abs(bcx - rcx) <= 0.6 * max(bw, rw) and abs(bcy - rcy) <= 0.6 * max(bh, rh):
                        cluster.append(box)
                        matched = True
                        break
                if not matched:
                    clusters.append([box])

        # Order clusters largest-area first so multi-singer selection targets foreground singers.
        upper_boxes: list[tuple[float, tuple[int, int, int, int]]] = []
        for cluster in clusters:
            x1 = int(round(float(np.median([b[0] for b in cluster]))))
            y1 = int(round(float(np.median([b[1] for b in cluster]))))
            x2 = int(round(float(np.median([b[2] for b in cluster]))))
            y2 = int(round(float(np.median([b[3] for b in cluster]))))
            face_h = max(0, y2 - y1)
            # Upper 52% of the face bbox covers forehead, brows, eyes, and nose bridge while
            # explicitly excluding mouth/jaw movement in the lower half.
            uy2 = y1 + int(round(face_h * 0.52))
            cx1, cy1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
            cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, uy2))
            if (cx2 - cx1) >= 8 and (cy2 - cy1) >= 6:
                area = float((x2 - x1) * face_h)
                upper_boxes.append((area, (cx1, cy1, cx2, cy2)))
        if upper_boxes:
            upper_boxes.sort(key=lambda item: item[0], reverse=True)
            return [box for _, box in upper_boxes]

    # Generic OSS fallback when no face bbox is available: tight upper-head/eye band that stays
    # strictly above mouth height even on medium-close and medium framing.
    if framing in (Framing.MEDIUM_CLOSE, Framing.MEDIUM):
        fx1, fx2 = int(round(w * 0.22)), int(round(w * 0.78))
        fy1, fy2 = int(round(h * 0.08)), int(round(h * 0.30))
    else:
        fx1, fx2 = int(round(w * 0.20)), int(round(w * 0.80))
        fy1, fy2 = int(round(h * 0.10)), int(round(h * 0.34))
    if (fx2 - fx1) >= 8 and (fy2 - fy1) >= 6:
        return [(fx1, fy1, fx2, fy2)]
    return []


def _crop_episodic_motion(
    norm_frames: list[np.ndarray], box: tuple[int, int, int, int], *, fps: float
) -> float | None:
    """Measure episodic upper-face activity (blinks, brow lifts, phrasing head motion).

    Uses ``max(p85(1-frame diff), p75(~0.25s stride diff))`` so natural blinks and phrase-timed
    brow lifts (which occupy <50% of 41ms frame pairs) register clearly while completely frozen
    upper faces still score near ``0.0``.
    """
    x1, y1, x2, y2 = box
    crops: list[np.ndarray] = []
    for arr in norm_frames:
        if arr.shape[0] < y2 or arr.shape[1] < x2:
            return None
        sub = arr[y1:y2, x1:x2]
        crops.append(
            np.asarray(
                Image.fromarray(sub).convert("L").resize((_UPPER_FACE_SIDE, _UPPER_FACE_SIDE)),
                dtype=np.float64,
            )
        )
    if len(crops) < 2:
        return None
    diffs_1 = np.array([np.abs(b - a).mean() / 255.0 for a, b in zip(crops[:-1], crops[1:])])
    score = float(np.percentile(diffs_1, 85)) if diffs_1.size else 0.0
    safe_fps = fps if (math.isfinite(fps) and fps > 0.0) else 24.0
    stride = max(2, min(len(crops) - 1, int(round(0.25 * safe_fps))))
    if len(crops) > stride:
        diffs_s = np.array(
            [np.abs(b - a).mean() / 255.0 for a, b in zip(crops[:-stride], crops[stride:])]
        )
        if diffs_s.size:
            score = max(score, float(np.percentile(diffs_s, 75)))
    return score


def upper_face_motion_median(
    frames: list[np.ndarray],
    *,
    face_analyzer: FaceAnalyzer | None = None,
    framing: Framing | None = None,
    fps: float = 24.0,
    expected_singers: int = 1,
    max_candidate_faces: int | None = None,
) -> float | None:
    """Upper-face episodic motion score (0-1) across tracked foreground face eye/brow crops."""
    if len(frames) < 2:
        return None
    norm_frames: list[np.ndarray] = []
    for f in frames:
        nf = _to_uint8_frame(f)
        if nf is None:
            return None
        norm_frames.append(nf)
    boxes = _cluster_upper_face_boxes(norm_frames, face_analyzer=face_analyzer, framing=framing)
    if not boxes:
        return None
    scores = [
        s for box in boxes if (s := _crop_episodic_motion(norm_frames, box, fps=fps)) is not None
    ]
    if not scores:
        return None
    needed = max(1, int(expected_singers))
    if needed >= 2 and len(scores) >= needed:
        # Duet/ensemble singing: require all foreground singers to show living upper-face motion.
        return float(min(scores[:needed]))
    # Boxes are ordered largest-area first; restrict solo checks to the foreground subject pool
    # so a moving small background extra can never rescue a frozen foreground solo singer.
    pool_limit = max(1, int(max_candidate_faces)) if max_candidate_faces is not None else 1
    return float(max(scores[:pool_limit]))


_UPPER_FACE_VITALITY_CHECK_NAMES = frozenset(
    {
        "upper_face_vitality",
        "upper_face_motion",
        "brow_vitality",
        "eye_brow_vitality",
        "face_vitality",
        "vitality",
    }
)
_FROZEN_UPPER_FACE_FLAG_KEYS = ("advisory_alert", "upper_face_frozen", "frozen_upper_face")
_UPPER_FACE_FLOOR_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("upper_face_std", "upper_face_min_std"),
    ("upper_face_vitality", "upper_face_vitality_min"),
)
_BROW_FLOOR_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("brow_squint_std", "brow_squint_min_std"),
    ("brow_std", "brow_min_std"),
)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _below_metric_floor(
    metrics: dict[str, float], pairs: Sequence[tuple[str, str]]
) -> tuple[float, float] | None:
    for val_key, floor_key in pairs:
        val, floor = _finite_number(metrics.get(val_key)), _finite_number(metrics.get(floor_key))
        if val is not None and floor is not None and floor > 0.0 and val < floor:
            return val, floor
    return None


def _upper_face_vitality_block_reason(checks: Sequence[CheckResult]) -> str | None:
    """Return a concise block reason when any vitality check flags a frozen upper face."""
    external_blink_alive = any(
        c.name == "blink_rate"
        and c.status is CheckStatus.PASSED
        and (_finite_number(c.metrics.get("advisory_alert")) or 0.0) < 0.5
        and (_finite_number(c.metrics.get("blink_count")) or 0.0) >= 1.0
        for c in checks
    )
    for check in checks:
        if check.status is CheckStatus.SKIPPED:
            continue
        m = check.metrics
        if check.name in _UPPER_FACE_VITALITY_CHECK_NAMES:
            if check.status is CheckStatus.FAILED:
                return f"{check.name} failed"
            if any((_finite_number(m.get(k)) or 0.0) >= 0.5 for k in _FROZEN_UPPER_FACE_FLAG_KEYS):
                return f"{check.name} flagged frozen upper face"
            if low := _below_metric_floor(m, _UPPER_FACE_FLOOR_METRIC_PAIRS):
                return f"{check.name} below floor ({low[0]:.4f} < {low[1]:.4f})"
            blink_val, blink_floor = (
                _finite_number(m.get("eye_blink_std")),
                _finite_number(m.get("eye_blink_min_std")),
            )
            blink_alive = external_blink_alive or (
                blink_val is not None
                and blink_floor is not None
                and blink_floor > 0.0
                and blink_val >= blink_floor
            )
            if not blink_alive and (brow_low := _below_metric_floor(m, _BROW_FLOOR_METRIC_PAIRS)):
                return (
                    f"{check.name} brow motion below floor ({brow_low[0]:.4f} < {brow_low[1]:.4f})"
                )
        elif check.name == "blink_rate":
            flagged = check.status is CheckStatus.FAILED or (
                (_finite_number(m.get("advisory_alert")) or 0.0) >= 0.5
            )
            blink_count = _finite_number(m.get("blink_count"))
            unblinking = (blink_count is not None and blink_count <= 0.0) or (
                "unblinking" in (check.detail or "").lower()
            )
            if flagged and unblinking:
                return "blink_rate flagged unblinking stare"
        elif any(
            (_finite_number(m.get(k)) or 0.0) >= 0.5
            for k in ("upper_face_frozen", "frozen_upper_face")
        ):
            return f"{check.name} flagged frozen upper face"
    return None


def _waive_static_for_passing_lipsync(
    checks: list[CheckResult],
    *,
    upper_face_motion: float | None = None,
    min_upper_face_motion: float = _UPPER_FACE_DEFAULT_FLOOR,
) -> list[CheckResult]:
    """Accept a near-static singing clip when lip-sync passes AND the upper face is alive.

    In a lip-sync close-up the background may be locked, keeping whole-frame motion near
    ``static_max_motion``. However, waiving blindly on mouth-only lip-sync correlation lets
    "frozen statue / talking photograph" takes pass where only the jaw moves. We therefore refuse
    the waiver when:
    1. An active upper-face vitality plugin check failed or flagged a frozen upper face (including
       advisory alerts and separated brow/blink vitality checks), OR
    2. The generic OSS ``upper_face_motion`` measurement sits below ``min_upper_face_motion``.
    """
    sync = next((c for c in checks if c.name == "lipsync"), None)
    if sync is None or sync.status is not CheckStatus.PASSED:
        return checks
    vitality_reason = _upper_face_vitality_block_reason(checks)
    motion_val = _finite_number(upper_face_motion)
    floor_val = _finite_number(min_upper_face_motion)
    eff_floor = (
        floor_val if (floor_val is not None and floor_val >= 0.0) else _UPPER_FACE_DEFAULT_FLOOR
    )
    upper_frozen = motion_val is not None and motion_val < eff_floor
    waived: list[CheckResult] = []
    for check in checks:
        if (
            check.name == "temporal"
            and check.status is CheckStatus.FAILED
            and check.detail == _STATIC_DETAIL
        ):
            extra_metrics = dict(check.metrics)
            if motion_val is not None:
                extra_metrics["upper_face_motion"] = round(motion_val, 5)
                extra_metrics["upper_face_floor"] = round(eff_floor, 5)
            if vitality_reason is not None or upper_frozen:
                if vitality_reason is not None:
                    extra_metrics["vitality_blocked_waiver"] = 1.0
                if upper_frozen:
                    extra_metrics["upper_face_blocked_waiver"] = 1.0
                reason = (
                    vitality_reason
                    if vitality_reason is not None
                    else f"upper face remained frozen ({motion_val:.5f} < {eff_floor:.5f})"
                )
                waived.append(
                    check.model_copy(
                        update={
                            "detail": f"{_STATIC_DETAIL} ({reason}; lip-sync waiver withheld)",
                            "fix_hint": (
                                "Add natural eye focus, blinks, brow movement, breath, and "
                                "subtle head phrasing alongside lip-sync."
                            ),
                            "metrics": extra_metrics,
                        }
                    )
                )
                continue
            waived.append(
                CheckResult(
                    name="temporal",
                    status=CheckStatus.PASSED,
                    hard=False,
                    score=None,
                    detail=(
                        "near-static framing accepted: mouth lip-sync and upper-face motion passed"
                    ),
                    metrics={**extra_metrics, "static_waived": 1.0},
                )
            )
        else:
            waived.append(check)
    return waived


def frame_differences(frames: list[np.ndarray]) -> np.ndarray:
    """Mean absolute difference (0-1) between consecutive frames, on tiny grayscale copies."""
    small = [
        np.asarray(
            Image.fromarray(f).convert("L").resize((_MOTION_SIDE, _MOTION_SIDE)), dtype=np.float64
        )
        for f in frames
    ]
    if len(small) < 2:
        return np.zeros(0)
    return np.array([np.abs(b - a).mean() / 255.0 for a, b in zip(small[:-1], small[1:])])


_DISSOLVE_SIDE = 48
_DISSOLVE_TARGET_HZ = 12.0
_DISSOLVE_MAX_SAMPLED_FRAMES = 120
_DISSOLVE_WINDOW_SECONDS: tuple[float, ...] = (0.45, 0.90, 1.50)
_DISSOLVE_ZOOM_SCALES: tuple[float, ...] = (1.16, 1.35, 1.58, 1.85)
_DISSOLVE_LOG_EPS = 0.02


def _make_dissolve_border_mask(side: int) -> np.ndarray:
    mask = np.ones((side, side), dtype=bool)
    lo, hi = int(round(side * 0.22)), int(round(side * 0.78))
    mask[lo:hi, lo:hi] = False
    mask.setflags(write=False)
    return mask


_DISSOLVE_BORDER_MASK = _make_dissolve_border_mask(_DISSOLVE_SIDE)


@dataclasses.dataclass(frozen=True)
class MidClipDissolveReport:
    """Multi-frame windowed dissolve / soft scene-cut diagnostics for single-take clips."""

    detected: bool
    kind: str = ""
    start_seconds: float = 0.0
    end_seconds: float = 0.0
    struct_similarity: float = 1.0
    border_similarity: float = 1.0
    monotonicity: float = 0.0
    blend_residual: float = 1.0
    grad_dip_ratio: float = 1.0
    detail: str = ""


def _dissolve_border_mask(side: int = _DISSOLVE_SIDE) -> np.ndarray:
    if side == _DISSOLVE_SIDE:
        return _DISSOLVE_BORDER_MASK
    return _make_dissolve_border_mask(side)


def _linear_grad(luma: np.ndarray) -> np.ndarray:
    gx = np.diff(luma, axis=1, prepend=luma[:, :1])
    gy = np.diff(luma, axis=0, prepend=luma[:1, :])
    return np.hypot(gx, gy)


def _retinex_log_grad(luma: np.ndarray) -> np.ndarray:
    """Illumination-invariant reflectance edge magnitude ``|grad(log(L + eps))|``."""
    logged = np.log(np.maximum(luma, 0.0) + _DISSOLVE_LOG_EPS)
    gx = np.diff(logged, axis=1, prepend=logged[:, :1])
    gy = np.diff(logged, axis=0, prepend=logged[:1, :])
    return np.hypot(gx, gy)


def _normalized_corr(x: np.ndarray, y: np.ndarray) -> float:
    xf = x.ravel()
    yf = y.ravel()
    if xf.size < 16:
        return 0.0
    xm = xf - float(np.mean(xf))
    ym = yf - float(np.mean(yf))
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom < 1e-8:
        return 1.0 if float(np.mean(np.abs(xf - yf))) < 0.04 else 0.0
    return float(np.dot(xm, ym) / denom)


def _phase_shift_pixels(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """Integer ``(dx, dy)`` pixel translation between two 2D grids via FFT phase correlation."""
    h, w = a.shape
    dx_norm, dy_norm, _ = continuity_mod.estimate_frame_shift(a, b)
    return int(round(dx_norm * w)), int(round(dy_norm * h))


def _overlap_slices(length: int, shift: int) -> tuple[slice, slice]:
    if shift >= 0:
        return slice(0, length - shift), slice(shift, length)
    return slice(-shift, length), slice(0, length + shift)


def _shifted_overlap_ncc(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> float:
    h, w = a.shape
    if abs(dx) >= w // 2 or abs(dy) >= h // 2:
        return 0.0
    best = -1.0
    for sign in (1, -1):
        ay, by = _overlap_slices(h, sign * dy)
        ax, bx = _overlap_slices(w, sign * dx)
        score = _normalized_corr(a[ay, ax], b[by, bx])
        if score > best:
            best = score
    return best


def _zoom_crop_2d(arr: np.ndarray, scale: float) -> np.ndarray:
    """Center-crop ``arr`` by ``1 / scale`` and bilinear-resample back to ``arr.shape``."""
    h, w = arr.shape
    span_y = (h - 1.0) / scale
    span_x = (w - 1.0) / scale
    y0 = 0.5 * ((h - 1.0) - span_y)
    x0 = 0.5 * ((w - 1.0) - span_x)
    ys = np.linspace(y0, y0 + span_y, h)
    xs = np.linspace(x0, x0 + span_x, w)
    y_lo = np.floor(ys).astype(np.intp)
    x_lo = np.floor(xs).astype(np.intp)
    y_hi = np.minimum(y_lo + 1, h - 1)
    x_hi = np.minimum(x_lo + 1, w - 1)
    wy = (ys - y_lo)[:, None]
    wx = (xs - x_lo)[None, :]
    return (
        arr[y_lo[:, None], x_lo[None, :]] * (1.0 - wy) * (1.0 - wx)
        + arr[y_lo[:, None], x_hi[None, :]] * (1.0 - wy) * wx
        + arr[y_hi[:, None], x_lo[None, :]] * wy * (1.0 - wx)
        + arr[y_hi[:, None], x_hi[None, :]] * wy * wx
    )


def _motion_compensated_similarity(
    la: np.ndarray,
    ga: np.ndarray,
    lb: np.ndarray,
    gb: np.ndarray,
    *,
    early_struct_stop: float,
    early_border_stop: float,
) -> tuple[float, float]:
    """Return ``(struct_sim, border_sim)`` invariant to pans, zooms, and lighting changes."""
    border = _dissolve_border_mask(la.shape[0])
    best_border = max(
        _normalized_corr(la[border], lb[border]),
        _normalized_corr(ga[border], gb[border]),
    )
    best_struct = max(_normalized_corr(la, lb), _normalized_corr(ga, gb))
    if best_struct >= early_struct_stop or best_border >= early_border_stop:
        return best_struct, best_border

    dx, dy = _phase_shift_pixels(la, lb)
    if dx == 0 and dy == 0:
        dx, dy = _phase_shift_pixels(ga, gb)
    if dx != 0 or dy != 0:
        best_struct = max(
            best_struct,
            _shifted_overlap_ncc(la, lb, dx, dy),
            _shifted_overlap_ncc(ga, gb, dx, dy),
        )
        if best_struct >= early_struct_stop:
            return best_struct, best_border

    for scale in _DISSOLVE_ZOOM_SCALES:
        la_z = _zoom_crop_2d(la, scale)
        best_struct = max(
            best_struct,
            _normalized_corr(la_z, lb),
            _normalized_corr(_retinex_log_grad(la_z), gb),
        )
        if best_struct >= early_struct_stop:
            return best_struct, best_border
        lb_z = _zoom_crop_2d(lb, scale)
        best_struct = max(
            best_struct,
            _normalized_corr(la, lb_z),
            _normalized_corr(ga, _retinex_log_grad(lb_z)),
        )
        if best_struct >= early_struct_stop:
            return best_struct, best_border

    return best_struct, best_border


def detect_mid_clip_dissolve(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 24.0,
    struct_sim_max: float = 0.45,
) -> MidClipDissolveReport:
    """Detect gradual mid-clip dissolves, dips-to-black/white, or soft scene morphs.

    Evaluates multi-frame windows (~0.45s, 0.90s, 1.50s) using motion-compensated luminance and
    Retinex log-luminance gradient correlation so legitimate camera pans, tilts, zooms, lighting
    pulses, spotlight sweeps, and foreground performer motion are tolerated while genuine
    unintended mid-clip scene replacements on single-take clips are caught.
    """
    if (
        len(frames) < 8
        or isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not math.isfinite(fps)
        or fps <= 0.0
        or isinstance(struct_sim_max, bool)
        or not isinstance(struct_sim_max, (int, float))
        or not math.isfinite(struct_sim_max)
        or struct_sim_max <= 0.0
    ):
        return MidClipDissolveReport(detected=False)

    safe_fps = float(fps)
    sim_cap = min(1.0, float(struct_sim_max))
    border_cap = min(1.0, sim_cap + 0.10)
    revert_struct_min = min(1.0, sim_cap + 0.05)
    revert_border_min = min(1.0, sim_cap + 0.15)
    morph_struct_max = max(0.05, sim_cap - 0.10)

    step = max(
        1,
        int(round(safe_fps / _DISSOLVE_TARGET_HZ)),
        len(frames) // _DISSOLVE_MAX_SAMPLED_FRAMES,
    )
    sampled_indices: list[int] = []
    rgbs: list[np.ndarray] = []
    for idx in range(0, len(frames), step):
        norm = _to_uint8_frame(frames[idx])
        if norm is None:
            continue
        small = (
            np.asarray(
                Image.fromarray(norm)
                .convert("RGB")
                .resize((_DISSOLVE_SIDE, _DISSOLVE_SIDE), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            / 255.0
        )
        sampled_indices.append(idx)
        rgbs.append(small)

    n = len(rgbs)
    if n < 6:
        return MidClipDissolveReport(detected=False)

    eff_fps = safe_fps / float(step)
    lumas = [0.2126 * r[:, :, 0] + 0.7152 * r[:, :, 1] + 0.0722 * r[:, :, 2] for r in rgbs]
    log_grads = [_retinex_log_grad(luma) for luma in lumas]
    lin_grads = [_linear_grad(luma) for luma in lumas]
    luma_stds = [float(np.std(luma)) for luma in lumas]
    luma_means = [float(np.mean(luma)) for luma in lumas]
    lin_grad_means = [float(np.mean(grad)) for grad in lin_grads]

    step_mads = [float(np.mean(np.abs(lumas[k + 1] - lumas[k]))) for k in range(n - 1)]
    step_shifts = [_phase_shift_pixels(lumas[k], lumas[k + 1]) for k in range(n - 1)]
    step_aligned_nccs = [
        _shifted_overlap_ncc(lumas[k], lumas[k + 1], dx, dy)
        for k, (dx, dy) in enumerate(step_shifts)
    ]

    win_sizes = sorted(
        {
            max(4, min(n - 2, int(round(dur * eff_fps))))
            for dur in _DISSOLVE_WINDOW_SECONDS
            if int(round(dur * eff_fps)) < n
        }
    )
    if not win_sizes and n >= 6:
        win_sizes = [n - 2]

    best: MidClipDissolveReport | None = None
    best_score = -1.0
    for w in win_sizes:
        if w < 4 or w >= n:
            continue
        stride = max(1, w // 4)
        starts = list(range(0, n - w, stride))
        last_start = n - 1 - w
        if last_start >= 0 and (not starts or starts[-1] != last_start):
            starts.append(last_start)
        for i in starts:
            j = i + w
            if luma_stds[i] < 0.025 or luma_stds[j] < 0.025:
                continue
            ra, rb = rgbs[i], rgbs[j]
            ab_mad = float(np.mean(np.abs(rb - ra)))
            rel_mad = ab_mad / max(0.5 * (luma_stds[i] + luma_stds[j]), 0.04)
            if ab_mad < 0.045 or rel_mad < 0.55:
                continue

            # Require change spread across multiple frames (1-frame hard cuts are handled by
            # _temporal_checks and never carry interior blending frames).
            win_mads = step_mads[i:j]
            mad_sum = sum(win_mads)
            if mad_sum < 1e-6:
                continue
            max_step_frac = max(win_mads) / mad_sum
            step_floor = max(0.0015, 0.25 * (mad_sum / w))
            active_steps = sum(1 for m in win_mads if m >= step_floor)
            if max_step_frac >= 0.55 or active_steps < 3:
                continue

            # Reject sustained coherent camera pans/tilts where consecutive steps translate
            # steadily with high overlap correlation.
            win_shifts = step_shifts[i:j]
            shift_mags = [math.hypot(dx, dy) for dx, dy in win_shifts]
            nonzero_steps = sum(1 for mag in shift_mags if mag >= 0.5)
            path_len = sum(shift_mags)
            net_shift = math.hypot(
                sum(dx for dx, _ in win_shifts),
                sum(dy for _, dy in win_shifts),
            )
            dir_coherence = net_shift / (path_len + 1e-6)
            max_step_shift = max(shift_mags) if shift_mags else 0.0
            p15_step_ncc = float(np.percentile(step_aligned_nccs[i:j], 15))
            if (
                nonzero_steps >= max(3, int(round(0.45 * w)))
                and net_shift >= 4.0
                and dir_coherence >= 0.70
                and max_step_shift <= 0.45 * max(path_len, 1e-6)
                and p15_step_ncc >= 0.65
            ):
                continue

            la, ga = lumas[i], log_grads[i]
            lb, gb = lumas[j], log_grads[j]
            struct_sim, border_sim = _motion_compensated_similarity(
                la,
                ga,
                lb,
                gb,
                early_struct_stop=sim_cap,
                early_border_stop=border_cap,
            )
            if struct_sim >= sim_cap or border_sim >= border_cap:
                continue

            # Require sustained scene replacement: reject transient flashes/occlusions that return
            # to the pre-window scene later in the clip.
            tail_step = max(1, (n - j) // 4)
            reverted = False
            for tk in range(j + 1, n, tail_step):
                if luma_stds[tk] < 0.025:
                    continue
                t_struct, t_border = _motion_compensated_similarity(
                    la,
                    ga,
                    lumas[tk],
                    log_grads[tk],
                    early_struct_stop=revert_struct_min,
                    early_border_stop=revert_border_min,
                )
                if t_struct >= revert_struct_min or t_border >= revert_border_min:
                    reverted = True
                    break
            if reverted:
                continue

            mids_r = rgbs[i + 1 : j]
            prog = [0.0]
            for mr in mids_r:
                da = float(np.mean(np.abs(mr - ra)))
                db = float(np.mean(np.abs(mr - rb)))
                prog.append(da / (da + db + 1e-6))
            prog.append(1.0)
            prog_arr = np.asarray(prog, dtype=np.float64)
            if float(np.std(prog_arr)) > 1e-6:
                t_axis = np.arange(prog_arr.size, dtype=np.float64)
                raw_mono = float(np.corrcoef(t_axis, prog_arr)[0, 1])
                mono_r = raw_mono if math.isfinite(raw_mono) else 0.0
            else:
                mono_r = 0.0

            diff_ab = rb - ra
            ab_norm2 = float(np.sum(diff_ab * diff_ab))
            ab_norm = math.sqrt(max(ab_norm2, 1e-12))
            blend_resids: list[float] = []
            for mr in mids_r:
                alpha = float(np.clip(np.sum((mr - ra) * diff_ab) / max(ab_norm2, 1e-9), 0.0, 1.0))
                blend_resids.append(float(np.linalg.norm(mr - (ra + alpha * diff_ab)) / ab_norm))
            med_blend_resid = float(np.median(blend_resids))

            end_grad = 0.5 * (lin_grad_means[i] + lin_grad_means[j])
            min_mid_grad = min(lin_grad_means[i + 1 : j])
            grad_dip_ratio = min_mid_grad / max(end_grad, 1e-6)

            end_luma_min = min(luma_means[i], luma_means[j])
            end_luma_max = max(luma_means[i], luma_means[j])
            min_mid_luma = min(luma_means[i + 1 : j])
            max_mid_luma = max(luma_means[i + 1 : j])

            is_dip_black = (
                min_mid_luma <= 0.12
                and (
                    end_luma_min - min_mid_luma >= 0.12
                    or (end_luma_min >= 0.08 and min_mid_luma <= end_luma_min * 0.35)
                )
                and grad_dip_ratio <= 0.40
            )
            is_dip_white = (
                max_mid_luma >= 0.90
                and max_mid_luma - end_luma_max >= 0.12
                and grad_dip_ratio <= 0.40
            )
            is_crossfade = med_blend_resid <= 0.35 and mono_r >= 0.85
            is_morph = (
                mono_r >= 0.85
                and struct_sim <= morph_struct_max
                and border_sim <= sim_cap
                and grad_dip_ratio <= 0.88
            )
            if not (is_dip_black or is_dip_white or is_crossfade or is_morph):
                continue

            kind = (
                "dip-to-black soft cut"
                if is_dip_black
                else "dip-to-white soft cut"
                if is_dip_white
                else "crossfade dissolve"
                if is_crossfade
                else "gradual scene morph"
            )
            candidate_score = 1.0 - struct_sim
            if candidate_score > best_score:
                best_score = candidate_score
                start_s = round(sampled_indices[i] / safe_fps, 2)
                end_s = round(sampled_indices[j] / safe_fps, 2)
                best = MidClipDissolveReport(
                    detected=True,
                    kind=kind,
                    start_seconds=start_s,
                    end_seconds=end_s,
                    struct_similarity=round(struct_sim, 4),
                    border_similarity=round(border_sim, 4),
                    monotonicity=round(mono_r, 4),
                    blend_residual=round(med_blend_resid, 4),
                    grad_dip_ratio=round(grad_dip_ratio, 4),
                    detail=(
                        f"unintended mid-clip {kind} detected ({start_s:.2f}s-{end_s:.2f}s; "
                        f"struct sim {struct_sim:.2f}, mono {mono_r:.2f})"
                    ),
                )
    return best if best is not None else MidClipDissolveReport(detected=False)


def _temporal_thresholds(
    cfg: VideoQCConfig,
    *,
    genre: str | None = None,
    tempo_bpm: float | None = None,
    intensity: float = 0.5,
) -> tuple[float, float]:
    """Modulate ``(static_max_motion, flicker_bad)`` modestly for tempo, genre, and energy."""
    static_min = float(cfg.static_max_motion)
    flicker_max = float(cfg.flicker_bad)
    genre_key = (genre or "").strip().lower()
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
    is_slow_ballad = genre_key == "ballad" or (
        valid_bpm is not None and valid_bpm < 82.0 and intensity < 0.55
    )
    is_fast_kinetic = (
        genre_key in ("edm", "rock", "dance_pop")
        and intensity >= 0.70
        and (valid_bpm is None or valid_bpm >= 120.0)
    )
    if is_slow_ballad:
        static_min *= 0.70
        flicker_max *= 0.90
    elif is_fast_kinetic:
        flicker_max *= 1.15
    return static_min, flicker_max


def _maybe_salvage_grade_only_video_spec(
    checks: list[CheckResult],
    *,
    max_margin: float,
    weights: dict[str, float],
    pass_score: float,
) -> None:
    """Accept a take whose only failure is a grade-only ``vision_spec`` miss (exposure/WB).

    Runs in ``VideoQC.evaluate`` with every check in view, before the marginal soft pass (so a
    marginal grade-only miss is tagged and color-matched rather than soft-passed ungraded).
    Refuses when any other weighted check failed (lip-sync, temporal, color drift, identity,
    artifacts...), when the judge also reported a frame-1, direction-beat or structural defect,
    when vision was unverified, or when the score is more than ``max_margin`` (and more than
    40%) below the bar. The raw score is kept, and the salvage is committed only when the take
    then clears the overall pass score. A zero-weight ``salvage_by_grade`` check is appended so
    assembly color-matches the take.
    """
    spec_idx: int | None = None
    for idx, chk in enumerate(checks):
        if chk.name == "vision_spec":
            spec_idx = idx
            continue
        if chk.status is CheckStatus.FAILED:
            eff_weight = weights.get(chk.name, chk.weight)
            if chk.hard or (math.isfinite(eff_weight) and eff_weight > 0.0):
                return
    if spec_idx is None:
        return
    spec = checks[spec_idx]
    m = spec.metrics
    if (
        spec.status is not CheckStatus.FAILED
        or spec.score is None
        or not math.isfinite(spec.score)
        or m.get("grade_only_mismatch", 0.0) < 0.5
        or spec.present_in_frame1 is True
        or spec.repair_scope == "structural_regenerate"
        or bool(spec.defect_tags)
        or any(
            m.get(key, 0.0) >= 0.5
            for key in (
                "vision_unverified",
                "frame1_defect",
                "beats_missed",
                "beats_reversed",
                "structural_defect",
            )
        )
    ):
        return
    bar = float(m.get("spec_min", 0.0))
    if not math.isfinite(bar) or not math.isfinite(max_margin) or bar <= 0.0 or spec.score >= bar:
        return
    floor = max(bar - max(0.0, max_margin), bar * SALVAGE_MIN_SPEC_FRACTION)
    if spec.score + 1e-9 < floor:
        return
    metrics = dict(spec.metrics)
    metrics["salvage_by_grade"] = 1.0
    salvaged = spec.model_copy(
        update={
            "status": CheckStatus.PASSED,
            "detail": f"salvaged by grade: {spec.detail}".rstrip(": "),
            "metrics": metrics,
        }
    )
    marker = CheckResult(
        name=SALVAGE_BY_GRADE_CHECK,
        status=CheckStatus.PASSED,
        hard=False,
        weight=0.0,
        detail=f"exposure/white balance to be matched at assembly: {spec.detail}".rstrip(": "),
        metrics={"salvage_by_grade": 1.0},
    )
    candidate = list(checks)
    candidate[spec_idx] = salvaged
    candidate.append(marker)
    if aggregate([c.model_copy() for c in candidate], weights, pass_score).passed:
        checks[spec_idx] = salvaged
        checks.append(marker)


def _maybe_soften_marginal_video_spec(
    checks: list[CheckResult],
    *,
    effective_spec_min: float,
    effective_soft_min: float,
    weights: dict[str, float],
    pass_score: float,
) -> None:
    """Soft-pass a marginal video ``vision_spec`` miss when all other checks are healthy.

    Avoids burning another full video render when lip-sync, face tracking, temporal/motion
    checks, artifacts, and character identity all pass cleanly and the overall weighted score
    already clears ``pass_score``.
    """
    if effective_soft_min >= effective_spec_min:
        return
    spec_idx: int | None = None
    for idx, chk in enumerate(checks):
        if chk.name == "vision_spec":
            spec_idx = idx
            continue
        if chk.hard and chk.status is CheckStatus.FAILED:
            return
    if spec_idx is None:
        return
    spec = checks[spec_idx]
    if (
        not spec.hard
        or spec.status is not CheckStatus.FAILED
        or spec.score is None
        or not math.isfinite(spec.score)
        or spec.metrics.get("vision_unverified", 0.0) >= 0.5
        or spec.present_in_frame1 is True
        or spec.metrics.get("frame1_defect", 0.0) >= 0.5
        or spec.metrics.get("beats_missed", 0.0) >= 0.5
        or spec.metrics.get("beats_reversed", 0.0) >= 0.5
    ):
        return
    if spec.score < effective_soft_min or spec.score >= effective_spec_min:
        return
    softened_metrics = dict(spec.metrics)
    softened_metrics["soft_passed_marginal_spec"] = 1.0
    softened = spec.model_copy(
        update={
            "status": CheckStatus.PASSED,
            "hard": False,
            "metrics": softened_metrics,
        }
    )
    candidate_checks = list(checks)
    candidate_checks[spec_idx] = softened
    trial = aggregate([c.model_copy() for c in candidate_checks], weights, pass_score)
    if trial.passed:
        checks[spec_idx] = softened


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """True when ``fn`` accepts keyword argument ``name`` directly or via ``**kwargs``."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (
            p.name == name
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for p in params
    )


def _face_horizontal_label(center_x: float | None) -> str:
    if center_x is None or not math.isfinite(center_x):
        return ""
    return "left" if center_x < 0.38 else ("right" if center_x > 0.62 else "center")


def _valid_box4(value: Any) -> tuple[float, float, float, float] | None:
    if not (isinstance(value, tuple) and len(value) == 4):
        return None
    n0, n1, n2, n3 = (_finite_number(v) for v in value)
    if n0 is None or n1 is None or n2 is None or n3 is None or n2 <= 0.0 or n3 <= 0.0:
        return None
    return (n0, n1, n2, n3)


def _box_at(seq: Any, idx: int) -> tuple[float, float, float, float] | None:
    if isinstance(seq, Sequence) and 0 <= idx < len(seq):
        return _valid_box4(seq[idx])
    return None


def _is_stylized_or_nonhuman_singer(manifest: Manifest, shot: Shot) -> bool:
    """True when singing cast or visual style is non-human, masked, or stylized."""
    return _has_nonhuman_face(manifest, shot, singing_only=True) or has_stylized_proportions(
        manifest.visual_bible.style, _characters_text(manifest, shot, singing_only=True)
    )


class VideoQC:
    def __init__(
        self,
        qc: QCConfig,
        video: VideoConfig,
        face_analyzer: FaceAnalyzer | None,
        mouth_tracker: MouthTracker | None,
        vision: VisionJudge | None,
        lipsync_scorer: lipsync.LipSyncScorer | None = None,
        qc_check_plugins: Sequence[str] = (),
        *,
        opening_seconds: float = DEFAULT_OPENING_SECONDS,
        remote_local_qc: RemoteLocalQCExecutor | None = None,
        local_fallback: Callable[[], LocalQCBackends] | None = None,
    ) -> None:
        self._qc = qc
        self._cfg = qc.video
        self._video = video
        self._faces = face_analyzer
        self._mouth = mouth_tracker
        self._vision = vision
        self._lipsync_scorer = lipsync_scorer
        self._qc_check_plugins = tuple(dict.fromkeys(qc_check_plugins))
        self._opening_seconds = opening_seconds
        self._remote_local_qc = remote_local_qc
        self._local_fallback = local_fallback
        self._mouth_lock = threading.Lock()
        self._lazy_mouth: MouthTracker | None = None
        self._mouth_unavailable = False
        self._closed = False

    def close(self) -> None:
        """Release any lazily created mouth landmark backend owned by this VideoQC instance."""
        with self._mouth_lock:
            self._closed = True
            owned, self._lazy_mouth = self._lazy_mouth, None
        if owned is not None:
            closer = getattr(owned, "close", None)
            if callable(closer):
                with contextlib.suppress(Exception):
                    closer()

    def _resolve_mouth_tracker(self) -> MouthTracker | None:
        """Return the active MouthTracker, lazily loading a dedicated one if needed."""
        if self._mouth is not None:
            return self._mouth
        with self._mouth_lock:
            if self._lazy_mouth is not None:
                return self._lazy_mouth
            if self._closed or self._mouth_unavailable:
                return None
            if isinstance(self._faces, (MediaPipeFaceAnalyzer, InsightFaceAnalyzer)):
                try:
                    self._lazy_mouth = MediaPipeMouthTracker()
                except (DependencyMissing, OSError, RuntimeError, ValueError) as exc:
                    log.debug("Lazy face landmarker unavailable for video QC: %s", exc)
                    self._mouth_unavailable = True
                    return None
            return self._lazy_mouth

    def _ensure_local_backends(
        self, reference: IdentityReference | None
    ) -> IdentityReference | None:
        """Load in-process backends when a remote executor declined, so no check is skipped."""
        if self._local_fallback is None:
            return reference
        if self._faces is None and self._mouth is None and self._lipsync_scorer is None:
            backends = self._local_fallback()
            self._faces = backends.faces
            self._mouth = backends.mouth
            self._lipsync_scorer = backends.scorer
        binder = getattr(reference, "bind_analyzer", None)
        if callable(binder):
            binder(self._faces)
        return reference

    def _opening_margin(self, shot: Shot) -> float:
        margin = self._qc.opening_threshold_margin
        if margin > 0.0 and shot.is_opening_at(self._opening_seconds):
            return margin
        return 0.0

    def evaluate_local_checks(
        self,
        path: Path,
        shot: Shot,
        manifest: Manifest,
        audio_slice: Path,
        reference: IdentityReference | None,
        *,
        expected_size: tuple[int, int] | None = None,
        prev_tail_frames: list[np.ndarray] | None = None,
        beat_times: list[float] | None = None,
        preroll_seconds: float = 0.0,
        tempo_bpm: float | None = None,
        genre: str | None = None,
        margin: float | None = None,
        effective_pass: float | None = None,
        compiled: CompiledAttempt | None = None,
        outputs_audio: bool = False,
    ) -> RemoteVideoQCResult:
        """Run deterministic (non-vision) video QC checks and sample keyframes locally."""
        eff_compiled = compiled or compile_shot_for_qc(manifest, shot, kind=AssetKind.VIDEO)
        eff_margin = self._opening_margin(shot) if margin is None else margin
        eff_pass = (
            min(1.0, self._qc.pass_score + eff_margin) if effective_pass is None else effective_pass
        )
        preroll_s = (
            max(0.0, float(preroll_seconds))
            if (
                not isinstance(preroll_seconds, bool)
                and isinstance(preroll_seconds, (int, float))
                and math.isfinite(preroll_seconds)
                and shot.type is not ShotType.LIPSYNC
            )
            else 0.0
        )
        info = media.probe(path)
        technical = self._technical_checks(
            info, shot, expected_size=expected_size, preroll_seconds=preroll_s
        )
        if any(c.status is CheckStatus.FAILED for c in technical):
            # A broken file makes every later measurement meaningless.
            return RemoteVideoQCResult(checks=technical, early_technical_fail=True)

        frames = media.extract_frames(path, self._cfg.analysis_width)
        fps = info.fps or float(self._video.fps)
        if preroll_s > 0.0 and fps > 0.0:
            drop_n = int(round(preroll_s * fps))
            if 0 < drop_n < len(frames) - 1:
                frames = frames[drop_n:]
        expected_internal_cuts = (
            max(0, len(shot.internal_cuts) - 1)
            if (
                shot.allow_cuts
                and shot.internal_cuts
                and shot.type is not ShotType.LIPSYNC
                and not shot.singers
            )
            else 0
        )
        if genre is not None or tempo_bpm is not None:
            temporal_checks = (
                self._temporal_checks(
                    frames,
                    allow_cuts=shot.allow_cuts,
                    expected_internal_cuts=expected_internal_cuts,
                    genre=genre,
                    tempo_bpm=tempo_bpm,
                    intensity=shot.intensity,
                )
                if expected_internal_cuts > 0
                else self._temporal_checks(
                    frames,
                    allow_cuts=shot.allow_cuts,
                    genre=genre,
                    tempo_bpm=tempo_bpm,
                    intensity=shot.intensity,
                )
            )
        else:
            temporal_checks = (
                self._temporal_checks(
                    frames,
                    allow_cuts=shot.allow_cuts,
                    expected_internal_cuts=expected_internal_cuts,
                )
                if expected_internal_cuts > 0
                else self._temporal_checks(frames, allow_cuts=shot.allow_cuts)
            )
        checks = [*technical, *temporal_checks]
        if self._cfg.dissolve_detection_enabled and not shot.allow_cuts:
            dissolve_check = self._mid_clip_dissolve_check(frames, fps, allow_cuts=shot.allow_cuts)
            if dissolve_check is not None:
                checks.append(dissolve_check)
        if self._cfg.motion_jitter_enabled and not shot.allow_cuts:
            jitter_check = self._motion_smoothness_check(frames, fps, shot, compiled=eff_compiled)
            if jitter_check is not None:
                checks.append(jitter_check)
        if self._cfg.color_drift_enabled and not shot.allow_cuts:
            drift_check = self._color_exposure_drift_check(frames, shot, compiled=eff_compiled)
            if drift_check is not None:
                checks.append(drift_check)
        if prev_tail_frames:
            checks.append(self._join_continuity_check(prev_tail_frames, frames))
        if beat_times and len(beat_times) >= 2:
            checks.append(self._beat_motion_check(frames, fps, beat_times, tempo_bpm=tempo_bpm))
        lipsync_active = (
            shot.type is ShotType.LIPSYNC
            and shot.video_role not in MOUTH_HIDDEN_VIDEO_ROLES
            and not eff_compiled.mouth_hidden
            and not shot_staging_hides_mouth(shot)
        )
        if lipsync_active:
            checks += self._lipsync_checks(
                frames,
                fps,
                shot,
                manifest,
                audio_slice,
                pass_score=eff_pass,
                tempo_bpm=tempo_bpm,
                compiled=eff_compiled,
                clip_path=path,
                clip_has_audio=bool(getattr(info, "has_audio", False)),
                outputs_audio=outputs_audio,
                reference=reference,
            )
        elif self._cfg.mouth_leak_enabled and shot.lock_mouth and shot.type.shows_singer:
            leak_check = self._mouth_leak_check(frames, shot, compiled=eff_compiled)
            if leak_check is not None:
                checks.append(leak_check)
        checks += self._plugin_checks(frames, fps, shot, manifest, audio_slice)
        if lipsync_active:
            needs_static_waiver = any(
                c.name == "temporal"
                and c.status is CheckStatus.FAILED
                and c.detail == _STATIC_DETAIL
                for c in checks
            ) and any(c.name == "lipsync" and c.status is CheckStatus.PASSED for c in checks)
            if needs_static_waiver:
                static_floor, _ = _temporal_thresholds(
                    self._cfg, genre=genre, tempo_bpm=tempo_bpm, intensity=shot.intensity
                )
                vd = shot.vocal_dynamics
                eff_intensity = (
                    vd.intensity if vd is not None else max(0.0, min(1.0, float(shot.intensity)))
                )
                v_regime = vd.delivery_regime if vd is not None else "normal"
                if v_regime == "whisper" or (v_regime == "normal" and eff_intensity < 0.32):
                    static_floor *= 0.70
                eff_framing = eff_compiled.framing if eff_compiled is not None else shot.framing
                expected_singers = max(1, len(manifest.singing_characters(shot)))
                visible_faces = max(expected_singers, len(manifest.visible_characters(shot)))
                upper_motion = upper_face_motion_median(
                    frames,
                    face_analyzer=self._faces,
                    framing=eff_framing,
                    fps=fps,
                    expected_singers=expected_singers,
                    max_candidate_faces=visible_faces,
                )
                checks = _waive_static_for_passing_lipsync(
                    checks,
                    upper_face_motion=upper_motion,
                    min_upper_face_motion=static_floor,
                )

        pending_vlm_samples: list[tuple[np.ndarray, list[Face]]] | None = None
        if shot.type.shows_singer:
            if (
                self._faces is not None
                and reference is not None
                and self._qc.face_backend != "insightface"
                and self._qc.vision_identity
            ):
                samples = self._vision_identity_samples(frames)
                has_embeddings = any(f.embedding is not None for _, faces in samples for f in faces)
                if has_embeddings:
                    checks.append(
                        self._embedding_identity_check(frames, fps, reference, margin=eff_margin)
                    )
                else:
                    pending_vlm_samples = samples
            else:
                checks.append(
                    self._identity_check(
                        frames, fps, reference, margin=eff_margin, pass_score=eff_pass
                    )
                )

        hard_failures = _vision_skip_triggers(checks)
        sampled = (
            []
            if (self._qc.skip_vision_on_hard_fail and hard_failures)
            else self._sample(frames, self._cfg.vision_frames)
        )
        return RemoteVideoQCResult(
            checks=checks,
            vision_frames=sampled,
            pending_vlm_samples=pending_vlm_samples,
            early_technical_fail=False,
        )

    def evaluate(
        self,
        path: Path,
        shot: Shot,
        manifest: Manifest,
        audio_slice: Path,
        reference: IdentityReference | None,
        *,
        reference_image: Path | None = None,
        extra_references: list[tuple[str, Path]] | None = None,
        expected_size: tuple[int, int] | None = None,
        prev_tail_frames: list[np.ndarray] | None = None,
        beat_times: list[float] | None = None,
        preroll_seconds: float = 0.0,
        tempo_bpm: float | None = None,
        genre: str | None = None,
        supports_camera_motion: bool = True,
        compiled: CompiledAttempt | None = None,
        outputs_audio: bool = False,
    ) -> QCReport:
        eff_compiled = compiled or compile_shot_for_qc(
            manifest,
            shot,
            kind=AssetKind.VIDEO,
            supports_camera_motion=supports_camera_motion,
        )
        eff_supports_cam = supports_camera_motion and eff_compiled.supports_camera_motion
        margin = self._opening_margin(shot)
        effective_pass = min(1.0, self._qc.pass_score + margin)
        local_result: RemoteVideoQCResult | None = None
        if self._remote_local_qc is not None:
            extra_remote = (
                {"outputs_audio": outputs_audio}
                if _accepts_kwarg(self._remote_local_qc.evaluate_video_local, "outputs_audio")
                else {}
            )
            local_result = self._remote_local_qc.evaluate_video_local(
                path=path,
                shot=shot,
                manifest=manifest,
                audio_slice=audio_slice,
                reference_image=reference_image,
                reference_images=reference.paths if reference is not None else [],
                expected_size=expected_size,
                prev_tail_frames=prev_tail_frames,
                beat_times=beat_times,
                preroll_seconds=preroll_seconds,
                tempo_bpm=tempo_bpm,
                genre=genre,
                margin=margin,
                effective_pass=effective_pass,
                # The remote side cannot see the caller's keep-vision scope: send it a config
                # that still samples vision frames, and decide the skip here.
                qc_config=(
                    self._qc.model_copy(update={"skip_vision_on_hard_fail": False})
                    if vision_kept_after_lipsync_failure()
                    else self._qc
                ),
                video_config=self._video,
                qc_check_plugins=self._qc_check_plugins,
                compiled=eff_compiled,
                **extra_remote,
            )
        if local_result is None:
            reference = self._ensure_local_backends(reference)
            local_result = self.evaluate_local_checks(
                path,
                shot,
                manifest,
                audio_slice,
                reference,
                expected_size=expected_size,
                prev_tail_frames=prev_tail_frames,
                beat_times=beat_times,
                preroll_seconds=preroll_seconds,
                tempo_bpm=tempo_bpm,
                genre=genre,
                margin=margin,
                effective_pass=effective_pass,
                compiled=eff_compiled,
                outputs_audio=outputs_audio,
            )
        checks = list(local_result.checks)
        if local_result.early_technical_fail:
            return aggregate(checks, self._qc.weights, effective_pass)
        pending_vlm_samples = local_result.pending_vlm_samples

        hard_failures = _vision_skip_triggers(checks)
        if self._qc.skip_vision_on_hard_fail and hard_failures:
            reason = f"skipped vision QC after hard failure in: {', '.join(hard_failures)}"
            if pending_vlm_samples is not None:
                checks.append(skipped("identity", reason))
            checks.append(skipped("vision_fast_failed", reason))
            return aggregate(checks, self._qc.weights, effective_pass)

        if pending_vlm_samples is not None and reference is not None:
            eff_vi_min = min(1.0, self._cfg.vision_identity_hard_min + margin)
            checks.append(
                vision_identity_check(
                    self._vision,
                    pending_vlm_samples,
                    reference,
                    min_face_px=self._cfg.vision_identity_min_face_px,
                    hard_min=eff_vi_min,
                    good=max(self._cfg.vision_identity_good, eff_vi_min),
                    pass_score=effective_pass,
                )
            )
            hard_failures = _vision_skip_triggers(checks)
            if self._qc.skip_vision_on_hard_fail and hard_failures:
                checks.append(
                    skipped(
                        "vision_fast_failed",
                        f"skipped vision QC after hard failure in: {', '.join(hard_failures)}",
                    )
                )
                return aggregate(checks, self._qc.weights, effective_pass)

        eff_spec_min = min(1.0, self._cfg.vision_spec_hard_min + margin)
        checks += vision_checks(
            self._vision,
            local_result.vision_frames,
            shot,
            manifest,
            AssetKind.VIDEO,
            min(1.0, self._cfg.vision_hard_min + margin),
            min(1.0, self._cfg.vision_character_hard_min + margin),
            reference_image,
            extra_references=extra_references,
            spec_hard_min=eff_spec_min,
            supports_camera_motion=eff_supports_cam,
            compiled=eff_compiled,
            transient_retries=self._qc.vision_transient_retries,
            prop_drift_hard=self._qc.prop_drift_hard,
            mirror_hard=self._qc.mirror_qc_hard,
            trademark_hard=self._qc.trademark_bleed_hard,
            salvage_by_grade=self._qc.salvage_by_grade,
        )
        if self._qc.salvage_by_grade:
            _maybe_salvage_grade_only_video_spec(
                checks,
                max_margin=self._qc.grade_salvage_max_margin,
                weights=self._qc.weights,
                pass_score=effective_pass,
            )
        _maybe_soften_marginal_video_spec(
            checks,
            effective_spec_min=eff_spec_min,
            effective_soft_min=min(eff_spec_min, self._cfg.vision_spec_soft_pass_min + margin),
            weights=self._qc.weights,
            pass_score=effective_pass,
        )
        return aggregate(checks, self._qc.weights, effective_pass)

    def _plugin_checks(
        self,
        frames: list[np.ndarray],
        fps: float,
        shot: Shot,
        manifest: Manifest,
        audio_slice: Path,
    ) -> list[CheckResult]:
        if not self._qc_check_plugins:
            return []
        fail_hard = self._qc.on_missing_dependency == "fail"
        results: list[CheckResult] = []
        for name in self._qc_check_plugins:
            try:
                fn = plugins.load_plugin(plugins.QC_CHECKS_GROUP, name)
                out = fn(list(frames), fps, shot, manifest, audio_slice)
                if not isinstance(out, list) or not all(isinstance(c, CheckResult) for c in out):
                    raise TypeError(f"plugin {name!r} must return list[CheckResult]")
                sanitized: list[CheckResult] = []
                for check in out:
                    updates: dict[str, float] = {}
                    if check.score is not None:
                        if not math.isfinite(check.score):
                            raise ValueError(
                                f"plugin {name!r} returned non-finite score for {check.name!r}"
                            )
                        clamped_score = min(1.0, max(0.0, float(check.score)))
                        if clamped_score != check.score:
                            updates["score"] = clamped_score
                    if not math.isfinite(check.weight):
                        raise ValueError(
                            f"plugin {name!r} returned non-finite weight for {check.name!r}"
                        )
                    if check.weight < 0.0:
                        updates["weight"] = 0.0
                    for metric_key, metric_val in check.metrics.items():
                        if (
                            isinstance(metric_val, bool)
                            or not isinstance(metric_val, (int, float))
                            or not math.isfinite(float(metric_val))
                        ):
                            raise ValueError(
                                f"plugin {name!r} returned invalid metric {metric_key!r} "
                                f"for {check.name!r}"
                            )
                    sanitized.append(check.model_copy(update=updates) if updates else check)
                results.extend(sanitized)
            except Exception as exc:  # noqa: BLE001
                log.warning("QC plugin %r failed on %s: %s", name, shot.id, exc)
                if fail_hard:
                    results.append(
                        CheckResult(
                            name=name,
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.0,
                            detail=f"plugin error: {exc}",
                        )
                    )
                else:
                    results.append(skipped(name, f"plugin error: {exc}"))
        return results

    def _mid_clip_dissolve_check(
        self,
        frames: list[np.ndarray],
        fps: float,
        *,
        allow_cuts: bool = False,
    ) -> CheckResult | None:
        """Detect gradual unintended mid-clip dissolves or soft cuts on single-take clips."""
        if allow_cuts:
            return None
        report = detect_mid_clip_dissolve(
            frames,
            fps=fps,
            struct_sim_max=self._cfg.dissolve_struct_sim_max,
        )
        metrics: dict[str, float] = {
            "dissolve_detected": 1.0 if report.detected else 0.0,
            "dissolve_struct_similarity": report.struct_similarity,
            "dissolve_border_similarity": report.border_similarity,
            "dissolve_monotonicity": report.monotonicity,
            "dissolve_blend_residual": report.blend_residual,
            "dissolve_grad_dip_ratio": report.grad_dip_ratio,
        }
        if report.detected:
            metrics["dissolve_start_seconds"] = report.start_seconds
            metrics["dissolve_end_seconds"] = report.end_seconds
        return CheckResult(
            name="temporal_dissolve",
            status=CheckStatus.FAILED if report.detected else CheckStatus.PASSED,
            score=0.0 if report.detected else None,
            weight=0.0,
            hard=report.detected,
            detail=report.detail,
            fix_hint=(
                "Keep one continuous unbroken take in a single location with no dissolves, "
                "crossfades, fade-through-black transitions, or mid-clip scene morphs."
                if report.detected
                else None
            ),
            metrics=metrics,
        )

    def _motion_smoothness_check(
        self,
        frames: list[np.ndarray],
        fps: float,
        shot: Shot,
        *,
        compiled: CompiledAttempt | None = None,
    ) -> CheckResult | None:
        """Flag nervous twitching, erratic jitter, or aimless back-and-forth pacing loops."""
        if shot.video_role is VideoRole.DANCE_SEQUENCE:
            return None
        if (
            shot.spec is not None
            and shot.spec.expected_oscillation is not None
            and _spec_motion_is_current(shot, compiled)
            and _spec_still_is_current(shot, compiled)
        ):
            if shot.spec.expected_oscillation:
                return None
        else:
            prompt_text = " ".join(
                part
                for part in (
                    (compiled.motion_action if compiled is not None else "")
                    or shot.video.prompt_override
                    or shot.motion_prompt,
                    (compiled.still_scene if compiled is not None else "")
                    or shot.still.prompt_override
                    or shot.still_prompt,
                )
                if part
            )
            if _LEGACY_OSCILLATION_RE.search(prompt_text):
                return None
        report = continuity_mod.measure_motion_smoothness(
            frames,
            fps=fps,
            reversal_max=self._cfg.motion_reversal_hard_max,
            jerk_max=self._cfg.motion_jerk_hard_max,
        )
        return CheckResult(
            name="motion_smoothness",
            status=CheckStatus.PASSED if report.smooth else CheckStatus.FAILED,
            score=None if report.smooth else 0.0,
            weight=0.0,
            hard=not report.smooth,
            detail="; ".join(report.issues),
            fix_hint=(
                "Use one single steady, grounded physical movement in a consistent direction "
                "with smooth natural pacing and a stable camera."
                if report.issues
                else None
            ),
            metrics={
                "motion_reversal_rate": report.reversal_rate,
                "motion_jerk_ratio": report.jerk_ratio,
                "motion_active_steps": float(report.active_steps),
                "motion_mean_speed": report.mean_speed,
            },
        )

    def _color_exposure_drift_check(
        self,
        frames: list[np.ndarray],
        shot: Shot,
        *,
        compiled: CompiledAttempt | None = None,
    ) -> CheckResult | None:
        """Flag unrequested mid-clip crush-to-black, exposure blowout, or severe color shift."""
        if (
            shot.spec is not None
            and shot.spec.lighting_change is not None
            and _spec_motion_is_current(shot, compiled)
        ):
            lc = shot.spec.lighting_change
            intentional_darkening = lc in ("darken", "moving_source")
            intentional_brightening = lc in ("brighten", "strobe", "moving_source")
        else:
            # Legacy fallback: evaluate motion text only so static still terms never waive clip QC.
            motion_text = (
                (compiled.motion_action if compiled is not None else "")
                or shot.video.prompt_override
                or shot.motion_prompt
                or ""
            )
            intentional_darkening = bool(_LEGACY_DARKENING_RE.search(motion_text))
            intentional_brightening = bool(_LEGACY_BRIGHTENING_RE.search(motion_text))
        report = continuity_mod.measure_color_exposure_drift(
            frames,
            luma_shift_max=self._cfg.color_drift_luma_max,
            chroma_shift_max=self._cfg.color_drift_chroma_max,
            allow_darkening=intentional_darkening,
            allow_brightening=intentional_brightening,
            # Large lighting changes legitimately move the color balance with them.
            allow_chroma_shift=intentional_darkening or intentional_brightening,
        )
        return CheckResult(
            name="color_exposure_drift",
            status=CheckStatus.PASSED if report.stable else CheckStatus.FAILED,
            score=None if report.stable else 0.0,
            weight=0.0,
            hard=not report.stable,
            detail="; ".join(report.issues),
            fix_hint=(
                "Preserve the exact exposure, brightness, and color grade of Frame 1 steadily "
                "across every frame of the clip."
                if report.issues
                else None
            ),
            metrics={
                "luma_drop": report.luma_drop,
                "luma_spike": report.luma_spike,
                "max_chroma_shift": report.max_chroma_shift,
            },
        )

    def _mouth_leak_check(
        self,
        frames: list[np.ndarray],
        shot: Shot,
        *,
        compiled: CompiledAttempt | None = None,
    ) -> CheckResult | None:
        """Detect unwanted jaw-drop or talking mouth movement on silent ``lock_mouth`` shots."""
        eff_framing = compiled.framing if compiled is not None else shot.framing
        if self._mouth is None or eff_framing not in self._cfg.lipsync_framings:
            return None
        raw_still = (
            (compiled.still_scene if compiled is not None else "")
            or shot.still.prompt_override
            or shot.still_prompt
        )
        raw_motion = (
            (compiled.motion_action if compiled is not None else "")
            or shot.video.prompt_override
            or shot.motion_prompt
        )
        mouth_visually_hidden = (
            compiled.is_rear
            or compiled.is_silhouette
            or compiled.is_hands_detail
            or compiled.is_face_obscured
            if compiled is not None
            else False
        )
        if mouth_visually_hidden:
            return None
        if (
            shot.spec is not None
            and shot.spec.expected_open_mouth is not None
            and _spec_still_is_current(shot, compiled)
            and _spec_motion_is_current(shot, compiled)
        ):
            if shot.spec.expected_open_mouth:
                return None
        else:
            from mvdirector.models import current_motion_facts

            facts = current_motion_facts(
                shot.spec,
                still_scene=(raw_still or "").strip(),
                motion_action=(raw_motion or "").strip(),
            )
            if facts is not None and facts.speaks is True:
                return None
            if _LEGACY_OPEN_MOUTH_RE.search(f"{raw_still} {raw_motion}"):
                return None
        if len(frames) < 6:
            return None
        series = self._mouth.track(frames)
        if series.size < 6:
            return None
        valid = series[np.isfinite(series)]
        presence = float(valid.size) / float(series.size)
        if presence < 0.50 or valid.size < 6:
            return None
        base_open = float(np.median(valid[: min(3, valid.size)]))
        # Compute dispersion over a bounded ~1-second sliding window (24 frames at 24fps)
        # so 4-6s clips do not dilute 0.25-0.35s talking bursts via 1/sqrt(N) averaging.
        win = min(valid.size, 24)
        if valid.size <= win:
            open_std = float(np.std(valid))
        else:
            windows = np.lib.stride_tricks.sliding_window_view(valid, win)
            open_std = float(np.max(np.std(windows, axis=1)))
        open_threshold = base_open + self._cfg.mouth_leak_delta_max
        severe_threshold = base_open + (self._cfg.mouth_leak_delta_max * 1.5)
        open_frames = int(np.sum(valid >= open_threshold))
        severe_open_frames = int(np.sum(valid >= severe_threshold))
        # Require sustained mouth opening across multiple frames (3 on short clips, capped at 6
        # frames = ~0.25s on 97-145 frame 24fps clips) so a brief 1-2 frame natural breath or
        # micro-smile passes while real sub-second silent-shot talking leaks still hard-fail.
        min_sustained_frames = min(6, max(3, int(math.ceil(valid.size * 0.06))))
        sustained_open = open_frames >= min_sustained_frames or severe_open_frames >= 3
        # Also catch a jaw that opens past threshold early and stays held open across most
        # of the clip (where per-window std collapses to ~0 once held steady).
        sustained_held_open = open_frames >= max(min_sustained_frames, valid.size // 2)
        # Measure peak opening at the sustained-frame order statistic rather than a fixed
        # 95th percentile so 6-second (145-frame) clips do not dilute 0.25-0.35s talking bursts.
        peak_k = 3 if severe_open_frames >= 3 else min_sustained_frames
        peak_open = float(np.sort(valid)[-min(peak_k, valid.size)])
        open_delta = max(0.0, peak_open - base_open)
        leaked = (
            open_delta >= self._cfg.mouth_leak_delta_max
            and (open_std >= self._cfg.mouth_leak_std_max or sustained_held_open)
            and sustained_open
        )
        return CheckResult(
            name="mouth_leak",
            status=CheckStatus.FAILED if leaked else CheckStatus.PASSED,
            score=0.0 if leaked else None,
            weight=0.0,
            hard=leaked,
            detail=(
                f"unwanted mouth opening detected on non-singing shot "
                f"(delta {open_delta:.3f}, std {open_std:.3f}, {open_frames}/{valid.size} frames)"
                if leaked
                else ""
            ),
            fix_hint=(
                "Keep the performer's lips gently closed and relaxed throughout the shot."
                if leaked
                else None
            ),
            metrics={
                "mouth_open_delta": round(open_delta, 4),
                "mouth_open_std": round(open_std, 4),
                "mouth_open_frames": float(open_frames),
                "mouth_face_presence": round(presence, 4),
            },
        )

    @staticmethod
    def _join_continuity_check(
        prev_tail_frames: list[np.ndarray], frames: list[np.ndarray]
    ) -> CheckResult:
        """Advisory camera-motion continuity audit across a CONTINUE shot join."""
        report = continuity_mod.measure_join_continuity(prev_tail_frames, frames[:4])
        return CheckResult(
            name="join_continuity",
            status=CheckStatus.PASSED if report.smooth else CheckStatus.FAILED,
            score=None,
            weight=0.0,
            hard=False,
            detail="; ".join(report.issues),
            fix_hint=(
                "Avoid sudden camera velocity lurches or stalled first frames at the handoff seam."
                if report.issues
                else None
            ),
            metrics={
                "velocity_jump": report.velocity_jump,
                "speed_dip_ratio": report.speed_dip_ratio,
                "duplicate_boundary_frame": 1.0 if report.duplicate_boundary_frame else 0.0,
            },
        )

    @staticmethod
    def _beat_motion_check(
        frames: list[np.ndarray],
        fps: float,
        beat_times: list[float],
        *,
        tempo_bpm: float | None = None,
    ) -> CheckResult:
        """Advisory beat-to-visual-motion cross-correlation telemetry."""
        report = continuity_mod.measure_beat_motion_sync(
            frames, fps, beat_times, tempo_bpm=tempo_bpm, permutations=40
        )
        return CheckResult(
            name="beat_motion",
            status=CheckStatus.PASSED,
            score=None,
            weight=0.0,
            hard=False,
            metrics={
                "beat_correlation": report.correlation,
                "best_lag_seconds": report.best_lag_seconds,
                "chance_baseline": report.chance_baseline,
                "z_score": report.z_score,
            },
        )

    # ---------------------------------------------------------------- checks

    def _technical_checks(
        self,
        info: media.MediaInfo,
        shot: Shot,
        expected_size: tuple[int, int] | None = None,
        *,
        preroll_seconds: float = 0.0,
    ) -> list[CheckResult]:
        if info.width is None or info.height is None or info.width <= 0 or info.height <= 0:
            return [
                CheckResult(
                    name="dimensions",
                    status=CheckStatus.FAILED,
                    hard=True,
                    detail="file has no valid video stream",
                )
            ]
        needed = shot.audio_slice.head_handle + max(0.0, preroll_seconds) + shot.duration
        long_enough = info.duration >= needed - self._cfg.duration_tolerance
        target_w, target_h = expected_size or (self._video.width, self._video.height)
        return [
            dimensions_check(
                info.width,
                info.height,
                target_w,
                target_h,
                self._cfg.aspect_tolerance,
                self._cfg.min_resolution_scale,
            ),
            CheckResult(
                name="duration",
                status=CheckStatus.PASSED if long_enough else CheckStatus.FAILED,
                hard=True,
                detail=""
                if long_enough
                else f"clip is {info.duration:.2f}s, shot needs {needed:.2f}s",
                metrics={"duration": round(info.duration, 3)},
            ),
        ]

    def _temporal_checks(
        self,
        frames: list[np.ndarray],
        *,
        allow_cuts: bool = False,
        expected_internal_cuts: int = 0,
        genre: str | None = None,
        tempo_bpm: float | None = None,
        intensity: float = 0.5,
    ) -> list[CheckResult]:
        differences = frame_differences(frames)
        if differences.size == 0:
            return [skipped("temporal", "clip has a single frame")]
        static_max_motion, flicker_bad = _temporal_thresholds(
            self._cfg, genre=genre, tempo_bpm=tempo_bpm, intensity=intensity
        )
        median, peak = float(np.median(differences)), float(differences.max())
        cut_mask = differences > self._cfg.jump_cut_threshold
        cut_count = int(np.sum(cut_mask))
        non_cut = differences[~cut_mask]
        flicker = float(np.percentile(non_cut if non_cut.size else differences, 95))
        flicker_excess = max(0.0, flicker - median)
        metrics: dict[str, float] = {
            "median_motion": round(median, 5),
            "peak_motion": round(peak, 4),
            "p95_motion": round(flicker, 4),
            "flicker_excess": round(flicker_excess, 4),
        }
        if allow_cuts:
            metrics["cut_count"] = float(cut_count)
            if expected_internal_cuts > 0:
                metrics["expected_internal_cuts"] = float(expected_internal_cuts)
        density_cap = max(3, differences.size // 4)
        max_montage_cuts = (
            min(density_cap, max(3, expected_internal_cuts + 2))
            if expected_internal_cuts > 0
            else density_cap
        )
        if cut_count > 0 and (not allow_cuts or cut_count > max_montage_cuts or not non_cut.size):
            detail = (
                f"too many abrupt scene changes ({cut_count}); looks like flicker or strobe"
                if allow_cuts
                else "clip contains an abrupt scene change"
            )
            hint = (
                "Limit cuts to a few deliberate angle changes per clip."
                if allow_cuts
                else "Describe one continuous take in a single location, with no cuts."
            )
            return [
                CheckResult(
                    name="temporal",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.0,
                    detail=detail,
                    metrics=metrics,
                    fix_hint=hint,
                )
            ]
        unstable = flicker > flicker_bad
        if unstable:
            return [
                CheckResult(
                    name="temporal",
                    status=CheckStatus.FAILED,
                    score=0.0,
                    detail="heavy flicker or erratic motion",
                    fix_hint="Ask for smooth, stable motion and a steady camera.",
                    metrics=metrics,
                )
            ]
        if median < static_max_motion:
            return [
                CheckResult(
                    name="temporal",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.0,
                    detail=_STATIC_DETAIL,
                    metrics=metrics,
                    fix_hint="Describe clear, continuous motion of the singer and the camera.",
                )
            ]
        # Measure erratic spikes above steady continuous motion (p95 - median) so smooth camera
        # moves or steady environmental motion (water, embers, snow) are not penalized as flicker,
        # while raw p95 > flicker_bad is already rejected above.
        score = linear_score(flicker_excess, flicker_bad, self._cfg.flicker_good)
        detail = f"multi-cut montage ({cut_count} cut(s))" if allow_cuts and cut_count else ""
        return [
            CheckResult(
                name="temporal",
                status=CheckStatus.PASSED,
                score=score,
                detail=detail,
                metrics=metrics,
            )
        ]

    def _measure_clip_audio_xcorr(
        self,
        clip_path: Path | None,
        clip_has_audio: bool,
        ref_mono: np.ndarray,
        sample_rate: int,
        max_lag_seconds: float,
    ) -> lipsync.AudioXcorrMeasurement | None:
        """Cross-correlate a clip's embedded audio stream against the reference vocal slice."""
        if (
            clip_path is None
            or not clip_has_audio
            or sample_rate <= 0
            or not math.isfinite(max_lag_seconds)
            or max_lag_seconds <= 0.0
        ):
            return None
        work_sr = sample_rate if 8000 <= sample_rate <= 48000 else 16000
        ref_work = np.asarray(ref_mono, dtype=np.float64)
        if work_sr != sample_rate:
            try:
                import librosa  # lazy: core dependency, only needed for exotic sample rates

                ref_work = librosa.resample(
                    ref_work, orig_sr=sample_rate, target_sr=work_sr
                ).astype(np.float64)
            except Exception as exc:  # noqa: BLE001
                log.debug("Audio xcorr resample failed for %s: %s", clip_path, exc)
                return None
        ref_duration = len(ref_mono) / float(sample_rate)
        max_dur = min(120.0, max(1.0, ref_duration + max_lag_seconds + 2.0))
        try:
            clip_mono, decoded_sr = media.extract_audio_mono(
                clip_path, sample_rate=work_sr, max_duration=max_dur
            )
        except (MediaToolError, OSError, sf.LibsndfileError, ValueError) as exc:
            log.debug("Skipping embedded-audio xcorr for %s: %s", clip_path, exc)
            return None
        if decoded_sr != work_sr:
            return None
        min_conf = max(
            lipsync.DEFAULT_AUDIO_XCORR_MIN_CONFIDENCE,
            float(self._cfg.lipsync_min_confidence),
        )
        return lipsync.measure_audio_xcorr(
            clip_mono,
            ref_work,
            work_sr,
            max_lag_seconds=max_lag_seconds,
            min_confidence=min_conf,
        )

    def _apply_sync_delay_metrics(
        self,
        sync_metrics: dict[str, float],
        *,
        outputs_audio: bool,
        clip_path: Path | None,
        clip_has_audio: bool,
        mono: np.ndarray,
        sample_rate: int,
        neural_result: lipsync.SyncMeasurement | None = None,
        neural_lag_seconds: float = 0.0,
        beats_decoys: bool = True,
    ) -> None:
        """Populate ``sync_delay_seconds``, ``sync_delay_source``, and audio-xcorr diagnostics."""
        xcorr = (
            self._measure_clip_audio_xcorr(
                clip_path, clip_has_audio, mono, sample_rate, self._cfg.lipsync_max_lag_seconds
            )
            if outputs_audio
            else None
        )
        if xcorr is not None:
            sync_metrics["audio_xcorr_lag_seconds"] = round(xcorr.lag_seconds, 4)
            sync_metrics["audio_xcorr_confidence"] = round(xcorr.confidence, 4)
        if xcorr is not None and xcorr.accepted:
            sync_metrics["sync_delay_seconds"] = round(xcorr.lag_seconds, 4)
            sync_metrics["sync_delay_source"] = lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR
            return
        if neural_result is not None and self._lipsync_scorer is not None:
            conf = neural_result.confidence
            neural_ok = (
                conf is not None
                and math.isfinite(conf)
                and conf > 0.0
                and conf >= self._cfg.lipsync_min_confidence
                and neural_result.correlation >= self._cfg.lipsync_bad
                and beats_decoys
            )
            if neural_ok:
                sync_metrics["sync_delay_seconds"] = neural_lag_seconds
                sync_metrics["sync_delay_source"] = lipsync.SYNC_DELAY_SOURCE_NEURAL
                return
        sync_metrics["sync_delay_seconds"] = 0.0
        sync_metrics["sync_delay_source"] = lipsync.SYNC_DELAY_SOURCE_NONE

    def _lipsync_checks(
        self,
        frames: list[np.ndarray],
        fps: float,
        shot: Shot,
        manifest: Manifest,
        audio_slice: Path,
        *,
        pass_score: float | None = None,
        tempo_bpm: float | None = None,
        compiled: CompiledAttempt | None = None,
        clip_path: Path | None = None,
        clip_has_audio: bool = False,
        outputs_audio: bool = False,
        reference: IdentityReference | None = None,
    ) -> list[CheckResult]:
        names = ("face_presence", "lipsync")
        eff_framing = compiled.framing if compiled is not None else shot.framing
        if eff_framing not in self._cfg.lipsync_framings:
            return [
                skipped(n, f"mouth too small to measure in a {eff_framing.value} shot")
                for n in names
            ]
        if self._lipsync_scorer is None and self._mouth is None and not outputs_audio:
            return [skipped(n, "lip-sync scorer unavailable") for n in names]

        try:
            samples, sample_rate = sf.read(str(audio_slice), always_2d=True)
        except (sf.LibsndfileError, OSError) as exc:
            raise MediaToolError(f"Could not read audio slice {audio_slice}: {exc}") from exc
        if samples.size == 0 or sample_rate <= 0:
            return [skipped(n, "no vocal in this audio slice") for n in names]
        mono = samples.mean(axis=1)
        envelope = lipsync.envelope_at_fps(mono, sample_rate, fps, len(frames))
        if lipsync.is_silent(envelope):
            return [skipped(n, "no vocal in this audio slice") for n in names]
        vocal_ratio = lipsync.active_vocal_ratio(envelope)
        sparse_vocal = (
            self._cfg.lipsync_min_active_vocal_ratio > 0.0
            and vocal_ratio < self._cfg.lipsync_min_active_vocal_ratio
        )
        if self._lipsync_scorer is None and self._mouth is None:
            sync_metrics_only: dict[str, float] = {}
            self._apply_sync_delay_metrics(
                sync_metrics_only,
                outputs_audio=outputs_audio and not sparse_vocal,
                clip_path=clip_path,
                clip_has_audio=clip_has_audio,
                mono=mono,
                sample_rate=sample_rate,
            )
            return [
                skipped("face_presence", "lip-sync scorer unavailable"),
                CheckResult(
                    name="lipsync",
                    status=CheckStatus.SKIPPED,
                    hard=False,
                    detail="lip-sync scorer unavailable",
                    metrics=sync_metrics_only,
                ),
            ]

        singing_count = len(manifest.singing_characters(shot))
        needed_singers = min(singing_count, 2) if singing_count >= 2 else 1
        visible_count = max(len(manifest.visible_characters(shot)), needed_singers)
        max_faces = min(max(visible_count, 1), 4)
        shot_syl = tuning_mod.shot_syllable_rate(shot.lyrics, shot.duration)
        eff_max_lag, smooth_width, decoy_shifts = lipsync.adaptive_lipsync_params(
            self._cfg.lipsync_max_lag_seconds,
            tempo_bpm=tempo_bpm,
            syllables_per_second=shot_syl if shot_syl > 0.0 else None,
            base_decoy_shifts=self._cfg.lipsync_decoy_shifts,
        )
        mouth_tracks: list[list[np.ndarray]] = []  # landmark tracks, reused for decoy audio
        sampled_face_hits: list[tuple[np.ndarray, list[Face]]] = []
        if self._faces is not None and frames and not sparse_vocal:
            step = max(1, len(frames) // 5)
            for fr in frames[::step]:
                hits = self._faces.faces(fr)
                if hits:
                    sampled_face_hits.append((fr, hits))

        embedding_target_idx: int | None = None
        scored_idx = -1
        if sparse_vocal and (self._mouth is not None or self._faces is not None):
            # Avoid running heavy neural lip-sync inference when the vocal slice is too sparse to
            # score; measure face_presence with the lightweight mouth/face tracker instead.
            if self._mouth is not None:
                track_all = getattr(self._mouth, "track_all", None)
                multi_capable = visible_count > 1 and callable(track_all)
                tracks = (
                    list(track_all(frames, max_faces=max_faces))
                    if multi_capable and callable(track_all)
                    else [self._mouth.track(frames)]
                )
                measurements = [
                    lipsync.SyncMeasurement(
                        correlation=0.0,
                        lag_frames=0,
                        face_presence=float(np.mean(~np.isnan(series))) if len(series) else 0.0,
                    )
                    for series in tracks
                ]
            else:
                assert self._faces is not None
                multi_capable = False
                sample_step = max(1, len(frames) // 12)
                sampled = frames[::sample_step] if frames else []
                detected = sum(1 for fr in sampled if len(self._faces.faces(fr)) >= needed_singers)
                measurements = [
                    lipsync.SyncMeasurement(
                        correlation=0.0,
                        lag_frames=0,
                        face_presence=(detected / len(sampled)) if sampled else 0.0,
                    )
                ]
            scored_idx, result = self._select_sync_result_with_index(
                measurements, needed_singers, multi_capable
            )
            decoy_best = None
        else:
            prepare_visual = (
                getattr(self._lipsync_scorer, "prepare_visual_features", None)
                if self._lipsync_scorer is not None
                else None
            )
            prepared_visual = (
                prepare_visual(frames, fps, max_faces=max_faces)
                if callable(prepare_visual)
                else None
            )
            measurements, multi_capable = self._sync_measurements(
                frames,
                fps,
                mono,
                sample_rate,
                visible_count,
                max_faces,
                mouth_tracks,
                max_lag_seconds=eff_max_lag,
                smooth_width=smooth_width,
                prepared_visual=prepared_visual,
            )
            embedding_target_idx = self._resolve_target_face_by_embedding(
                sampled_face_hits,
                measurements,
                shot,
                manifest,
                reference,
                needed_singers=needed_singers,
            )
            select_target = (
                embedding_target_idx
                if (
                    embedding_target_idx is not None
                    and embedding_target_idx >= 0
                    and needed_singers == 1
                    and multi_capable
                )
                else None
            )
            scored_idx, result = self._select_sync_result_with_index(
                measurements,
                needed_singers,
                multi_capable,
                target_face_index=select_target,
            )
            decoy_best = (
                None
                if sparse_vocal
                else self._decoy_best_correlation(
                    frames,
                    fps,
                    mono,
                    sample_rate,
                    visible_count,
                    max_faces,
                    mouth_tracks,
                    needed_singers,
                    max_lag_seconds=eff_max_lag,
                    smooth_width=smooth_width,
                    decoy_shifts=decoy_shifts,
                    prepared_visual=prepared_visual,
                    target_face_index=select_target,
                )
            )

        presence_ok = result.face_presence >= self._cfg.face_presence_min
        tracked_singers = sum(
            1 for m in measurements if m.face_presence >= self._cfg.face_presence_min
        )
        if presence_ok:
            presence_detail, presence_hint = "", None
        elif needed_singers >= 2 and multi_capable:
            presence_detail = (
                f"both singers must stay tracked (tracked {tracked_singers} of "
                f"{needed_singers} singing faces)"
            )
            presence_hint = (
                "Keep both singers facing the camera in a medium close-up two-shot for the whole "
                "clip; neither singer may turn away."
            )
        else:
            presence_detail = f"face tracked in only {result.face_presence:.0%} of frames"
            presence_hint = "Keep the singer facing the camera for the whole clip; no turning away."
        presence = CheckResult(
            name="face_presence",
            status=CheckStatus.PASSED if presence_ok else CheckStatus.FAILED,
            hard=True,
            detail=presence_detail,
            fix_hint=presence_hint,
            metrics={"face_presence": round(result.face_presence, 3)},
        )
        if sparse_vocal:
            return [
                presence,
                CheckResult(
                    name="lipsync",
                    status=CheckStatus.SKIPPED,
                    hard=False,
                    detail=f"sparse vocal energy in audio slice ({vocal_ratio:.0%} active frames)",
                    metrics={"active_vocal_ratio": round(vocal_ratio, 3)},
                ),
            ]
        raw_correlation = (
            float(result.correlation) if math.isfinite(float(result.correlation)) else 0.0
        )
        in_sync = raw_correlation >= self._cfg.lipsync_min
        severe_syncnet_fail = (
            not in_sync
            and self._qc.lipsync_backend == "stable_syncnet"
            and self._cfg.lipsync_severe_hard_min > 0.0
            and raw_correlation < self._cfg.lipsync_severe_hard_min
        )
        blocking = self._cfg.lipsync_blocking or severe_syncnet_fail
        lag_fps = result.eval_fps or fps
        lag_seconds = round(result.lag_frames / lag_fps, 3)
        sync_metrics: dict[str, float] = {
            "correlation": round(raw_correlation, 4),
            "lag_seconds": lag_seconds,
        }
        beats_decoys = True
        if decoy_best is not None:
            margin = raw_correlation - decoy_best
            sync_metrics["decoy_best"] = round(decoy_best, 4)
            sync_metrics["decoy_margin"] = round(margin, 4)
            beats_decoys = margin > self._cfg.lipsync_decoy_margin
            in_sync = in_sync and beats_decoys
        if result.confidence is not None and math.isfinite(float(result.confidence)):
            sync_metrics["sync_confidence"] = round(float(result.confidence), 4)

        face_mouth_boxes: list[tuple[float, float, float, float]] = []
        face_fracs: list[float] = []
        face_counts: list[int] = []
        for fr, face_hits in sampled_face_hits:
            face_counts.append(len(face_hits))
            face_fracs.append(face_hits[0].height_fraction)
            if mbox := derive_mouth_box_from_face_bbox(face_hits[0].bbox, fr.shape[1], fr.shape[0]):
                face_mouth_boxes.append(mbox)
        if face_fracs:
            med_face = float(np.median(face_fracs))
            sync_metrics["median_face_fraction"] = round(med_face, 4)
            vis_w = (
                1.0
                if med_face >= self._cfg.desync_face_fraction_min
                else med_face / max(self._cfg.desync_face_fraction_min, 1e-6)
            )
            sync_metrics["desync_risk"] = round(abs(lag_seconds) * vis_w, 4)

        # Target-face attribution telemetry for solo and multi-performer shots.
        tracked_face_count = sum(1 for m in measurements if m.face_presence > 0.0)
        analyzer_face_count = int(round(float(np.median(face_counts)))) if face_counts else 0
        detected_face_count = max(tracked_face_count, analyzer_face_count)
        scored_face_index = scored_idx if (scored_idx >= 0 and result.face_presence > 0.0) else -1
        valid_fbox = _valid_box4(result.face_box)
        raw_cx = (
            valid_fbox[0] + 0.5 * valid_fbox[2]
            if valid_fbox is not None
            else _finite_number(result.face_center_x)
        )
        scored_cx = round(max(0.0, min(1.0, raw_cx)), 4) if raw_cx is not None else None
        raw_h = _finite_number(result.face_height_fraction)
        scored_height = raw_h if (raw_h is not None and raw_h > 0.0) else None
        target_face_matched, attribution_note = self._build_face_attribution(
            scored_face_index=scored_face_index,
            detected_face_count=detected_face_count,
            tracked_face_count=tracked_face_count,
            measurements=measurements,
            needed_singers=needed_singers,
            visible_count=visible_count,
            multi_capable=multi_capable,
            scored_cx=scored_cx,
            scored_height=scored_height,
            embedding_target_idx=embedding_target_idx,
            sync_metrics=sync_metrics,
        )
        sync_metrics.update(
            {
                "scored_face_index": float(scored_face_index),
                "detected_face_count": float(detected_face_count),
                "target_face_matched": 1.0 if target_face_matched else 0.0,
            }
        )
        if scored_cx is not None and math.isfinite(scored_cx):
            sync_metrics["scored_face_center_x"] = scored_cx
        if scored_height is not None and math.isfinite(scored_height):
            sync_metrics["scored_face_height_fraction"] = round(float(scored_height), 4)

        # Resolve landmark mouth series specifically for the scored face.
        scored_mouth_series, matched_mouth_box = self._resolve_scored_mouth_series(
            frames,
            measurements=measurements,
            scored_idx=scored_face_index,
            result=result,
            mouth_tracks=mouth_tracks,
            max_faces=max_faces,
            detected_face_count=detected_face_count,
        )
        mouth_activity = (
            lipsync.measure_vocal_mouth_activity(scored_mouth_series, envelope)
            if scored_mouth_series is not None
            else None
        )
        if mouth_activity is not None and mouth_activity.valid_frames >= 1:
            sync_metrics["mouth_open_std"] = mouth_activity.std
            sync_metrics["mouth_open_delta"] = mouth_activity.delta
            sync_metrics["mouth_open_p95"] = mouth_activity.p95

        # Closed-mouth guard: cap suspiciously high sync scores when landmarks show the scored
        # mouth stayed effectively closed across active vocals (exempting soft/whisper & stylized).
        vd = shot.vocal_dynamics
        v_regime = vd.delivery_regime if vd is not None else "normal"
        v_intensity = vd.intensity if vd is not None else max(0.0, min(1.0, float(shot.intensity)))
        is_whisper_or_soft = v_regime == "whisper" or (v_regime == "normal" and v_intensity < 0.32)
        closed_mouth_anomaly = (
            mouth_activity is not None
            and mouth_activity.valid_frames >= _LIPSYNC_CLOSED_MOUTH_MIN_FRAMES
            and mouth_activity.presence >= _LIPSYNC_CLOSED_MOUTH_MIN_PRESENCE
            and not is_whisper_or_soft
            and not _is_stylized_or_nonhuman_singer(manifest, shot)
            and mouth_activity.std < _LIPSYNC_CLOSED_MOUTH_STD_MAX
            and mouth_activity.delta < _LIPSYNC_CLOSED_MOUTH_DELTA_MAX
            and mouth_activity.p95 < _LIPSYNC_CLOSED_MOUTH_P95_MAX
            and raw_correlation >= self._cfg.lipsync_min
        )
        effective_correlation = raw_correlation
        if closed_mouth_anomaly:
            effective_correlation = min(
                raw_correlation, max(0.0, round(self._cfg.lipsync_min - 0.05, 4))
            )
            sync_metrics["raw_correlation"] = round(raw_correlation, 4)
            sync_metrics["correlation"] = round(effective_correlation, 4)
            sync_metrics["closed_mouth_anomaly"] = 1.0
            in_sync = False

        self._apply_sync_delay_metrics(
            sync_metrics,
            outputs_audio=outputs_audio,
            clip_path=clip_path,
            clip_has_audio=clip_has_audio,
            mono=mono,
            sample_rate=sample_rate,
            neural_result=None if closed_mouth_anomaly else result,
            neural_lag_seconds=lag_seconds,
            beats_decoys=beats_decoys,
        )

        mouth_box: tuple[float, ...] | None = matched_mouth_box
        if mouth_box is None and valid_fbox is not None:
            fx, fy, fw, fh = valid_fbox
            px = (round(fx * 1e3), round(fy * 1e3), round((fx + fw) * 1e3), round((fy + fh) * 1e3))
            mouth_box = derive_mouth_box_from_face_bbox(px, 1000, 1000)
        elif mouth_box is None and face_mouth_boxes:
            mouth_box = tuple(
                round(float(np.median([b[i] for b in face_mouth_boxes])), 4) for i in range(4)
            )
        if mouth_box is not None:
            for k, v in zip(
                ("mouth_box_x", "mouth_box_y", "mouth_box_w", "mouth_box_h"), mouth_box
            ):  # noqa: E501
                sync_metrics[k] = v

        # Slice to played shot window [head_handle : head_handle + duration] (shot-relative).
        tail_series = scored_mouth_series
        if tail_series is None and mouth_tracks and mouth_tracks[0]:
            tail_series = max(
                mouth_tracks[0], key=lambda s: float(np.mean(~np.isnan(s))) if len(s) else -1.0
            )
        tail_assessment = None
        if tail_series is not None and len(tail_series) >= 6 and fps > 0:
            head_idx = max(0, int(round(shot.audio_slice.head_handle * fps)))
            win_end = min(
                len(tail_series), len(envelope), head_idx + max(1, int(round(shot.duration * fps)))
            )  # noqa: E501
            if win_end - head_idx >= 6:
                tail_assessment = lipsync.assess_lipsync_tail_quality(
                    tail_series[head_idx:win_end],
                    envelope[head_idx:win_end],
                    fps,
                    max_lag_frames=max(1, round(eff_max_lag * fps)),
                    smooth_width=smooth_width,
                    min_core_correlation=self._cfg.lipsync_min,
                )
        if tail_assessment is not None:
            sync_metrics["vocal_core_correlation"] = tail_assessment.vocal_core_correlation
            sync_metrics["post_vocal_tail_seconds"] = tail_assessment.tail_duration_seconds
            sync_metrics["tail_mouth_drift"] = tail_assessment.tail_mouth_drift
            if tail_assessment.tail_cutaway_recommended_at_seconds is not None:
                sync_metrics["tail_cutaway_recommended_at_seconds"] = (
                    tail_assessment.tail_cutaway_recommended_at_seconds
                )
        if closed_mouth_anomaly and mouth_activity is not None:
            sync_detail = (
                "scored face mouth remained effectively closed across active vocals "
                f"(mouth_open_std={mouth_activity.std:.4f}, delta={mouth_activity.delta:.4f}, "
                f"raw correlation {raw_correlation:.2f} capped to {effective_correlation:.2f})"
            )
            sync_hint: str | None = (
                "Keep the vocalist's face frontal and visibly articulating each sung syllable "
                "with clear jaw and lip movement."
            )
        elif in_sync:
            sync_detail, sync_hint = "", None
        elif not beats_decoys and raw_correlation >= self._cfg.lipsync_min:
            sync_detail = (
                "mouth movement follows a time-shifted copy of the vocal as well as the real one "
                f"(correlation {raw_correlation:.2f}, best shifted {decoy_best:.2f})"
            )
            sync_hint = (
                "Keep the face frontal with the mouth unobstructed, and make the mouth shapes "
                "follow each sung syllable rather than opening and closing at a steady rhythm."
            )
        elif needed_singers >= 2 and multi_capable:
            sync_detail = (
                "both singers must lip-sync together; co-singer mouth movement does not follow "
                f"the vocal (correlation {raw_correlation:.2f})"
            )
            sync_hint = (
                "Both singers must visibly sing together with clear, unobstructed mouth movement "
                "in time with the vocal."
            )
        else:
            sync_detail = (
                f"mouth movement does not follow the vocal (correlation {raw_correlation:.2f})"
            )
            sync_hint = (
                "Keep the face frontal with the mouth unobstructed, and simplify body and "
                "camera movement so the mouth can follow the vocal."
            )
        if attribution_note:
            sync_detail = f"{sync_detail}; {attribution_note}" if sync_detail else attribution_note
        if not in_sync and tail_assessment and tail_assessment.tail_cutaway_recommended_at_seconds:
            cut_s = tail_assessment.tail_cutaway_recommended_at_seconds
            suffix = f" (vocal core passed; consider early B-roll tail cutaway at {cut_s:.2f}s)"
            sync_detail = f"{sync_detail}{suffix}" if sync_detail else suffix.strip()
        if in_sync:
            # A passing lip-sync check must score at least pass_score so its heavy weight cannot
            # drag an otherwise-passing clip below the overall pass mark and waste retry renders.
            sync_score: float | None = floor_passing_score(
                effective_correlation,
                self._cfg.lipsync_min,
                self._cfg.lipsync_good,
                self._qc.pass_score if pass_score is None else pass_score,
            )
        elif blocking:
            sync_score = linear_score(
                effective_correlation, self._cfg.lipsync_bad, self._cfg.lipsync_good
            )
        else:
            # A weak advisory result carries no score, so it cannot pull a clip below the pass mark.
            sync_score = None
        sync = CheckResult(
            name="lipsync",
            status=CheckStatus.PASSED if in_sync else CheckStatus.FAILED,
            hard=blocking,
            score=sync_score,
            detail=sync_detail,
            fix_hint=sync_hint if blocking else None,
            metrics=sync_metrics,
        )
        return [presence, sync]

    def _resolve_target_face_by_embedding(
        self,
        sampled_face_hits: Sequence[tuple[np.ndarray, list[Face]]],
        measurements: Sequence[lipsync.SyncMeasurement],
        shot: Shot,
        manifest: Manifest,
        reference: IdentityReference | None,
        *,
        needed_singers: int,
    ) -> int | None:
        """Match multi-face tracks to the sole target vocalist via embeddings when available."""
        if not (reference and sampled_face_hits and len(measurements) >= 2 and needed_singers == 1):
            return None
        singing, visible = manifest.singing_characters(shot), manifest.visible_characters(shot)
        if singing and visible and singing[0][0] != visible[0][0]:
            return None
        if not any(f.embedding is not None for _, hits in sampled_face_hits for f in hits):
            return None

        per_track: list[list[float]] = [[] for _ in measurements]
        t_centers = [
            (
                (fb[0] + 0.5 * fb[2], max(0.22, fb[2]))
                if (fb := _valid_box4(m.face_box)) is not None
                else ((cx, 0.22) if (cx := _finite_number(m.face_center_x)) is not None else None)
            )
            for m in measurements
        ]
        try:
            for fr, hits in sampled_face_hits:
                with_box = [f for f in hits if f.bbox is not None and f.embedding is not None]
                if not with_box:
                    continue
                fw = max(1, fr.shape[1])
                if all(tc is not None for tc in t_centers):
                    for face in with_box:
                        assert face.bbox is not None
                        fcx = 0.5 * (face.bbox[0] + face.bbox[2]) / fw
                        cands = [
                            (ti, abs(fcx - tc[0]))
                            for ti, tc in enumerate(t_centers)
                            if tc is not None and abs(fcx - tc[0]) <= tc[1]
                        ]
                        if cands:
                            sim = _finite_number(reference.similarity(face))
                            if sim is not None:
                                per_track[min(cands, key=lambda p: p[1])[0]].append(sim)
                elif len(with_box) == len(measurements):
                    ordered = sorted(with_box, key=lambda f: 0.5 * (f.bbox[0] + f.bbox[2]))  # type: ignore[index]
                    for ti, face in enumerate(ordered):
                        if (sim := _finite_number(reference.similarity(face))) is not None:
                            per_track[ti].append(sim)
        except ValueError:
            return None

        medians = [(ti, float(np.median(s))) for ti, s in enumerate(per_track) if s]
        if len(medians) < 2:
            return None
        medians.sort(key=lambda pair: pair[1], reverse=True)
        best_i, best_s = medians[0]
        id_min = self._cfg.identity_hard_min
        return best_i if (best_s >= id_min and best_s - medians[1][1] >= 0.08) else None

    def _build_face_attribution(
        self,
        *,
        scored_face_index: int,
        detected_face_count: int,
        tracked_face_count: int,
        measurements: Sequence[lipsync.SyncMeasurement],
        needed_singers: int,
        visible_count: int,
        multi_capable: bool,
        scored_cx: float | None,
        scored_height: float | None,
        embedding_target_idx: int | None,
        sync_metrics: dict[str, float],
    ) -> tuple[bool, str]:
        """Classify target-face attribution and construct human-readable multi-face detail."""
        if scored_face_index < 0 or detected_face_count <= 0:
            return False, ""
        if detected_face_count <= 1:
            return True, ""
        side = _face_horizontal_label(scored_cx)
        tag = f"face {scored_face_index + 1}/{detected_face_count}" + (f" ({side})" if side else "")
        heights = [
            fh
            for m in measurements
            if (fh := _finite_number(m.face_height_fraction)) is not None and fh > 0.0
        ]
        is_bg = (
            scored_height is not None
            and len(heights) >= 2
            and scored_height
            < sorted(heights, reverse=True)[min(needed_singers, len(heights)) - 1]
            * _LIPSYNC_BACKGROUND_FACE_SCALE
        )
        if embedding_target_idx is not None and embedding_target_idx == scored_face_index:
            others = [
                c
                for i, m in enumerate(measurements)
                if i != scored_face_index and (c := _finite_number(m.correlation)) is not None
            ]
            scored_c = _finite_number(measurements[scored_face_index].correlation) or 0.0
            if others and max(others) > scored_c + 0.05:
                sync_metrics["non_target_best_correlation"] = round(max(others), 4)
            return True, f"scored {tag} (matched target vocalist)"
        if is_bg and scored_height is not None and heights:
            return (
                False,
                f"scored secondary/background {tag} ({scored_height:.0%} height vs foreground "
                f"{max(heights):.0%})",
            )
        if needed_singers >= 2:
            if multi_capable and tracked_face_count >= needed_singers:
                return True, f"scored bottleneck {tag}"
            return False, f"scored {tag} (tracked {tracked_face_count} of {needed_singers} singers)"
        if visible_count == 1 and (not multi_capable or scored_height is not None):
            return True, f"scored foreground {tag}"
        return (
            False,
            f"scored {tag} (target vocalist unverified among {detected_face_count} visible faces)",
        )

    def _resolve_scored_mouth_series(
        self,
        frames: list[np.ndarray],
        *,
        measurements: Sequence[lipsync.SyncMeasurement],
        scored_idx: int,
        result: lipsync.SyncMeasurement,
        mouth_tracks: list[list[np.ndarray]],
        max_faces: int,
        detected_face_count: int,
    ) -> tuple[np.ndarray | None, tuple[float, float, float, float] | None]:
        """Resolve the facial-landmark mouth series and mouth box for the scored face only."""
        if mouth_tracks and mouth_tracks[0]:
            tracks = mouth_tracks[0]
            fallback = _valid_box4(getattr(self._mouth, "last_mouth_box", None))
            if 0 <= scored_idx < len(tracks):
                mbox = _box_at(getattr(self._mouth, "last_track_boxes", None), scored_idx)
                return tracks[scored_idx], (mbox or (fallback if len(tracks) == 1 else None))
            return (tracks[0], fallback) if len(tracks) == 1 else (None, None)

        tracker = self._resolve_mouth_tracker()
        if tracker is None or not frames:
            return None, None
        track_all = getattr(tracker, "track_all", None)
        try:
            if (detected_face_count > 1 or len(measurements) > 1) and callable(track_all):
                limit = min(4, max(max_faces, detected_face_count, len(measurements)))
                all_tracks = list(track_all(frames, max_faces=limit))
                if not all_tracks:
                    return None, None
                raw_centers = getattr(tracker, "last_track_centers_x", None)
                raw_boxes = getattr(tracker, "last_track_boxes", None)
                valid_rfbox = _valid_box4(result.face_box)
                scored_cx = (
                    valid_rfbox[0] + 0.5 * valid_rfbox[2]
                    if valid_rfbox is not None
                    else _finite_number(result.face_center_x)
                )
                if (
                    scored_cx is not None
                    and isinstance(raw_centers, Sequence)
                    and len(raw_centers) == len(all_tracks)
                ):
                    tol = (
                        max(0.08, min(0.18, 0.65 * valid_rfbox[2]))
                        if valid_rfbox is not None
                        else 0.15
                    )
                    cands = [
                        (j, abs(cx - scored_cx))
                        for j, raw_cx in enumerate(raw_centers)
                        if (cx := _finite_number(raw_cx)) is not None and abs(cx - scored_cx) <= tol
                    ]
                    if not cands:
                        return None, None
                    best_j = min(cands, key=lambda p: p[1])[0]
                    return all_tracks[best_j], _box_at(raw_boxes, best_j)
                if len(all_tracks) == len(measurements) and 0 <= scored_idx < len(all_tracks):
                    mbox = _box_at(raw_boxes, scored_idx)
                    if mbox is None and len(all_tracks) == 1:
                        mbox = _valid_box4(getattr(tracker, "last_mouth_box", None))
                    return all_tracks[scored_idx], mbox
                if len(measurements) == 1 and len(all_tracks) == 1:
                    return all_tracks[0], _valid_box4(getattr(tracker, "last_mouth_box", None))
                return None, None
            return tracker.track(frames), _valid_box4(getattr(tracker, "last_mouth_box", None))
        except Exception:  # noqa: BLE001
            return None, None

    def _sync_measurements(
        self,
        frames: list[np.ndarray],
        fps: float,
        mono: np.ndarray,
        sample_rate: int,
        visible_count: int,
        max_faces: int,
        mouth_tracks: list[list[np.ndarray]],
        *,
        max_lag_seconds: float | None = None,
        smooth_width: int = 3,
        prepared_visual: Any = None,
        audio_shift_seconds: float | None = None,
    ) -> tuple[list[lipsync.SyncMeasurement], bool]:
        """Per-face sync of ``frames`` against ``mono``, and whether faces were scored separately.

        Landmark mouth tracks and neural visual/audio embeddings only depend on the clip once,
        so later calls (decoy audio shifts) reuse them rather than re-encoding from scratch.
        """
        eff_max_lag = (
            self._cfg.lipsync_max_lag_seconds if max_lag_seconds is None else max_lag_seconds
        )
        if self._lipsync_scorer is not None:
            extra: dict[str, Any] = {}
            if prepared_visual is not None:
                extra["prepared_visual"] = prepared_visual
            if audio_shift_seconds is not None:
                extra["audio_shift_seconds"] = audio_shift_seconds
            score_all = getattr(self._lipsync_scorer, "score_all", None)
            if visible_count > 1 and callable(score_all):
                found = score_all(
                    frames, fps, mono, sample_rate, eff_max_lag, max_faces=max_faces, **extra
                )
                return list(found), True
            single = self._lipsync_scorer.score(
                frames, fps, mono, sample_rate, eff_max_lag, max_faces=max_faces, **extra
            )
            return [single], False
        assert self._mouth is not None
        track_all = getattr(self._mouth, "track_all", None)
        multi_capable = visible_count > 1 and callable(track_all)
        if not mouth_tracks:
            computed = (
                list(track_all(frames, max_faces=max_faces))
                if multi_capable and callable(track_all)
                else [self._mouth.track(frames)]
            )
            mouth_tracks.append(computed)
        envelope = lipsync.envelope_at_fps(mono, sample_rate, fps, len(frames))
        max_lag = max(1, round(eff_max_lag * fps))
        raw_centers = getattr(self._mouth, "last_track_centers_x", None)
        raw_heights = getattr(self._mouth, "last_track_face_heights", None)
        out: list[lipsync.SyncMeasurement] = []
        for idx, series in enumerate(mouth_tracks[0]):
            base = lipsync.measure_sync(series, envelope, max_lag, smooth_width=smooth_width)
            cx = (
                _finite_number(raw_centers[idx])
                if isinstance(raw_centers, Sequence) and idx < len(raw_centers)
                else None
            )
            fh_val = (
                _finite_number(raw_heights[idx])
                if isinstance(raw_heights, Sequence) and idx < len(raw_heights)
                else None
            )
            out.append(
                dataclasses.replace(
                    base,
                    face_center_x=cx,
                    face_height_fraction=fh_val if (fh_val and fh_val > 0.0) else None,
                )
            )
        return out, multi_capable

    def _select_sync_result_with_index(
        self,
        measurements: list[lipsync.SyncMeasurement],
        needed_singers: int,
        multi_capable: bool,
        *,
        target_face_index: int | None = None,
    ) -> tuple[int, lipsync.SyncMeasurement]:
        """Return ``(scored_index, measurement)`` for the face that decides the shot."""
        if (
            target_face_index is not None
            and needed_singers == 1
            and multi_capable
            and 0 <= target_face_index < len(measurements)
        ):
            return target_face_index, measurements[target_face_index]
        if needed_singers >= 2 and multi_capable:
            if len(measurements) < needed_singers:
                return -1, lipsync.SyncMeasurement(correlation=0.0, lag_frames=0, face_presence=0.0)
            ordered = sorted(
                enumerate(measurements),
                key=lambda pair: (
                    pair[1].face_presence >= self._cfg.face_presence_min,
                    pair[1].correlation,
                    pair[1].face_presence,
                ),
                reverse=True,
            )
            return ordered[needed_singers - 1]
        present = [
            (idx, m)
            for idx, m in enumerate(measurements)
            if m.face_presence >= self._cfg.face_presence_min
        ]
        if present:
            return max(present, key=lambda pair: (pair[1].correlation, pair[1].face_presence))
        if measurements:
            return max(
                enumerate(measurements),
                key=lambda pair: (pair[1].face_presence, pair[1].correlation),
            )
        return -1, lipsync.SyncMeasurement(correlation=0.0, lag_frames=0, face_presence=0.0)

    def _decoy_best_correlation(
        self,
        frames: list[np.ndarray],
        fps: float,
        mono: np.ndarray,
        sample_rate: int,
        visible_count: int,
        max_faces: int,
        mouth_tracks: list[list[np.ndarray]],
        needed_singers: int,
        *,
        max_lag_seconds: float | None = None,
        smooth_width: int = 3,
        decoy_shifts: Sequence[float] | None = None,
        prepared_visual: Any = None,
        target_face_index: int | None = None,
    ) -> float | None:
        """Best sync against the vocal circularly shifted by each ``lipsync_decoy_shifts`` value.

        A clip that really follows its vocal scores the real vocal above the same vocal played at
        the wrong time; the absolute correlation alone varies too much from shot to shot to tell.
        Shifts that land within ``lipsync_max_lag_seconds`` of either end are skipped: a circular
        shift by s also lines up at duration - s. Returns ``None`` when no shift applies.
        """
        duration = len(mono) / sample_rate
        window = self._cfg.lipsync_max_lag_seconds if max_lag_seconds is None else max_lag_seconds
        shifts = self._cfg.lipsync_decoy_shifts if decoy_shifts is None else decoy_shifts
        can_shift_cached_audio = (
            self._lipsync_scorer is not None
            and isinstance(prepared_visual, dict)
            and isinstance(prepared_visual.get("audio_embeds"), np.ndarray)
            and len(prepared_visual["audio_embeds"]) > 0
        )
        best: float | None = None
        for shift in shifts:
            if min(shift, duration - shift) <= window:
                continue
            if can_shift_cached_audio:
                found, multi = self._sync_measurements(
                    frames,
                    fps,
                    mono,
                    sample_rate,
                    visible_count,
                    max_faces,
                    mouth_tracks,
                    max_lag_seconds=window,
                    smooth_width=smooth_width,
                    prepared_visual=prepared_visual,
                    audio_shift_seconds=shift,
                )
            else:
                shifted = np.roll(mono, int(round(shift * sample_rate)))
                found, multi = self._sync_measurements(
                    frames,
                    fps,
                    shifted,
                    sample_rate,
                    visible_count,
                    max_faces,
                    mouth_tracks,
                    max_lag_seconds=window,
                    smooth_width=smooth_width,
                    prepared_visual=prepared_visual,
                )
            _, selected = self._select_sync_result_with_index(
                found, needed_singers, multi, target_face_index=target_face_index
            )
            correlation = selected.correlation
            best = correlation if best is None else max(best, correlation)
        return best

    def _embedding_identity_check(
        self,
        frames: list[np.ndarray],
        fps: float,
        reference: IdentityReference,
        *,
        margin: float = 0.0,
    ) -> CheckResult:
        assert self._faces is not None
        step = max(1, round(self._cfg.identity_sample_seconds * fps))
        similarities = []
        for frame in frames[::step]:
            faces = self._faces.faces(frame)
            if faces:
                sims = [s for f in faces if (s := reference.similarity(f)) is not None]
                if sims:
                    similarities.append(max(sims))
        # The median tolerates a few turned-away frames but catches real identity drift.
        similarity = float(np.median(similarities)) if similarities else None
        eff_id_min = min(1.0, self._cfg.identity_hard_min + margin)
        return identity_check(similarity, eff_id_min, max(self._cfg.identity_good, eff_id_min))

    def _identity_check(
        self,
        frames: list[np.ndarray],
        fps: float,
        reference: IdentityReference | None,
        *,
        margin: float = 0.0,
        pass_score: float | None = None,
    ) -> CheckResult:
        if self._faces is None or reference is None:
            return skipped("identity", "face analysis or reference portrait unavailable")
        effective_pass = self._qc.pass_score if pass_score is None else pass_score
        if self._qc.face_backend != "insightface" and self._qc.vision_identity:
            samples = self._vision_identity_samples(frames)
            has_embeddings = any(f.embedding is not None for _, faces in samples for f in faces)
            if not has_embeddings:
                # No embeddings (MediaPipe): the vision model compares face crops from a few frames.
                eff_vi_min = min(1.0, self._cfg.vision_identity_hard_min + margin)
                return vision_identity_check(
                    self._vision,
                    samples,
                    reference,
                    min_face_px=self._cfg.vision_identity_min_face_px,
                    hard_min=eff_vi_min,
                    good=max(self._cfg.vision_identity_good, eff_vi_min),
                    pass_score=effective_pass,
                )
        return self._embedding_identity_check(frames, fps, reference, margin=margin)

    def _vision_identity_samples(
        self, frames: list[np.ndarray]
    ) -> list[tuple[np.ndarray, list[Face]]]:
        """Evenly spaced frames (away from the very first and last) that contain a face.

        If a primary interior index has no detected face (for example a brief head turn or motion
        blur), scan a small bounded set of backup indices so video identity QC still populates
        reliably instead of silently skipping on a single occluded frame.
        """
        if self._faces is None or not frames:
            return []
        count = self._cfg.vision_identity_frames
        if len(frames) > 2:
            positions = np.linspace(0, len(frames) - 1, num=count + 2)[1:-1]
        elif len(frames) == 2 and count >= 2:
            positions = np.array([0.0, 1.0])
        else:
            positions = np.array([0.0])
        primary = sorted({int(round(float(p))) for p in positions})
        checked: set[int] = set()
        found_by_index: dict[int, list[Face]] = {}
        for index in primary:
            checked.add(index)
            faces = self._faces.faces(frames[index])
            if faces:
                found_by_index[index] = faces
        if len(found_by_index) < count and len(frames) > 2:
            # Sample strictly interior backup frames (excluding Frame 0 — the approved I2V still —
            # and the last frame) so drifted clips cannot false-pass on Frame 0 alone.
            interior_count = min(len(frames) - 2, max(count * 3, count + 4))
            backups = [
                int(round(float(p)))
                for p in np.linspace(0, len(frames) - 1, interior_count + 2)[1:-1]
            ]
            for index in backups:
                if index in checked or index <= 0 or index >= len(frames) - 1:
                    continue
                checked.add(index)
                faces = self._faces.faces(frames[index])
                if faces:
                    found_by_index[index] = faces
                    if len(found_by_index) >= count:
                        break
        return [(frames[idx], found_by_index[idx]) for idx in sorted(found_by_index)]

    @staticmethod
    def _sample(frames: list[np.ndarray], count: int) -> list[Path | np.ndarray]:
        """Select ``count`` chronological keyframes, anchoring on localized visual-change spikes.

        Purely uniform sampling leaves ~1s blind spots where transient artifacts (brief flashes,
        stray light streaks, or short double-exposure/ghosting bursts) hide between sampled frames.
        For ``count >= 4`` on clips longer than ``count``, always anchor Frame 1 and the last
        frame, reserve up to ``min(2, count - 3)`` interior slots for frames with abnormally high
        localized (99th-percentile) pixel-change spikes, and place the remaining slots in the
        largest uncovered chronological gaps. Smooth clips without spikes fall back cleanly to
        uniform spacing.
        """
        if count <= 0 or not frames:
            return []
        n = len(frames)
        if count >= n:
            return list(frames)
        if count <= 3:
            indices = np.linspace(0, n - 1, num=count).round().astype(int)
            return [frames[i] for i in indices]

        # Downsample cheaply in numpy to measure localized frame-to-frame spikes without mutating.
        small: list[np.ndarray] = []
        for f in frames:
            arr = np.asarray(f)
            if arr.ndim < 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                indices = np.linspace(0, n - 1, num=count).round().astype(int)
                return [frames[i] for i in indices]
            sy = max(1, arr.shape[0] // 54)
            sx = max(1, arr.shape[1] // 96)
            sub = arr[::sy, ::sx].astype(np.float32, copy=False)
            if sub.ndim == 3 and sub.shape[2] > 3:
                sub = sub[:, :, :3]
            if not np.all(np.isfinite(sub)):
                sub = np.nan_to_num(sub, nan=0.0, posinf=255.0, neginf=0.0)
            small.append(sub)

        if any(s.shape != small[0].shape for s in small[1:]):
            indices = np.linspace(0, n - 1, num=count).round().astype(int)
            return [frames[i] for i in indices]

        p99 = np.array(
            [float(np.percentile(np.abs(b - a), 99)) for a, b in zip(small[:-1], small[1:])],
            dtype=np.float64,
        )
        # Score each interior frame ``1..n-2`` symmetrically against both adjacent transitions so a
        # brief artifact peaks on the corrupted frame itself rather than the clean frame after it.
        # Use the 25th percentile as the quiet-motion baseline so sustained half-clip ghosting or
        # strobing cannot inflate the reference and mask its own spikes.
        interior_scores = 0.5 * (p99[:-1] + p99[1:])
        baseline = float(np.percentile(interior_scores, 25)) if interior_scores.size else 0.0
        spike_floor = max(24.0, baseline * 1.55)

        min_gap = max(2, n // (count * 2))
        max_anomalies = min(2, count - 3)
        selected: list[int] = [0, n - 1]

        # Pick strongest interior localized spikes separated by at least ``min_gap`` from anchors.
        order = np.argsort(interior_scores)[::-1]
        picked_anomalies = 0
        for score_idx in order:
            if picked_anomalies >= max_anomalies:
                break
            if float(interior_scores[score_idx]) < spike_floor:
                break
            frame_idx = int(score_idx) + 1
            if all(abs(frame_idx - s) >= min_gap for s in selected):
                selected.append(frame_idx)
                picked_anomalies += 1

        if picked_anomalies == 0:
            indices = np.linspace(0, n - 1, num=count).round().astype(int)
            return [frames[i] for i in indices]

        # Fill remaining interior slots by bisecting the largest uncovered chronological gaps.
        selected.sort()
        while len(selected) < count:
            best_gap = -1
            best_mid = -1
            for a, b in zip(selected[:-1], selected[1:]):
                gap = b - a
                if gap > best_gap and gap > 1:
                    best_gap = gap
                    best_mid = (a + b) // 2
            if best_mid < 0 or best_mid in selected:
                break
            selected.append(best_mid)
            selected.sort()

        return [frames[i] for i in selected]
