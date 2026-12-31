# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Final assembly: trim each clip to its shot, join them and lay the original mix on top.

Clip lengths are computed in whole frames from the cumulative timeline, so rounding
never accumulates and the picture stays locked to the music from start to finish.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from mvdirector import media
from mvdirector import tuning as tuning_mod
from mvdirector.audio import broadcast_qa as broadcast_qa_mod
from mvdirector.audio import foley as foley_mod
from mvdirector.audio import genre as genre_mod
from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.config import VideoConfig
from mvdirector.errors import ConfigError, MediaToolError, MVDError
from mvdirector.models import (
    _HEX_COLOR_RE,
    Analysis,
    Attempt,
    CameraMove,
    ContinuityMode,
    Manifest,
    RetryStrategy,
    Shot,
    ShotType,
    UpscaleSegment,
    UpscaleWindow,
)
from mvdirector.planning.resolver import _infer_camera_move_from_text_optional
from mvdirector.planning.scored_cutter import auto_transition_seconds
from mvdirector.project import Project, require_safe_id
from mvdirector.qc import dedup as dedup_mod
from mvdirector.qc import lipsync as lipsync_mod
from mvdirector.qc.color_drift import (
    ColorAffine,
    fit_color_drift_affine,
    fit_live_action_color_and_grain_match,
    fit_optimal_transport_color_match,
    match_sensor_grain_strength,
)
from mvdirector.qc.common import report_salvaged_by_grade
from mvdirector.review.policy import is_ready, refresh_reviews
from mvdirector.store import atomic_write, path_is_file
from mvdirector.timebase import (
    as_frame_rate,
    ffmpeg_fps_expr,
    ffmpeg_timebase_expr,
    mp4_video_track_timescale,
    nominal_fps,
    resolve_frame_rate,
    seconds_to_frames,
)

log = logging.getLogger(__name__)

_ENCODE = media.encode_args_for("libx264")
_XFADE_MAP = {
    "blend": "fade",
    "whip": "smoothleft",
    "whip_right": "smoothright",
    "flash": "fadewhite",
    "dip_black": "fadeblack",
}
_MIN_STATIC_MICRO_PUSH_FRAMES = 12
_ZOOMPAN_SUPERSAMPLE = 4
_ZOOMPAN_SUPERSAMPLE_4X_MAX_DIM = 2048
_ZOOMPAN_MAX_DIM = 16384
_STILL_KEN_BURNS_ZOOM = 0.06
_MAX_FFMPEG_THREADS = 64
_FPS_EXPR_RE = re.compile(r"^[1-9][0-9]*(?:/[1-9][0-9]*)?\Z")
_ZOOM_EXPR_RE = re.compile(r"^[0-9A-Za-z_+\-*/.,()]+\Z")
_SAME_SET_MAX_MATRIX_DEVIATION = 0.14
_SAME_SET_MAX_BIAS = 0.08
_OUTRO_SECTION_RE = re.compile(
    r"(?:\b(?:outro|coda|ending|finale|epilogue)\b|(?:尾声|尾聲|アウトロ|아웃트로))",
    re.IGNORECASE,
)
_DROP_SECTION_RE = re.compile(r"\bdrop\b", re.IGNORECASE)
_FLASH_GENRES = frozenset(
    {"edm", "electronic", "pop", "dance_pop", "rock", "metal", "punk", "dance", "club"}
)
_WHIP_GENRES = frozenset({"hiphop", "rap", "trap"})


def _base_section_name(section: str | None) -> str:
    """Return normalized base section name with any ``': <singer>'`` qualifier stripped."""
    return (section or "").split(":", 1)[0].strip().lower()


_LETTERBOX_ASPECT_RATIOS: dict[str, float] = {
    "21:9": 21.0 / 9.0,
    "2.39:1": 2.39,
}


def letterbox_filter(width: int, height: int, aspect: str) -> str | None:
    """Build black top/bottom FFmpeg ``drawbox`` matte bars preserving container dimensions.

    Returns ``None`` when ``aspect`` is ``'none'``/empty or when the frame is already at least as
    wide as the target aspect ratio.
    """
    cleaned = (aspect or "").strip().lower()
    if not cleaned or cleaned == "none":
        return None
    target_ar = _LETTERBOX_ASPECT_RATIOS.get(cleaned)
    if target_ar is None:
        raise ConfigError(
            f"Unsupported letterbox_aspect {aspect!r}; expected 'none', '21:9', or '2.39:1'."
        )
    if width <= 0 or height <= 0:
        return None
    bar_h = max(0, int(round((height - width / target_ar) / 2.0)))
    bar_h = min(bar_h, max(0, (height - 2) // 2))
    if bar_h <= 0:
        return None
    return (
        f"drawbox=x=0:y=0:w=iw:h={bar_h}:color=black:t=fill,"
        f"drawbox=x=0:y=ih-{bar_h}:w=iw:h={bar_h}:color=black:t=fill"
    )


def color_grade_filter(grade: str, film_grain: float = 0.0) -> str | None:
    """Build an RGB-space (``gbrp``) FFmpeg film color grade + optional grain filter chain.

    Orders YUV ``eq`` strictly before ``format=gbrp`` before RGB curves/colorbalance so highlight
    shifts never introduce a YUV chroma magenta cast.

    Credits & Attribution:
        RGB-space (``gbrp``) film grading ordering and presets inspired by
        ``hexeosis-prime/nightshift``
        (https://github.com/hexeosis-prime/nightshift — ``nightshift/grade.py``).
    """
    stages: list[str] = []
    rgb_to_yuv = media.SDR_BT709_RGB_TO_YUV_FILTER
    if grade == "kodak_2383":
        stages.append(
            "eq=contrast=1.10:saturation=1.12,format=gbrp,"
            "colorbalance=rs=-0.03:gs=0.01:bs=0.04:rm=0.02:gm=0.0:bm=-0.02:rh=0.05:gh=0.02:bh=-0.04,"
            f"{rgb_to_yuv}"
        )
    elif grade == "teal_amber":
        stages.append(
            "eq=contrast=1.12:saturation=1.16,format=gbrp,"
            "colorbalance=rs=-0.07:gs=0.02:bs=0.07:rm=-0.02:gm=0.01:bm=0.02:rh=0.08:gh=0.03:bh=-0.06,"
            f"{rgb_to_yuv}"
        )
    elif grade == "neon_noir":
        stages.append(
            "eq=contrast=1.20:brightness=-0.03:saturation=0.92,format=gbrp,"
            "colorbalance=rs=-0.05:gs=-0.02:bs=0.08:rm=-0.02:gm=-0.01:bm=0.04:rh=0.04:gh=-0.01:bh=0.05,"
            f"{rgb_to_yuv}"
        )
    elif grade == "warm_35mm":
        stages.append(
            "eq=contrast=1.05:brightness=0.02:saturation=1.08,format=gbrp,"
            "colorbalance=rs=0.05:gs=0.02:bs=-0.03:rm=0.05:gm=0.02:bm=-0.05:rh=0.07:gh=0.03:bh=-0.06,"
            f"{rgb_to_yuv}"
        )
    elif grade == "bleach_bypass":
        stages.append(
            "eq=contrast=1.28:brightness=0.01:saturation=0.48,format=gbrp,"
            "colorbalance=rs=-0.02:gs=0.0:bs=0.02:rm=0.0:gm=0.0:bm=0.0:rh=0.02:gh=0.02:bh=0.01,"
            f"{rgb_to_yuv}"
        )
    elif grade == "portra_dusk":
        stages.append(
            "eq=contrast=1.04:saturation=1.06,format=gbrp,"
            "colorbalance=rs=0.03:gs=0.01:bs=-0.02:rm=0.02:gm=0.0:bm=-0.03:rh=0.04:gh=0.02:bh=-0.03,"
            f"{rgb_to_yuv}"
        )
    elif grade == "cinestill_night":
        stages.append(
            "eq=contrast=1.08:saturation=1.08,format=gbrp,"
            "colorbalance=rs=-0.04:gs=0.01:bs=0.05:rm=-0.02:gm=0.0:bm=0.03:rh=0.05:gh=0.01:bh=-0.02,"
            f"{rgb_to_yuv}"
        )
    elif grade == "faded_pastel":
        stages.append(
            "eq=contrast=0.92:brightness=0.02:saturation=0.88,format=gbrp,"
            "colorbalance=rs=0.02:gs=0.02:bs=0.03:rh=0.02:gh=0.01:bh=0.0,"
            f"{rgb_to_yuv}"
        )
    elif grade == "neutral_film":
        stages.append(
            "eq=contrast=1.03:saturation=0.98,format=gbrp,"
            "colorbalance=rs=0.01:bs=-0.01:rh=0.01:bh=-0.01,"
            f"{rgb_to_yuv}"
        )
    if film_grain > 0.0:
        strength = max(0.0, min(25.0, float(film_grain)))
        stages.append(f"noise=alls={strength:.2f}:allf=t+u")
    return ",".join(stages) if stages else None


def paper_grain_filter(strength: float) -> str | None:
    """Build an FFmpeg grain filter applied post-concat when ``strength > 0.0``."""
    if isinstance(strength, bool) or not math.isfinite(strength) or strength <= 0.0:
        return None
    clamped = max(0.0, min(25.0, float(strength)))
    return f"noise=alls={clamped:.2f}:allf=t+u"


def halation_filter(strength: float, *, width: int = 0, height: int = 0) -> str | None:
    """Build an RGB-space (``gbrp``) warm highlight halation bloom filter for post-concat glue.

    Thresholds bright highlights (>200/255) with red-weighted film backing roll-off, blurs at a
    resolution-proportional sigma, screen-blends onto the base image, and converts back to
    limited-range BT.709 ``yuv420p``.
    """
    if (
        isinstance(strength, bool)
        or not math.isfinite(strength)
        or strength <= 0.0
        or isinstance(width, bool)
        or isinstance(height, bool)
    ):
        return None
    clamped = max(0.0, min(1.0, float(strength)))
    opacity = round(0.55 * clamped, 3)
    if opacity <= 0.0:
        return None
    sigma = (
        max(1.5, min(24.0, round(min(width, height) * 0.015, 2)))
        if width > 0 and height > 0
        else 8.0
    )
    return (
        f"format=gbrp,split[mvd_hb][mvd_hg];"
        f"[mvd_hg]lutrgb=r='clip((val-200)*3.2,0,255)':"
        f"g='clip((val-205)*2.0,0,255)':"
        f"b='clip((val-215)*0.9,0,255)',"
        f"gblur=sigma={sigma:.2f}[mvd_hblur];"
        f"[mvd_hb][mvd_hblur]blend=all_mode=screen:all_opacity={opacity:.3f},"
        f"{media.SDR_BT709_RGB_TO_YUV_FILTER}"
    )


def _zoompan_supersample_factor(width: int, height: int) -> int:
    """Return a bounded pre-``zoompan`` supersampling factor keeping frames within 16384 px.

    FFmpeg ``zoompan`` crops at whole-pixel x/y coordinates, so slow pushes at native resolution
    step and visibly jitter (~1.6 px frame-to-frame at 720p). Pre-scaling gives the crop
    sub-pixel precision: 4x up to 2048 px, 2x up to 8192 px (keeping 4K/8K within FFmpeg's
    16384 px frame limit), and 1x above 8192 px so dimensions never exceed the limit.
    """
    max_dim = max(width, height)
    if max_dim <= _ZOOMPAN_SUPERSAMPLE_4X_MAX_DIM:
        return _ZOOMPAN_SUPERSAMPLE
    if max_dim * 2 <= _ZOOMPAN_MAX_DIM:
        return 2
    return 1


def _supersampled_zoompan_filter(
    zoom_expr: str,
    *,
    width: int,
    height: int,
    fps_expr: str,
    bt709_scale_opts: bool = False,
) -> str | None:
    """Build a centered ``zoompan`` filter preceded by bounded bicubic supersampling.

    Forces ``format=yuv444p`` ahead of ``zoompan`` so 4:2:0 output encoding never triggers
    even-pixel chroma-aligned crop snapping (which would otherwise double crop jitter).
    """
    if (
        not isinstance(zoom_expr, str)
        or not _ZOOM_EXPR_RE.fullmatch(zoom_expr)
        or isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < 2
        or height < 2
        or width > _ZOOMPAN_MAX_DIM
        or height > _ZOOMPAN_MAX_DIM
        or not isinstance(fps_expr, str)
        or not _FPS_EXPR_RE.fullmatch(fps_expr)
    ):
        return None
    supersample = _zoompan_supersample_factor(width, height)
    zoompan = (
        f"format=yuv444p,"
        f"zoompan=z='{zoom_expr}':d=1:"
        f"x='round(iw/2-(iw/zoom/2))':y='round(ih/2-(ih/zoom/2))':"
        f"s={width}x{height}:fps={fps_expr},setsar=1"
    )
    if supersample <= 1:
        if bt709_scale_opts:
            return f"scale=flags=accurate_rnd:{media.SDR_BT709_SCALE_OPTS},{zoompan}"
        return zoompan
    scale_tail = f":{media.SDR_BT709_SCALE_OPTS}" if bt709_scale_opts else ""
    return f"scale={width * supersample}:{height * supersample}:flags=bicubic{scale_tail},{zoompan}"


def static_micro_push_filter(
    push: float,
    *,
    frames: int,
    width: int,
    height: int,
    fps_expr: str,
) -> str | None:
    """Build a smooth cosine-eased centered push-in ``zoompan`` filter for static video clips."""
    if (
        isinstance(push, bool)
        or not isinstance(push, (int, float))
        or not math.isfinite(push)
        or push <= 0.0
        or isinstance(frames, bool)
        or not isinstance(frames, int)
        or frames < _MIN_STATIC_MICRO_PUSH_FRAMES
    ):
        return None
    clamped = max(0.0, min(0.10, float(push)))
    if round(clamped, 4) <= 0.0:
        return None
    denom = max(1, frames - 1)
    return _supersampled_zoompan_filter(
        f"1+{clamped:.4f}*0.5*(1-cos(PI*min(on/{denom},1)))",
        width=width,
        height=height,
        fps_expr=fps_expr,
    )


def still_ken_burns_filter(
    *,
    frames: int,
    width: int,
    height: int,
    fps_expr: str,
) -> str | None:
    """Build a smooth supersampled centered push-in ``zoompan`` filter for still-image clips."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
        return None
    denom = max(1, frames - 1)
    return _supersampled_zoompan_filter(
        f"1+{_STILL_KEN_BURNS_ZOOM:.2f}*min(on/{denom},1)",
        width=width,
        height=height,
        fps_expr=fps_expr,
        bt709_scale_opts=True,
    )


def _shot_has_static_camera(shot: Shot) -> bool:
    """True when ``shot`` is staged with a static camera eligible for gentle micro-push-in."""
    override = shot.video.retry_override
    if (
        shot.previz_video
        or shot.driving_video
        or shot.end_frame_path
        or shot.requires_first_last_frame
        or shot.flf2v_static_pin
        or (override is not None and override.flf2v_static_pin)
        or bool(shot.video.selected and shot.video.selected.params.get("flf2v_static_pin"))
    ):
        return False
    if override is not None and override.camera_move is not None:
        return override.camera_move is CameraMove.STATIC
    raw_override = (shot.video.prompt_override or "").strip()
    if raw_override:
        inferred_override = _infer_camera_move_from_text_optional(shot, motion_text=raw_override)
        if inferred_override is not None:
            return inferred_override is CameraMove.STATIC
        return shot.type is ShotType.LIPSYNC
    if shot.spec is not None and shot.spec.camera_move is not None:
        return shot.spec.camera_move is CameraMove.STATIC
    inferred = _infer_camera_move_from_text_optional(shot, motion_text=shot.motion_prompt)
    if shot.type is ShotType.LIPSYNC:
        return inferred is None or inferred is CameraMove.STATIC
    return inferred is CameraMove.STATIC


class NotReadyError(MVDError):
    """Some shots are unfinished or awaiting review."""


@dataclass(frozen=True)
class ClipPlan:
    shot_id: str
    frames: int
    source: Path | None  # video clip, still image, or None for black
    is_video: bool
    head_handle: float
    sync_delay: float = 0.0
    drop_first_frame: bool = False
    continuity: ContinuityMode = ContinuityMode.CUT
    tail_handle: float = 0.0
    transition_in: str | None = None  # 'cut'|'blend'|'whip'|'whip_right'|'flash'|'dip_black'
    actual_fps: float | None = None
    step_down_fps: int | None = None
    post_recolor_mask: Path | None = None
    post_recolor_hex: str | None = None
    is_live_action: bool = False
    source_shot_id: str | None = None
    grade_match: bool = False  # QC salvaged the take by grade: color-match it to its setting
    section: str | None = None
    intensity: float = 0.5
    static_camera: bool = False
    has_end_frame: bool = False


def effective_frame_rate(manifest: Manifest, video_cfg: VideoConfig | None = None) -> Fraction:
    """Resolve exact rational timeline frame rate from manifest and optional video config."""
    if manifest.fps_rational is not None:
        return resolve_frame_rate(manifest.fps, manifest.fps_rational)
    if video_cfg is not None and video_cfg.fps_rational is not None:
        cfg_rate = resolve_frame_rate(video_cfg.fps, video_cfg.fps_rational)
        if nominal_fps(cfg_rate) == manifest.fps:
            return cfg_rate
    return Fraction(manifest.fps, 1)


def is_live_action_attempt(attempt: Attempt | None) -> bool:
    """Return True when a selected video attempt represents ingested real camera footage."""
    if attempt is None:
        return False
    if str(attempt.profile_id or "").strip().lower() == "live_action":
        return True
    if str(attempt.strategy or "").strip().lower() == "live_action":
        return True
    params = attempt.params
    if isinstance(params, dict):
        if params.get("live_action") is True:
            return True
        if str(params.get("source") or "").strip().lower() == "live_action":
            return True
        if str(params.get("strategy") or "").strip().lower() == "live_action":
            return True
    return False


def _nearest_live_action_index(
    plans: Sequence[ClipPlan],
    target_idx: int,
    available_indices: Collection[int] | None = None,
) -> int | None:
    """Find the closest live-action clip index to ``target_idx`` (ties prefer preceding clip)."""
    best_idx: int | None = None
    best_dist: int | None = None
    for idx, plan in enumerate(plans):
        if idx == target_idx or not plan.is_live_action or plan.source is None or not plan.is_video:
            continue
        if available_indices is not None and idx not in available_indices:
            continue
        dist = abs(idx - target_idx)
        if best_dist is None or dist < best_dist or (dist == best_dist and idx < target_idx):
            best_dist = dist
            best_idx = idx
    return best_idx


def _resolve_plan_source_fps(plan: ClipPlan, timeline_rate: Fraction) -> float:
    """Return native source clip fps, ignoring minor container jitter around timeline rate."""
    timeline_f = float(timeline_rate)
    probed_fps: float | None = None
    if (
        plan.actual_fps is not None
        and not isinstance(plan.actual_fps, bool)
        and math.isfinite(plan.actual_fps)
        and plan.actual_fps > 0.0
    ):
        probed_fps = plan.actual_fps
    elif plan.source is not None and plan.is_video:
        with suppress(MediaToolError, OSError):
            probed = media.probe(plan.source)
            if (
                probed.fps is not None
                and not isinstance(probed.fps, bool)
                and math.isfinite(probed.fps)
                and probed.fps > 0.0
            ):
                probed_fps = probed.fps
    if probed_fps is not None and abs(probed_fps - timeline_f) > 0.5:
        return probed_fps
    return timeline_f


def _sample_plan_frames(
    plan: ClipPlan,
    timeline_rate: Fraction,
    work: Path,
    tag: str,
) -> list[np.ndarray]:
    """Extract up to 3 representative RGB frames from a clip or still for color/grain matching."""
    if plan.source is None or not path_is_file(plan.source):
        return []
    if not plan.is_video:
        with suppress(OSError, ValueError), Image.open(plan.source) as img:
            return [np.asarray(img.convert("RGB"))]
        return []

    source_fps = _resolve_plan_source_fps(plan, timeline_rate)
    in_pt = max(0.0, plan.head_handle + plan.sync_delay)
    total = max(1, plan.frames)
    played_positions = sorted({int(total * frac) for frac in (0.2, 0.5, 0.8)})
    frames: list[np.ndarray] = []
    for pos in played_positions:
        clamped_pos = max(0, min(total - 1, pos))
        src_idx = source_frame_index(
            in_pt, plan.drop_first_frame, clamped_pos, timeline_rate, source_fps
        )
        dst_png = work / f"{tag}_sample_{clamped_pos:04d}.png"
        with suppress(MediaToolError, OSError, ValueError):
            media.extract_frame_at_index(plan.source, src_idx, dst_png)
            with Image.open(dst_png) as img:
                frames.append(np.asarray(img.convert("RGB")))
    return frames


def _mean_frames_luma(frames: Sequence[np.ndarray]) -> float | None:
    """Compute BT.709 mean luminance across sampled RGB frames, or ``None`` if empty."""
    vals: list[float] = []
    for frame in frames:
        arr = np.asarray(frame, dtype=np.float64)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            continue
        if arr.ndim == 3 and arr.shape[-1] >= 3:
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        else:
            luma = arr
        mean_val = float(np.mean(luma))
        if math.isfinite(mean_val):
            vals.append(mean_val)
    if not vals:
        return None
    return float(np.mean(vals))


def same_set_color_references(
    plans: Sequence[ClipPlan],
    manifest: Manifest,
    sampled_frames_by_source: Mapping[str, Sequence[np.ndarray]],
) -> dict[int, int]:
    """Map each eligible clip index to its setting's canonical color-anchor clip index.

    Groups generated non-live-action, non-``grade_match`` video clips by normalized ``setting``
    and deduplicates by ``source_shot_id`` so intercut sub-clips of one take do not bias anchor
    selection. Settings with 2 distinct source clips anchor on the earliest clip; settings with
    3+ source clips anchor on the clip whose mean BT.709 luminance is closest to the set's
    median (tie-breaking by earliest timeline index). Anchor clips and clips sharing the anchor's
    source shot are omitted from the returned mapping.
    """
    settings = {shot.id: (shot.setting or "").strip().lower() for shot in manifest.shots}

    # Per setting -> ordered unique (source_key, first_plan_idx, mean_luma)
    by_setting_sources: dict[str, list[tuple[str, int, float]]] = {}
    seen_sources: dict[str, set[str]] = {}
    eligible_by_setting: dict[str, list[tuple[int, str]]] = {}

    for idx, plan in enumerate(plans):
        if (
            not plan.is_video
            or plan.source is None
            or plan.is_live_action
            or plan.grade_match
            or plan.continuity is ContinuityMode.CONTINUE
        ):
            continue
        source_key = plan.source_shot_id or plan.shot_id
        setting = settings.get(source_key, "")
        if not setting:
            continue
        frames = sampled_frames_by_source.get(source_key)
        if not frames:
            continue
        eligible_by_setting.setdefault(setting, []).append((idx, source_key))
        seen = seen_sources.setdefault(setting, set())
        if source_key in seen:
            continue
        luma = _mean_frames_luma(frames)
        if luma is None:
            continue
        seen.add(source_key)
        by_setting_sources.setdefault(setting, []).append((source_key, idx, luma))

    refs: dict[int, int] = {}
    for setting, sources in by_setting_sources.items():
        if len(sources) < 2:
            continue
        if len(sources) == 2:
            anchor_source, anchor_idx, _ = sources[0]
        else:
            median_luma = float(np.median([luma for _, _, luma in sources]))
            anchor_source, anchor_idx, _ = min(
                sources, key=lambda item: (abs(item[2] - median_luma), item[1])
            )
        for idx, source_key in eligible_by_setting.get(setting, ()):
            if source_key != anchor_source:
                refs[idx] = anchor_idx
    return refs


def grade_match_references(plans: Sequence[ClipPlan], manifest: Manifest) -> dict[int, int]:
    """Map each ``grade_match`` clip index to the clip whose color it should be matched to.

    The reference is the nearest clip (by position, ties going to the earlier one) from the same
    ``setting`` that is a generated video clip and was not itself salvaged by grade. Clips with no
    such neighbor are left out and assemble unchanged.
    """
    settings = {shot.id: (shot.setting or "").strip().lower() for shot in manifest.shots}

    def _setting(plan: ClipPlan) -> str:
        return settings.get(plan.source_shot_id or plan.shot_id, "")

    def _usable(plan: ClipPlan) -> bool:
        return (
            plan.is_video
            and plan.source is not None
            and not plan.grade_match
            and not plan.is_live_action
        )

    refs: dict[int, int] = {}
    for idx, plan in enumerate(plans):
        if not plan.grade_match or not plan.is_video or plan.source is None or plan.is_live_action:
            continue
        setting = _setting(plan)
        if not setting:
            continue
        earlier = next(
            (
                j
                for j in range(idx - 1, -1, -1)
                if _usable(plans[j]) and _setting(plans[j]) == setting
            ),
            None,
        )
        later = next(
            (
                j
                for j in range(idx + 1, len(plans))
                if _usable(plans[j]) and _setting(plans[j]) == setting
            ),
            None,
        )
        if earlier is None or later is None:
            ref = earlier if earlier is not None else later
        else:
            ref = earlier if idx - earlier <= later - idx else later
        if ref is not None:
            refs[idx] = ref
    return refs


def _sample_plan_dedup_frames(
    plan: ClipPlan, timeline_rate: Fraction, work: Path, tag: str
) -> list[np.ndarray | None]:
    """Played frames at ``dedup.SAMPLE_FRACTIONS`` of a video clip (``None`` when unreadable)."""
    if plan.source is None or not plan.is_video or not path_is_file(plan.source):
        return []
    source_fps = _resolve_plan_source_fps(plan, timeline_rate)
    in_pt = max(0.0, plan.head_handle + plan.sync_delay)
    total = max(1, plan.frames)
    frames: list[np.ndarray | None] = []
    for k, frac in enumerate(dedup_mod.SAMPLE_FRACTIONS):
        pos = max(0, min(total - 1, int(total * frac)))
        src_idx = source_frame_index(in_pt, plan.drop_first_frame, pos, timeline_rate, source_fps)
        dst_png = work / f"{tag}_dedup_{k}.png"
        frame: np.ndarray | None = None
        with suppress(MediaToolError, OSError, ValueError):
            media.extract_frame_at_seconds(plan.source, src_idx / float(source_fps), dst_png)
            with Image.open(dst_png) as img:
                frame = np.asarray(img.convert("RGB"))
        frames.append(frame)
    return frames


def find_duplicate_clip_plans(
    plans: Sequence[ClipPlan],
    manifest: Manifest,
    timeline_rate: Fraction,
    work: Path,
    *,
    max_hamming: int = dedup_mod.DEFAULT_MAX_HAMMING,
    workers: int = 4,
) -> list[dedup_mod.DuplicateClipPair]:
    """Likely duplicate generated clips among ``plans`` (video, non-live-action clips only).

    One clip per source shot is fingerprinted: intercut sub-clips of one take are the same take,
    so sampling each of them again only repeats decodes.
    """
    groups = {shot.id: shot.coverage_group for shot in manifest.shots}
    candidates: list[tuple[int, ClipPlan]] = []
    seen_sources: set[str] = set()
    for idx, plan in enumerate(plans):
        if not (plan.is_video and not plan.is_live_action and plan.source is not None):
            continue
        source_id = plan.source_shot_id or plan.shot_id
        if plan.frames <= 0 or source_id in seen_sources:
            continue
        seen_sources.add(source_id)
        candidates.append((idx, plan))
    if len(candidates) < 2:
        return []

    def _hash(item: tuple[int, ClipPlan]) -> dedup_mod.ClipFingerprint | None:
        idx, plan = item
        tag = f"{idx:04d}_{require_safe_id(plan.shot_id, 'shot id')}"
        hashes = dedup_mod.fingerprint_hashes(
            _sample_plan_dedup_frames(plan, timeline_rate, work, tag)
        )
        if sum(h is not None for h in hashes) < dedup_mod.MIN_INFORMATIVE_SAMPLES:
            return None
        source_id = plan.source_shot_id or plan.shot_id
        return dedup_mod.ClipFingerprint(
            shot_id=plan.shot_id,
            hashes=hashes,
            source_shot_id=source_id,
            coverage_group=groups.get(source_id),
        )

    with ThreadPoolExecutor(max_workers=max(1, min(8, workers))) as pool:
        fingerprints = [fp for fp in pool.map(_hash, candidates) if fp is not None]
    return dedup_mod.find_duplicate_clips(fingerprints, max_hamming=max_hamming)


def duplicate_clips_sidecar(output: Path) -> Path:
    """Where assembly writes the duplicate-clip guard's findings for ``output``."""
    return output.with_name(output.name + ".duplicates.json")


def _write_duplicate_clips_sidecar(
    output: Path, pairs: Sequence[dedup_mod.DuplicateClipPair]
) -> None:
    sidecar = duplicate_clips_sidecar(output)
    if not pairs:
        sidecar.unlink(missing_ok=True)
        return
    payload = {"duplicates": [pair.to_dict() for pair in pairs]}
    atomic_write(sidecar, json.dumps(payload, indent=2) + "\n")


def frame_counts(shots: list[Shot], fps: int | Fraction) -> list[int]:
    """Frames per shot such that every cut lands on the nearest frame of the timeline."""
    rate = as_frame_rate(fps)
    return [
        seconds_to_frames(shot.end, rate) - seconds_to_frames(shot.start, rate) for shot in shots
    ]


@dataclass(frozen=True)
class ClipTiming:
    """Which frames of a shot's generated clip are played at assembly.

    The single source of truth shared with the runner, so continuity handoff frames and seam QC
    look at exactly the frames that end up on screen.
    """

    in_point: float  # seconds into the source clip (ffmpeg -ss), lip-sync delay included
    sync_delay: float  # lip-sync delay or optimal in-point offset applied, clamped to handles
    drop_first_frame: bool  # a CONTINUE clip's frame 0 repeats the previous clip's last frame
    continuity: ContinuityMode  # CONTINUE only when the still really was a handoff frame

    def first_played_frame(self, fps: int | Fraction, source_fps: float | None = None) -> int:
        """Source-clip index of the first frame played (``source_fps`` defaults to ``fps``)."""
        return self.source_frame(0, fps, source_fps)

    def last_played_frame(
        self, frames: int, fps: int | Fraction, source_fps: float | None = None
    ) -> int:
        """Source-clip index of the last of ``frames`` played frames."""
        return self.source_frame(max(1, frames) - 1, fps, source_fps)

    def source_frame(
        self, played: int, fps: int | Fraction, source_fps: float | None = None
    ) -> int:
        """Native index in the source clip of played frame ``played`` (0-based)."""
        native = float(fps) if source_fps is None else source_fps
        return source_frame_index(self.in_point, self.drop_first_frame, played, fps, native)


# Largest source frame index a float64 timestamp still resolves one frame apart (2**52).
_MAX_EXACT_FRAME_INDEX = float(2**52)
# The closed form lands within a frame or two of the answer; this only caps pathological input.
_SOURCE_FRAME_SETTLE_STEPS = 64


def source_frame_index(
    in_point: float,
    drop_first_frame: bool,
    played: int,
    fps: int | Fraction,
    source_fps: float,
) -> int:
    """Native source-clip frame shown as timeline frame ``played`` of a conformed clip.

    Mirrors ``clip_command``: ``-ss in_point`` keeps source frames from the first one at or after
    ``in_point``; ``fps={fps}`` (round=near) starts its output grid at that frame's tick and shows
    the latest source frame whose rounded tick is not past each output tick; then
    ``trim=start_frame=1`` drops one *timeline* frame, not one source frame. Verified frame-exact
    against ffmpeg for 16/24/25/30 fps sources conformed to 24 fps, except on exact half-tick ties
    that depend on the container's timestamp precision.

    At equal rates this is ``ceil(in_point * fps) + drop + played``: an in-point between frames
    plays the *next* source frame first, which ``round(in_point * fps)`` got wrong whenever the
    fractional frame was below one half.
    """
    fps_val = float(fps)
    if (
        fps_val <= 0
        or not math.isfinite(fps_val)
        or not math.isfinite(source_fps)
        or source_fps <= 0
    ):
        return 0
    start = max(0.0, in_point) if math.isfinite(in_point) else 0.0
    # Past 2**52 source frames a float can no longer tell idx from idx + 1, so the settle loops
    # below would never move: treat such (corrupt-probe) inputs as the clip start.
    if not start * source_fps < _MAX_EXACT_FRAME_INDEX:
        return 0

    def tick(idx: int) -> int:
        return math.floor((idx / source_fps - start) * fps_val + 0.5)

    first = max(0, math.ceil(start * source_fps - 1e-9))
    target = tick(first) + max(0, played) + (1 if drop_first_frame else 0)
    # Closed form for the last source frame whose tick is <= target, then settle float error with
    # the exact predicate (O(1): a probed rate such as 90000 fps must not make this a long scan).
    # The settle steps are bounded so no float corner case can turn them into an endless loop.
    idx = max(first, math.ceil((start + (target + 0.5) / fps_val) * source_fps) - 1)
    for _ in range(_SOURCE_FRAME_SETTLE_STEPS):
        if tick(idx + 1) > target:
            break
        idx += 1
    for _ in range(_SOURCE_FRAME_SETTLE_STEPS):
        if idx <= first or tick(idx) <= target:
            break
        idx -= 1
    return idx


def _attempt_sync_delay_is_trusted(video: Attempt) -> bool:
    """True unless ``video.qc`` proves the recorded lag came only from raw mouth-vs-RMS tracking."""
    if video.qc is None:
        return True
    sync_check = next((c for c in video.qc.checks if c.name == "lipsync"), None)
    if sync_check is None:
        return True
    return lipsync_mod.is_trusted_sync_delay_metrics(sync_check.metrics)


def clip_timing(
    shot: Shot, video: Attempt, still: Attempt | None, *, sync_delay_compensation: bool
) -> ClipTiming:
    """Timing of ``shot``'s clip ``video`` as assembly will play it."""
    base_head = shot.audio_slice.head_handle
    tail = max(0.0, shot.audio_slice.end - shot.end)
    used_handoff = (
        shot.index > 0
        and shot.continuity is ContinuityMode.CONTINUE
        and still is not None
        and still.strategy is RetryStrategy.HANDOFF
    )
    raw_preroll = getattr(video, "preroll_seconds", 0.0)
    preroll = (
        round(float(raw_preroll), 4)
        if (
            shot.type is not ShotType.LIPSYNC
            and not used_handoff
            and isinstance(raw_preroll, (int, float))
            and not isinstance(raw_preroll, bool)
            and math.isfinite(raw_preroll)
            and raw_preroll > 0.0
        )
        else 0.0
    )
    if used_handoff:
        raw_offset = 0.0
    elif shot.type is ShotType.LIPSYNC:
        raw_offset = (
            video.sync_delay_seconds
            if (sync_delay_compensation and _attempt_sync_delay_is_trusted(video))
            else 0.0
        )
    else:
        raw_offset = video.optimal_in_offset
    if not math.isfinite(raw_offset):
        raw_offset = 0.0
    # Clamp offset to [-base_head, tail] so optimal_in_offset never shifts back into discarded
    # leading I2V pre-roll.
    delay = round(max(-base_head, min(tail, raw_offset)), 4)
    continuity = shot.continuity
    if continuity is ContinuityMode.CONTINUE and not used_handoff:
        # A fresh (non-handoff) still makes the join a plain cut: no seam treatment applies.
        continuity = ContinuityMode.CUT
    return ClipTiming(
        in_point=max(0.0, base_head + preroll + delay),
        sync_delay=delay,
        drop_first_frame=used_handoff and base_head == 0.0,
        continuity=continuity,
    )


_MIN_TRIMMED_UPSCALE_FRAMES = 21
_MIN_TRIM_SAVED_FRAMES = 4
_MIN_SANE_TRIM_FPS = 1.0
_MAX_SANE_TRIM_FPS = 240.0
# Distinguish NTSC pull-down mismatches (e.g. 23.976 vs 24.0, diff ~0.024) from container jitter
# around a rational rate (e.g. 23.976 vs 24000/1001, diff ~0.000024).
_SAME_FPS_TOLERANCE = 0.005


def _is_sane_trim_fps(fps: float | None) -> bool:
    return (
        fps is not None
        and not isinstance(fps, bool)
        and math.isfinite(fps)
        and _MIN_SANE_TRIM_FPS <= fps <= _MAX_SANE_TRIM_FPS
    )


def _info_frame_count(info: media.MediaInfo | None) -> int:
    if info is None:
        return 0
    if info.nb_frames is not None and info.nb_frames > 0:
        return info.nb_frames
    if _is_sane_trim_fps(info.fps) and info.duration > 0.0 and math.isfinite(info.duration):
        assert info.fps is not None
        return max(0, round(info.duration * info.fps))
    return 0


def _probe_raw_frame_count(path: Path | None) -> int | None:
    if path is None or not path_is_file(path):
        return None
    try:
        if path.stat().st_size < 64:
            return None
        count = _info_frame_count(media.probe(path))
        return count if count > 0 else None
    except (MVDError, OSError, AttributeError):
        return None


def _rebase_seek_seconds(
    orig_in_point: float,
    start_frame: int,
    source_fps: float,
    timeline_rate: Fraction,
    *,
    dest_frame: int = 0,
) -> float:
    """Rebase a raw-clip seek timestamp into a trimmed or packed-segment upscaled clip."""
    orig_in_exec = _truncate_seek_seconds(max(0.0, orig_in_point))
    orig_first = source_frame_index(orig_in_exec, False, 0, timeline_rate, source_fps)
    rel_frame = dest_frame + max(0, orig_first - start_frame)
    if abs(source_fps - float(timeline_rate)) <= _SAME_FPS_TOLERANCE:
        return _truncate_seek_seconds(rel_frame / source_fps)
    local_in = max(0.0, orig_in_exec - start_frame / source_fps)
    raw_rebased = dest_frame / source_fps + local_in
    rebased = _truncate_seek_seconds(raw_rebased)
    got = source_frame_index(rebased, False, 0, timeline_rate, source_fps)
    if got < rel_frame:
        bumped = round(rebased + 0.0001, 4)
        if source_frame_index(bumped, False, 0, timeline_rate, source_fps) == rel_frame:
            return bumped
        return _truncate_seek_seconds(rel_frame / source_fps)
    if got > rel_frame:
        return _truncate_seek_seconds(rel_frame / source_fps)
    return rebased


def _merge_frame_intervals(
    intervals: Sequence[tuple[int, int]], *, min_gap: int
) -> list[tuple[int, int]]:
    """Merge sorted/unsorted half-open ``[start, end)`` intervals separated by ``< min_gap``."""
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e < min_gap:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _build_disjoint_upscale_window(
    span_bounds: Sequence[tuple[int, int, float]],
    *,
    same_rate: bool,
    source_fps: float,
    clip_frames: int,
    pad: int,
) -> UpscaleWindow | None:
    """Build a multi-segment ``UpscaleWindow`` skipping unused interior frame gaps."""
    padded: list[tuple[int, int]] = []
    for first_src, end_src, in_exec in span_bounds:
        if first_src >= clip_frames:
            continue
        clamped_end = min(clip_frames, max(first_src + 1, end_src))
        seg_s = max(0, first_src - pad)
        if not same_rate:
            phase_anchor = max(0, math.floor(in_exec * source_fps + 1e-9))
            seg_s = min(seg_s, phase_anchor)
        seg_e = min(clip_frames, clamped_end + pad)
        padded.append((seg_s, seg_e))
    merged = _merge_frame_intervals(padded, min_gap=_MIN_TRIM_SAVED_FRAMES)
    if len(merged) < 2:
        return None

    # Expand short disjoint segments up to _MIN_TRIMMED_UPSCALE_FRAMES, then re-merge if they meet.
    expanded: list[tuple[int, int]] = []
    for seg_s, seg_e in merged:
        seg_len = seg_e - seg_s
        if seg_len < _MIN_TRIMMED_UPSCALE_FRAMES:
            deficit = _MIN_TRIMMED_UPSCALE_FRAMES - seg_len
            add_head = min(seg_s, deficit // 2)
            seg_s -= add_head
            deficit -= add_head
            add_tail = min(clip_frames - seg_e, deficit)
            seg_e += add_tail
            deficit -= add_tail
            if deficit > 0:
                seg_s = max(0, seg_s - deficit)
        expanded.append((seg_s, seg_e))
    merged = _merge_frame_intervals(expanded, min_gap=_MIN_TRIM_SAVED_FRAMES)
    if len(merged) < 2 or len(merged) > 32:
        return None
    if any(e - s < _MIN_TRIMMED_UPSCALE_FRAMES for s, e in merged):
        return None
    packed_frames = sum(e - s for s, e in merged)
    if clip_frames - packed_frames < _MIN_TRIM_SAVED_FRAMES:
        return None

    segments: list[UpscaleSegment] = []
    dest = 0
    for seg_s, seg_e in merged:
        length = seg_e - seg_s
        segments.append(UpscaleSegment(start_frame=seg_s, frames=length, dest_frame=dest))
        dest += length
    min_needed = min(s for s, _, _ in span_bounds if s < clip_frames)
    max_needed = min(clip_frames, max(max(s + 1, e) for s, e, _ in span_bounds if s < clip_frames))
    return UpscaleWindow(
        start_frame=segments[0].start_frame,
        frames=packed_frames,
        margin_head=max(0, min_needed - segments[0].start_frame),
        margin_tail=max(0, (segments[-1].start_frame + segments[-1].frames) - max_needed),
        source_fps=source_fps,
        segments=segments,
    )


def _window_from_frame_spans(
    spans: Sequence[tuple[float, bool, int]],
    *,
    fps: int | Fraction,
    source_fps: float,
    clip_frames: int,
    margin_frames: int,
    allow_disjoint: bool = False,
) -> UpscaleWindow | None:
    """Compute a minimal ``UpscaleWindow`` covering all played ``spans``.

    Each span is ``(in_point_seconds, drop_first_frame, total_timeline_frames)`` in raw-clip
    coordinates. Supports both equal-FPS and cross-FPS clips (for example 12 or 16 fps sources
    conformed to a 24 fps timeline), expanding short windows up to
    ``_MIN_TRIMMED_UPSCALE_FRAMES`` when the source is long enough so temporal upscalers always
    receive enough frames without falling back to the full untrimmed clip. When
    ``allow_disjoint`` is True and spans leave unused interior gaps >= ``_MIN_TRIM_SAVED_FRAMES``,
    returns a segmented ``UpscaleWindow`` so unused interior frames are never upscaled.
    """
    fps_val = float(fps)
    if (
        not spans
        or isinstance(clip_frames, bool)
        or isinstance(margin_frames, bool)
        or clip_frames < _MIN_TRIMMED_UPSCALE_FRAMES
        or not _is_sane_trim_fps(source_fps)
        or not _is_sane_trim_fps(fps_val)
    ):
        return None
    same_rate = abs(source_fps - fps_val) <= _SAME_FPS_TOLERANCE
    needed_start: int | None = None
    needed_end: int | None = None
    earliest_in: float | None = None
    span_bounds: list[tuple[int, int, float]] = []
    for raw_in, drop_first, span_frames in spans:
        if isinstance(span_frames, bool) or span_frames <= 0 or isinstance(raw_in, bool):
            continue
        in_exec = _truncate_seek_seconds(raw_in if math.isfinite(raw_in) and raw_in > 0.0 else 0.0)
        first_src = source_frame_index(in_exec, False, 0, fps, source_fps)
        last_src = source_frame_index(
            in_exec,
            drop_first,
            max(1, span_frames) - 1,
            fps,
            source_fps,
        )
        # Keep 1 extra tail frame on cross-FPS sources to absorb exact half-tick ties.
        end_src = last_src + 1 + (0 if same_rate else 1)
        span_bounds.append((first_src, end_src, in_exec))
        if needed_start is None or first_src < needed_start:
            needed_start = first_src
        if needed_end is None or end_src > needed_end:
            needed_end = end_src
        if earliest_in is None or in_exec < earliest_in:
            earliest_in = in_exec
    if needed_start is None or needed_end is None or earliest_in is None:
        return None
    if needed_start >= clip_frames:
        return None
    pad = max(0, margin_frames)
    if allow_disjoint and len(span_bounds) >= 2:
        disjoint = _build_disjoint_upscale_window(
            span_bounds,
            same_rate=same_rate,
            source_fps=source_fps,
            clip_frames=clip_frames,
            pad=pad,
        )
        if disjoint is not None:
            return disjoint
    clamped_end = min(clip_frames, max(needed_start + 1, needed_end))
    win_start = max(0, needed_start - pad)
    if not same_rate:
        # Keep win_start <= floor(earliest_in * source_fps) so rebased -ss stays >= 0 and
        # preserves the exact cross-FPS resampling phase even when margin_frames == 0.
        phase_anchor = max(0, math.floor(earliest_in * source_fps + 1e-9))
        win_start = min(win_start, phase_anchor)
    win_end = min(clip_frames, clamped_end + pad)
    win_frames = win_end - win_start
    if win_frames < _MIN_TRIMMED_UPSCALE_FRAMES:
        deficit = _MIN_TRIMMED_UPSCALE_FRAMES - win_frames
        add_head = min(win_start, deficit // 2)
        win_start -= add_head
        deficit -= add_head
        add_tail = min(clip_frames - win_end, deficit)
        win_end += add_tail
        deficit -= add_tail
        if deficit > 0:
            extra_head = min(win_start, deficit)
            win_start -= extra_head
            deficit -= extra_head
        win_frames = win_end - win_start
        if win_frames < _MIN_TRIMMED_UPSCALE_FRAMES:
            return None
    if clip_frames - win_frames < _MIN_TRIM_SAVED_FRAMES:
        return None
    return UpscaleWindow(
        start_frame=win_start,
        frames=win_frames,
        margin_head=needed_start - win_start,
        margin_tail=max(0, win_end - clamped_end),
        source_fps=source_fps,
    )


def played_window(
    shot: Shot,
    video: Attempt,
    still: Attempt | None,
    *,
    fps: int | Fraction,
    source_fps: float,
    clip_frames: int,
    frames: int,
    margin_frames: int,
    sync_delay_compensation: bool,
    extra_frames: int = 0,
) -> UpscaleWindow | None:
    """Source-frame slice played by assembly plus ``margin_frames`` safety padding per side.

    Returns ``None`` when trimming is unsafe or saves too few frames (insane frame rates, clip
    shorter than ``_MIN_TRIMMED_UPSCALE_FRAMES``, or fewer than ``_MIN_TRIM_SAVED_FRAMES`` saved).
    """
    if (
        isinstance(frames, bool)
        or isinstance(extra_frames, bool)
        or frames <= 0
        or extra_frames < 0
    ):
        return None
    timing = clip_timing(shot, video, still, sync_delay_compensation=sync_delay_compensation)
    return _window_from_frame_spans(
        [(timing.in_point, timing.drop_first_frame, frames + extra_frames)],
        fps=fps,
        source_fps=source_fps,
        clip_frames=clip_frames,
        margin_frames=margin_frames,
    )


def _apply_upscaled_window_to_plan(
    plan: ClipPlan,
    upscaled_path: Path,
    win: UpscaleWindow | None,
    timeline_rate: Fraction,
) -> ClipPlan:
    """Swap ``plan`` onto ``upscaled_path``, rebasing seek and tail handles for ``win``."""
    if win is None:
        return replace(plan, source=upscaled_path, actual_fps=None)
    if (
        isinstance(win.start_frame, bool)
        or isinstance(win.frames, bool)
        or win.start_frame < 0
        or win.frames < 1
        or not _is_sane_trim_fps(win.source_fps)
    ):
        log.warning(
            "%s: invalid upscaled window (%r); using untrimmed source",
            plan.shot_id,
            win,
        )
        return plan
    orig_in = max(0.0, plan.head_handle + plan.sync_delay)
    orig_in_exec = _truncate_seek_seconds(orig_in)
    orig_first = source_frame_index(orig_in_exec, False, 0, timeline_rate, win.source_fps)
    orig_last = source_frame_index(
        orig_in_exec,
        plan.drop_first_frame,
        max(1, plan.frames) - 1,
        timeline_rate,
        win.source_fps,
    )
    raw_segments = getattr(win, "segments", None)
    if raw_segments:
        expected_dest = 0
        prev_end = -1
        matched_seg: UpscaleSegment | None = None
        last_idx = len(raw_segments) - 1
        for seg_idx, seg in enumerate(raw_segments):
            if (
                not isinstance(seg, UpscaleSegment)
                or isinstance(seg.start_frame, bool)
                or isinstance(seg.frames, bool)
                or isinstance(seg.dest_frame, bool)
                or seg.start_frame < 0
                or seg.frames < 1
                or seg.dest_frame != expected_dest
                or seg.start_frame < prev_end
            ):
                log.warning(
                    "%s: invalid upscaled window segments (%r); using untrimmed source",
                    plan.shot_id,
                    win,
                )
                return plan
            seg_end = seg.start_frame + seg.frames
            if matched_seg is None and seg.start_frame <= orig_first:
                if orig_last < seg_end:
                    matched_seg = seg
                elif seg_idx == last_idx:
                    raw_frames = (
                        _probe_raw_frame_count(plan.source) if plan.source is not None else None
                    )
                    if raw_frames is not None and seg_end >= raw_frames:
                        matched_seg = seg
            prev_end = seg_end
            expected_dest += seg.frames
        if expected_dest != win.frames or matched_seg is None:
            log.warning(
                "%s: upscaled segments do not cover needed frames [%d..%d]; using untrimmed source",
                plan.shot_id,
                orig_first,
                orig_last,
            )
            return plan
        new_head_handle = _rebase_seek_seconds(
            orig_in_exec,
            matched_seg.start_frame,
            win.source_fps,
            timeline_rate,
            dest_frame=matched_seg.dest_frame,
        )
        seg_end = matched_seg.start_frame + matched_seg.frames
        rem_src_frames = max(0, seg_end - (orig_last + 1))
        eff_tail = max(0.0, plan.tail_handle - max(0.0, plan.sync_delay))
        new_tail_handle = round(min(eff_tail, rem_src_frames / win.source_fps), 4)
        return replace(
            plan,
            source=upscaled_path,
            head_handle=new_head_handle,
            sync_delay=0.0,
            tail_handle=new_tail_handle,
            actual_fps=None,
        )
    win_end = win.start_frame + win.frames
    if orig_first < win.start_frame:
        log.warning(
            "%s: upscaled window [%d..%d) starts after needed frame %d; using untrimmed source",
            plan.shot_id,
            win.start_frame,
            win_end,
            orig_first,
        )
        return plan
    if orig_last >= win_end:
        raw_frames = _probe_raw_frame_count(plan.source) if plan.source is not None else None
        if raw_frames is None or win_end < raw_frames:
            log.warning(
                "%s: upscaled window [%d..%d) ends before needed frame %d; using untrimmed source",
                plan.shot_id,
                win.start_frame,
                win_end,
                orig_last,
            )
            return plan
    new_head_handle = _rebase_seek_seconds(
        orig_in_exec, win.start_frame, win.source_fps, timeline_rate
    )
    rem_src_frames = max(0, win_end - (orig_last + 1))
    eff_tail = max(0.0, plan.tail_handle - max(0.0, plan.sync_delay))
    new_tail_handle = round(min(eff_tail, rem_src_frames / win.source_fps), 4)
    return replace(
        plan,
        source=upscaled_path,
        head_handle=new_head_handle,
        sync_delay=0.0,
        tail_handle=new_tail_handle,
        actual_fps=None,
    )


def _apply_upscaled_sources(
    plans: Sequence[ClipPlan],
    project: Project,
    manifest: Manifest,
    timeline_rate: Fraction,
) -> list[ClipPlan]:
    """Rebase raw-source ``ClipPlan`` entries (including intercut sub-clips) onto upscaled clips."""
    shots_by_id = {s.id: s for s in manifest.shots}
    resolved: list[ClipPlan] = []
    for plan in plans:
        if not plan.is_video or plan.source is None:
            resolved.append(plan)
            continue
        parent_id = plan.source_shot_id or plan.shot_id
        shot = shots_by_id.get(parent_id)
        if shot is None:
            resolved.append(plan)
            continue
        video = shot.video.selected or shot.video.best_attempt()
        if (
            video is None
            or not shot.video.upscaled_path
            or shot.video.upscaled_from_attempt != video.number
        ):
            resolved.append(plan)
            continue
        upscaled_path = project.path(shot.video.upscaled_path)
        if not path_is_file(upscaled_path):
            resolved.append(plan)
            continue
        resolved.append(
            _apply_upscaled_window_to_plan(
                plan,
                upscaled_path,
                shot.video.upscaled_window,
                timeline_rate,
            )
        )
    return resolved


def _last_vocal_end_seconds(analysis: Analysis) -> float:
    """Latest finite vocal/lyric/word timestamp in ``analysis`` (0.0 if instrumental)."""
    word_spans = analysis.cut_features.word_spans if analysis.cut_features is not None else ()
    vocal_ends = [
        float(sp.end)
        for sp in (*analysis.vocal_windows, *analysis.vocal_turns, *word_spans)
        if math.isfinite(sp.start) and math.isfinite(sp.end) and sp.end > sp.start
    ] + [
        float(ln.end)
        for ln in analysis.lyric_lines
        if ln.start is not None
        and ln.end is not None
        and math.isfinite(ln.start)
        and math.isfinite(ln.end)
        and ln.end > ln.start
        and ln.text.strip()
    ]
    return max(vocal_ends, default=0.0)


def resolve_hit_aligned_end_seconds(
    analysis: Analysis | None,
    planned_duration: float,
    *,
    min_trim_seconds: float = 0.5,
    vocal_tail_clearance: float = 0.35,
) -> float | None:
    """Resolve a hit-aligned ending timestamp for songs with a decaying non-vocal outro tail."""
    if (
        analysis is None
        or analysis.cut_features is None
        or analysis.cut_features.tail_start is None
        or not math.isfinite(planned_duration)
        or planned_duration <= 0.5
    ):
        return None
    tail_start = float(analysis.cut_features.tail_start)
    if not math.isfinite(tail_start) or tail_start <= 0.0 or tail_start >= planned_duration:
        return None

    last_vocal = _last_vocal_end_seconds(analysis)
    min_safe = (last_vocal + max(0.0, vocal_tail_clearance)) if last_vocal > 0.0 else 0.0
    if min_safe >= planned_duration - min_trim_seconds + 1e-6:
        return None

    cf = analysis.cut_features
    floor_t = max(tail_start - 0.1, min_safe)
    beats = [
        (idx, float(b))
        for idx, b in enumerate(analysis.beats)
        if math.isfinite(b) and floor_t <= float(b) < planned_duration
    ]
    cadences = [float(c) for c in cf.cadences if math.isfinite(c)]
    strong = [
        b
        for idx, b in beats
        if (
            idx < len(cf.beat_strength)
            and math.isfinite(cf.beat_strength[idx])
            and cf.beat_strength[idx] >= 0.35
        )
        or (
            idx < len(cf.beat_crash)
            and math.isfinite(cf.beat_crash[idx])
            and cf.beat_crash[idx] >= 0.35
        )
        or any(abs(b - c) <= 0.15 for c in cadences)
    ]
    if strong:
        target = max(strong)
    else:
        tail_beats = [b for _, b in beats if b >= max(tail_start, min_safe) - 1e-3]
        target = tail_beats[0] if tail_beats else max(tail_start, min_safe)

    target = max(target, min_safe)
    if target < 0.5 or (planned_duration - target) < min_trim_seconds - 1e-6:
        return None
    return round(target, 4)


def _apply_hit_aligned_ending(
    active_plans: Sequence[ClipPlan],
    analysis: Analysis | None,
    timeline_rate: Fraction,
    *,
    enabled: bool = True,
) -> tuple[list[ClipPlan], int]:
    """Trim trailing dead outro frames to land cleanly on the song's final musical hit."""
    plans = list(active_plans)
    total_frames = sum(p.frames for p in plans)
    if not enabled or not plans or analysis is None or total_frames <= 1:
        return plans, 0
    planned_dur = float(Fraction(total_frames, 1) / timeline_rate)
    target_end = resolve_hit_aligned_end_seconds(analysis, planned_dur)
    if target_end is None:
        return plans, 0
    target_frames = seconds_to_frames(target_end, timeline_rate)
    if target_frames <= 0 or target_frames >= total_frames:
        return plans, 0

    min_tail_frames = max(2, round(0.25 * float(timeline_rate)))
    last_vocal = _last_vocal_end_seconds(analysis)
    min_safe = (last_vocal + 0.35) if last_vocal > 0.0 else 0.0
    trimmed: list[ClipPlan] = []
    remaining = target_frames
    for plan in plans:
        if remaining <= 0:
            break
        if plan.frames <= remaining:
            trimmed.append(plan)
            remaining -= plan.frames
        else:
            if trimmed and remaining < min_tail_frames:
                prev_dur = float(Fraction(sum(p.frames for p in trimmed), 1) / timeline_rate)
                if prev_dur >= max(0.5, min_safe):
                    break
            trimmed.append(replace(plan, frames=remaining))
            break
    trimmed_frames = total_frames - sum(p.frames for p in trimmed)
    if not trimmed or trimmed_frames <= 0:
        return plans, 0
    log.info(
        "Hit-aligned ending trimmed %d trailing outro frame(s) (%.2fs -> %.2fs)",
        trimmed_frames,
        planned_dur,
        float(Fraction(sum(p.frames for p in trimmed), 1) / timeline_rate),
    )
    return trimmed, trimmed_frames


def _apply_mix_tail_extension(
    active_plans: Sequence[ClipPlan],
    mix: Path | None,
    timeline_rate: Fraction,
) -> tuple[list[ClipPlan], int, float | None]:
    """Extend the last clip when ``mix`` exceeds the planned frame grid by 20-250 ms."""
    plans = list(active_plans)
    if not plans or mix is None:
        return plans, 0, None
    timeline_fps_f = float(timeline_rate)
    total_planned_frames = sum(p.frames for p in plans)
    planned_dur = float(Fraction(total_planned_frames, 1) / timeline_rate)
    extra_tail_frames = 0
    mix_duration: float | None = None
    try:
        mix_info = media.probe(mix) if mix.is_file() and mix.stat().st_size >= 64 else None
        if mix_info is not None and mix_info.duration > 0.0 and math.isfinite(mix_info.duration):
            mix_duration = mix_info.duration
            shortfall = mix_info.duration - planned_dur
            if 0.02 <= shortfall <= 0.25:
                target_total_frames = max(
                    total_planned_frames,
                    math.ceil(mix_info.duration * timeline_fps_f - 1e-6),
                )
                extra_tail_frames = target_total_frames - total_planned_frames
                if extra_tail_frames > 0:
                    last_plan = plans[-1]
                    plans[-1] = replace(last_plan, frames=last_plan.frames + extra_tail_frames)
    except (MVDError, OSError, AttributeError) as exc:
        # An unreadable/unprobeable mix only disables the optional tail extension; assembly
        # (and pre-upscale planning) proceed on the planned frame grid.
        log.debug("Skipping mix tail extension: could not probe mix %s (%s)", mix, exc)
    return plans, extra_tail_frames, mix_duration


def resolve_section_transition(
    prev_plan: ClipPlan,
    next_plan: ClipPlan,
    video_cfg: VideoConfig,
    *,
    assembly_genre: str | None = None,
) -> str | None:
    """Resolve an elevated transition on structural song-section boundaries when enabled.

    Returns ``None`` inside the same section, on ``CONTINUE`` seams, after FLF2V end-frame shots,
    when ``video_cfg.section_transition == 'none'``, or when ``next_plan`` already carries an
    explicit non-cut ``transition_in``.
    """
    mode = video_cfg.section_transition
    if mode == "none":
        return None
    if next_plan.continuity is ContinuityMode.CONTINUE or prev_plan.has_end_frame:
        return None
    if next_plan.transition_in not in (None, "cut"):
        return None
    prev_sec = _base_section_name(prev_plan.section)
    next_sec = _base_section_name(next_plan.section)
    if not prev_sec or not next_sec or prev_sec == next_sec:
        return None
    if mode != "auto":
        return mode

    genre_key = (assembly_genre or "").strip().lower()
    energy_delta = next_plan.intensity - prev_plan.intensity
    if _OUTRO_SECTION_RE.search(next_sec) or (
        energy_delta <= -0.25 and next_plan.intensity <= 0.45
    ):
        return "dip_black"
    if (
        lyrics_mod.is_hook_section(next_sec)
        or _DROP_SECTION_RE.search(next_sec)
        or (energy_delta >= 0.20 and next_plan.intensity >= 0.65)
    ):
        if genre_key in _FLASH_GENRES:
            return "flash"
        if genre_key in _WHIP_GENRES:
            return "whip"
        return "blend"
    if next_plan.intensity < 0.55:
        return "blend"
    if genre_key in _WHIP_GENRES or genre_key in _FLASH_GENRES:
        return "whip"
    return "blend"


def _compute_xfade_overlaps(
    active_plans: Sequence[ClipPlan],
    video_cfg: VideoConfig,
    timeline_rate: Fraction,
    *,
    assembly_tempo: float | None,
    assembly_genre: str | None,
) -> list[tuple[int, str | None]]:
    """Compute beat-preserving xfade tail overlap frames and transition name for each clip."""
    timeline_fps_f = float(timeline_rate)

    overlaps: list[tuple[int, str | None]] = []
    for idx, plan in enumerate(active_plans):
        is_last = idx == len(active_plans) - 1
        next_plan = active_plans[idx + 1] if not is_last else None
        next_frames = next_plan.frames if next_plan is not None else 0
        next_is_continue = next_plan is not None and next_plan.continuity is ContinuityMode.CONTINUE
        section_t = (
            resolve_section_transition(plan, next_plan, video_cfg, assembly_genre=assembly_genre)
            if next_plan is not None
            else None
        )
        if next_plan is not None:
            eff_transition = section_t or next_plan.transition_in or video_cfg.transition
            pair_name = _XFADE_MAP.get(eff_transition)
            if section_t is not None or next_plan.transition_in is not None:
                pair_seconds = auto_transition_seconds(
                    video_cfg,
                    transition=eff_transition,
                    tempo_bpm=assembly_tempo,
                    genre=assembly_genre,
                )
            else:
                pair_seconds = video_cfg.transition_seconds
        else:
            pair_name = None
            pair_seconds = 0.0
        if (
            pair_name is not None
            and pair_seconds > 0.0
            and not is_last
            and not next_is_continue
            and plan.frames >= 3
            and next_frames >= 3
        ):
            xfade_frames = max(1, round(pair_seconds * timeline_fps_f))
            overlap = min(xfade_frames, plan.frames // 3, next_frames // 3)
            if plan.is_video:
                avail_tail = max(
                    0, round((plan.tail_handle - max(0.0, plan.sync_delay)) * timeline_fps_f)
                )
                probed_total = _probe_source_timeline_frames(plan, timeline_rate)
                if probed_total is not None:
                    c_frame = source_frame_index(
                        max(0.0, plan.head_handle + plan.sync_delay),
                        plan.drop_first_frame,
                        0,
                        timeline_rate,
                        timeline_fps_f,
                    )
                    avail_tail = min(avail_tail, max(0, probed_total - c_frame - plan.frames))
                overlap = min(overlap, avail_tail)
            if overlap < _MIN_XFADE_FRAMES:
                overlap = 0
        else:
            overlap = 0
        overlaps.append((overlap, pair_name if overlap > 0 else None))
    return overlaps


def _will_intercut(video_cfg: VideoConfig, manifest: Manifest, analysis: Analysis | None) -> bool:
    """Whether ``assemble()`` will run ``intercut_plans`` for this manifest.

    Shared by assembly and pre-upscale window planning so both always slice identical
    sub-clips: explicit multi-take coverage groups are intercut even without analysis or with
    ``assembly_intercut`` off; beat-driven intercutting otherwise needs the analysis.
    """
    has_coverage_groups = any((s.coverage_group or "").strip() for s in manifest.shots)
    wants = video_cfg.assembly_intercut or video_cfg.multi_take_coverage or has_coverage_groups
    return bool(wants and (analysis is not None or has_coverage_groups))


def plan_upscale_windows(
    project: Project,
    manifest: Manifest,
    source_infos: Mapping[str, media.MediaInfo | None],
    *,
    force: bool = False,
    margin_frames: int | None = None,
    unused_shot_ids_out: set[str] | None = None,
    intercut_shot_ids_out: set[str] | None = None,
) -> dict[str, UpscaleWindow | None]:
    """Compute exact pre-upscale trim windows matching assembly (including intercut and xfade).

    Simulates the exact raw-source edit plan ``assemble()`` will execute — including
    ``intercut_plans`` sub-clip slicing, mix-tail extension, and beat-preserving xfade tail
    borrowing — so every shot in ``source_infos`` keeps all frames played on screen plus safety
    margins while dropping unused handles and unused coverage frames before upscaling.
    """
    video_cfg = project.config.video
    timeline_rate = effective_frame_rate(manifest, video_cfg)
    pad = (
        project.config.upscale.trim_margin_frames
        if margin_frames is None
        else max(0, margin_frames)
    )
    analysis: Analysis | None = None
    try:
        analysis = project.load_analysis()
    except Exception as exc:  # noqa: BLE001
        if video_cfg.assembly_intercut and not _will_intercut(video_cfg, manifest, None):
            log.warning(
                "Skipping pre-upscale trimming: assembly_intercut requires analysis (%s)", exc
            )
            return {}
    if (
        video_cfg.assembly_intercut
        and analysis is None
        and not _will_intercut(video_cfg, manifest, None)
    ):
        return {}

    assembly_tempo = (
        analysis.tempo_bpm
        if analysis is not None and math.isfinite(analysis.tempo_bpm) and analysis.tempo_bpm > 0.0
        else None
    )
    assembly_genre = (
        genre_mod.resolve_genre_name(analysis, project.config.music.genre)
        if analysis is not None or project.config.music.genre != "auto"
        else None
    )

    base_plans = plan_clips(project, manifest, force=True, draft=True)
    raw_video_ids = {p.shot_id for p in base_plans if p.is_video and p.source is not None}
    plans = list(base_plans)
    if _will_intercut(video_cfg, manifest, analysis):
        plans = intercut_plans(
            plans,
            manifest,
            analysis,
            min_intensity=video_cfg.assembly_intercut_min_intensity,
            anticipation_frames=video_cfg.assembly_intercut_anticipation_frames,
            fps_rate=timeline_rate,
        )
    if intercut_shot_ids_out is not None:
        for s in manifest.shots:
            if (s.coverage_group or "").strip():
                intercut_shot_ids_out.add(s.id)
        for p in plans:
            if p.source_shot_id and p.source_shot_id != p.shot_id:
                intercut_shot_ids_out.add(p.source_shot_id)
    plans = apply_tail_cutaway_plans(
        plans,
        manifest,
        fps_rate=timeline_rate,
        cover_pool=base_plans,
    )
    active_plans = [p for p in plans if p.frames > 0]
    mix_path: Path | None = None
    with suppress(ConfigError, OSError):
        candidate_mix = project.input_path(project.config.inputs.mix, "mix")
        if candidate_mix.is_file():
            mix_path = candidate_mix
    active_plans, hit_trimmed_frames = _apply_hit_aligned_ending(
        active_plans,
        analysis,
        timeline_rate,
        enabled=video_cfg.hit_aligned_ending,
    )
    if hit_trimmed_frames == 0:
        active_plans, _, _ = _apply_mix_tail_extension(active_plans, mix_path, timeline_rate)
    overlaps = _compute_xfade_overlaps(
        active_plans,
        video_cfg,
        timeline_rate,
        assembly_tempo=assembly_tempo,
        assembly_genre=assembly_genre,
    )

    spans_by_shot: dict[str, list[tuple[float, bool, int]]] = {}
    for plan, (overlap, _) in zip(active_plans, overlaps):
        if not plan.is_video or plan.source is None:
            continue
        parent_id = plan.source_shot_id or plan.shot_id
        spans_by_shot.setdefault(parent_id, []).append(
            (
                max(0.0, plan.head_handle + plan.sync_delay),
                plan.drop_first_frame,
                plan.frames + overlap,
            )
        )

    timeline_frames_by_shot = dict(
        zip(
            (s.id for s in manifest.shots),
            frame_counts(manifest.shots, timeline_rate),
        )
    )
    windows: dict[str, UpscaleWindow | None] = {}
    for shot in manifest.shots:
        if shot.id not in source_infos:
            continue
        info = source_infos.get(shot.id)
        clip_frames = _info_frame_count(info)
        src_fps = info.fps if (info is not None and _is_sane_trim_fps(info.fps)) else 0.0
        assert src_fps is not None
        spans = spans_by_shot.get(shot.id)
        if spans:
            windows[shot.id] = _window_from_frame_spans(
                spans,
                fps=timeline_rate,
                source_fps=src_fps,
                clip_frames=clip_frames,
                margin_frames=pad,
                allow_disjoint=True,
            )
            continue
        if shot.id in raw_video_ids:
            # 0 frames of this video clip are used in the resolved assembly plan.
            windows[shot.id] = None
            if unused_shot_ids_out is not None:
                unused_shot_ids_out.add(shot.id)
            continue
        chosen = shot.video.selected or (shot.video.best_attempt() if force else None)
        if chosen is None:
            windows[shot.id] = None
            continue
        still_sel = shot.still.selected or shot.still.best_attempt()
        windows[shot.id] = played_window(
            shot,
            chosen,
            still_sel,
            fps=timeline_rate,
            source_fps=src_fps,
            clip_frames=clip_frames,
            frames=timeline_frames_by_shot.get(shot.id, 0),
            margin_frames=pad,
            sync_delay_compensation=video_cfg.sync_delay_compensation,
        )
    return windows


def plan_clips(
    project: Project, manifest: Manifest, force: bool, *, draft: bool = False
) -> list[ClipPlan]:
    blocked = [s.id for s in manifest.shots if not is_ready(s)]
    if blocked and not force:
        raise NotReadyError(
            f"{len(blocked)} shot(s) are unfinished or awaiting review: {', '.join(blocked[:12])}"
            f"{' ...' if len(blocked) > 12 else ''}. Finish them, or pass --force for a draft."
        )
    use_sync_delay = project.config.video.sync_delay_compensation
    step_down_fps = project.config.video.step_down_fps
    rate = effective_frame_rate(manifest, project.config.video)
    plans = []
    shots_list = manifest.shots
    for idx, (shot, frames) in enumerate(zip(shots_list, frame_counts(shots_list, rate))):
        shot_id = require_safe_id(shot.id, "shot id")
        next_is_continue = (
            idx + 1 < len(shots_list) and shots_list[idx + 1].continuity is ContinuityMode.CONTINUE
        )
        shot_static_camera = (
            not next_is_continue
            and shot.continuity is not ContinuityMode.CONTINUE
            and _shot_has_static_camera(shot)
        )
        shot_has_end_frame = bool(shot.end_frame_path or shot.requires_first_last_frame)
        if (shot.post_recolor_mask is None) != (shot.post_recolor_hex is None):
            raise ConfigError(
                f"{shot.id}: post_recolor_mask and post_recolor_hex must both be set or both "
                "be null."
            )
        recolor_mask: Path | None = None
        recolor_hex: str | None = None
        if shot.post_recolor_mask is not None and shot.post_recolor_hex is not None:
            candidate_mask = project.path(shot.post_recolor_mask)
            if not path_is_file(candidate_mask):
                raise ConfigError(
                    f"{shot.id}: post_recolor_mask not found or not a regular file: "
                    f"{shot.post_recolor_mask}"
                )
            if not isinstance(shot.post_recolor_hex, str) or not _HEX_COLOR_RE.match(
                shot.post_recolor_hex
            ):
                raise ConfigError(
                    f"{shot.id}: invalid post_recolor_hex {shot.post_recolor_hex!r}; "
                    "expected '#RRGGBB'."
                )
            recolor_mask = candidate_mask
            recolor_hex = shot.post_recolor_hex
        video = shot.video.selected or shot.video.best_attempt()
        still = shot.still.selected or shot.still.best_attempt()
        tail_handle = max(0.0, shot.audio_slice.end - shot.end)
        if video is not None and video.path:
            timing = clip_timing(shot, video, still, sync_delay_compensation=use_sync_delay)
            plan_head_handle = round(max(0.0, timing.in_point - timing.sync_delay), 4)
            plan_sync_delay = timing.sync_delay
            plan_tail_handle = tail_handle
            actual_fps = (
                float(video.actual_fps)
                if (
                    video.actual_fps is not None
                    and not isinstance(video.actual_fps, bool)
                    and math.isfinite(video.actual_fps)
                    and video.actual_fps > 0.0
                )
                else None
            )
            plan = ClipPlan(
                shot_id,
                frames,
                project.path(video.path),
                True,
                plan_head_handle,
                sync_delay=plan_sync_delay,
                drop_first_frame=timing.drop_first_frame,
                continuity=timing.continuity,
                tail_handle=plan_tail_handle,
                transition_in=shot.transition_in,
                actual_fps=actual_fps,
                step_down_fps=step_down_fps,
                post_recolor_mask=recolor_mask,
                post_recolor_hex=recolor_hex,
                is_live_action=is_live_action_attempt(video),
                grade_match=report_salvaged_by_grade(video.qc),
                section=shot.section,
                intensity=shot.intensity,
                static_camera=shot_static_camera,
                has_end_frame=shot_has_end_frame,
            )
            if (
                not draft
                and shot.video.upscaled_path
                and shot.video.upscaled_from_attempt == video.number
                and path_is_file(project.path(shot.video.upscaled_path))
            ):
                plan = _apply_upscaled_window_to_plan(
                    plan,
                    project.path(shot.video.upscaled_path),
                    shot.video.upscaled_window,
                    rate,
                )
            plans.append(plan)
        elif still is not None and still.path:  # draft: hold the still
            plans.append(
                ClipPlan(
                    shot_id,
                    frames,
                    project.path(still.path),
                    False,
                    0.0,
                    transition_in=shot.transition_in,
                    post_recolor_mask=recolor_mask,
                    post_recolor_hex=recolor_hex,
                    section=shot.section,
                    intensity=shot.intensity,
                    has_end_frame=shot_has_end_frame,
                )
            )
        else:  # draft: black placeholder
            plans.append(
                ClipPlan(
                    shot_id,
                    frames,
                    None,
                    False,
                    0.0,
                    transition_in=shot.transition_in,
                    section=shot.section,
                    intensity=shot.intensity,
                    has_end_frame=shot_has_end_frame,
                )
            )
    return plans


_MAX_INTERCUT_WINDOW_SECONDS = 3600.0
# Fewer than 3 frames leaves libx264 without B-frames (dts=0), which shifts PTS/DTS when
# concat-copied beside B-frame body pieces (duplicating a frame) and yields no visible dissolve
# at 1 frame. Fall back to a clean hard cut below this floor.
_MIN_XFADE_FRAMES = 3


def _partition_intercut_windows(
    run: list[tuple[Shot, ClipPlan]],
) -> list[list[tuple[Shot, ClipPlan]]]:
    """Split a long non-lipsync run into temporally local 2-3 shot intercut windows."""
    n = len(run)
    if n <= 3:
        return [run]
    windows: list[list[tuple[Shot, ClipPlan]]] = []
    idx = 0
    while idx < n:
        rem = n - idx
        size = 2 if rem in (2, 4) else 3
        windows.append(run[idx : idx + size])
        idx += size
    return windows


def _probe_source_timeline_frames(
    plan: ClipPlan,
    rate: Fraction,
) -> int | None:
    """Return actual available source frames in ``rate`` units when ``plan.source`` is readable."""
    if not plan.is_video or plan.source is None or not path_is_file(plan.source):
        return None
    try:
        if plan.source.stat().st_size < 64:
            return None
        info = media.probe(plan.source)
    except (MVDError, OSError, AttributeError):
        return None
    rate_f = float(rate)
    if rate_f <= 0.0:
        return None
    if info.nb_frames is not None and info.nb_frames > 0:
        src_fps = (
            float(plan.actual_fps)
            if (
                plan.actual_fps is not None
                and math.isfinite(plan.actual_fps)
                and plan.actual_fps > 0.0
            )
            else (
                info.fps
                if (info.fps is not None and math.isfinite(info.fps) and info.fps > 0.0)
                else rate_f
            )
        )
        return max(0, math.floor(info.nb_frames * rate_f / src_fps + 1e-6))
    if info.duration > 0.0 and math.isfinite(info.duration):
        return max(0, math.floor(info.duration * rate_f + 1e-6))
    return None


def _intercut_window(
    run: list[tuple[Shot, ClipPlan]],
    beats: list[float],
    fps: int | Fraction,
    *,
    tempo_bpm: float | None = None,
    min_intensity: float,
    anticipation_frames: int,
    used_ids: set[str],
    avoid_first_source: Path | None = None,
) -> list[ClipPlan]:
    """Beat-lock intercut one local 2-3 shot non-lipsync window, preserving exact frame count."""
    originals = [p for _, p in run]
    if len(run) < 2 or fps <= 0:
        return originals
    rate = as_frame_rate(fps)
    fps_f = float(rate)

    total_frames = sum(p.frames for p in originals)
    if total_frames <= 0:
        return originals

    first_cov_group = (run[0][0].coverage_group or "").strip()
    is_explicit_coverage = bool(
        first_cov_group and all((s.coverage_group or "").strip() == first_cov_group for s, _ in run)
    )

    weighted_intensity = sum(s.intensity * p.frames for s, p in run) / total_frames
    if not is_explicit_coverage and weighted_intensity < min_intensity:
        return originals

    run_start = run[0][0].start
    run_start_frame = seconds_to_frames(run_start, rate)
    run_end_frame = run_start_frame + total_frames
    run_end = run_end_frame / fps_f
    if run_end - run_start > _MAX_INTERCUT_WINDOW_SECONDS:
        return originals

    # Keep every intercut comfortably readable (>= 0.75s) so edits never feel stroby/jumpy,
    # while breaking up 3-4s B-roll holds that drag like slow motion.
    min_sub_frames = max(18, round(0.75 * fps_f))
    relaxed_min = max(12, round(0.50 * fps_f))

    explicit_cuts = (
        sorted(
            {
                t
                for s, _ in run
                for t in s.coverage_cut_times
                if not isinstance(t, bool)
                and math.isfinite(t)
                and run_start + 1e-3 < t < run_end - 1e-3
            }
        )
        if is_explicit_coverage
        else []
    )

    frame_edges = [run_start_frame]
    if explicit_cuts:
        for cut_t in explicit_cuts:
            cut_frame = seconds_to_frames(cut_t, rate) - anticipation_frames
            if (
                cut_frame - frame_edges[-1] >= min_sub_frames
                and run_end_frame - cut_frame >= min_sub_frames
            ):
                frame_edges.append(cut_frame)
    else:
        run_beats = sorted(
            {b for b in beats if math.isfinite(b) and run_start + 1e-3 < b < run_end - 1e-3}
        )
        if (
            len(run_beats) < 2
            and tempo_bpm is not None
            and math.isfinite(tempo_bpm)
            and 50.0 <= tempo_bpm <= 220.0
        ):
            step_s = 60.0 / tempo_bpm
            k = 1
            synth: list[float] = []
            while run_start + k * step_s < run_end - 1e-3:
                synth.append(run_start + k * step_s)
                k += 1
            run_beats = synth
        if len(run_beats) < 2:
            return originals

        beat_step_s = float(np.median(np.diff(run_beats)))
        step_pattern: tuple[int, ...]
        if beat_step_s >= 0.70:
            # Mid-tempo / ballad (<= 85 BPM): 2-beat hold alternating with 1-beat punch (~1.6s/0.8s)
            step_pattern = (
                (2, 1, 1) if (weighted_intensity >= 0.85 or is_explicit_coverage) else (2,)
            )
        elif weighted_intensity >= 0.85 or is_explicit_coverage:
            # Upbeat peak (120-160 BPM): 1-bar (~1.75s) anchor + two half-bar (~0.88s) punches
            step_pattern = (4, 2, 2)
        else:
            # Moderate-high energy: clean 1-bar (~1.75-2.0s) cuts
            step_pattern = (4,)

        pat_idx = 0
        beat_idx = step_pattern[0] - 1
        while beat_idx < len(run_beats):
            cut_frame = seconds_to_frames(run_beats[beat_idx], rate) - anticipation_frames
            if (
                cut_frame - frame_edges[-1] >= min_sub_frames
                and run_end_frame - cut_frame >= min_sub_frames
            ):
                frame_edges.append(cut_frame)
                pat_idx += 1
                beat_idx += step_pattern[pat_idx % len(step_pattern)]
            else:
                beat_idx += 1
    frame_edges.append(run_end_frame)
    if len(frame_edges) <= 2:
        return originals

    # Track per-source playback cursors in exact integer frames so repeated sub-cuts never
    # accumulate floating-point drift on 24 fps timelines.
    cursor_frames = [
        source_frame_index(max(0.0, p.head_handle + p.sync_delay), False, 0, rate, fps_f)
        for p in originals
    ]
    # Bound available frames strictly by actual probed source frames when readable (preventing
    # sub-clip cuts or xfade tail borrowing from running past EOF into tpad=stop_mode=clone),
    # or conservatively by shot.num_frames on synthetic manifest-only tests.
    remaining_frames: list[int] = []
    for (s, p), c_frame in zip(run, cursor_frames):
        eff_tail = max(0.0, p.tail_handle - max(0.0, p.sync_delay))
        tail_bonus = max(0, round((eff_tail - min(0.10, eff_tail)) * fps_f))
        probed_total = _probe_source_timeline_frames(p, rate)
        if probed_total is not None:
            avail_after_cursor = max(0, probed_total - c_frame)
            if avail_after_cursor < p.frames:
                return originals
            remaining_frames.append(min(p.frames + tail_bonus, avail_after_cursor))
        elif s.num_frames > p.frames:
            avail_after_cursor = max(p.frames, s.num_frames - c_frame)
            remaining_frames.append(min(p.frames + tail_bonus, avail_after_cursor))
        else:
            remaining_frames.append(p.frames)
    if any(r < min_sub_frames for r in remaining_frames):
        return originals

    slice_needs = [f_b - f_a for f_a, f_b in zip(frame_edges[:-1], frame_edges[1:])]
    rem_total = sum(slice_needs)
    sub_plans: list[ClipPlan] = []
    sub_sources: list[int] = []
    prev_src = -1

    def _usable_after(chosen: int, take: int, *, prev_extra: int = 0) -> int:
        total = 0
        for j, r in enumerate(remaining_frames):
            nr = r
            if prev_extra and j == prev_src:
                nr -= prev_extra
            if j == chosen:
                nr -= take
            if nr < 0:
                return -1
            if j == chosen or nr >= min_sub_frames:
                total += nr
        return total

    def _no_sliver(idx: int, take: int) -> bool:
        left = remaining_frames[idx] - take
        return left == 0 or left >= min_sub_frames

    def _next_shot_id(base_id: str) -> str:
        seq = len(sub_plans)
        cand = f"{base_id}_ic{seq:02d}"
        while cand in used_ids:
            seq += 1
            cand = f"{base_id}_ic{seq:02d}"
        used_ids.add(cand)
        return cand

    def _emit(src_idx: int, frames: int) -> None:
        nonlocal prev_src, rem_total
        src_plan = originals[src_idx]
        sub_plans.append(
            ClipPlan(
                shot_id=_next_shot_id(src_plan.shot_id),
                frames=frames,
                source=src_plan.source,
                is_video=True,
                head_handle=_truncate_seek_seconds(cursor_frames[src_idx] / fps_f),
                sync_delay=0.0,
                drop_first_frame=False,
                continuity=ContinuityMode.CUT,
                tail_handle=0.0,
                actual_fps=src_plan.actual_fps,
                step_down_fps=src_plan.step_down_fps,
                post_recolor_mask=src_plan.post_recolor_mask,
                post_recolor_hex=src_plan.post_recolor_hex,
                is_live_action=src_plan.is_live_action,
                source_shot_id=src_plan.source_shot_id or src_plan.shot_id,
                # A salvaged take's sub-clips still need their grade, and must not become a
                # "clean" reference for other salvaged clips.
                grade_match=src_plan.grade_match,
                section=src_plan.section,
                intensity=src_plan.intensity,
                static_camera=src_plan.static_camera,
                has_end_frame=False,
            )
        )
        sub_sources.append(src_idx)
        cursor_frames[src_idx] += frames
        remaining_frames[src_idx] -= frames
        rem_total -= frames
        prev_src = src_idx

    def _extend_prev(extra: int) -> None:
        nonlocal rem_total
        prev_plan = sub_plans[-1]
        sub_plans[-1] = replace(prev_plan, frames=prev_plan.frames + extra, tail_handle=0.0)
        cursor_frames[prev_src] += extra
        remaining_frames[prev_src] -= extra
        rem_total -= extra

    def _rollback() -> list[ClipPlan]:
        for p in sub_plans:
            used_ids.discard(p.shot_id)
        return originals

    for s_idx in range(len(slice_needs)):
        need = slice_needs[s_idx]
        has_next_slice = s_idx + 1 < len(slice_needs)
        while need > 0:
            rem_after_slice = rem_total - need
            full = (
                [
                    idx
                    for idx in range(len(originals))
                    if idx != prev_src
                    and remaining_frames[idx] >= need
                    and _usable_after(idx, need) >= rem_after_slice
                ]
                if need >= relaxed_min
                else []
            )
            if full:
                chosen = max(
                    full,
                    key=lambda idx: (
                        not sub_plans and originals[idx].source != avoid_first_source,
                        _no_sliver(idx, need),
                        remaining_frames[idx],
                        -idx,
                    ),
                )
                _emit(chosen, need)
                need = 0
                break

            if need >= 2 * min_sub_frames:
                split_cands: list[tuple[tuple[bool, bool, int, int], int, int]] = []
                for idx in range(len(originals)):
                    if idx == prev_src or remaining_frames[idx] < min_sub_frames:
                        continue
                    max_take = min(remaining_frames[idx], need - min_sub_frames)
                    take_options = [max_take]
                    if (
                        remaining_frames[idx] > max_take
                        and remaining_frames[idx] - max_take < min_sub_frames
                    ):
                        alt_take = remaining_frames[idx] - min_sub_frames
                        if min_sub_frames <= alt_take <= max_take:
                            take_options.append(alt_take)
                    for take in take_options:
                        if _usable_after(idx, take) >= rem_total - take:
                            split_cands.append(
                                (
                                    (
                                        not sub_plans
                                        and originals[idx].source != avoid_first_source,
                                        _no_sliver(idx, take),
                                        remaining_frames[idx],
                                        -idx,
                                    ),
                                    idx,
                                    take,
                                )
                            )
                if split_cands:
                    _, chosen, take = max(split_cands, key=lambda item: item[0])
                    _emit(chosen, take)
                    need -= take
                    continue

            if sub_plans and prev_src >= 0 and remaining_frames[prev_src] > 0:
                nudge_options: list[tuple[tuple[bool, int, int, int], int, int]] = []
                for alt in range(len(originals)):
                    if alt == prev_src or remaining_frames[alt] < min_sub_frames:
                        continue
                    min_gap = max(0, need - remaining_frames[alt])
                    floor_gap = need - min_sub_frames
                    drain_gap = remaining_frames[prev_src]
                    for gap in dict.fromkeys((min_gap, floor_gap, drain_gap)):
                        alt_take = need - gap
                        if (
                            0 < gap <= remaining_frames[prev_src]
                            and min_sub_frames <= alt_take <= remaining_frames[alt]
                            and _usable_after(alt, alt_take, prev_extra=gap) >= rem_after_slice
                        ):
                            nudge_options.append(
                                (
                                    (
                                        _no_sliver(alt, alt_take),
                                        -gap,
                                        remaining_frames[alt],
                                        -alt,
                                    ),
                                    alt,
                                    gap,
                                )
                            )
                if nudge_options:
                    _, alt, gap = max(nudge_options, key=lambda item: item[0])
                    _extend_prev(gap)
                    _emit(alt, need - gap)
                    need = 0
                    break

            if sub_plans and prev_src >= 0 and remaining_frames[prev_src] > 0:
                if (
                    remaining_frames[prev_src] >= need
                    and _usable_after(prev_src, need) >= rem_after_slice
                ):
                    _extend_prev(need)
                    need = 0
                    break
                if remaining_frames[prev_src] < need:
                    ext = remaining_frames[prev_src]
                    _extend_prev(ext)
                    need -= ext
                    if need < min_sub_frames:
                        if has_next_slice:
                            slice_needs[s_idx + 1] += need
                            need = 0
                            break
                        if need < relaxed_min:
                            return _rollback()
                    continue

            if need >= 2 * relaxed_min:
                relaxed_cands = [
                    idx
                    for idx in range(len(originals))
                    if idx != prev_src and remaining_frames[idx] >= relaxed_min
                ]
                if relaxed_cands:
                    chosen = max(
                        relaxed_cands,
                        key=lambda idx: (
                            not sub_plans and originals[idx].source != avoid_first_source,
                            remaining_frames[idx],
                            -idx,
                        ),
                    )
                    take = min(remaining_frames[chosen], need - relaxed_min)
                    _emit(chosen, take)
                    need -= take
                    continue

            return _rollback()

    if len(sub_plans) < 2:
        return _rollback()

    # Non-final sub-clips of a source keep tail_handle=0.0 so xfade never borrows and replays
    # frames that will appear in a later sub-clip from that same source.
    last_pos: dict[int, int] = {src_idx: pos for pos, src_idx in enumerate(sub_sources)}
    final_plans: list[ClipPlan] = []
    # Beat-locked sub-cuts are hard cuts; only the run's first cut keeps the shot's transition.
    sub_plans = [
        replace(plan, transition_in=originals[0].transition_in if pos == 0 else "cut")
        for pos, plan in enumerate(sub_plans)
    ]
    for pos, (plan, src_idx) in enumerate(zip(sub_plans, sub_sources)):
        new_tail = (
            round(remaining_frames[src_idx] / fps_f, 4)
            if pos == last_pos[src_idx] and remaining_frames[src_idx] > 0
            else plan.tail_handle
        )
        new_end_frame = pos == len(sub_plans) - 1 and originals[-1].has_end_frame
        if new_tail != plan.tail_handle or new_end_frame != plan.has_end_frame:
            final_plans.append(replace(plan, tail_handle=new_tail, has_end_frame=new_end_frame))
        else:
            final_plans.append(plan)
    return final_plans


def _intercut_run(
    run: list[tuple[Shot, ClipPlan]],
    beats: list[float],
    fps: int | Fraction,
    *,
    tempo_bpm: float | None = None,
    min_intensity: float,
    anticipation_frames: int,
    used_ids: set[str] | None = None,
) -> list[ClipPlan]:
    """Beat-lock intercut one contiguous non-lipsync video run, preserving exact frame count."""
    originals = [p for _, p in run]
    if len(run) < 2 or fps <= 0:
        return originals
    active_ids = used_ids if used_ids is not None else {p.shot_id for p in originals}
    out: list[ClipPlan] = []
    for window in _partition_intercut_windows(run):
        avoid_src = out[-1].source if out else None
        out.extend(
            _intercut_window(
                window,
                beats,
                fps,
                tempo_bpm=tempo_bpm,
                min_intensity=min_intensity,
                anticipation_frames=anticipation_frames,
                used_ids=active_ids,
                avoid_first_source=avoid_src,
            )
        )
    return out


# Sections that resolve or frame the story (an outro's last strike, laying the sticks down, the
# empty stage) play as a sequence of events; beat-intercutting them scrambles cause and effect.
_SEQUENTIAL_SECTION_WORDS = frozenset({"intro", "outro", "coda", "ending", "epilogue", "prologue"})


def _is_sequential_section(section: str | None) -> bool:
    """True for intro/outro-style sections (``outro``, ``Outro 2``, ``coda_1``)."""
    normalized = (section or "").casefold().replace("_", " ").replace("-", " ")
    return any(
        word.rstrip("0123456789") in _SEQUENTIAL_SECTION_WORDS for word in normalized.split()
    )


def intercut_plans(
    plans: list[ClipPlan],
    manifest: Manifest,
    analysis: Analysis | None,
    *,
    min_intensity: float = 0.70,
    anticipation_frames: int = 1,
    fps_rate: int | Fraction | None = None,
) -> list[ClipPlan]:
    """Beat-lock intercut high-intensity contiguous non-lipsync video runs at assembly time.

    Lip-sync shots, calm sections (< ``min_intensity``), still holds, and ``CONTINUE`` chains
    are preserved untouched. Total frame count is conserved identically for every run.
    """
    has_coverage_groups = any((s.coverage_group or "").strip() for s in manifest.shots)
    if (
        (analysis is None and not has_coverage_groups)
        or len(plans) != len(manifest.shots)
        or len(plans) < 2
        or isinstance(min_intensity, bool)
        or not math.isfinite(min_intensity)
    ):
        return list(plans)
    safe_anticipation = (
        max(0, int(anticipation_frames)) if not isinstance(anticipation_frames, bool) else 0
    )
    active_rate = (
        as_frame_rate(fps_rate) if fps_rate is not None else effective_frame_rate(manifest)
    )
    beats_list = analysis.beats if analysis is not None else []
    tempo_bpm = analysis.tempo_bpm if analysis is not None else None
    genre_name = (
        analysis.genre.genre.lower()
        if analysis is not None and analysis.genre is not None
        else None
    )
    slow_non_hiphop = (
        tempo_bpm is not None
        and not isinstance(tempo_bpm, bool)
        and math.isfinite(tempo_bpm)
        and 0.0 < tempo_bpm < 80.0
        and genre_name != "hiphop"
    )
    effective_min_intensity = (
        max(min_intensity, 0.90) if (genre_name == "ballad" or slow_non_hiphop) else min_intensity
    )
    has_performer_shots = any(s.type.shows_singer for s in manifest.shots)
    has_explicit_allow_cuts = any(s.allow_cuts for s in manifest.shots)

    used_ids: set[str] = {p.shot_id for p in plans}
    result: list[ClipPlan] = []
    run: list[tuple[Shot, ClipPlan]] = []
    run_section: str = ""
    run_setting: str = ""
    run_coverage_group: str = ""

    def _flush() -> None:
        nonlocal run_section, run_setting, run_coverage_group
        if not run:
            return
        # On performer/narrative videos, do not A-B-A-B ping-pong static B-roll-only cutaway pairs
        # unless the shots were explicitly planned as a multi-take coverage group; preserve purely
        # visual/characterless manifests (where every shot is BROLL) unchanged.
        if (
            not run_coverage_group
            and has_performer_shots
            and all(s.type is ShotType.BROLL for s, _ in run)
        ):
            result.extend(p for _, p in run)
            run.clear()
            run_section = ""
            run_setting = ""
            run_coverage_group = ""
            return
        # When analysis is absent, only intercut explicit multi-take coverage groups.
        if analysis is None and not run_coverage_group:
            result.extend(p for _, p in run)
            run.clear()
            run_section = ""
            run_setting = ""
            run_coverage_group = ""
            return
        result.extend(
            _intercut_run(
                run,
                beats_list,
                active_rate,
                tempo_bpm=tempo_bpm,
                min_intensity=effective_min_intensity,
                anticipation_frames=safe_anticipation,
                used_ids=used_ids,
            )
        )
        run.clear()
        run_section = ""
        run_setting = ""
        run_coverage_group = ""

    last_idx = len(manifest.shots) - 1
    for idx, (shot, plan) in enumerate(zip(manifest.shots, plans)):
        next_is_continue = (
            idx + 1 < len(plans) and plans[idx + 1].continuity is ContinuityMode.CONTINUE
        )
        dense_narrative_lyrics = (
            genre_name in ("hiphop", "ballad")
            and tuning_mod.shot_syllable_rate(shot.lyrics, shot.duration) >= 3.5
        )
        has_flf_anchor = bool((shot.end_frame_path or "").strip()) or shot.requires_first_last_frame
        is_closing_finale = idx == last_idx and (len(manifest.shots) >= 4 or len(run) >= 2)
        allow_cuts_locked = has_explicit_allow_cuts and not shot.allow_cuts
        cur_cov_group = (shot.coverage_group or "").strip()
        # Intro/outro shots keep their planned order unless explicitly planned as A/B/C coverage
        # of one moment (a coverage group), so a resolution sequence never plays out of order.
        sequential_section = not cur_cov_group and _is_sequential_section(shot.section)
        eligible = (
            shot.type is not ShotType.LIPSYNC
            and shot.composited_surface is None
            and not sequential_section
            and not dense_narrative_lyrics
            and not has_flf_anchor
            and not is_closing_finale
            and (bool(cur_cov_group) or not allow_cuts_locked)
            and plan.is_video
            and plan.source is not None
            and plan.continuity is ContinuityMode.CUT
            and not next_is_continue
            and plan.frames > 0
        )
        if eligible:
            cur_section = (shot.section or "").strip().casefold()
            cur_setting = (shot.setting or "").strip().casefold()
            if run and (
                cur_cov_group != run_coverage_group
                or cur_section != run_section
                or (not cur_cov_group and cur_setting != run_setting)
            ):
                _flush()
            if not run:
                run_section = cur_section
                run_setting = cur_setting
                run_coverage_group = cur_cov_group
            run.append((shot, plan))
        else:
            _flush()
            result.append(plan)
    _flush()
    return result


_MIN_TAIL_CUTAWAY_KEEP_FRAMES = 6
_MIN_TAIL_CUTAWAY_COVER_FRAMES = 6


def _select_tail_cutaway_cover(
    target: Shot, target_idx: int, tail_frames: int, manifest: Manifest, pool: Sequence[ClipPlan]
) -> ClipPlan | None:
    """Choose a B-roll/non-lipsync cover ``ClipPlan`` for ``target``'s trailing tail."""
    shots_by_id = {s.id: (i, s) for i, s in enumerate(manifest.shots)}
    by_shot: dict[str, ClipPlan] = {}
    for c in pool:
        k = c.source_shot_id or c.shot_id
        if k not in by_shot and c.is_video and c.source and c.frames > 0:
            by_shot[k] = c
    explicit = (target.tail_cutaway_source_shot_id or "").strip()
    if explicit:
        return None if explicit == target.id else by_shot.get(explicit)
    t_set = (target.setting or "").strip().casefold()
    ranked: list[tuple[int, int, int, int, ClipPlan]] = []
    for cid, cp in by_shot.items():
        meta = shots_by_id.get(cid)
        if cid == target.id or meta is None or meta[1].type is ShotType.LIPSYNC:
            continue
        c_idx, c_shot = meta
        same_set = bool(t_set and (c_shot.setting or "").strip().casefold() == t_set)
        ranked.append((
            0 if c_shot.type is ShotType.BROLL else 1,
            0 if cp.frames >= tail_frames else 1,
            0 if same_set else 1,
            abs(c_idx - target_idx),
            cp,
        ))  # fmt: skip
    return min(ranked, key=lambda x: x[:4])[4] if ranked else None


def apply_tail_cutaway_plans(
    plans: list[ClipPlan],
    manifest: Manifest,
    *,
    fps_rate: int | Fraction | None = None,
    cover_pool: Sequence[ClipPlan] | None = None,
) -> list[ClipPlan]:
    """Apply opt-in early B-roll tail covers on shots with ``tail_cutaway_at_seconds`` set."""
    cutaway_shots = {
        s.id: (i, s) for i, s in enumerate(manifest.shots) if s.tail_cutaway_at_seconds is not None
    }
    if not cutaway_shots or not plans:
        return list(plans)
    rate = as_frame_rate(fps_rate) if fps_rate is not None else effective_frame_rate(manifest)
    pool, used_ids = cover_pool if cover_pool is not None else plans, {p.shot_id for p in plans}

    def _uid(base: str) -> str:
        name, n = base, 2
        while name in used_ids:
            name, n = f"{base}_{n}", n + 1
        used_ids.add(name)
        return name

    out: list[ClipPlan] = []
    min_total = _MIN_TAIL_CUTAWAY_KEEP_FRAMES + _MIN_TAIL_CUTAWAY_COVER_FRAMES
    for pos, plan in enumerate(plans):
        meta = cutaway_shots.get(plan.shot_id) if plan.source_shot_id is None else None
        next_cont = pos + 1 < len(plans) and plans[pos + 1].continuity is ContinuityMode.CONTINUE
        if not meta or not plan.is_video or not plan.source or plan.frames < min_total or next_cont:
            out.append(plan)
            continue
        shot_idx, shot = meta
        cut_s = shot.tail_cutaway_at_seconds
        cut_f = (
            seconds_to_frames(cut_s, rate)
            if (cut_s is not None and math.isfinite(cut_s) and cut_s > 0)
            else 0
        )
        tail_f = plan.frames - cut_f
        if cut_f < _MIN_TAIL_CUTAWAY_KEEP_FRAMES or tail_f < _MIN_TAIL_CUTAWAY_COVER_FRAMES:
            out.append(plan)
            continue
        cover = _select_tail_cutaway_cover(shot, shot_idx, tail_f, manifest, pool)
        if cover is None:
            log.warning("Shot %s tail cutaway at %.2fs skipped: no B-roll cover.", shot.id, cut_s)
            out.append(plan)
            continue
        off = round((cover.frames - tail_f) / float(rate), 4) if cover.frames >= 2 * tail_f else 0.0
        head_id = _uid(f"{plan.shot_id}_head")
        out.append(
            replace(
                plan,
                shot_id=head_id,
                frames=cut_f,
                tail_handle=0.0,
                has_end_frame=False,
                source_shot_id=plan.shot_id,
            )
        )
        rem_tail = cover.tail_handle + (cover.frames - tail_f) / float(rate) - off
        tail_h = (
            round(max(0.0, min(cover.tail_handle, rem_tail)), 4) if cover.frames > tail_f else 0.0
        )  # noqa: E501
        out.append(
            replace(
                cover,
                shot_id=_uid(f"{plan.shot_id}_tail_cutaway"),
                frames=tail_f,
                head_handle=_truncate_seek_seconds(max(0.0, cover.head_handle + off)),
                tail_handle=tail_h,
                drop_first_frame=cover.drop_first_frame and off == 0.0,
                continuity=ContinuityMode.CUT,
                transition_in="cut",
                source_shot_id=cover.source_shot_id or cover.shot_id,
                section=plan.section,
                intensity=plan.intensity,
                has_end_frame=False,
            )  # fmt: skip
        )
    return out


def _truncate_seek_seconds(seconds: float) -> float:
    """Truncate a non-negative seek timestamp down to 0.1 ms precision.

    Standard 4-decimal rounding (``:.4f``) rounds ``1/24 = 0.041666...`` up to ``0.0417``,
    which pushes ``-ss`` past frame 1's PTS on a 24 fps clip and causes FFmpeg to skip a frame.
    """
    if not math.isfinite(seconds) or seconds <= 0.0:
        return 0.0
    return math.floor(seconds * 10000.0 + 1e-9) / 10000.0


def _format_seek_seconds(seconds: float) -> str:
    """Format a seek timestamp truncated down to 4 decimal places for FFmpeg ``-ss``."""
    return f"{_truncate_seek_seconds(seconds):.4f}"


def _normalize_ffmpeg_threads(ffmpeg_threads: int | None) -> int | None:
    """Validate an optional FFmpeg thread cap, returning ``None`` when unconstrained."""
    if ffmpeg_threads is None:
        return None
    if (
        isinstance(ffmpeg_threads, bool)
        or not isinstance(ffmpeg_threads, int)
        or ffmpeg_threads < 1
        or ffmpeg_threads > _MAX_FFMPEG_THREADS
    ):
        raise ConfigError(
            f"video.ffmpeg_threads must be an integer between 1 and {_MAX_FFMPEG_THREADS}, "
            f"got {ffmpeg_threads!r}."
        )
    return ffmpeg_threads


def _resolve_ffmpeg_threads(project: Project) -> int | None:
    """Resolve FFmpeg thread cap from ``video.ffmpeg_threads`` or ``MVD_FFMPEG_THREADS``."""
    configured = project.config.video.ffmpeg_threads
    if configured is not None:
        return _normalize_ffmpeg_threads(configured)
    raw_env = project.environ().get("MVD_FFMPEG_THREADS", "").strip()
    if not raw_env:
        return None
    if not raw_env.isascii() or not raw_env.isdigit():
        raise ConfigError(
            f"MVD_FFMPEG_THREADS must be an integer between 1 and {_MAX_FFMPEG_THREADS}, "
            f"got {raw_env!r}."
        )
    parsed = int(raw_env)
    if parsed < 1 or parsed > _MAX_FFMPEG_THREADS:
        raise ConfigError(
            f"MVD_FFMPEG_THREADS must be an integer between 1 and {_MAX_FFMPEG_THREADS}, "
            f"got {raw_env!r}."
        )
    return parsed


def _ffmpeg_thread_args(ffmpeg_threads: int | None) -> list[str]:
    resolved = _normalize_ffmpeg_threads(ffmpeg_threads)
    return ["-threads", str(resolved)] if resolved is not None else []


def _ffmpeg_filter_thread_args(ffmpeg_threads: int | None) -> list[str]:
    resolved = _normalize_ffmpeg_threads(ffmpeg_threads)
    if resolved is None:
        return []
    count = str(resolved)
    return ["-filter_threads", count, "-filter_complex_threads", count]


def clip_command(
    plan: ClipPlan,
    output: Path,
    width: int,
    height: int,
    fps: int | Fraction,
    *,
    extra_frames: int = 0,
    extra_vf: str | None = None,
    letterbox_aspect: str = "none",
    encode_args: list[str] | None = None,
    step_down_fps: int | None = None,
    source_color_space: str | None = None,
    static_micro_push: float = 0.0,
    ffmpeg_threads: int | None = None,
) -> list[str]:
    """ffmpeg command that conforms one source to ``plan.frames + extra_frames`` frames.

    ``source_color_space`` is the video source's probed matrix tag; an untagged video source is
    read as BT.709 so the BT.709 output conversion leaves its pixels unchanged.

    Applies per-take ``sync_delay`` offset compensation (inspired by
    ``VisualFrisson/ComfyUI-OneShotMV``) and ``trim=start_frame=1`` seam-frame drop on
    ``CONTINUE`` one-take shots (inspired by ``afj176/open-cinema-studio``).
    """
    if (plan.post_recolor_mask is None) != (plan.post_recolor_hex is None):
        raise ConfigError(
            f"{plan.shot_id}: post_recolor_mask and post_recolor_hex must both be set or both "
            "be null."
        )
    rate = as_frame_rate(fps)
    fps_expr = ffmpeg_fps_expr(rate)
    tb_expr = ffmpeg_timebase_expr(rate)
    timescale = mp4_video_track_timescale(rate)
    thread_args = _ffmpeg_thread_args(ffmpeg_threads)
    filter_thread_args = _ffmpeg_filter_thread_args(ffmpeg_threads)
    rational_out_args = (
        ["-r", fps_expr, "-video_track_timescale", str(timescale)] if timescale is not None else []
    )
    # Still images define their own matrix (JPEG/WebP are tagged or BT.601 by spec, PNG is RGB),
    # so only video sources get the untagged-means-BT.709 assumption.
    scale_opts = (
        media.sdr_bt709_scale_opts(source_color_space)
        if plan.is_video
        else media.SDR_BT709_SCALE_OPTS
    )
    fit = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
        f"flags=accurate_rnd:{scale_opts},"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    target_frames = plan.frames + max(0, extra_frames)
    if plan.source is None:
        source = ["-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps_expr}"]
        filters = "setsar=1"
    elif plan.is_video:
        effective_ss = max(0.0, plan.head_handle + plan.sync_delay)
        source = [
            "-protocol_whitelist",
            "file",
            *thread_args,
            "-ss",
            _format_seek_seconds(effective_ss),
            "-i",
            str(plan.source.resolve()),
        ]
        # Drop duplicated handoff frame 0 on CONTINUE one-take chains; tpad covers slight shorts.
        chain = [f"fps={fps_expr}"]
        if plan.drop_first_frame and target_frames > 1:
            chain.append("trim=start_frame=1,setpts=PTS-STARTPTS")
        eff_step_down = step_down_fps if step_down_fps is not None else plan.step_down_fps
        if eff_step_down is not None:
            if isinstance(eff_step_down, bool) or eff_step_down < 1:
                raise ConfigError(
                    f"{plan.shot_id}: step_down_fps must be a positive integer, got "
                    f"{eff_step_down!r}."
                )
            chain.append(f"fps={eff_step_down},fps={fps_expr}")
        chain.append("tpad=stop_mode=clone:stop_duration=2")
        chain.append(fit)
        if (
            plan.static_camera
            and plan.continuity is not ContinuityMode.CONTINUE
            and not plan.is_live_action
            and plan.post_recolor_mask is None
        ):
            push_vf = static_micro_push_filter(
                static_micro_push,
                frames=target_frames,
                width=width,
                height=height,
                fps_expr=fps_expr,
            )
            if push_vf:
                chain.append(push_vf)
        filters = ",".join(chain)
    else:
        source = [
            "-protocol_whitelist",
            "file",
            *thread_args,
            "-loop",
            "1",
            "-framerate",
            fps_expr,
            "-i",
            str(plan.source.resolve()),
        ]
        kb_vf = (
            still_ken_burns_filter(
                frames=target_frames,
                width=width,
                height=height,
                fps_expr=fps_expr,
            )
            if plan.post_recolor_mask is None
            else None
        )
        filters = f"fps={fps_expr},{fit},{kb_vf}" if kb_vf else f"fps={fps_expr},{fit}"
    lb_vf = letterbox_filter(width, height, letterbox_aspect)
    settb_vf = f"settb={tb_expr}"
    if (
        plan.source is not None
        and plan.post_recolor_mask is not None
        and plan.post_recolor_hex is not None
    ):
        post_parts = [
            part for part in (extra_vf, lb_vf, media.SDR_BT709_SETPARAMS_FILTER, settb_vf) if part
        ]
        graph = media.recolor_filter_complex(
            filters,
            fit,
            plan.post_recolor_hex,
            post_filters=",".join(post_parts),
        )
        return [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *filter_thread_args,
            *source,
            "-protocol_whitelist",
            "file",
            *thread_args,
            "-loop",
            "1",
            "-framerate",
            fps_expr,
            "-i",
            str(plan.post_recolor_mask.resolve()),
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-an",
            "-frames:v",
            str(target_frames),
            *thread_args,
            *(encode_args if encode_args is not None else _ENCODE),
            *rational_out_args,
            str(output.resolve()),
        ]
    if extra_vf:
        filters = f"{filters},{extra_vf}"
    if lb_vf:
        filters = f"{filters},{lb_vf}"
    filters = f"{filters},{media.SDR_BT709_SETPARAMS_FILTER}"
    if settb_vf:
        filters = f"{filters},{settb_vf}"
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *filter_thread_args,
        *source,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        filters,
        "-frames:v",
        str(target_frames),
        *thread_args,
        *(encode_args if encode_args is not None else _ENCODE),
        *rational_out_args,
        str(output.resolve()),
    ]


# Largest width/height accepted as a size override (covers 8K UHD and DCI 8K). Frames are
# conformed in memory at this size, so an unbounded override (e.g. 100000x100000 from an MCP
# caller) asked PIL and ffmpeg for tens of gigabytes per frame.
MAX_OUTPUT_DIMENSION = 8192


def validate_override_size(width: int, height: int, label: str) -> None:
    """Reject a width/height override that is odd, below 64, or above MAX_OUTPUT_DIMENSION."""
    if (
        width < 64
        or height < 64
        or width % 2
        or height % 2
        or width > MAX_OUTPUT_DIMENSION
        or height > MAX_OUTPUT_DIMENSION
    ):
        raise ConfigError(
            f"{label} dimensions must be even integers between 64 and {MAX_OUTPUT_DIMENSION}, "
            f"got {width}x{height}."
        )


_DRAFT_SIZE_PROBE_LIMIT = 5
_DRAFT_ASPECT_TOLERANCE = 0.15


def _native_draft_clip_size(
    plans: Sequence[ClipPlan],
    *,
    max_width: int,
    max_height: int,
    min_size: tuple[int, int],
) -> tuple[int, int]:
    """Preserve native draft clip resolution when larger than the default half-res draft size."""
    best = min_size
    best_area = min_size[0] * min_size[1]
    target_aspect = max_width / max_height
    seen: set[Path] = set()
    probed = 0
    for plan in plans:
        if probed >= _DRAFT_SIZE_PROBE_LIMIT:
            break
        if not plan.is_video or plan.source is None or plan.source in seen:
            continue
        seen.add(plan.source)
        if not path_is_file(plan.source):
            continue
        probed += 1
        try:
            info = media.probe(plan.source)
        except (MVDError, OSError):
            continue
        w, h = info.width, info.height
        if (
            w is None
            or h is None
            or w < 64
            or h < 64
            or w % 2
            or h % 2
            or w > max_width
            or h > max_height
            or w > MAX_OUTPUT_DIMENSION
            or h > MAX_OUTPUT_DIMENSION
        ):
            continue
        clip_aspect = w / h
        if abs(clip_aspect / target_aspect - 1.0) > _DRAFT_ASPECT_TOLERANCE:
            continue
        area = w * h
        if area > max_width * max_height:
            continue
        if area > best_area:
            best = (w, h)
            best_area = area
    return best


def _resolve_output_size(
    project: Project,
    *,
    draft: bool,
    width: int | None,
    height: int | None,
    plans: Sequence[ClipPlan] | None = None,
) -> tuple[int, int]:
    if (width is None) != (height is None):
        raise ConfigError("Set both width and height together when overriding assembly size.")
    if width is not None and height is not None:
        validate_override_size(width, height, "Assembly")
        return (width, height)
    video = project.config.video
    if not draft:
        return (video.width, video.height)
    base_size = video.generation_size(draft=True)
    if video.draft_width is not None and video.draft_height is not None:
        return base_size
    if plans:
        return _native_draft_clip_size(
            plans,
            max_width=video.width,
            max_height=video.height,
            min_size=base_size,
        )
    return base_size


def _fit_active_pair(
    prev_img: Image.Image, curr_img: Image.Image, out_w: int, out_h: int
) -> tuple[np.ndarray, np.ndarray]:
    """Conform ``curr_img`` identically to FFmpeg scale+pad and crop out letterbox margins."""
    prev_rgb = prev_img.convert("RGB")
    curr_rgb = curr_img.convert("RGB")
    scale = min(out_w / max(1, curr_rgb.width), out_h / max(1, curr_rgb.height))
    nw = max(1, int(round(curr_rgb.width * scale)))
    nh = max(1, int(round(curr_rgb.height * scale)))
    ox = max(0, (out_w - nw) // 2)
    oy = max(0, (out_h - nh) // 2)
    if prev_rgb.size != (out_w, out_h):
        prev_rgb = prev_rgb.resize((out_w, out_h), Image.Resampling.BILINEAR)
    prev_active = prev_rgb.crop((ox, oy, ox + nw, oy + nh))
    curr_active = curr_rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    return np.asarray(prev_active), np.asarray(curr_active)


def _transition_pieces_with_frames(
    clips: list[tuple[ClipPlan, Path, int]],
    work: Path,
    fps: int | Fraction,
    transition: str | Sequence[str],
    *,
    encode_args: list[str] | None = None,
    workers: int = 1,
    ffmpeg_threads: int | None = None,
) -> list[tuple[Path, int]]:
    """Build body and crossfade pieces with exact integer frame counts per piece."""
    codec_flags = encode_args if encode_args is not None else _ENCODE
    thread_args = _ffmpeg_thread_args(ffmpeg_threads)
    filter_thread_args = _ffmpeg_filter_thread_args(ffmpeg_threads)
    rate = as_frame_rate(fps)
    fps_expr = ffmpeg_fps_expr(rate)
    tb = ffmpeg_timebase_expr(rate)
    timescale = mp4_video_track_timescale(rate)
    rational_out_args = (
        ["-r", fps_expr, "-video_track_timescale", str(timescale)] if timescale is not None else []
    )
    tasks: list[tuple[Path, int, list[str]]] = []
    head_skip = 0  # frames of this clip already shown inside the previous crossfade
    for idx, (plan, clip_path, overlap) in enumerate(clips):
        if plan.frames > head_skip:
            body = work / f"{clip_path.stem}_body.mp4"
            body_frames = plan.frames - head_skip
            tasks.append(
                (
                    body,
                    body_frames,
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        *filter_thread_args,
                        "-protocol_whitelist",
                        "file",
                        *thread_args,
                        "-i",
                        str(clip_path.resolve()),
                        "-map",
                        "0:v:0",
                        "-an",
                        "-vf",
                        f"trim=start_frame={head_skip}:end_frame={plan.frames},"
                        f"setpts=PTS-STARTPTS,settb={tb}",
                        "-frames:v",
                        str(body_frames),
                        *thread_args,
                        *codec_flags,
                        *rational_out_args,
                        str(body.resolve()),
                    ],
                )
            )
        head_skip = 0
        if overlap > 0 and idx + 1 < len(clips):
            name = transition if isinstance(transition, str) else transition[idx]
            blend = work / f"{clip_path.stem}_xfade.mp4"
            tail_end = plan.frames + overlap
            xfade_dur = float(Fraction(overlap, 1) / rate)
            graph = (
                f"[0:v]trim=start_frame={plan.frames}:end_frame={tail_end},"
                f"setpts=PTS-STARTPTS,settb={tb}[a];"
                f"[1:v]trim=start_frame=0:end_frame={overlap},setpts=PTS-STARTPTS,settb={tb}[b];"
                f"[a][b]xfade=transition={name}:duration={xfade_dur:.9f}:offset=0,"
                f"setpts=N/({fps_expr}*TB),settb={tb}[v]"
            )
            tasks.append(
                (
                    blend,
                    overlap,
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        *filter_thread_args,
                        "-protocol_whitelist",
                        "file",
                        *thread_args,
                        "-i",
                        str(clip_path.resolve()),
                        "-protocol_whitelist",
                        "file",
                        *thread_args,
                        "-i",
                        str(clips[idx + 1][1].resolve()),
                        "-filter_complex",
                        graph,
                        "-map",
                        "[v]",
                        "-an",
                        "-frames:v",
                        str(overlap),
                        *thread_args,
                        *codec_flags,
                        *rational_out_args,
                        str(blend.resolve()),
                    ],
                )
            )
            head_skip = overlap
    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            list(pool.map(lambda item: media.run(item[2]), tasks))
    else:
        for _, _, cmd in tasks:
            media.run(cmd)
    return [(piece, count) for piece, count, _ in tasks]


def _transition_pieces(
    clips: list[tuple[ClipPlan, Path, int]],
    work: Path,
    fps: int | Fraction,
    transition: str | Sequence[str],
    *,
    encode_args: list[str] | None = None,
    workers: int = 1,
    ffmpeg_threads: int | None = None,
) -> list[Path]:
    """Body and crossfade pieces that concatenate into the frame-exact, beat-locked timeline."""
    return [
        piece
        for piece, _ in _transition_pieces_with_frames(
            clips,
            work,
            fps,
            transition,
            encode_args=encode_args,
            workers=workers,
            ffmpeg_threads=ffmpeg_threads,
        )
    ]


_TRUE_PEAK_SUMMARY_RE = re.compile(
    r"True\s+peak:\s*[\r\n]+\s*Peak:\s*([+-]?\d+(?:\.\d+)?|-inf|inf)\s*dBFS",
    re.IGNORECASE,
)
_TRUE_PEAK_CEILING_DBTP = -1.0
_TRUE_PEAK_TARGET_DBTP = -1.2
_TRUE_PEAK_PASS2_MIN_TRIM_DB = 0.5


def _measure_true_peak_dbtp(audio_path: Path, *, ffmpeg_threads: int | None = None) -> float | None:
    """Measure true peak (dBTP) of an encoded audio file via FFmpeg ``ebur128=peak=true``."""
    thread_args = _ffmpeg_thread_args(ffmpeg_threads)
    filter_thread_args = _ffmpeg_filter_thread_args(ffmpeg_threads)
    try:
        res = media.run(
            [
                "ffmpeg",
                "-nostats",
                "-v",
                "info",
                *filter_thread_args,
                "-protocol_whitelist",
                "file",
                *thread_args,
                "-i",
                str(audio_path.resolve()),
                "-filter_complex",
                "ebur128=peak=true",
                *thread_args,
                "-f",
                "null",
                os.devnull,
            ]
        )
    except MediaToolError as exc:
        log.warning(
            "Could not measure post-AAC true peak on %s (%s); skipping trim",
            audio_path.name,
            exc,
        )
        return None
    stderr_text = getattr(res, "stderr", None) or ""
    matches = _TRUE_PEAK_SUMMARY_RE.findall(stderr_text)
    if not matches:
        return None
    raw = matches[-1].strip().lower()
    if raw == "-inf":
        return float("-inf")
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _audio_trim_fade_filter(trim_end_seconds: float | None) -> str | None:
    """Build a click-free ``atrim`` + micro-``afade`` audio filter for hit-aligned ending cuts."""
    if (
        trim_end_seconds is None
        or isinstance(trim_end_seconds, bool)
        or not math.isfinite(trim_end_seconds)
        or trim_end_seconds <= 0.05
    ):
        return None
    end_s = float(trim_end_seconds)
    fade_d = min(0.08, max(0.02, end_s * 0.2))
    fade_st = max(0.0, end_s - fade_d)
    return f"atrim=0:{end_s:.6f},afade=t=out:st={fade_st:.6f}:d={fade_d:.6f}"


def _encode_aac_from_source(
    source_audio: Path,
    dst_m4a: Path,
    *,
    gain_db: float | None = None,
    trim_end_seconds: float | None = None,
    ffmpeg_threads: int | None = None,
) -> Path:
    """Encode original PCM/master audio directly to AAC 320k with optional fixed linear gain."""
    thread_args = _ffmpeg_thread_args(ffmpeg_threads)
    filter_thread_args = _ffmpeg_filter_thread_args(ffmpeg_threads)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *filter_thread_args,
        "-protocol_whitelist",
        "file",
        *thread_args,
        "-i",
        str(source_audio.resolve()),
        "-map",
        "0:a:0",
        "-map_metadata",
        "-1",
    ]
    af_parts: list[str] = []
    if gain_db is not None and math.isfinite(gain_db) and gain_db < 0.0:
        af_parts.append(f"volume={gain_db:.3f}dB")
    if trim_af := _audio_trim_fade_filter(trim_end_seconds):
        af_parts.append(trim_af)
    if af_parts:
        cmd.extend(["-af", ",".join(af_parts)])
    cmd.extend([*thread_args, "-c:a", "aac", "-b:a", "320k", str(dst_m4a.resolve())])
    media.run(cmd)
    return dst_m4a


def _encode_guarded_aac(
    mux_audio: Path,
    work_dir: Path,
    *,
    max_true_peak_dbtp: float = _TRUE_PEAK_CEILING_DBTP,
    target_dbtp: float = _TRUE_PEAK_TARGET_DBTP,
    trim_end_seconds: float | None = None,
    ffmpeg_threads: int | None = None,
) -> Path:
    """Encode ``mux_audio`` to AAC 320k and keep post-encode true peak <= ``max_true_peak_dbtp``.

    Always re-encodes from the original ``mux_audio`` PCM/master source (zero AAC->AAC
    generation loss) with a bounded maximum of 2 linear gain trims (preserving artist dynamics).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    thread_kw = {"ffmpeg_threads": ffmpeg_threads} if ffmpeg_threads is not None else {}

    def _encode(dst: Path, *, gain_db: float | None = None) -> Path:
        if trim_end_seconds is not None:
            return _encode_aac_from_source(
                mux_audio,
                dst,
                gain_db=gain_db,
                trim_end_seconds=trim_end_seconds,
                **thread_kw,
            )
        if gain_db is not None:
            return _encode_aac_from_source(mux_audio, dst, gain_db=gain_db, **thread_kw)
        return _encode_aac_from_source(mux_audio, dst, **thread_kw)

    pass0 = _encode(work_dir / "mix_aac_pass0.m4a")
    tp0 = _measure_true_peak_dbtp(pass0, **thread_kw)
    if tp0 is None or tp0 <= max_true_peak_dbtp:
        return pass0

    # Pass 1 trim directly from original PCM source: -(tp0 - target_dbtp), e.g. +0.2 -> -1.4 dB
    gain1 = min(-0.1, -(tp0 - target_dbtp))
    pass1 = _encode(work_dir / "mix_aac_pass1.m4a", gain_db=gain1)
    tp1 = _measure_true_peak_dbtp(pass1, **thread_kw)
    if tp1 is None or tp1 <= max_true_peak_dbtp:
        if tp1 is None:
            log.info(
                "Post-AAC true-peak guard trimmed %.2f dB on PCM source (%.2f dBTP -> unmeasured)",
                gain1,
                tp0,
            )
        else:
            log.info(
                "Post-AAC true-peak guard trimmed %.2f dB on PCM source (%.2f -> %.2f dBTP)",
                gain1,
                tp0,
                tp1,
            )
        return pass1

    # Pass 2 bounded corrective trim (still from original PCM source)
    extra_trim = max(_TRUE_PEAK_PASS2_MIN_TRIM_DB, tp1 - target_dbtp)
    gain2 = gain1 - extra_trim
    pass2 = _encode(work_dir / "mix_aac_pass2.m4a", gain_db=gain2)
    tp2 = _measure_true_peak_dbtp(pass2, **thread_kw)
    if tp2 is not None and tp2 > max_true_peak_dbtp:
        log.warning(
            "Post-AAC true peak remained %.2f dBTP (> %.1f dBTP) after max 2 PCM gain trims "
            "(total %.2f dB); shipping trimmed AAC without further loops",
            tp2,
            max_true_peak_dbtp,
            gain2,
        )
    elif tp2 is None:
        log.info(
            "Post-AAC true-peak guard applied pass-2 trim %.2f dB on PCM source "
            "(%.2f dBTP -> unmeasured)",
            gain2,
            tp0,
        )
    else:
        log.info(
            "Post-AAC true-peak guard converged on pass 2 with %.2f dB total trim "
            "(%.2f -> %.2f dBTP)",
            gain2,
            tp0,
            tp2,
        )
    return pass2


@dataclass(frozen=True)
class ResolvedAssemblyPlan:
    """Canonical edit plan shared by ``assemble()`` and declarative ``timeline.json`` export."""

    plans: list[ClipPlan]
    overlaps: list[tuple[int, str | None]]
    width: int
    height: int
    timeline_rate: Fraction
    extra_tail_frames: int
    mix_duration: float | None
    mix_path: Path | None
    analysis: Analysis | None
    assembly_tempo: float | None = None
    hit_trimmed_frames: int = 0


def resolve_assembly_plan(
    project: Project,
    manifest: Manifest,
    *,
    force: bool = False,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
    analysis: Analysis | None = None,
    require_mix: bool = False,
) -> ResolvedAssemblyPlan:
    """Resolve the exact clip order, intercuts, tail extension, upscales, and xfade overlaps."""
    if (width is None) != (height is None):
        raise ConfigError("Set both width and height together when overriding assembly size.")
    if width is not None and height is not None:
        validate_override_size(width, height, "Assembly")
    refresh_reviews(manifest, project.config)
    # Build raw-source plans first so intercut_plans always sees identical clip geometry between
    # draft preview, pre-upscale window planning, and final upscaled assembly.
    base_plans = plan_clips(project, manifest, force, draft=True)
    plans = list(base_plans)
    out_w, out_h = _resolve_output_size(
        project, draft=draft, width=width, height=height, plans=plans
    )
    video_cfg = project.config.video
    timeline_rate = effective_frame_rate(manifest, video_cfg)
    resolved_analysis = analysis
    if resolved_analysis is None:
        try:
            resolved_analysis = project.load_analysis()
        except Exception as exc:  # noqa: BLE001
            if video_cfg.assembly_intercut:
                log.warning("Skipping assembly intercut: could not load analysis (%s)", exc)
    assembly_tempo = (
        resolved_analysis.tempo_bpm
        if resolved_analysis is not None
        and math.isfinite(resolved_analysis.tempo_bpm)
        and resolved_analysis.tempo_bpm > 0.0
        else None
    )
    assembly_genre = (
        genre_mod.resolve_genre_name(resolved_analysis, project.config.music.genre)
        if resolved_analysis is not None or project.config.music.genre != "auto"
        else None
    )
    if _will_intercut(video_cfg, manifest, resolved_analysis):
        before_count = len(plans)
        plans = intercut_plans(
            plans,
            manifest,
            resolved_analysis,
            min_intensity=video_cfg.assembly_intercut_min_intensity,
            anticipation_frames=video_cfg.assembly_intercut_anticipation_frames,
            fps_rate=timeline_rate,
        )
        if len(plans) != before_count:
            log.info(
                "Assembly intercut expanded %d shot(s) into %d beat-locked clip(s).",
                before_count,
                len(plans),
            )
    plans = apply_tail_cutaway_plans(
        plans,
        manifest,
        fps_rate=timeline_rate,
        cover_pool=base_plans,
    )
    mix: Path | None
    if require_mix:
        mix = project.input_path(project.config.inputs.mix, "mix")
    else:
        try:
            mix = project.input_path(project.config.inputs.mix, "mix")
        except MVDError:
            mix = None

    active_plans = [p for p in plans if p.frames > 0]
    if not active_plans:
        raise MVDError("No shots with frames to assemble.")
    active_plans, hit_trimmed_frames = _apply_hit_aligned_ending(
        active_plans,
        resolved_analysis,
        timeline_rate,
        enabled=video_cfg.hit_aligned_ending,
    )
    if hit_trimmed_frames > 0:
        extra_tail_frames = 0
        mix_duration = None
        if mix is not None:
            with suppress(MVDError, OSError, AttributeError):
                mix_info = media.probe(mix) if mix.is_file() and mix.stat().st_size >= 64 else None
                if (
                    mix_info is not None
                    and mix_info.duration > 0.0
                    and math.isfinite(mix_info.duration)
                ):
                    mix_duration = mix_info.duration
    else:
        active_plans, extra_tail_frames, mix_duration = _apply_mix_tail_extension(
            active_plans, mix, timeline_rate
        )
    if not draft:
        active_plans = _apply_upscaled_sources(active_plans, project, manifest, timeline_rate)
    overlaps = _compute_xfade_overlaps(
        active_plans,
        video_cfg,
        timeline_rate,
        assembly_tempo=assembly_tempo,
        assembly_genre=assembly_genre,
    )
    return ResolvedAssemblyPlan(
        plans=active_plans,
        overlaps=overlaps,
        width=out_w,
        height=out_h,
        timeline_rate=timeline_rate,
        extra_tail_frames=extra_tail_frames,
        mix_duration=mix_duration,
        mix_path=mix,
        analysis=resolved_analysis,
        assembly_tempo=assembly_tempo,
        hit_trimmed_frames=hit_trimmed_frames,
    )


def assemble(
    project: Project,
    manifest: Manifest,
    output: Path,
    force: bool = False,
    *,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
) -> Path:
    """Build the final video. Raises NotReadyError unless every shot is ready or ``force``."""
    resolved = resolve_assembly_plan(
        project,
        manifest,
        force=force,
        draft=draft,
        width=width,
        height=height,
        require_mix=True,
    )
    active_plans = resolved.plans
    overlaps = resolved.overlaps
    out_w, out_h = resolved.width, resolved.height
    video_cfg = project.config.video
    timeline_rate = resolved.timeline_rate
    timescale = mp4_video_track_timescale(timeline_rate)
    extra_tail_frames = resolved.extra_tail_frames
    mix_duration = resolved.mix_duration
    assembly_tempo = resolved.assembly_tempo
    assert resolved.mix_path is not None
    mix = resolved.mix_path
    output.parent.mkdir(parents=True, exist_ok=True)

    color_lut_vf = color_grade_filter(video_cfg.color_grade, 0.0)
    halation_vf = halation_filter(video_cfg.halation_strength, width=out_w, height=out_h)
    film_grain_vf = paper_grain_filter(video_cfg.film_grain)
    paper_grain_vf = paper_grain_filter(video_cfg.paper_grain_strength)
    letterbox_vf = letterbox_filter(out_w, out_h, video_cfg.letterbox_aspect)
    # Apply global LUT/halation/grain once post-concat whenever cross-shot color matching,
    # halation, or timeline grain is enabled so color matching runs in native space and optical
    # bloom/grain flow uninterrupted across cuts and xfade transitions.
    use_post_grade = bool(
        video_cfg.color_drift_correction
        or video_cfg.same_set_color_match
        or halation_vf
        or film_grain_vf
        or paper_grain_vf
    )

    with tempfile.TemporaryDirectory(prefix="mvd_assemble_") as tmp:
        work = Path(tmp)
        encoder = media.resolve_video_encoder(video_cfg.encoder)
        encode_args = media.encode_args_for(encoder, draft=draft)
        workers = max(1, min(8, video_cfg.assembly_workers))
        ffmpeg_threads = _resolve_ffmpeg_threads(project)
        thread_args = _ffmpeg_thread_args(ffmpeg_threads)
        filter_thread_args = _ffmpeg_filter_thread_args(ffmpeg_threads)
        thread_kw = {"ffmpeg_threads": ffmpeg_threads} if ffmpeg_threads is not None else {}

        duplicate_pairs: list[dedup_mod.DuplicateClipPair] = []
        if video_cfg.duplicate_clip_guard:
            try:
                duplicate_pairs = find_duplicate_clip_plans(
                    active_plans,
                    manifest,
                    timeline_rate,
                    work,
                    max_hamming=video_cfg.duplicate_clip_max_hamming,
                    workers=workers,
                )
            except Exception as exc:  # noqa: BLE001 - advisory guard must never block assembly
                log.warning("Duplicate-clip guard skipped: %s", exc)
            for pair in duplicate_pairs:
                log.warning(
                    "Possible duplicate clips: %s looks like %s (hash distance %d/%d)",
                    pair.shot_a,
                    pair.shot_b,
                    pair.distance,
                    dedup_mod.HASH_BITS,
                )

        clips: list[tuple[ClipPlan, Path, int]] = []
        pair_names: list[str | None] = []
        for idx, (plan, (overlap, pair_name)) in enumerate(zip(active_plans, overlaps)):
            safe_id = require_safe_id(plan.shot_id, "shot id")
            clip = work / f"{idx:04d}_{safe_id}.mp4"
            clips.append((plan, clip, overlap))
            pair_names.append(pair_name)

        has_any_xfade = len(clips) > 1 and any(ov > 0 for _, _, ov in clips[:-1])
        has_post_visual_vf = bool(
            (color_lut_vf and use_post_grade) or halation_vf or film_grain_vf or paper_grain_vf
        )
        defer_letterbox = bool(letterbox_vf) and (
            video_cfg.color_drift_correction or has_post_visual_vf or has_any_xfade
        )

        # Pre-sample live-action camera clips once so AI cutaways can non-destructively match
        # their exposure, white balance, black floor, and sensor grain while leaving camera
        # footage 100% untouched.
        live_action_frames_by_idx: dict[int, list[np.ndarray]] = {}
        if video_cfg.live_action_color_match:
            for la_idx, (la_plan, _, _) in enumerate(clips):
                if la_plan.is_live_action and la_plan.is_video and la_plan.source is not None:
                    safe_la_id = require_safe_id(la_plan.shot_id, "shot id")
                    sampled = _sample_plan_frames(
                        la_plan, timeline_rate, work, f"la_{la_idx:04d}_{safe_la_id}"
                    )
                    if sampled:
                        live_action_frames_by_idx[la_idx] = sampled

        # Cache sampled representative frames per source shot across salvage-by-grade and
        # same-set color matching so each clip is decoded at most once.
        sampled_frames_by_source: dict[str, list[np.ndarray]] = {}

        def _get_source_samples(
            plan_idx: int, target_plan: ClipPlan, prefix: str
        ) -> list[np.ndarray]:
            src_key = target_plan.source_shot_id or target_plan.shot_id
            cached = sampled_frames_by_source.get(src_key)
            if cached is not None:
                return cached
            safe_tag = f"{prefix}_{plan_idx:04d}_{require_safe_id(target_plan.shot_id, 'shot id')}"
            samples = _sample_plan_frames(target_plan, timeline_rate, work, safe_tag)
            sampled_frames_by_source[src_key] = samples
            return samples

        # Salvage-by-grade: takes QC accepted despite a global exposure/white-balance mismatch are
        # color-matched (Gaussian optimal transport) to the nearest clean clip of the same setting.
        # When live-action color matching is active, AI clips already match live-action footage.
        grade_ref_frames: dict[int, list[np.ndarray]] = {}
        grade_refs: dict[int, int] = {}
        same_set_refs: dict[int, int] = {}
        if not live_action_frames_by_idx:
            clip_plans_only = [c[0] for c in clips]
            if video_cfg.same_set_color_match:
                settings_by_shot = {s.id: (s.setting or "").strip().lower() for s in manifest.shots}
                for plan_idx, (s_plan, _, _) in enumerate(clips):
                    if (
                        not s_plan.is_video
                        or s_plan.source is None
                        or s_plan.is_live_action
                        or s_plan.grade_match
                        or s_plan.continuity is ContinuityMode.CONTINUE
                    ):
                        continue
                    src_key = s_plan.source_shot_id or s_plan.shot_id
                    if settings_by_shot.get(src_key):
                        _get_source_samples(plan_idx, s_plan, "set_ref")
                same_set_refs = same_set_color_references(
                    clip_plans_only, manifest, sampled_frames_by_source
                )
            raw_grade_refs = grade_match_references(clip_plans_only, manifest)
            # When same_set_color_match normalizes a setting toward one canonical anchor, point
            # grade-salvaged clips in that setting at the same anchor so every clip converges.
            grade_refs = {
                idx: same_set_refs.get(ref_idx, ref_idx) for idx, ref_idx in raw_grade_refs.items()
            }
            for ref_idx in sorted(set(grade_refs.values())):
                grade_ref_frames[ref_idx] = _get_source_samples(
                    ref_idx, clips[ref_idx][0], "grade_ref"
                )
            for plan_idx, (g_plan, _, _) in enumerate(clips):
                if g_plan.grade_match and not g_plan.is_live_action and plan_idx not in grade_refs:
                    log.info(
                        "%s was accepted for an assembly grade match but no clean clip shares its "
                        "setting; leaving its color unchanged.",
                        g_plan.shot_id,
                    )

        # Partition clips into independent chains so CONTINUE joins run sequentially (carrying
        # boundary drift or propagating the chain head's same-set color transform with zero seam
        # pops) while independent CUT clips conform in parallel.
        chains: list[list[int]] = []
        for idx, (plan, _, _) in enumerate(clips):
            needs_prev = (
                (video_cfg.color_drift_correction or video_cfg.same_set_color_match)
                and not plan.is_live_action
                and plan.continuity is ContinuityMode.CONTINUE
                and plan.is_video
                and plan.source is not None
                and idx > 0
            )
            if needs_prev and chains:
                chains[-1].append(idx)
            else:
                chains.append([idx])

        def _conform_chain(indices: list[int]) -> None:
            prev_clip_info: tuple[Path, int] | None = None
            prev_was_color_matched = False
            chain_same_set_affine: ColorAffine | None = None
            chain_same_set_mixer: str | None = None
            for c_idx in indices:
                plan, clip, overlap = clips[c_idx]
                safe_id = require_safe_id(plan.shot_id, "shot id")
                vf_parts: list[str] = []
                applied_continue_drift = False
                handled_continue_boundary = False
                if plan.continuity is not ContinuityMode.CONTINUE:
                    chain_same_set_affine = None
                    chain_same_set_mixer = None
                if (
                    video_cfg.color_drift_correction
                    and not plan.is_live_action
                    and plan.continuity is ContinuityMode.CONTINUE
                    and prev_clip_info is not None
                    and plan.is_video
                    and plan.source is not None
                ):
                    handled_continue_boundary = True
                    # Clean-room VAE color-drift affine match using exact boundary frames only
                    # (inspired by SonderSaid/ComfyUI-Sonder-Editor color_correction.py).
                    prev_path, prev_last_idx = prev_clip_info
                    prev_png = work / f"{c_idx:04d}_{safe_id}_prev_ref.png"
                    curr_png = work / f"{c_idx:04d}_{safe_id}_curr_ref.png"
                    source_fps = _resolve_plan_source_fps(plan, timeline_rate)
                    start_idx = source_frame_index(
                        max(0.0, plan.head_handle + plan.sync_delay),
                        plan.drop_first_frame,
                        0,
                        timeline_rate,
                        source_fps,
                    )
                    media.extract_frame_at_index(prev_path, max(0, prev_last_idx), prev_png)
                    media.extract_frame_at_index(plan.source, start_idx, curr_png)
                    with Image.open(prev_png) as p_img, Image.open(curr_png) as c_img:
                        prev_arr, curr_arr = _fit_active_pair(p_img, c_img, out_w, out_h)
                    # When the chain head received a same-set color match, propagate its exact
                    # transform first so ridge-regularized boundary drift only removes residual
                    # VAE drift instead of damping the full setting shift.
                    if (
                        chain_same_set_affine is not None
                        and chain_same_set_mixer is not None
                        and not live_action_frames_by_idx
                    ):
                        vf_parts.append(chain_same_set_mixer)
                        curr_arr = chain_same_set_affine.apply(curr_arr)
                    # When live-action color matching or a predecessor setting grade/same-set
                    # match is active, the preceding conformed clip may carry a larger exposure or
                    # white-balance shift than normal VAE drift; widen boundary affine bounds so
                    # CONTINUE seams never saturate and pop.
                    if live_action_frames_by_idx or plan.grade_match or prev_was_color_matched:
                        affine = fit_color_drift_affine(
                            [curr_arr],
                            [prev_arr],
                            max_matrix_deviation=0.25,
                            max_bias=0.15,
                        )
                    else:
                        affine = fit_color_drift_affine([curr_arr], [prev_arr])
                    if mixer := affine.to_ffmpeg_colorchannelmixer():
                        vf_parts.append(mixer)
                        applied_continue_drift = True
                if (
                    live_action_frames_by_idx
                    and not plan.is_live_action
                    and plan.source is not None
                ):
                    nearest_la_idx = _nearest_live_action_index(
                        active_plans, c_idx, live_action_frames_by_idx
                    )
                    if nearest_la_idx is not None:
                        ai_samples = _sample_plan_frames(
                            plan, timeline_rate, work, f"ai_{c_idx:04d}_{safe_id}"
                        )
                        if ai_samples:
                            if applied_continue_drift:
                                grain = match_sensor_grain_strength(
                                    ai_samples, live_action_frames_by_idx[nearest_la_idx]
                                )
                                if grain > 0.0:
                                    vf_parts.append(f"noise=alls={grain:.2f}:allf=t+u")
                            else:
                                la_match = fit_live_action_color_and_grain_match(
                                    ai_samples, live_action_frames_by_idx[nearest_la_idx]
                                )
                                if la_vf := la_match.to_ffmpeg_filter():
                                    vf_parts.append(la_vf)
                ref_for_grade = grade_refs.get(c_idx)
                applied_setting_grade = False
                applied_same_set = False
                if (
                    ref_for_grade is not None
                    and not handled_continue_boundary
                    and not live_action_frames_by_idx
                    and grade_ref_frames.get(ref_for_grade)
                ):
                    src_samples = _sample_plan_frames(
                        plan, timeline_rate, work, f"grade_src_{c_idx:04d}_{safe_id}"
                    )
                    if src_samples:
                        grade_affine = fit_optimal_transport_color_match(
                            src_samples,
                            grade_ref_frames[ref_for_grade],
                            max_matrix_deviation=0.25,
                            max_bias=0.15,
                        )
                        if grade_mixer := grade_affine.to_ffmpeg_colorchannelmixer():
                            vf_parts.append(grade_mixer)
                            applied_setting_grade = True
                            log.info(
                                "Graded %s to match %s (salvage by grade)",
                                plan.shot_id,
                                clips[ref_for_grade][0].shot_id,
                            )
                anchor_for_set = same_set_refs.get(c_idx)
                if (
                    plan.continuity is ContinuityMode.CONTINUE
                    and not handled_continue_boundary
                    and not applied_setting_grade
                    and not live_action_frames_by_idx
                    and chain_same_set_mixer is not None
                ):
                    # Propagate the CONTINUE chain head's exact same-set affine so one-take seams
                    # stay pixel-continuous without independent follower shifts.
                    vf_parts.append(chain_same_set_mixer)
                    applied_same_set = True
                elif (
                    anchor_for_set is not None
                    and not applied_setting_grade
                    and not handled_continue_boundary
                    and not live_action_frames_by_idx
                ):
                    anchor_plan = clips[anchor_for_set][0]
                    anchor_key = anchor_plan.source_shot_id or anchor_plan.shot_id
                    src_key = plan.source_shot_id or plan.shot_id
                    anchor_samples = sampled_frames_by_source.get(anchor_key)
                    set_src_samples = sampled_frames_by_source.get(src_key)
                    if anchor_samples and set_src_samples:
                        set_affine = fit_optimal_transport_color_match(
                            set_src_samples,
                            anchor_samples,
                            max_matrix_deviation=_SAME_SET_MAX_MATRIX_DEVIATION,
                            max_bias=_SAME_SET_MAX_BIAS,
                        )
                        if set_mixer := set_affine.to_ffmpeg_colorchannelmixer():
                            vf_parts.append(set_mixer)
                            applied_same_set = True
                            chain_same_set_affine = set_affine
                            chain_same_set_mixer = set_mixer
                            log.info(
                                "Color-matched %s to setting anchor %s (same-set glue)",
                                plan.shot_id,
                                anchor_plan.shot_id,
                            )
                # When no post-concat grading pass runs, apply color_lut_vf per-clip so concat
                # stays stream-copy (-c copy) without an extra full-timeline re-encode.
                if color_lut_vf and not use_post_grade:
                    vf_parts.append(color_lut_vf)
                media.run(
                    clip_command(
                        plan,
                        clip,
                        out_w,
                        out_h,
                        timeline_rate,
                        extra_frames=overlap,
                        extra_vf=",".join(vf_parts) if vf_parts else None,
                        letterbox_aspect="none" if defer_letterbox else video_cfg.letterbox_aspect,
                        encode_args=encode_args,
                        source_color_space=(
                            media.probe_color_space(plan.source)
                            if plan.is_video and plan.source is not None
                            else None
                        ),
                        static_micro_push=video_cfg.static_micro_push,
                        **thread_kw,
                    )
                )
                prev_clip_info = (
                    (clip, plan.frames - 1) if (plan.is_video and plan.source is not None) else None
                )
                prev_was_color_matched = bool(
                    applied_setting_grade or applied_same_set or applied_continue_drift
                )

        if workers > 1 and len(chains) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(chains))) as pool:
                list(pool.map(_conform_chain, chains))
        else:
            for chain in chains:
                _conform_chain(chain)

        silent = work / "picture.mp4"
        post_vf_parts = [
            part
            for part in (
                color_lut_vf if use_post_grade else None,
                halation_vf,
                film_grain_vf,
                paper_grain_vf,
                letterbox_vf if defer_letterbox else None,
            )
            if part
        ]
        post_vf = (
            ",".join([*post_vf_parts, media.SDR_BT709_SETPARAMS_FILTER]) if post_vf_parts else None
        )
        pieces_with_frames = (
            _transition_pieces_with_frames(
                clips,
                work,
                timeline_rate,
                [name or "fade" for name in pair_names],
                encode_args=encode_args,
                workers=workers,
                **thread_kw,
            )
            if has_any_xfade
            else [(clip_path, plan.frames) for plan, clip_path, _ in clips]
        )
        entries = [
            f"file '{piece.name}'\nduration {float(Fraction(piece_frames, 1) / timeline_rate):.10f}"
            for piece, piece_frames in pieces_with_frames
        ]
        concat_list = work / "clips.txt"
        concat_list.write_text("\n".join(entries) + "\n", encoding="utf-8")
        fps_out_expr = ffmpeg_fps_expr(timeline_rate)
        rational_post_args = [
            "-r",
            fps_out_expr,
            "-fps_mode",
            "cfr",
            *(["-video_track_timescale", str(timescale)] if timescale is not None else []),
        ]
        copy_timescale_args = (
            ["-video_track_timescale", str(timescale)] if timescale is not None else []
        )
        concat_codec = (
            ["-vf", post_vf, *thread_args, *encode_args, *rational_post_args]
            if post_vf
            else [*thread_args, "-c", "copy", *copy_timescale_args]
        )
        media.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                *(filter_thread_args if post_vf else []),
                "-protocol_whitelist",
                "file",
                *(thread_args if post_vf else []),
                "-f",
                "concat",
                "-i",
                str(concat_list.resolve()),
                "-an",
                *concat_codec,
                str(silent.resolve()),
            ]
        )
        # Automatically level & duck diegetic SFX cues over the mix when any shot carries sfx_path.
        mux_audio = mix
        sfx_cues: list[foley_mod.DiegeticCue] = []
        for shot in manifest.shots:
            if not shot.sfx_path:
                continue
            sfx_src = project.path(shot.sfx_path)
            if not sfx_src.is_file():
                log.warning("%s: sfx_path not found (%s); skipping cue", shot.id, shot.sfx_path)
                continue
            safe_sfx_id = require_safe_id(shot.id, "shot id")
            leveled_sfx = work / f"{safe_sfx_id}_sfx.wav"
            # Only the shot's span of the SFX is played, so only that much is read and leveled.
            foley_mod.write_leveled_foley(
                sfx_src, leveled_sfx, max_seconds=max(0.05, shot.end - shot.start)
            )
            shot_syl = tuning_mod.shot_syllable_rate(shot.lyrics, shot.duration)
            fade_s, eff_duck_db, eff_gain_db, _ = foley_mod.beat_scaled_foley_params(
                tempo_bpm=assembly_tempo,
                syllables_per_second=shot_syl if shot_syl > 0.0 else None,
                base_duck_db=shot.sfx_duck_db,
                base_gain_db=shot.sfx_gain_db,
            )
            sfx_cues.append(
                foley_mod.DiegeticCue(
                    audio_path=leveled_sfx,
                    start=shot.start,
                    end=shot.end,
                    gain_db=eff_gain_db,
                    duck_db=eff_duck_db,
                    fade_seconds=fade_s,
                )
            )
        if sfx_cues:
            mux_audio = foley_mod.build_ducked_audio_mix(mix, sfx_cues, work / "mix_ducked.wav")
            log.info("Blended %d diegetic SFX cue(s) with automatic song ducking", len(sfx_cues))

        try:
            sfx_boundaries = (
                sorted({t for cue in sfx_cues for t in (cue.start, cue.end) if t > 0.0})
                if sfx_cues
                else []
            )
            bqa = broadcast_qa_mod.analyze_broadcast_audio(mux_audio, boundary_times=sfx_boundaries)
            if bqa.problems():
                log.warning("Final audio QA: %s", bqa.summary())
        except Exception as exc:  # noqa: BLE001
            log.warning("Skipped broadcast audio QA on %s: %s", mux_audio.name, exc)

        fd_out, out_tmp = tempfile.mkstemp(
            prefix=f".mvd_{output.stem}_", suffix=".part.mp4", dir=output.parent
        )
        os.close(fd_out)
        out_part = Path(out_tmp)
        final_video_dur = float(Fraction(sum(p.frames for p in active_plans), 1) / timeline_rate)
        hit_trimmed = resolved.hit_trimmed_frames > 0
        use_shortest = hit_trimmed or not (
            extra_tail_frames > 0
            or (mix_duration is not None and abs(final_video_dur - mix_duration) <= 0.25)
        )
        try:
            audio_input = mux_audio
            audio_codec_args = ["-c:a", "aac", "-b:a", "320k"]
            if video_cfg.audio_true_peak_guard:
                audio_input = _encode_guarded_aac(
                    mux_audio,
                    work,
                    trim_end_seconds=final_video_dur if hit_trimmed else None,
                    **thread_kw,
                )
                audio_codec_args = ["-c:a", "copy"]
            elif hit_trimmed and (trim_af := _audio_trim_fade_filter(final_video_dur)):
                audio_codec_args = ["-af", trim_af, "-c:a", "aac", "-b:a", "320k"]
            mux_cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
                str(silent.resolve()),
                "-protocol_whitelist",
                "file",
                "-i",
                str(audio_input.resolve()),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                *thread_args,
                "-c:v",
                "copy",
                *audio_codec_args,
                # -shortest alone is not reliable with a stream-copied video (FFmpeg 7/8 can keep
                # muxing audio seconds past the last video packet under load), so the exact
                # video length also caps the output.
                *(["-shortest", "-t", f"{final_video_dur:.6f}"] if use_shortest else []),
            ]
            if timescale is not None:
                mux_cmd.extend(["-video_track_timescale", str(timescale)])
            if video_cfg.strip_metadata:
                mux_cmd.extend(["-map_metadata", "-1"])
            mux_cmd.extend(["-movflags", "+faststart", str(out_part.resolve())])
            media.run(mux_cmd)
            os.replace(out_part, output)
        except BaseException:
            out_part.unlink(missing_ok=True)
            raise
    try:
        _write_duplicate_clips_sidecar(output, duplicate_pairs)
    except OSError as exc:
        log.warning("Could not write duplicate-clip findings for %s: %s", output, exc)
    if video_cfg.emit_timeline:
        from pydantic import ValidationError

        from mvdirector.timeline import (
            build_timeline_from_plan,
            timeline_sidecar_path,
            video_fingerprint,
            write_timeline,
        )

        try:
            tl = build_timeline_from_plan(project, manifest, resolved)
            tl = tl.model_copy(update={"source_video": video_fingerprint(output)})
            write_timeline(tl, timeline_sidecar_path(output))
        except (MVDError, OSError, ValidationError) as exc:
            log.warning("Could not write timeline sidecar for %s: %s", output, exc)
    if video_cfg.emit_captions or video_cfg.emit_chapters:
        from mvdirector.captions import read_project_user_lyrics, write_caption_sidecars

        cap_root: Path | None = None
        with suppress(OSError, RuntimeError):
            root_res = project.root.resolve()
            if output.resolve().is_relative_to(root_res) or output.parent.resolve().is_relative_to(
                root_res
            ):
                cap_root = project.root
        try:
            cap_res = write_caption_sidecars(
                output,
                resolved.analysis,
                manifest=manifest,
                project_root=cap_root,
                emit_srt=video_cfg.emit_captions,
                emit_vtt=video_cfg.emit_captions,
                emit_chapters=video_cfg.emit_chapters,
                user_lyrics=read_project_user_lyrics(project),
            )
            for warning in cap_res.chapter_warnings:
                log.warning("YouTube chapters: %s", warning)
        except (MVDError, OSError) as exc:
            log.warning("Could not write caption/chapter sidecars for %s: %s", output, exc)
    log.info("Wrote %s (%d shots)", output, len(active_plans))
    return output
