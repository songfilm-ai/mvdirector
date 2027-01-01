# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for the temporal mid-clip dissolve / soft scene-cut detector in qc/video.py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from mvdirector import media
from mvdirector.config import ProjectConfig, VideoQCConfig
from mvdirector.models import (
    AudioSlice,
    CheckStatus,
    Framing,
    Manifest,
    ProjectMode,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
)
from mvdirector.qc.video import VideoQC, detect_mid_clip_dissolve


def _textured_scene(
    seed: int,
    *,
    h: int = 128,
    w: int = 128,
    monochrome: bool = False,
) -> np.ndarray:
    """Synthesize a deterministic multi-scale textured RGB scene."""
    rng = np.random.default_rng(seed)
    yy, _xx = np.mgrid[0:h, 0:w].astype(np.float64)
    bg = rng.integers(35, 115, size=(1, 1, 3)).astype(np.float64)
    img = np.broadcast_to(bg, (h, w, 3)).copy()
    img += (yy[:, :, None] / max(h, 1)) * rng.uniform(-30.0, 45.0, size=(1, 1, 3))
    for _ in range(32):
        y0 = int(rng.integers(0, max(1, h - 14)))
        x0 = int(rng.integers(0, max(1, w - 14)))
        sh = int(rng.integers(10, max(11, min(32, h))))
        sw = int(rng.integers(10, max(11, min(32, w))))
        col = rng.integers(20, 240, size=3).astype(np.float64)
        img[y0 : min(h, y0 + sh), x0 : min(w, x0 + sw)] = col
    img += rng.normal(0.0, 5.0, size=(h, w, 3))
    clipped = np.clip(img, 0, 255).astype(np.uint8)
    if monochrome:
        gray = np.mean(clipped, axis=2, keepdims=True)
        return np.repeat(gray, 3, axis=2).astype(np.uint8)
    return clipped


def _wide_landscape(seed: int = 505, *, h: int = 300, w: int = 360) -> np.ndarray:
    """Large textured canvas for smooth camera pan, tilt, roll, and zoom trajectories."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)
    img[:, :, 0] = 65.0 + 48.0 * np.sin(xx / 18.0) + 36.0 * np.cos(yy / 22.0)
    img[:, :, 1] = 85.0 + 44.0 * np.cos(xx / 14.0 + 1.0) + 32.0 * np.sin(yy / 17.0)
    img[:, :, 2] = 110.0 + 48.0 * np.sin((xx + yy) / 20.0)
    for _ in range(100):
        y0 = int(rng.integers(0, h - 12))
        x0 = int(rng.integers(0, w - 12))
        sh = int(rng.integers(8, 26))
        sw = int(rng.integers(8, 26))
        img[y0 : min(h, y0 + sh), x0 : min(w, x0 + sw)] = rng.integers(30, 235, size=3).astype(
            np.float64
        )
    img += rng.normal(0.0, 4.5, size=(h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def _living_frame(base: np.ndarray, t: int, *, speed: float = 0.3) -> np.ndarray:
    """Add mild breathing motion so single-scene clips have realistic non-zero motion."""
    shift = int(round(math.sin(t * 0.25) * 2.0 * speed))
    out = np.roll(base, shift, axis=1).astype(np.float64)
    out += math.sin(t * 0.4) * 1.5
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_crossfade_clip(
    scene_a: np.ndarray,
    scene_b: np.ndarray,
    *,
    fps: float = 24.0,
    total_frames: int = 96,
    dissolve_seconds: float = 1.0,
    start_frame: int | None = None,
) -> list[np.ndarray]:
    n_trans = max(3, int(round(dissolve_seconds * fps)))
    t0 = (total_frames - n_trans) // 2 if start_frame is None else start_frame
    frames: list[np.ndarray] = []
    for t in range(total_frames):
        fa = _living_frame(scene_a, t).astype(np.float64)
        fb = _living_frame(scene_b, t).astype(np.float64)
        if t < t0:
            frames.append(fa.astype(np.uint8))
        elif t >= t0 + n_trans:
            frames.append(fb.astype(np.uint8))
        else:
            alpha = (t - t0 + 1) / float(n_trans + 1)
            frames.append(np.clip((1.0 - alpha) * fa + alpha * fb, 0, 255).astype(np.uint8))
    return frames


def _make_shot(*, allow_cuts: bool = False, duration: float = 4.0) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=duration,
        audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=duration, head_handle=0.0),
        num_frames=int(round(duration * 24)),
        type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        intensity=0.5,
        still_prompt="Medium shot of an architectural courtyard in soft evening light.",
        motion_prompt="Steady slow camera drift across the courtyard.",
        video_role=VideoRole.ATMOSPHERIC_CUTAWAY,
        allow_cuts=allow_cuts,
    )


def _make_manifest(shot: Shot) -> Manifest:
    return Manifest(
        title="Synthetic Test",
        duration=max(shot.end, 8.0),
        fps=24,
        mode=ProjectMode.STANDARD,
        visual_bible=VisualBible(
            style="Naturalistic live-action",
            palette="amber and slate",
            lighting="soft practical key light",
        ),
        shots=[shot],
    )


# ---------------------------------------------------------------------------
# Positive detection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dissolve_seconds", [0.5, 1.0, 1.5])
def test_detects_linear_crossfades_across_durations(dissolve_seconds: float) -> None:
    scene_a = _textured_scene(101)
    scene_b = _textured_scene(202)
    frames = _make_crossfade_clip(scene_a, scene_b, dissolve_seconds=dissolve_seconds)

    report = detect_mid_clip_dissolve(frames, fps=24.0)
    assert report.detected is True
    assert "crossfade" in report.kind or "dissolve" in report.kind
    assert report.start_seconds < report.end_seconds
    assert report.struct_similarity < 0.45
    assert report.monotonicity >= 0.85


def test_detects_early_and_tail_crossfades() -> None:
    scene_a = _textured_scene(101)
    scene_b = _textured_scene(202)
    early = _make_crossfade_clip(scene_a, scene_b, dissolve_seconds=0.75, start_frame=8)
    tail = _make_crossfade_clip(scene_a, scene_b, dissolve_seconds=0.80, start_frame=74)
    assert detect_mid_clip_dissolve(early, fps=24.0).detected is True
    assert detect_mid_clip_dissolve(tail, fps=24.0).detected is True


def test_detects_monochrome_and_low_key_crossfades() -> None:
    mono_frames = _make_crossfade_clip(
        _textured_scene(303, monochrome=True),
        _textured_scene(404, monochrome=True),
        dissolve_seconds=1.0,
    )
    mono_report = detect_mid_clip_dissolve(mono_frames, fps=24.0)
    assert mono_report.detected is True

    dark_a = np.clip(_textured_scene(101).astype(np.float64) * 0.32, 0, 255).astype(np.uint8)
    dark_b = np.clip(_textured_scene(202).astype(np.float64) * 0.32, 0, 255).astype(np.uint8)
    dark_frames = _make_crossfade_clip(dark_a, dark_b, dissolve_seconds=1.0)
    dark_report = detect_mid_clip_dissolve(dark_frames, fps=24.0)
    assert dark_report.detected is True


@pytest.mark.parametrize("scale", [1.0, 0.35], ids=["standard", "low-key"])
def test_detects_fade_through_black_soft_cut(scale: float) -> None:
    scene_a = np.clip(_textured_scene(101).astype(np.float64) * scale, 0, 255).astype(np.uint8)
    scene_b = np.clip(_textured_scene(202).astype(np.float64) * scale, 0, 255).astype(np.uint8)
    frames: list[np.ndarray] = []
    for t in range(96):
        fa = _living_frame(scene_a, t).astype(np.float64)
        fb = _living_frame(scene_b, t).astype(np.float64)
        if t < 36:
            frames.append(fa.astype(np.uint8))
        elif t < 46:
            gain = 1.0 - (t - 35) / 10.0
            frames.append(np.clip(fa * gain, 0, 255).astype(np.uint8))
        elif t < 56:
            gain = (t - 45) / 10.0
            frames.append(np.clip(fb * gain, 0, 255).astype(np.uint8))
        else:
            frames.append(fb.astype(np.uint8))

    report = detect_mid_clip_dissolve(frames, fps=24.0)
    assert report.detected is True
    assert "dip-to-black" in report.kind
    assert report.grad_dip_ratio <= 0.40


def test_detects_dip_to_white_soft_cut() -> None:
    scene_a = _textured_scene(101)
    scene_b = _textured_scene(202)
    frames: list[np.ndarray] = []
    for t in range(96):
        fa = _living_frame(scene_a, t).astype(np.float64)
        fb = _living_frame(scene_b, t).astype(np.float64)
        if t < 36:
            frames.append(fa.astype(np.uint8))
        elif t < 46:
            u = (t - 35) / 10.0
            frames.append(np.clip(fa * (1.0 - u) + 255.0 * u, 0, 255).astype(np.uint8))
        elif t < 56:
            u = (t - 45) / 10.0
            frames.append(np.clip(255.0 * (1.0 - u) + fb * u, 0, 255).astype(np.uint8))
        else:
            frames.append(fb.astype(np.uint8))

    report = detect_mid_clip_dissolve(frames, fps=24.0)
    assert report.detected is True
    assert "dip-to-white" in report.kind


def test_detects_gradual_nonlinear_morph_and_panning_dissolve() -> None:
    scene_a = _textured_scene(101)
    scene_b = _textured_scene(202)
    scene_c = _textured_scene(707)
    morph_frames: list[np.ndarray] = []
    for t in range(96):
        fa = _living_frame(scene_a, t).astype(np.float64)
        fb = _living_frame(scene_b, t).astype(np.float64)
        fc = _living_frame(scene_c, t).astype(np.float64)
        if t < 38:
            morph_frames.append(fa.astype(np.uint8))
        elif t >= 58:
            morph_frames.append(fb.astype(np.uint8))
        else:
            alpha = (t - 37) / 21.0
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            w_mid = 0.45 * math.sin(math.pi * s)
            mid = (1.0 - w_mid) * ((1.0 - s) * fa + s * fb) + w_mid * fc
            morph_frames.append(np.clip(mid, 0, 255).astype(np.uint8))

    assert detect_mid_clip_dissolve(morph_frames, fps=24.0).detected is True

    # Dissolve between two gently panning distinct scenes must still be caught.
    wide_a = _wide_landscape(505)
    wide_b = _wide_landscape(606)
    pan_dissolve: list[np.ndarray] = []
    for t in range(96):
        x0 = int(round(t * 0.6))
        fa = wide_a[86:214, x0 : x0 + 128].astype(np.float64)
        fb = wide_b[86:214, x0 : x0 + 128].astype(np.float64)
        if t < 36:
            pan_dissolve.append(fa.astype(np.uint8))
        elif t >= 60:
            pan_dissolve.append(fb.astype(np.uint8))
        else:
            alpha = (t - 35) / 25.0
            pan_dissolve.append(np.clip((1.0 - alpha) * fa + alpha * fb, 0, 255).astype(np.uint8))

    assert detect_mid_clip_dissolve(pan_dissolve, fps=24.0).detected is True


@pytest.mark.parametrize(
    ("fps", "total_frames", "h", "w"),
    [
        (16.0, 64, 128, 128),
        (30.0, 120, 96, 160),
        (24.0, 96, 160, 90),
    ],
    ids=["16fps-square", "30fps-16x9", "24fps-9x16"],
)
def test_detects_dissolve_across_frame_rates_and_aspect_ratios(
    fps: float, total_frames: int, h: int, w: int
) -> None:
    frames = _make_crossfade_clip(
        _textured_scene(111, h=h, w=w),
        _textured_scene(222, h=h, w=w),
        fps=fps,
        total_frames=total_frames,
        dissolve_seconds=1.0,
    )
    assert detect_mid_clip_dissolve(frames, fps=fps).detected is True


# ---------------------------------------------------------------------------
# Negative boundary tests (must NOT trigger false positives)
# ---------------------------------------------------------------------------


def test_tolerates_smooth_pans_tilts_diagonal_and_scurve_camera_moves() -> None:
    wide = _wide_landscape(505)
    soft_wide = np.asarray(Image.fromarray(wide).filter(ImageFilter.GaussianBlur(radius=2.5)))

    # Moderate horizontal pan
    h_pan = [
        wide[86:214, int(round(t * 1.5)) : int(round(t * 1.5)) + 128].copy() for t in range(96)
    ]
    assert detect_mid_clip_dissolve(h_pan, fps=24.0).detected is False

    # Fast horizontal pan (>1.7x frame width across clip)
    fast_pan = [
        wide[
            86:214,
            min(wide.shape[1] - 128, int(round(t * 2.3))) : min(
                wide.shape[1] - 128, int(round(t * 2.3))
            )
            + 128,
        ].copy()
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(fast_pan, fps=24.0).detected is False

    # Smooth vertical tilt
    v_tilt = [
        wide[
            min(wide.shape[0] - 128, int(round(t * 1.6))) : min(
                wide.shape[0] - 128, int(round(t * 1.6))
            )
            + 128,
            116:244,
        ].copy()
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(v_tilt, fps=24.0).detected is False

    # Diagonal pan + tilt
    diag = [
        wide[
            min(wide.shape[0] - 128, int(round(t * 1.4))) : min(
                wide.shape[0] - 128, int(round(t * 1.4))
            )
            + 128,
            min(wide.shape[1] - 128, int(round(t * 1.7))) : min(
                wide.shape[1] - 128, int(round(t * 1.7))
            )
            + 128,
        ].copy()
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(diag, fps=24.0).detected is False

    # S-curve shallow-DOF pan
    scurve: list[np.ndarray] = []
    for t in range(96):
        u = t / 95.0
        s = u * u * (3.0 - 2.0 * u)
        x0 = int(round(s * 180))
        scurve.append(soft_wide[86:214, x0 : x0 + 128].copy())
    assert detect_mid_clip_dissolve(scurve, fps=24.0).detected is False


def test_tolerates_smooth_zoom_dolly_and_camera_roll() -> None:
    wide = _wide_landscape(505)
    pil_wide = Image.fromarray(wide)
    cx, cy = wide.shape[1] / 2.0, wide.shape[0] / 2.0

    zoom_in: list[np.ndarray] = []
    for t in range(96):
        zoom = 1.0 + 0.9 * (t / 95.0)
        cw = 280.0 / zoom
        crop = pil_wide.crop((cx - cw / 2, cy - cw / 2, cx + cw / 2, cy + cw / 2)).resize(
            (128, 128), Image.Resampling.BILINEAR
        )
        zoom_in.append(np.asarray(crop))
    assert detect_mid_clip_dissolve(zoom_in, fps=24.0).detected is False
    assert detect_mid_clip_dissolve(list(reversed(zoom_in)), fps=24.0).detected is False

    roll: list[np.ndarray] = []
    for t in range(96):
        rot = pil_wide.rotate(25.0 * (t / 95.0), resample=Image.Resampling.BILINEAR)
        roll.append(np.asarray(rot.crop((int(cx) - 64, int(cy) - 64, int(cx) + 64, int(cy) + 64))))
    assert detect_mid_clip_dissolve(roll, fps=24.0).detected is False


def test_tolerates_strobes_lighting_pulses_color_washes_and_spotlight_sweeps() -> None:
    scene = _textured_scene(101)
    wide = _wide_landscape(505)

    # Single bright flash / lightning pulse
    flash = [
        np.clip(
            _living_frame(scene, t).astype(np.float64)
            + (math.sin(math.pi * (t - 40) / 12.0) * 140.0 if 40 <= t <= 52 else 0.0),
            0,
            255,
        ).astype(np.uint8)
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(flash, fps=24.0).detected is False

    # Multi-pulse club strobe
    multi_strobe = [
        np.clip(
            _living_frame(scene, t).astype(np.float64)
            + (max(0.0, math.sin(t * 0.55)) ** 4) * 110.0,
            0,
            255,
        ).astype(np.uint8)
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(multi_strobe, fps=24.0).detected is False

    # Sustained warm-to-cool stage color wash on the same scene
    wash: list[np.ndarray] = []
    for t in range(96):
        base = _living_frame(scene, t).astype(np.float64)
        s = float(np.clip((t - 35) / 24.0, 0.0, 1.0))
        gains = np.array([1.0 - 0.35 * s, 1.0 + 0.05 * s, 1.0 + 0.55 * s])
        wash.append(
            np.clip(
                base * gains[None, None, :] + np.array([-10 * s, 5 * s, 25 * s]), 0, 255
            ).astype(np.uint8)
        )
    assert detect_mid_clip_dissolve(wash, fps=24.0).detected is False

    # Extreme moving spotlight sweep across a dark room (same scene geometry)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    spotlight = [
        np.clip(
            scene.astype(np.float64)
            * (
                0.05
                + 1.8
                * np.exp(-((xx - (10.0 + 108.0 * t / 95.0)) ** 2 + (yy - 64.0) ** 2) / (2 * 28**2))
            )[:, :, None],
            0,
            255,
        ).astype(np.uint8)
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(spotlight, fps=24.0).detected is False

    # Combined pan + lighting pulse
    pan_pulse = [
        np.clip(
            wide[86:214, int(round(t * 1.5)) : int(round(t * 1.5)) + 128].astype(np.float64)
            + (math.sin(math.pi * (t - 36) / 18.0) * 90.0 if 36 <= t <= 54 else 0.0),
            0,
            255,
        ).astype(np.uint8)
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(pan_pulse, fps=24.0).detected is False

    # Same-scene blackout-and-restore + start-of-clip fade-in from black
    blackout_same = [
        np.clip(
            _living_frame(scene, t).astype(np.float64)
            * (max(0.05, abs((t - 48) / 10.0)) if 38 <= t <= 58 else 1.0),
            0,
            255,
        ).astype(np.uint8)
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(blackout_same, fps=24.0).detected is False

    fade_in = [
        np.clip(_living_frame(scene, t).astype(np.float64) * min(1.0, t / 20.0), 0, 255).astype(
            np.uint8
        )
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(fade_in, fps=24.0).detected is False


def test_tolerates_active_performer_motion_over_stable_background() -> None:
    bg = _textured_scene(101)
    subject = _textured_scene(999, h=58, w=48)

    # Active foreground swaying/gesturing against stable set
    sway: list[np.ndarray] = []
    for t in range(96):
        frame = _living_frame(bg, t, speed=0.2).copy()
        cx = int(round(64 + 28 * math.sin(t * 0.14)))
        cy = int(round(66 + 10 * math.cos(t * 0.18)))
        y0, x0 = max(0, cy - 29), max(0, cx - 24)
        y1, x1 = min(128, y0 + 58), min(128, x0 + 48)
        frame[y0:y1, x0:x1] = subject[: y1 - y0, : x1 - x0]
        sway.append(frame)
    assert detect_mid_clip_dissolve(sway, fps=24.0).detected is False

    # Performer walking across frame from left to right
    walk_across: list[np.ndarray] = []
    for t in range(96):
        frame = _living_frame(bg, t, speed=0.15).copy()
        x0 = int(round(-30 + t * 1.6))
        src_x0 = max(0, -x0)
        dst_x0 = max(0, x0)
        dst_x1 = min(128, x0 + 48)
        if dst_x1 > dst_x0:
            frame[40:98, dst_x0:dst_x1] = subject[:, src_x0 : src_x0 + (dst_x1 - dst_x0)]
        walk_across.append(frame)
    assert detect_mid_clip_dissolve(walk_across, fps=24.0).detected is False

    # Close-up performer swaying against shallow-DOF bokeh background
    bokeh_bg = np.asarray(Image.fromarray(bg).filter(ImageFilter.GaussianBlur(radius=6.0)))
    torso = _textured_scene(612, h=96, w=76)
    closeup_sway: list[np.ndarray] = []
    for t in range(96):
        frame = bokeh_bg.copy()
        x0 = 26 + int(round(18 * math.sin(t * 0.10)))
        y0 = 28 + int(round(6 * math.cos(t * 0.14)))
        src_x0, src_y0 = max(0, -x0), max(0, -y0)
        dst_x0, dst_y0 = max(0, x0), max(0, y0)
        dst_x1, dst_y1 = min(128, x0 + 76), min(128, y0 + 96)
        frame[dst_y0:dst_y1, dst_x0:dst_x1] = torso[
            src_y0 : src_y0 + (dst_y1 - dst_y0), src_x0 : src_x0 + (dst_x1 - dst_x0)
        ]
        closeup_sway.append(frame)
    assert detect_mid_clip_dissolve(closeup_sway, fps=24.0).detected is False


def test_graceful_no_op_on_hard_cuts_short_clips_and_degenerate_inputs() -> None:
    scene_a = _textured_scene(101)
    scene_b = _textured_scene(202)

    # 1-frame hard cut belongs to _temporal_checks, not dissolve detection.
    hard_cut = [
        _living_frame(scene_a, t) if t < 48 else _living_frame(scene_b, t) for t in range(96)
    ]
    assert detect_mid_clip_dissolve(hard_cut, fps=24.0).detected is False

    # Short clips, flat brightness ramps, invalid fps/thresholds, grayscale & float frames.
    assert detect_mid_clip_dissolve([], fps=24.0).detected is False
    assert detect_mid_clip_dissolve([scene_a] * 6, fps=24.0).detected is False
    flat_ramp = [np.full((64, 64, 3), int(20 + t * 2), dtype=np.uint8) for t in range(96)]
    assert detect_mid_clip_dissolve(flat_ramp, fps=24.0).detected is False
    assert detect_mid_clip_dissolve([scene_a] * 24, fps=0.0).detected is False
    assert detect_mid_clip_dissolve([scene_a] * 24, fps=float("nan")).detected is False
    assert detect_mid_clip_dissolve([scene_a] * 24, fps=True).detected is False  # type: ignore[arg-type]
    assert detect_mid_clip_dissolve([scene_a] * 24, struct_sim_max=float("nan")).detected is False

    # 2D grayscale & float [0, 1] crossfades normalize cleanly without crashing.
    gray_a = scene_a[:, :, 0]
    gray_b = scene_b[:, :, 0]
    gray_clip = [
        (
            gray_a
            if t < 36
            else (
                gray_b if t >= 60 else ((1 - (t - 35) / 25.0) * gray_a + ((t - 35) / 25.0) * gray_b)
            )
        ).astype(np.float32)
        / 255.0
        for t in range(96)
    ]
    assert detect_mid_clip_dissolve(gray_clip, fps=24.0).detected is True


# ---------------------------------------------------------------------------
# Composed end-to-end VideoQC.evaluate() integration & config validation
# ---------------------------------------------------------------------------


def test_video_qc_evaluate_hard_fails_dissolve_and_honors_allow_cuts_and_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene_a = _textured_scene(101)
    scene_b = _textured_scene(202)
    dissolve_frames = _make_crossfade_clip(scene_a, scene_b, dissolve_seconds=1.0)
    wide = _wide_landscape(505)
    pan_frames = [
        wide[86:214, int(round(t * 1.5)) : int(round(t * 1.5)) + 128].copy() for t in range(96)
    ]

    info = media.MediaInfo(width=128, height=128, fps=24.0, duration=4.0, has_audio=False)
    monkeypatch.setattr(media, "probe", lambda _p: info)

    vision_calls = 0

    class _SpyVision:
        def judge_video(self, *args: object, **kwargs: object) -> object:
            nonlocal vision_calls
            vision_calls += 1
            raise AssertionError("vision judge should be skipped on hard dissolve failure")

    # 1. Single-take clip (allow_cuts=False): temporal passes (no 1-frame cut),
    # temporal_dissolve hard-fails, report fails, and vision QC is fast-failed.
    cfg = ProjectConfig()
    cfg.qc.skip_vision_on_hard_fail = True
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: list(dissolve_frames))
    gate = VideoQC(cfg.qc, cfg.video, None, None, _SpyVision())  # type: ignore[arg-type]
    shot = _make_shot(allow_cuts=False)
    rep_fail = gate.evaluate(
        tmp_path / "v.mp4",
        shot,
        _make_manifest(shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    temporal = next(c for c in rep_fail.checks if c.name == "temporal")
    dissolve = next(c for c in rep_fail.checks if c.name == "temporal_dissolve")
    assert temporal.status is CheckStatus.PASSED
    assert dissolve.status is CheckStatus.FAILED
    assert dissolve.hard is True
    assert dissolve.metrics["dissolve_detected"] == 1.0
    assert dissolve.fix_hint
    assert rep_fail.passed is False
    assert vision_calls == 0

    # 2. allow_cuts=True: dissolve check is exempt and the clip passes.
    montage_shot = _make_shot(allow_cuts=True)
    gate_no_vision = VideoQC(cfg.qc, cfg.video, None, None, None)
    rep_montage = gate_no_vision.evaluate(
        tmp_path / "v.mp4",
        montage_shot,
        _make_manifest(montage_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    assert all(c.name != "temporal_dissolve" for c in rep_montage.checks)
    assert rep_montage.passed is True

    # 3. dissolve_detection_enabled=False: check is disabled cleanly.
    cfg_off = ProjectConfig()
    cfg_off.qc.video.dissolve_detection_enabled = False
    gate_off = VideoQC(cfg_off.qc, cfg_off.video, None, None, None)
    rep_off = gate_off.evaluate(
        tmp_path / "v.mp4",
        shot,
        _make_manifest(shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    assert all(c.name != "temporal_dissolve" for c in rep_off.checks)
    assert rep_off.passed is True

    # 4. Smooth pan single-take clip: temporal_dissolve passes cleanly.
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: list(pan_frames))
    rep_pan = gate_no_vision.evaluate(
        tmp_path / "v.mp4",
        shot,
        _make_manifest(shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    pan_dissolve = next(c for c in rep_pan.checks if c.name == "temporal_dissolve")
    assert pan_dissolve.status is CheckStatus.PASSED
    assert pan_dissolve.hard is False
    assert rep_pan.passed is True


def test_video_qc_config_validates_dissolve_thresholds() -> None:
    defaults = VideoQCConfig()
    assert defaults.dissolve_detection_enabled is True
    assert defaults.dissolve_struct_sim_max == pytest.approx(0.45)

    with pytest.raises(ValueError, match="must be a number, not a boolean"):
        VideoQCConfig(dissolve_struct_sim_max=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VideoQCConfig(dissolve_struct_sim_max=0.0)
    with pytest.raises(ValueError):
        VideoQCConfig(dissolve_struct_sim_max=1.5)
    with pytest.raises(ValueError):
        VideoQCConfig(dissolve_struct_sim_max=float("nan"))
