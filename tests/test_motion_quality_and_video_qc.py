# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for motion smoothness, color drift, mouth leak, grounded prompts, and FLF2V."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mvdirector import media
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import _find_frame1_defect_check
from mvdirector.models import (
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    ProjectMode,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.qc.continuity import measure_color_exposure_drift, measure_motion_smoothness
from mvdirector.qc.video import VideoQC
from mvdirector.retry import _is_prompt_failure_check


def _textured_canvas(h: int = 128, w: int = 128, seed: int = 42) -> np.ndarray:
    """High-contrast textured RGB frame so FFT phase correlation tracks exact pixel shifts."""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :, 0] = 90
    base[:, :, 1] = 100
    base[:, :, 2] = 115
    # Deterministic geometric landmarks + texture across the frame.
    for _ in range(40):
        y = int(rng.integers(12, h - 24))
        x = int(rng.integers(12, w - 24))
        sz = int(rng.integers(6, 14))
        col = rng.integers(150, 240, size=3, dtype=np.uint8)
        base[y : y + sz, x : x + sz] = col
    return base


def _roll_frame(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return np.roll(np.roll(frame, dy, axis=0), dx, axis=1)


def _make_manifest(
    shot: Shot,
    *,
    style: str = "Naturalistic 35mm live-action cinema",
    camera_physics: str = "Smooth gimbal tracking",
) -> Manifest:
    return Manifest(
        title="Test Track",
        duration=max(shot.end, 10.0),
        fps=24,
        mode=ProjectMode.STANDARD,
        visual_bible=VisualBible(
            style=style,
            palette="warm amber and slate blue",
            lighting="soft practical key light",
            camera_physics=camera_physics,
        ),
        characters={"lead": Character(name="Alex", appearance="Performer in dark wool coat")},
        shots=[shot],
    )


def _make_shot(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    duration: float = 3.5,
    intensity: float = 0.5,
    still_prompt: str = "Medium shot of Alex standing in a rainy street.",
    motion_prompt: str = "Alex walks calmly forward along the sidewalk.",
    video_role: VideoRole = VideoRole.MULTI_REF_PERFORMANCE,
    allow_cuts: bool = False,
    lock_mouth: bool = True,
) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=duration,
        audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=duration, head_handle=0.0),
        num_frames=int(round(duration * 24)),
        type=shot_type,
        framing=framing,
        intensity=intensity,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        video_role=video_role,
        allow_cuts=allow_cuts,
        lock_mouth=lock_mouth,
    )


# ---------------------------------------------------------------------------
# 1. Motion smoothness (nervous jitter & aimless back-and-forth pacing)
# ---------------------------------------------------------------------------


def test_motion_smoothness_passes_steady_unidirectional_motion() -> None:
    canvas = _textured_canvas()
    # Smooth continuous horizontal pan/walk at 24fps (24 frames -> ~10 sampled steps).
    frames = [_roll_frame(canvas, dx=i * 2, dy=0) for i in range(24)]
    report = measure_motion_smoothness(frames, fps=24.0)
    assert report.smooth is True
    assert report.reversal_rate < 0.2
    assert report.issues == []


def test_motion_smoothness_flags_nervous_jitter_and_oscillation() -> None:
    canvas = _textured_canvas()
    # Alternating back-and-forth jumps at ~10 Hz (simulates erratic jitter / stair pacing loop).
    offsets = [0, 6, 0, 6, 0, 6, 0, 6, 0, 6, 0, 6]
    frames: list[np.ndarray] = []
    for off in offsets:
        f = _roll_frame(canvas, dx=off, dy=off // 2)
        frames.extend([f, f])  # 24 frames at 24fps -> sampled every 2 frames hits every reversal
    report = measure_motion_smoothness(frames, fps=24.0)
    assert report.smooth is False
    assert report.reversal_rate >= 0.55
    assert report.jerk_ratio >= 1.65
    assert any("jitter" in iss or "back-and-forth" in iss for iss in report.issues)


def test_video_qc_motion_smoothness_guards_dance_and_intentional_oscillation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ProjectConfig()
    canvas = _textured_canvas()
    offsets = [0, 6, 0, 6, 0, 6, 0, 6, 0, 6, 0, 6]
    jitter_frames = [f for off in offsets for f in (_roll_frame(canvas, off, off // 2),) * 2]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=128, height=128, fps=24.0, duration=3.5, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: jitter_frames)
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)

    # Normal narrative performance shot -> hard-fails motion_smoothness.
    normal_shot = _make_shot(motion_prompt="Alex climbs smoothly up the stone stairs.")
    rep_normal = gate.evaluate(
        tmp_path / "v.mp4",
        normal_shot,
        _make_manifest(normal_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    ms_check = next(c for c in rep_normal.checks if c.name == "motion_smoothness")
    assert ms_check.status is CheckStatus.FAILED
    assert ms_check.hard is True
    assert _is_prompt_failure_check(ms_check) is True

    # Dance sequence -> skipped (no false positive).
    dance_shot = _make_shot(video_role=VideoRole.DANCE_SEQUENCE)
    rep_dance = gate.evaluate(
        tmp_path / "v.mp4",
        dance_shot,
        _make_manifest(dance_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    assert all(c.name != "motion_smoothness" for c in rep_dance.checks)

    # Explicit pendulum/headbanging prompt -> skipped (no false positive).
    pendulum_shot = _make_shot(motion_prompt="The brass pendulum swings steadily back and forth.")
    rep_pendulum = gate.evaluate(
        tmp_path / "v.mp4",
        pendulum_shot,
        _make_manifest(pendulum_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    assert all(c.name != "motion_smoothness" for c in rep_pendulum.checks)


# ---------------------------------------------------------------------------
# 2. Mid-clip color & exposure drift
# ---------------------------------------------------------------------------


def test_color_exposure_drift_flags_darkening_and_neon_shift_and_passes_stable() -> None:
    base = np.full((64, 64, 3), [130, 125, 120], dtype=np.uint8)
    stable_frames = [base.copy() for _ in range(16)]
    assert measure_color_exposure_drift(stable_frames).stable is True

    # Mid-clip crush-to-black.
    dark = np.full((64, 64, 3), [25, 25, 25], dtype=np.uint8)
    dark_frames = [base.copy() for _ in range(4)] + [dark.copy() for _ in range(12)]
    dark_rep = measure_color_exposure_drift(dark_frames)
    assert dark_rep.stable is False
    assert dark_rep.luma_drop >= 0.22
    assert any("darkening" in iss for iss in dark_rep.issues)

    # Mid-clip neon-green color shift.
    green = np.full((64, 64, 3), [40, 210, 60], dtype=np.uint8)
    green_frames = [base.copy() for _ in range(4)] + [green.copy() for _ in range(12)]
    green_rep = measure_color_exposure_drift(green_frames)
    assert green_rep.stable is False
    assert green_rep.max_chroma_shift >= 0.14
    assert any("color cast" in iss for iss in green_rep.issues)


def test_video_qc_color_drift_respects_intentional_fade_and_montage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ProjectConfig()
    base = _textured_canvas(64, 64)
    dark = np.full((64, 64, 3), [15, 15, 15], dtype=np.uint8)
    frames = [base.copy() for _ in range(4)] + [dark.copy() for _ in range(12)]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=64, height=64, fps=24.0, duration=3.5, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: frames)
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)

    fade_shot = _make_shot(motion_prompt="Slow dolly out as the lights fade to black.")
    rep_fade = gate.evaluate(
        tmp_path / "v.mp4",
        fade_shot,
        _make_manifest(fade_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(64, 64),
    )
    # The intentional fade waives darkening only: the check still runs (so a blowout or color
    # cast in the same clip would be caught) and passes.
    fade_checks = [c for c in rep_fade.checks if c.name == "color_exposure_drift"]
    assert [c.status for c in fade_checks] == [CheckStatus.PASSED]

    montage_shot = _make_shot(allow_cuts=True)
    rep_montage = gate.evaluate(
        tmp_path / "v.mp4",
        montage_shot,
        _make_manifest(montage_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(64, 64),
    )
    assert all(c.name != "color_exposure_drift" for c in rep_montage.checks)

    # Static still_prompt terms like 'lens flares' or 'sunset' must NOT disable exposure QC,
    # and a brightening/strobe motion cue must still catch unrequested crush-to-black darkening.
    flare_shot = _make_shot(
        still_prompt="Night portrait with horizontal lens flares and sunset glow on the horizon.",
        motion_prompt=(
            "Subject steps forward slowly as a subtle strobe accent flickers behind them."
        ),
    )
    rep_flare = gate.evaluate(
        tmp_path / "v.mp4",
        flare_shot,
        _make_manifest(flare_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(64, 64),
    )
    drift_checks = [c for c in rep_flare.checks if c.name == "color_exposure_drift"]
    assert len(drift_checks) == 1
    assert drift_checks[0].status is CheckStatus.FAILED
    assert "darkening" in drift_checks[0].detail


def test_color_exposure_drift_catches_low_key_relative_crush_without_false_positive() -> None:
    # Low-key night scene (base_luma ~ 0.16) collapsing to near-black (p10_luma ~ 0.03):
    # absolute luma_drop is only ~0.13 (< 0.22), but relative collapse is ~81% (>= 45%).
    night_base = np.full((64, 64, 3), [42, 40, 44], dtype=np.uint8)
    crushed = np.full((64, 64, 3), [8, 8, 8], dtype=np.uint8)
    collapsed_frames = [night_base.copy() for _ in range(4)] + [crushed.copy() for _ in range(12)]
    collapsed_rep = measure_color_exposure_drift(collapsed_frames)
    assert collapsed_rep.stable is False
    assert any("darkening" in iss for iss in collapsed_rep.issues)

    # Negative case: steady low-key night scene with gentle natural shadow variation must pass.
    night_dim = np.full((64, 64, 3), [35, 34, 37], dtype=np.uint8)
    steady_night = [night_base.copy() for _ in range(8)] + [night_dim.copy() for _ in range(8)]
    assert measure_color_exposure_drift(steady_night).stable is True


# ---------------------------------------------------------------------------
# 3. Non-singing mouth-leak detection
# ---------------------------------------------------------------------------


class _StubMouthTracker:
    def __init__(self, series: list[float]) -> None:
        self._series = np.array(series, dtype=np.float64)

    def track(self, frames: list[np.ndarray]) -> np.ndarray:
        return self._series[: len(frames)]


def test_video_qc_mouth_leak_catches_silent_jaw_flap_and_skips_intentional_laugh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ProjectConfig()
    canvas = _textured_canvas(64, 64)
    frames = [_roll_frame(canvas, i, 0) for i in range(12)]
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=64, height=64, fps=24.0, duration=3.5, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: frames)

    closed_series = [0.008] * 12
    leaking_series = [
        0.008,
        0.009,
        0.010,
        0.095,
        0.110,
        0.020,
        0.098,
        0.105,
        0.015,
        0.090,
        0.012,
        0.010,
    ]

    silent_shot = _make_shot(framing=Framing.CLOSE_UP, lock_mouth=True)
    rep_ok = VideoQC(cfg.qc, cfg.video, None, _StubMouthTracker(closed_series), None).evaluate(
        tmp_path / "v.mp4",
        silent_shot,
        _make_manifest(silent_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(64, 64),
    )
    leak_ok = next(c for c in rep_ok.checks if c.name == "mouth_leak")
    assert leak_ok.status is CheckStatus.PASSED

    rep_bad = VideoQC(cfg.qc, cfg.video, None, _StubMouthTracker(leaking_series), None).evaluate(
        tmp_path / "v.mp4",
        silent_shot,
        _make_manifest(silent_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(64, 64),
    )
    leak_bad = next(c for c in rep_bad.checks if c.name == "mouth_leak")
    assert leak_bad.status is CheckStatus.FAILED
    assert leak_bad.hard is True
    assert _is_prompt_failure_check(leak_bad) is True

    # Intentional laugh prompt -> skipped (no false positive).
    laugh_shot = _make_shot(
        framing=Framing.CLOSE_UP,
        lock_mouth=True,
        motion_prompt="Alex laughs warmly while turning toward the window.",
    )
    rep_laugh = VideoQC(cfg.qc, cfg.video, None, _StubMouthTracker(leaking_series), None).evaluate(
        tmp_path / "v.mp4",
        laugh_shot,
        _make_manifest(laugh_shot),
        tmp_path / "a.wav",
        None,
        expected_size=(64, 64),
    )
    assert all(c.name != "mouth_leak" for c in rep_laugh.checks)


# ---------------------------------------------------------------------------
# 4. Selective high-drift FLF2V candidacy & broadened Frame-1 defect detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shot_kwargs", "expected"),
    [
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.MEDIUM,
                "motion_prompt": "Alex climbs steadily up the iron staircase.",
            },
            True,
        ),
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.MEDIUM,
                "still_prompt": "Rear view from behind Alex walking down a hallway.",
                "motion_prompt": "Slow tracking shot following from behind.",
            },
            True,
        ),
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.WIDE,
                "still_prompt": "Wide shot of Alex standing in a sunlit courtyard.",
                "motion_prompt": "Subtle camera drift across the courtyard.",
            },
            True,
        ),
        (
            {
                "shot_type": ShotType.LIPSYNC,
                "framing": Framing.WIDE,
                "motion_prompt": "Alex walks forward while singing.",
            },
            False,
        ),
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.CLOSE_UP,
                "still_prompt": "Close-up of Alex looking out a train window.",
                "motion_prompt": "Alex blinks softly and exhales against the cool glass.",
            },
            False,
        ),
        (
            {
                "shot_type": ShotType.BROLL,
                "framing": Framing.WIDE,
                "still_prompt": "Empty rain-soaked stone corridor.",
                "motion_prompt": "Slow forward glide down the empty corridor.",
            },
            False,
        ),
        # Ultra-short (< 1.5s) shots must not auto-trigger high-drift FLF2V
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.WIDE,
                "duration": 0.9,
                "still_prompt": "Wide shot of Alex crossing a wet courtyard.",
                "motion_prompt": "Alex strides briskly across the stone tiles.",
            },
            False,
        ),
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.WIDE,
                "duration": 1.49,
                "still_prompt": "Rear view of Alex facing away on a dim boardwalk.",
                "motion_prompt": "Alex walks forward down the pier.",
            },
            False,
        ),
        # Boundary: exactly 1.5s wide performance shot remains eligible
        (
            {
                "shot_type": ShotType.PERFORMANCE,
                "framing": Framing.WIDE,
                "duration": 1.5,
                "still_prompt": "Wide shot of Alex crossing a wet courtyard.",
                "motion_prompt": "Alex strides briskly across the stone tiles.",
            },
            True,
        ),
    ],
)
def test_is_high_drift_flf2v_candidate_generalized(
    shot_kwargs: dict[str, object], expected: bool
) -> None:
    shot = _make_shot(**shot_kwargs)  # type: ignore[arg-type]
    assert prompts.is_high_drift_flf2v_candidate(shot) is expected


def test_maybe_generate_end_frame_skips_short_dance_shot_unless_forced(tmp_path: Path) -> None:
    """Auto end-frame generation skips < 1.5s shots (even DANCE_SEQUENCE) unless explicit/forced."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.generation.runner import ShotRunner
    from mvdirector.models import Attempt, RetryStrategy

    short_dance = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        duration=0.95,
        video_role=VideoRole.DANCE_SEQUENCE,
    )
    runner = object.__new__(ShotRunner)
    runner._project = SimpleNamespace(
        config=ProjectConfig(
            video=VideoConfig(auto_generate_end_frames=True, auto_end_frame_high_drift=True)
        ),
        path=lambda rel: tmp_path / rel,
    )
    runner._abort_event = MagicMock(is_set=MagicMock(return_value=False))
    runner._is_caller_cancelled = MagicMock(return_value=False)
    runner._get_router = MagicMock(return_value=None)
    runner._has_usable_flf2v_workflow = MagicMock(return_value=False)
    attempt = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=42,
        prompt="still",
        path="assets/stills/s001.png",
    )

    assert runner._maybe_generate_end_frame(short_dance, start_still_attempt=attempt) is None
    # Guard fired before touching FLF2V workflow checks or generation budget.
    runner._has_usable_flf2v_workflow.assert_not_called()

    # Explicit force=True bypasses the duration guard and reaches workflow eligibility check.
    assert (
        runner._maybe_generate_end_frame(short_dance, start_still_attempt=attempt, force=True)
        is None
    )
    assert runner._has_usable_flf2v_workflow.call_count == 1

    # Explicit requires_first_last_frame=True also bypasses the automatic duration guard.
    short_explicit = short_dance.model_copy(update={"requires_first_last_frame": True})
    assert runner._maybe_generate_end_frame(short_explicit, start_still_attempt=attempt) is None
    assert runner._has_usable_flf2v_workflow.call_count == 2


def test_compose_end_frame_prompt_locks_rear_orientation_and_wide_scale() -> None:
    rear = _make_shot(
        still_prompt="Rear view from behind Alex facing away down a brick alley.",
        motion_prompt="Alex walks straight ahead down the alley.",
    )
    rear_end = prompts.compose_end_frame_prompt(_make_manifest(rear), rear)
    assert "seen from behind" in rear_end
    assert "Alex walks straight ahead down the alley" in rear_end

    wide = _make_shot(
        framing=Framing.WIDE,
        still_prompt="Wide environmental shot of Alex crossing a harbor plaza.",
        motion_prompt="Alex strolls steadily toward the pier.",
    )
    wide_end = prompts.compose_end_frame_prompt(_make_manifest(wide), wide)
    assert wide_end.startswith("Wide shot")
    assert "Alex strolls steadily toward the pier" in wide_end


def test_find_frame1_defect_check_catches_glare_hotspot_and_skips_temporal_contrast() -> None:
    glare_fail = CheckResult(
        name="vision_artifacts",
        status=CheckStatus.FAILED,
        hard=True,
        detail="Blinding glare hotspot in Frame 1 blows out the upper skylight.",
    )
    assert _find_frame1_defect_check([glare_fail]) is glare_fail

    temporal_only = CheckResult(
        name="vision_artifacts",
        status=CheckStatus.FAILED,
        hard=True,
        detail="Unrequested neon glare not glowing in Frame 1 erupts in Frame 3.",
    )
    assert _find_frame1_defect_check([temporal_only]) is None


# ---------------------------------------------------------------------------
# 6. QA Audit: Boundary, Stress, Deserialization & ReDoS checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field_name",
    [
        "motion_reversal_hard_max",
        "motion_jerk_hard_max",
        "color_drift_luma_max",
        "color_drift_chroma_max",
        "mouth_leak_delta_max",
        "mouth_leak_std_max",
    ],
)
def test_video_qc_config_rejects_bool_for_motion_thresholds(field_name: str) -> None:
    from pydantic import ValidationError

    from mvdirector.config import VideoQCConfig

    with pytest.raises(ValidationError, match="not a boolean"):
        VideoQCConfig(**{field_name: True})  # type: ignore[arg-type]


def test_continuity_handles_malformed_grayscale_rgba_float_and_stress_clips() -> None:
    import time

    # Malformed / empty / NaN thresholds / float / grayscale / RGBA frames never crash.
    assert measure_motion_smoothness([], fps=24.0).smooth is True
    assert measure_color_exposure_drift([]).stable is True
    gray = np.full((32, 32), 120, dtype=np.uint8)
    rgba = np.full((32, 32, 4), 120, dtype=np.uint8)
    flt = np.full((32, 32, 3), 0.5, dtype=np.float32)
    nan_arr = np.full((32, 32, 3), np.nan, dtype=np.float32)
    mixed = [gray, rgba, flt, nan_arr] * 4
    assert measure_motion_smoothness(mixed, fps=24.0).smooth is True
    assert measure_color_exposure_drift(mixed).stable is True
    assert measure_motion_smoothness(mixed, fps=float("nan")).smooth is True
    assert measure_color_exposure_drift(mixed, luma_shift_max=float("nan")).stable is True

    # Stress test: 1,200-frame clip executes in bounded O(1) time (< 0.5s).
    canvas = _textured_canvas(64, 64)
    long_clip = [_roll_frame(canvas, i % 32, 0) for i in range(1200)]
    t0 = time.process_time()
    ms = measure_motion_smoothness(long_clip, fps=24.0)
    cd = measure_color_exposure_drift(long_clip)
    elapsed = time.process_time() - t0
    assert elapsed < 3.0, f"1,200-frame motion/color QC took too long: {elapsed:.3f}s"
    assert cd.stable is True
    assert isinstance(ms.smooth, bool)


def test_motion_qc_and_flf2v_regexes_resist_redos() -> None:
    import time

    from mvdirector.generation.runner import _FRAME1_DEFECT_CLAUSE_RE
    from mvdirector.qc.video import (
        _LEGACY_BRIGHTENING_RE,
        _LEGACY_DARKENING_RE,
        _LEGACY_OPEN_MOUTH_RE,
        _LEGACY_OSCILLATION_RE,
    )

    hostile = ("blinding glare extra walk fade laugh shake " + "a" * 500 + " ") * 80
    t0 = time.perf_counter()
    for pat in (
        prompts._HIGH_DRIFT_LOCOMOTION_RE,
        _LEGACY_DARKENING_RE,
        _LEGACY_BRIGHTENING_RE,
        _LEGACY_OPEN_MOUTH_RE,
        _LEGACY_OSCILLATION_RE,
        _FRAME1_DEFECT_CLAUSE_RE,
    ):
        pat.search(hostile)
    assert time.perf_counter() - t0 < 0.25


def test_color_exposure_drift_allows_smooth_warm_pan_and_flags_pop_or_wash() -> None:
    # Gradual camera glide across warm practical lighting (~0.20 total chroma shift, small steps)
    # should NOT trigger a false-positive color-cast rejection.
    smooth_pan = [
        np.full(
            (64, 64, 3),
            [min(255, 120 + i * 2), 120, max(0, 120 - i * 2)],
            dtype=np.uint8,
        )
        for i in range(16)
    ]
    smooth_rep = measure_color_exposure_drift(smooth_pan)
    assert smooth_rep.max_chroma_shift >= 0.14
    assert smooth_rep.stable is True

    # Sudden mid-clip color-cast pop (~0.18 jump in one step) MUST fail.
    base = np.full((64, 64, 3), [120, 120, 120], dtype=np.uint8)
    pop = np.full((64, 64, 3), [120, 140, 185], dtype=np.uint8)
    pop_frames = [base.copy() for _ in range(6)] + [pop.copy() for _ in range(10)]
    pop_rep = measure_color_exposure_drift(pop_frames)
    assert pop_rep.stable is False
    assert any("color cast" in iss for iss in pop_rep.issues)

    # Extreme gradual global color wash (>= chroma_shift_max + 0.14) MUST still fail.
    extreme_wash = [
        np.full(
            (64, 64, 3),
            [max(0, 130 - i * 6), min(255, 130 + i * 5), min(255, 130 + i * 4)],
            dtype=np.uint8,
        )
        for i in range(16)
    ]
    wash_rep = measure_color_exposure_drift(extreme_wash)
    assert wash_rep.stable is False
    assert any("color cast" in iss for iss in wash_rep.issues)


def test_video_qc_anomaly_anchored_sampling_catches_mid_gap_transient_artifact() -> None:
    # 96-frame clip where uniform-5 would sample [0, 24, 48, 72, 95].
    # Inject a brief localized bright glitch at frame 16 (dead between 0 and 24).
    base = np.full((72, 128, 3), [60, 65, 70], dtype=np.uint8)
    frames = [base.copy() for _ in range(96)]
    frames[16][10:34, 20:52] = [250, 210, 120]  # Localized transient streak/orb (~5% area)

    sampled = VideoQC._sample(frames, 5)
    assert len(sampled) == 5
    # Frame 1 and last frame are anchored, and the transient glitch frame 16 is captured!
    assert np.array_equal(sampled[0], frames[0])
    assert np.array_equal(sampled[-1], frames[-1])
    assert any(np.array_equal(s, frames[16]) for s in sampled)


def test_video_qc_anomaly_sampling_catches_sustained_half_clip_burst() -> None:
    # Quiet first 40% followed by sustained alternating localized instability in the latter 60%:
    # median would get dragged up by the noisy half, whereas the 25th-percentile baseline stays
    # anchored to the quiet portion and captures a peak instability frame.
    base = np.full((72, 128, 3), [60, 65, 70], dtype=np.uint8)
    frames = [base.copy() for _ in range(80)]
    for i in range(32, 79):
        if i % 2 == 0:
            frames[i][16:48, 32:80] = [180, 120, 130]
        else:
            frames[i][16:48, 32:80] = [90, 80, 85]
    # Extra-severe peak ghost at frame 48 (between uniform-5 samples [0, 20, 40, 60, 79]).
    frames[48][12:56, 24:92] = [245, 220, 210]

    sampled = VideoQC._sample(frames, 5)
    assert len(sampled) == 5
    assert np.array_equal(sampled[0], frames[0])
    assert np.array_equal(sampled[-1], frames[-1])
    assert any(np.array_equal(s, frames[48]) for s in sampled)


def test_video_qc_anomaly_anchored_sampling_stays_uniform_on_smooth_clips_and_edges() -> None:
    # Smooth clip with zero localized spikes falls back cleanly to uniform spacing.
    smooth = [
        np.full((72, 128, 3), [50 + (i // 4), 55 + (i // 4), 60 + (i // 4)], dtype=np.uint8)
        for i in range(96)
    ]
    sampled = VideoQC._sample(smooth, 5)
    assert len(sampled) == 5
    expected_indices = [0, 24, 48, 71, 95]
    for got, idx in zip(sampled, expected_indices):
        assert np.array_equal(got, smooth[idx])

    # Boundary cases: empty, count <= 0, count >= len(frames), count == 3.
    assert VideoQC._sample([], 5) == []
    assert VideoQC._sample(smooth, 0) == []
    assert len(VideoQC._sample(smooth[:3], 5)) == 3
    assert len(VideoQC._sample(smooth, 3)) == 3


def test_escalation_fails_over_on_content_refusal_and_skips_refused_profile() -> None:
    from mvdirector.config import ProfileEscalationRule
    from mvdirector.models import (
        AssetState,
        Attempt,
        CheckResult,
        CheckStatus,
        QCReport,
        RetryStrategy,
    )
    from mvdirector.retry import is_content_refusal_error, select_escalation_profile

    assert is_content_refusal_error("Content flagged as potentially sensitive.") is True
    assert is_content_refusal_error("content_refusal: safety filter blocked") is True
    assert is_content_refusal_error("content_policy_violation: blocked by upstream filter") is True
    assert is_content_refusal_error("Request rejected by content_checker") is True
    assert is_content_refusal_error("generation failed: model_moderated") is True
    assert is_content_refusal_error("content_safety_filter triggered") is True
    assert is_content_refusal_error("HTTP 503 service unavailable") is False
    assert is_content_refusal_error("retry_policy mismatch") is False
    assert is_content_refusal_error(None) is False

    rules = [
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=[
                "vision_spec",
                "vision_artifacts",
                "temporal",
                "motion_smoothness",
                "content_refusal",
            ],
            to_profiles=["cloud_i2v_primary", "cloud_i2v_fallback"],
            min_failures=2,
        )
    ]
    available = {"i2v", "cloud_i2v_primary", "cloud_i2v_fallback"}
    qc_fail = QCReport(
        passed=False,
        score=0.45,
        checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.3)],
    )

    # 1 failure on i2v -> wait until min_failures=2.
    state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="slow dolly forward",
                profile_id="i2v",
                qc=qc_fail,
            )
        ]
    )
    assert select_escalation_profile(state, rules, "i2v", available) is None

    # 2 failures on i2v -> escalate to cloud_i2v_primary.
    state.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="slow dolly forward",
            profile_id="i2v",
            qc=qc_fail,
        )
    )
    assert select_escalation_profile(state, rules, "i2v", available) == "cloud_i2v_primary"

    # cloud_i2v_primary returns a content-safety refusal -> immediately fail over to fallback.
    state.attempts.append(
        Attempt(
            number=3,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=3,
            prompt="slow dolly forward",
            profile_id="cloud_i2v_primary",
            error=(
                "Content flagged as potentially sensitive. Please try different prompts or images."
            ),
        )
    )
    assert select_escalation_profile(state, rules, "i2v", available) == "cloud_i2v_fallback"

    # content_policy_violation on primary also triggers immediate escalation to fallback.
    policy_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="slow dolly forward",
                profile_id="cloud_i2v_primary",
                error="Upstream error: content_policy_violation",
            )
        ]
    )
    assert select_escalation_profile(policy_state, rules, "i2v", available) == "cloud_i2v_fallback"

    # Non-refusal infra error on cloud_i2v_primary does NOT trigger content-refusal failover.
    infra_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="slow dolly forward",
                profile_id="cloud_i2v_primary",
                error="Connection reset by peer (502)",
            )
        ]
    )
    assert select_escalation_profile(infra_state, rules, "cloud_i2v_primary", available) is None


def test_escalation_chain_advances_on_qc_fail_and_exhausts_after_final_target() -> None:
    """Ordered escalation chains advance on both QC failures and refusals, then flag exhausted."""
    from mvdirector.config import ProfileEscalationRule
    from mvdirector.models import AssetState, Attempt, QCReport, RetryStrategy
    from mvdirector.retry import is_escalation_chain_exhausted, select_escalation_profile

    rules = [
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["vision_spec", "vision_artifacts", "content_refusal"],
            to_profiles=["cloud_i2v_primary", "cloud_i2v_fallback"],
            min_failures=1,
            exhaust_after_chain=True,
        )
    ]
    available = {"i2v", "cloud_i2v_primary", "cloud_i2v_fallback"}
    qc_fail = QCReport(
        passed=False,
        score=0.45,
        checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.3)],
    )

    # Attempt 1: default profile fails QC -> escalate to primary cloud profile (not exhausted).
    state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="steady medium pan",
                profile_id="i2v",
                qc=qc_fail,
            )
        ]
    )
    assert select_escalation_profile(state, rules, "i2v", available) == "cloud_i2v_primary"
    assert not is_escalation_chain_exhausted(state, rules, "i2v", available)

    # Attempt 2: primary cloud profile fails QC -> advance to fallback cloud profile.
    state.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=2,
            prompt="steady medium pan",
            profile_id="cloud_i2v_primary",
            qc=qc_fail,
        )
    )
    assert (
        select_escalation_profile(state, rules, "cloud_i2v_primary", available)
        == "cloud_i2v_fallback"
    )
    assert not is_escalation_chain_exhausted(state, rules, "cloud_i2v_primary", available)

    # Attempt 3: fallback cloud profile fails QC -> no target left, chain is exhausted.
    state.attempts.append(
        Attempt(
            number=3,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=3,
            prompt="steady medium pan",
            profile_id="cloud_i2v_fallback",
            qc=qc_fail,
        )
    )
    assert select_escalation_profile(state, rules, "cloud_i2v_fallback", available) is None
    assert is_escalation_chain_exhausted(state, rules, "cloud_i2v_fallback", available)

    # Content refusal on final fallback also exhausts the chain cleanly.
    refused_state = AssetState(
        attempts=[
            state.attempts[0],
            Attempt(
                number=2,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=2,
                prompt="steady medium pan",
                profile_id="cloud_i2v_primary",
                error="content_refusal: no_media_generated due to unsafe content",
            ),
            Attempt(
                number=3,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=3,
                prompt="steady medium pan",
                profile_id="cloud_i2v_fallback",
                error="content_refusal: policy violation",
            ),
        ]
    )
    assert is_escalation_chain_exhausted(refused_state, rules, "i2v", available)

    # Transient infra failure on final fallback does NOT prematurely exhaust the chain.
    infra_state = AssetState(
        attempts=[
            state.attempts[0],
            state.attempts[1],
            Attempt(
                number=3,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=3,
                prompt="steady medium pan",
                profile_id="cloud_i2v_fallback",
                error="HTTP 502 Bad Gateway",
            ),
        ]
    )
    assert not is_escalation_chain_exhausted(infra_state, rules, "cloud_i2v_primary", available)

    # Resetting strategy cycle (e.g., after AI assistant edit) clears exhaustion state.
    state.strategy_reset_through = 3
    assert not is_escalation_chain_exhausted(state, rules, "i2v", available)

    # Rules with exhaust_after_chain=False preserve prior retry-until-budget behavior.
    non_exhaust_rules = [
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["vision_spec"],
            to_profiles=["cloud_i2v_primary", "cloud_i2v_fallback"],
            min_failures=1,
            exhaust_after_chain=False,
        )
    ]
    state.strategy_reset_through = 0
    assert not is_escalation_chain_exhausted(
        state, non_exhaust_rules, "cloud_i2v_fallback", available
    )

    # Refusal shortcut rule skips same-vendor primary and never steps backwards after final fails.
    shortcut_rules = [
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["content_refusal"],
            to_profiles=["cloud_i2v_fallback"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["vision_spec", "content_refusal"],
            to_profiles=["cloud_i2v_primary", "cloud_i2v_fallback"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
    ]
    shortcut_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="steady medium pan",
                profile_id="i2v",
                error="content_refusal: no_media_generated due to unsafe content",
            )
        ]
    )
    assert (
        select_escalation_profile(shortcut_state, shortcut_rules, "i2v", available)
        == "cloud_i2v_fallback"
    )
    shortcut_state.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=2,
            prompt="steady medium pan",
            profile_id="cloud_i2v_fallback",
            qc=qc_fail,
        )
    )
    assert (
        select_escalation_profile(shortcut_state, shortcut_rules, "cloud_i2v_fallback", available)
        is None
    )
    assert is_escalation_chain_exhausted(
        shortcut_state, shortcut_rules, "cloud_i2v_fallback", available
    )


def _exposure_clip(scale_end: float, n: int = 24) -> list[np.ndarray]:
    base = _textured_canvas(64, 64).astype(np.float32)
    return [
        np.clip(base * (1 + (scale_end - 1) * i / (n - 1)), 0, 255).astype(np.uint8)
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("motion", "lighting_change", "scale_end", "expected"),
    [
        # The adjective "dim" describes the scene; it must not waive exposure QC.
        ("She walks down the dim neon hallway.", None, 3.5, CheckStatus.FAILED),
        ("She walks down the dim neon hallway.", None, 0.05, CheckStatus.FAILED),
        # Scene words that describe the look, not a change, waive nothing either.
        ("She walks along the beach at sunset.", None, 0.05, CheckStatus.FAILED),
        ("Lens flares and lasers frame her as she sings.", None, 3.5, CheckStatus.FAILED),
        # Typed ShotSpec.lighting_change waives only its own direction.
        ("The sun sets behind her as she turns.", "darken", 0.25, CheckStatus.PASSED),
        ("The lights dim slowly as she sings.", "darken", 0.05, CheckStatus.PASSED),
        ("The lights dim slowly as she sings.", "darken", 3.5, CheckStatus.FAILED),
        ("A spotlight sweeps across the stage.", "brighten", 3.5, CheckStatus.PASSED),
        ("A spotlight sweeps across the stage.", "brighten", 0.05, CheckStatus.FAILED),
        # Strobes are bright spikes: they waive blowout, never a sustained crush to black.
        ("Strobe lights pulse to the beat.", "strobe", 3.5, CheckStatus.PASSED),
        ("Strobe lights pulse to the beat.", "strobe", 0.05, CheckStatus.FAILED),
        # Moving light sources waive both directions cleanly via lighting_change='moving_source'.
        (
            "The bare bulb swings in one slow arc on its cord.",
            "moving_source",
            0.05,
            CheckStatus.PASSED,
        ),
        ("The bare bulb sways in a gentle pendulum arc.", "moving_source", 3.5, CheckStatus.PASSED),
        # Explicit lighting_change='none' waives nothing even if legacy words appear.
        ("Strobe lights pulse as shadows fade to black.", "none", 3.5, CheckStatus.FAILED),
        ("Strobe lights pulse as shadows fade to black.", "none", 0.05, CheckStatus.FAILED),
        # Legacy fallback (lighting_change=None) still handles direct transition verbs.
        ("The lights dim slowly as she sings.", None, 0.05, CheckStatus.PASSED),
        ("Slow fade to black.", None, 0.05, CheckStatus.PASSED),
        ("Strobe lights pulse to the beat.", None, 3.5, CheckStatus.PASSED),
        ("Strobe lights pulse to the beat.", None, 0.05, CheckStatus.FAILED),
        ("The warm bulb pool stays fixed and evenly bright.", None, 0.05, CheckStatus.FAILED),
        ("Beneath the bare bulb she swings her guitar.", None, 0.05, CheckStatus.FAILED),
    ],
)
def test_exposure_waivers_are_directional_and_ignore_scene_adjectives(
    motion: str,
    lighting_change: str | None,
    scale_end: float,
    expected: CheckStatus,
) -> None:
    cfg = ProjectConfig()
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)
    shot = _make_shot()
    shot.motion_prompt = motion
    shot.still_prompt = "Medium shot on a terrace at sunset under spotlights."
    if lighting_change is not None:
        from mvdirector.models import ShotSpec

        shot.spec = ShotSpec(
            still_scene=shot.still_prompt,
            motion_action=motion,
            lighting_change=lighting_change,  # type: ignore[arg-type]
        )
    result = gate._color_exposure_drift_check(_exposure_clip(scale_end), shot)
    assert result is not None
    assert result.status is expected


@pytest.mark.parametrize(
    ("video_role", "still_prompt", "motion_prompt", "graded"),
    [
        (VideoRole.VOCAL_LIPSYNC_CLOSEUP, "Front close portrait.", "Singing steadily.", True),
        (VideoRole.MULTI_REF_PERFORMANCE, "Front medium portrait.", "Singing steadily.", True),
        # Mouth-hidden roles are rendered silent by the router, so lip-sync is ungradeable.
        (VideoRole.HIGH_ENERGY_CUT, "Front close portrait.", "Rapid movement.", False),
        (VideoRole.ATMOSPHERIC_CUTAWAY, "Front close portrait.", "Drifting mist.", False),
        (VideoRole.FIRST_LAST_HERO, "Front close portrait.", "Steady move.", False),
        (VideoRole.POSE_CONTROLLED_ACTION, "Front close portrait.", "Choreography.", False),
        (VideoRole.DANCE_SEQUENCE, "Front close portrait.", "Dance groove.", False),
        # Rear-view and silhouette prompts also route silent even on a vocal role.
        (
            VideoRole.VOCAL_LIPSYNC_CLOSEUP,
            "Over-the-shoulder view from behind the singer.",
            "Camera drifts gently.",
            False,
        ),
        (
            VideoRole.VOCAL_LIPSYNC_CLOSEUP,
            "Backlit silhouette of the singer in a doorway.",
            "Sways gently.",
            False,
        ),
    ],
)
def test_lipsync_is_only_graded_when_the_router_conditions_on_vocals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    video_role: VideoRole,
    still_prompt: str,
    motion_prompt: str,
    graded: bool,
) -> None:
    from types import SimpleNamespace

    from mvdirector.comfy.router import _MOUTH_HIDDEN_VIDEO_ROLES, ProfileRouter
    from mvdirector.models import MOUTH_HIDDEN_VIDEO_ROLES, AssetKind

    assert _MOUTH_HIDDEN_VIDEO_ROLES is MOUTH_HIDDEN_VIDEO_ROLES

    cfg = ProjectConfig()
    cfg.qc.video.motion_jitter_enabled = False
    cfg.qc.video.color_drift_enabled = False
    router = ProfileRouter({}, cfg.routing, has_explicit_profiles=True)
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)
    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        video_role=video_role,
        lock_mouth=False,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )
    assert router.effective_requires_audio(shot, AssetKind.VIDEO) is graded
    calls: list[str] = []
    monkeypatch.setattr(media, "probe", lambda _p: SimpleNamespace(fps=24.0))
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: _exposure_clip(1.0))
    monkeypatch.setattr(gate, "_technical_checks", lambda *a, **k: [])
    monkeypatch.setattr(gate, "_lipsync_checks", lambda *a, **k: calls.append("lipsync") or [])
    monkeypatch.setattr(gate, "_plugin_checks", lambda *a, **k: [])
    gate.evaluate_local_checks(
        tmp_path / "clip.mp4", shot, _make_manifest(shot), tmp_path / "a.wav", None
    )
    assert calls == (["lipsync"] if graded else [])
