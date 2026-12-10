# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for model-agnostic beat-timestamped multi-cut shot blocks."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    SubCutBlock,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.multicut import (
    apply_multicut_blocks_to_manifest,
    format_multicut_prompt,
    is_multicut_eligible,
    plan_beat_timestamped_sub_cuts,
    sanitize_internal_cuts,
)
from mvdirector.qc.video import VideoQC


def _make_manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=45.0,
        fps=24,
        visual_bible=VisualBible(
            style="cinematic 35mm photography with warm practical lighting",
            settings=[SetDesign(name="alley", description="rain-slicked brick alley at twilight")],
        ),
        characters={"lead": Character(name="Alex", appearance="tall musician in a denim jacket")},
        shots=shots,
    )


def _make_shot(
    *,
    shot_id: str = "s001",
    index: int = 0,
    start: float = 0.0,
    end: float = 8.4,
    shot_type: ShotType = ShotType.PERFORMANCE,
    singers: list[str] | None = None,
    internal_cuts: list[SubCutBlock] | None = None,
    allow_cuts: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=Framing.MEDIUM,
        setting="alley",
        character="lead" if shot_type is not ShotType.BROLL else None,
        singers=list(singers or []),
        still_prompt="wide view of rain-slicked brick alley under sodium streetlights",
        motion_prompt="camera glides down the wet alleyway as rain ripples puddles",
        allow_cuts=allow_cuts,
        internal_cuts=list(internal_cuts or []),
        audio_slice=AudioSlice(path=f"audio/{shot_id}.wav", start=start, end=end, head_handle=0.0),
        num_frames=max(25, int(round((end - start) * 24))),
    )


def test_profile_capabilities_internal_cuts_defaults_and_validation() -> None:
    caps = ProfileCapabilities(modality="video")
    assert caps.supports_internal_cuts is False
    assert caps.max_internal_cuts_per_sec == pytest.approx(0.5)

    enabled = ProfileCapabilities(
        modality="video", supports_internal_cuts=True, max_internal_cuts_per_sec=0.4
    )
    assert enabled.supports_internal_cuts is True
    assert enabled.max_internal_cuts_per_sec == pytest.approx(0.4)

    with pytest.raises(ValidationError):
        ProfileCapabilities(modality="video", max_internal_cuts_per_sec=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ProfileCapabilities(modality="video", max_internal_cuts_per_sec=0.0)


def test_plan_beat_timestamped_sub_cuts_respects_beats_and_density_cap() -> None:
    # 128 BPM track (~0.468s per beat) over an 8.4s B-roll shot.
    shot = _make_shot(start=10.0, end=18.4, shot_type=ShotType.BROLL)
    beats = [10.0 + i * 0.46875 for i in range(25)]
    cuts = plan_beat_timestamped_sub_cuts(shot, beats, max_cuts_per_sec=0.5, max_segments=4)

    assert 2 <= len(cuts) <= 4
    assert cuts[0].start_offset == pytest.approx(0.0)
    assert cuts[-1].end_offset == pytest.approx(8.4, abs=0.02)
    assert all(c.beat_aligned for c in cuts)
    # Every segment respects min dwell time >= 2.0s (1 / 0.5 cuts/sec).
    for seg in cuts:
        assert seg.end_offset - seg.start_offset >= 1.99
    # Overall cut density never exceeds 0.5 cuts/sec.
    assert (len(cuts) - 1) / shot.duration <= 0.5 + 1e-6


def test_lipsync_and_short_shots_never_receive_internal_cuts() -> None:
    ls_shot = _make_shot(shot_type=ShotType.LIPSYNC, singers=["lead"], start=0.0, end=9.0)
    assert not is_multicut_eligible(ls_shot)
    assert plan_beat_timestamped_sub_cuts(ls_shot, [2.0, 4.0, 6.0]) == []

    short_shot = _make_shot(shot_type=ShotType.PERFORMANCE, start=0.0, end=2.5)
    assert not is_multicut_eligible(short_shot)
    assert plan_beat_timestamped_sub_cuts(short_shot, [1.2]) == []


def test_sanitize_internal_cuts_merges_fast_forward_strobe_segments() -> None:
    # 8 rapid 0.6s segments inside a 4.8s clip would cause a fast-forward glitch.
    rapid = [
        SubCutBlock(start_offset=i * 0.6, end_offset=(i + 1) * 0.6, prompt=f"angle {i}")
        for i in range(8)
    ]
    sanitized = sanitize_internal_cuts(rapid, clip_duration=4.8, max_cuts_per_sec=0.5)
    assert len(sanitized) <= 3
    for seg in sanitized:
        assert seg.end_offset - seg.start_offset >= 1.4


def test_compose_motion_prompt_gates_multicut_behind_capability_flag() -> None:
    cuts = [
        SubCutBlock(
            start_offset=0.0,
            end_offset=2.6,
            prompt="wide street reveal",
            camera_motion="slow push-in",
        ),
        SubCutBlock(
            start_offset=2.6,
            end_offset=5.4,
            prompt="tight wheel spray",
            camera_motion="low tracking shot",
        ),
        SubCutBlock(start_offset=5.4, end_offset=8.4, prompt="neon puddle reflection"),
    ]
    shot = _make_shot(internal_cuts=cuts, allow_cuts=False)
    manifest = _make_manifest([shot])

    # Single-shot workflow ignores internal_cuts and keeps single-take cue.
    single_prompt = prompts.compose_motion_prompt(manifest, shot, supports_internal_cuts=False)
    assert "[cut]" not in single_prompt
    assert "Single continuous shot, no cuts." in single_prompt

    # Multi-cut capable workflow (supports_internal_cuts=True): emits beat-timestamped block.
    multi_prompt = prompts.compose_motion_prompt(
        manifest, shot, supports_internal_cuts=True, max_internal_cuts_per_sec=0.5
    )
    assert "0.0-2.6s: wide street reveal, slow push-in" in multi_prompt
    assert "[cut] 2.6-5.4s: tight wheel spray, low tracking shot" in multi_prompt
    assert "[cut] 5.4-8.4s: neon puddle reflection" in multi_prompt
    assert "Single continuous shot, no cuts." not in multi_prompt


def test_apply_multicut_blocks_to_manifest_respects_capability_flag() -> None:
    narrative = _make_shot(
        shot_id="s001", index=0, start=0.0, end=8.0, shot_type=ShotType.PERFORMANCE
    )
    lipsync = _make_shot(
        shot_id="s002", index=1, start=8.0, end=16.0, shot_type=ShotType.LIPSYNC, singers=["lead"]
    )
    manifest = _make_manifest([narrative, lipsync])
    beats = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]

    assert apply_multicut_blocks_to_manifest(manifest, beats, supports_internal_cuts=False) == 0
    assert narrative.internal_cuts == []
    assert narrative.allow_cuts is False

    assert apply_multicut_blocks_to_manifest(manifest, beats, supports_internal_cuts=True) == 1
    assert len(narrative.internal_cuts) >= 2
    assert narrative.allow_cuts is True
    assert lipsync.internal_cuts == []
    assert lipsync.allow_cuts is False


def test_format_multicut_prompt_falls_back_cleanly() -> None:
    assert format_multicut_prompt([], base_motion_prompt="slow drift") == "slow drift"


def test_video_qc_temporal_checks_allows_planned_internal_cuts_but_rejects_strobe() -> None:
    qc = VideoQC(QCConfig(), VideoConfig(), None, None, None)
    # Build 20 synthetic frames with gentle baseline motion + 2 clean scene cuts.
    frames: list[np.ndarray] = []
    for i in range(20):
        base = 20 if i < 7 else (180 if i < 14 else 60)
        # Small per-frame progression so clip is not flagged as static.
        val = (base + (i % 7) * 4) % 255
        frames.append(np.full((32, 32, 3), val, dtype=np.uint8))

    res_allowed = qc._temporal_checks(frames, allow_cuts=True, expected_internal_cuts=2)
    assert res_allowed[0].status.value == "passed"
    assert res_allowed[0].metrics["expected_internal_cuts"] == 2.0

    # Strobe clip alternating every frame (19 abrupt cuts) must fail even with allow_cuts=True.
    strobe = [np.full((32, 32, 3), 10 if i % 2 == 0 else 245, dtype=np.uint8) for i in range(20)]
    res_strobe = qc._temporal_checks(strobe, allow_cuts=True, expected_internal_cuts=2)
    assert res_strobe[0].status.value == "failed"


def test_sub_cut_block_rejects_booleans_and_oversized_fields() -> None:
    with pytest.raises(ValidationError):
        SubCutBlock(start_offset=False, end_offset=2.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SubCutBlock(start_offset=0.0, end_offset=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SubCutBlock(start_offset=0.0, end_offset=2.0, prompt="x" * 501)
    with pytest.raises(ValidationError):
        SubCutBlock(start_offset=0.0, end_offset=2.0, camera_motion="x" * 201)


def test_sanitize_internal_cuts_handles_sub_centisecond_spans_and_cut_token_injection() -> None:
    # Sub-centisecond span (1.001..1.004) must be skipped rather than raising on rounding.
    cuts = [
        SubCutBlock(start_offset=0.0, end_offset=2.5, prompt="opening [cut] fake\ninjection"),
        SubCutBlock(start_offset=1.001, end_offset=1.004, prompt="tiny sliver"),
        SubCutBlock(start_offset=2.5, end_offset=5.2, prompt="closing angle"),
    ]
    sanitized = sanitize_internal_cuts(cuts, clip_duration=5.2, max_cuts_per_sec=0.5)
    assert len(sanitized) == 2
    formatted = format_multicut_prompt(sanitized)
    # Exactly one [cut] separator between the 2 legitimate segments; embedded [cut] stripped.
    assert formatted.count("[cut]") == 1
    assert "\n" not in formatted


def test_plan_beat_timestamped_sub_cuts_stress_large_beat_array_and_duplicates() -> None:
    # 50,000 beats including duplicates, NaN, inf, and booleans must stay fast and bounded.
    shot = _make_shot(start=100.0, end=109.0, shot_type=ShotType.BROLL)
    noisy_beats: list[float] = [float("nan"), float("inf"), -5.0]
    noisy_beats.extend(100.0 + (i % 40) * 0.22 for i in range(50_000))
    cuts = plan_beat_timestamped_sub_cuts(shot, noisy_beats, max_cuts_per_sec=0.5, max_segments=4)
    assert 2 <= len(cuts) <= 4
    assert (len(cuts) - 1) / shot.duration <= 0.5 + 1e-6
