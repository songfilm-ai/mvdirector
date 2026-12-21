# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for PlanningConfig.max_broll_share ("Performers always on screen")."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mvdirector.config import PlanningConfig, ProjectConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    TimeSpan,
    VideoStyle,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner


def _make_shot(
    idx: int,
    *,
    shot_type: ShotType,
    start: float,
    end: float,
    section: str = "Verse 1",
    lyrics: str = "",
    intensity: float = 0.5,
) -> Shot:
    return Shot(
        id=f"s{idx:03d}",
        index=idx - 1,
        start=start,
        end=end,
        type=shot_type,
        section=section,
        lyrics=lyrics,
        intensity=intensity,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx:03d}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=49,
    )


def _sample_analysis() -> Analysis:
    bars = [i * 2.0 for i in range(24)]
    bar_intensity = [0.35] * 4 + [0.55] * 8 + [0.85] * 8 + [0.30] * 4
    return Analysis(
        duration=48.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(96)],
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=[
            TimeSpan(start=8.0, end=24.0),
            TimeSpan(start=24.0, end=40.0),
        ],
        lyric_lines=[
            LyricLine(text="Line one in the room", start=8.0, end=12.0, section="Verse 1"),
            LyricLine(text="Line two moving steady", start=12.0, end=16.0, section="Verse 1"),
            LyricLine(text="Line three building up", start=16.0, end=20.0, section="Verse 1"),
            LyricLine(text="Line four into the hook", start=20.0, end=24.0, section="Verse 1"),
            LyricLine(text="Chorus hook soaring high", start=24.0, end=32.0, section="Chorus"),
            LyricLine(text="Chorus hook repeat strong", start=32.0, end=40.0, section="Chorus"),
        ],
    )


def test_max_broll_share_config_validation() -> None:
    cfg_default = PlanningConfig()
    assert cfg_default.max_broll_share is None

    cfg_zero = PlanningConfig(max_broll_share=0.0)
    assert cfg_zero.max_broll_share == 0.0

    cfg_half = PlanningConfig(max_broll_share=0.5)
    assert cfg_half.max_broll_share == 0.5

    for bad in (True, False, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            PlanningConfig(max_broll_share=bad)  # type: ignore[arg-type]

    for bad_lip in (True, False):
        with pytest.raises(ValidationError):
            PlanningConfig(max_lipsync_share=bad_lip)  # type: ignore[arg-type]


def test_thin_lipsync_zero_broll_converts_to_mouth_locked_performance() -> None:
    shots = [
        _make_shot(
            i + 1,
            shot_type=ShotType.LIPSYNC,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Verse 1" if i < 6 else "Chorus",
            lyrics=f"Sung line {i + 1}",
            intensity=0.45 + i * 0.03,
        )
        for i in range(8)
    ]

    planner._thin_lipsync(
        shots,
        max_share=0.45,
        allow_action_performance=False,
        max_broll_share=0.0,
    )

    assert all(s.type is not ShotType.BROLL for s in shots)
    perf_shots = [s for s in shots if s.type is ShotType.PERFORMANCE]
    assert perf_shots, "Expected thinned sung shots to become performance shots"
    assert all(s.lock_mouth for s in perf_shots)


def test_thin_lipsync_respects_nonzero_max_broll_share_cap() -> None:
    shots = [
        _make_shot(
            i + 1,
            shot_type=ShotType.LIPSYNC,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Verse 1" if i < 8 else "Chorus",
            lyrics=f"Sung line {i + 1}",
            intensity=0.35 + i * 0.02,
        )
        for i in range(10)
    ]

    planner._thin_lipsync(
        shots,
        max_share=0.30,
        allow_action_performance=False,
        max_broll_share=0.10,
    )

    total = sum(s.duration for s in shots)
    broll_dur = sum(s.duration for s in shots if s.type is ShotType.BROLL)
    assert broll_dur / total <= 0.10 + 1e-6
    assert any(s.type is ShotType.PERFORMANCE for s in shots)


def test_plan_lipsync_with_zero_broll_produces_zero_cutaways() -> None:
    config = ProjectConfig()
    config.planning.video_style = VideoStyle.LIPSYNC
    config.planning.max_lipsync_share = 0.45
    config.planning.max_broll_share = 0.0

    manifest = planner.build_manifest(
        config,
        _sample_analysis(),
        lyrics_text="[Verse 1]\nLine one in the room\n[Chorus]\nChorus hook soaring high\n",
        style_text="Warm acoustic ensemble performance in one sunlit studio.",
        llm=None,
    )

    assert manifest.shots
    assert all(s.type is not ShotType.BROLL for s in manifest.shots)
    assert any(s.type is ShotType.LIPSYNC for s in manifest.shots)
    assert any(s.type is ShotType.PERFORMANCE for s in manifest.shots)


def test_plan_visual_style_ignores_zero_broll_setting() -> None:
    """Negative boundary: VISUAL style has no performers and must remain 100% b-roll."""
    config = ProjectConfig()
    config.planning.video_style = VideoStyle.VISUAL
    config.planning.max_broll_share = 0.0

    manifest = planner.build_manifest(
        config,
        _sample_analysis(),
        lyrics_text="",
        style_text="Minimalist architectural atmosphere.",
        llm=None,
    )

    assert manifest.shots
    assert all(s.type is ShotType.BROLL for s in manifest.shots)


def test_apply_creative_blocks_broll_and_empty_scene_conversion_when_disallowed() -> None:
    bible = VisualBible(
        style="35mm live-action",
        settings=[SetDesign(name="Studio Room", description="Wood-paneled rehearsal room")],
    )
    cast = {
        "lead": Character(
            name="Avery",
            appearance="Curly dark hair",
            wardrobe=[WardrobeState(id="base", description="Denim jacket")],
        )
    }

    perf_shot = _make_shot(1, shot_type=ShotType.PERFORMANCE, start=0.0, end=4.0)
    broll_creative = planner.ShotCreative(
        id="s001",
        type=ShotType.BROLL,
        setting="Studio Room",
        framing=Framing.WIDE,
        still_prompt="Empty sunlit rehearsal room with silent instruments on stands.",
        motion_prompt="Slow dolly across the empty room.",
    )
    planner._apply_creative(
        perf_shot,
        broll_creative,
        bible,
        allow_broll_conversion=False,
        characters=cast,
    )
    assert perf_shot.type is ShotType.PERFORMANCE

    lip_shot = _make_shot(
        2, shot_type=ShotType.LIPSYNC, start=4.0, end=8.0, lyrics="Singing every word"
    )
    empty_lip_creative = planner.ShotCreative(
        id="s002",
        type=ShotType.LIPSYNC,
        setting="Studio Room",
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Empty unoccupied rehearsal room with nobody in frame.",
        motion_prompt="Gentle camera hold on the empty chairs.",
    )
    planner._apply_creative(
        lip_shot,
        empty_lip_creative,
        bible,
        allow_broll_conversion=False,
        characters=cast,
        has_other_lipsync=True,
    )
    assert lip_shot.type is ShotType.LIPSYNC


def test_direct_shots_passes_performer_presence_directive_when_zero_broll() -> None:
    captured_prompts: list[str] = []

    class _RecordingLLM:
        def complete_json(
            self, system: str, content: object, schema: type, **kwargs: object
        ) -> object:
            del system, kwargs
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        captured_prompts.append(str(block.get("text", "")))
            elif isinstance(content, str):
                captured_prompts.append(content)
            return schema.model_validate({"shots": []})

    config = ProjectConfig()
    config.planning.video_style = VideoStyle.NARRATIVE
    config.planning.max_broll_share = 0.0
    manifest = Manifest(
        title="Sample Track",
        duration=8.0,
        fps=24,
        visual_bible=VisualBible(
            style="Live-action",
            settings=[SetDesign(name="Stage", description="Intimate jazz club")],
        ),
        character=Character(name="Jordan", appearance="Short black hair"),
        shots=[_make_shot(1, shot_type=ShotType.PERFORMANCE, start=0.0, end=4.0)],
    )

    planner._direct_shots(manifest, config, _RecordingLLM())  # type: ignore[arg-type]
    joined = "\n".join(captured_prompts)
    assert "PERFORMER PRESENCE REQUIREMENT" in joined
    assert manifest.shots[0].type is ShotType.PERFORMANCE
