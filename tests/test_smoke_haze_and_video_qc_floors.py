"""Regression tests for unnecessary smoke/haze prompt sources and video QC floors."""

from __future__ import annotations

from mvdirector.config import ProjectConfig, VideoQCConfig
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning.prompts import (
    BIBLE_SYSTEM,
    MIX_THEMES_SYSTEM,
    SHOTS_SYSTEM,
    VISUAL_BIBLE_SYSTEM,
    VISUAL_SHOTS_SYSTEM,
    compose_motion_prompt,
)


def _sample_manifest(
    *,
    motion_prompt: str,
    shot_type: ShotType,
    characters: list[str] | None = None,
) -> tuple[Manifest, Shot]:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.5,
        type=shot_type,
        framing=Framing.MEDIUM,
        section="Verse 1",
        setting="Sunlit Studio",
        characters=characters or [],
        still_prompt="Medium shot of a sunlit wooden studio room with clean natural daylight.",
        motion_prompt=motion_prompt,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=3.5, head_handle=0.0),
        num_frames=85,
    )
    manifest = Manifest(
        title="Clean Scene Test",
        duration=3.5,
        fps=24.0,
        characters={
            "lead_vocal": Character(
                name="Maya",
                appearance="Woman in her mid-twenties with dark wavy hair.",
            )
        },
        visual_bible=VisualBible(
            concept="A clean sunlit performance space.",
            style="grounded 35mm photographic realism, natural grain, soft highlight rolloff",
            palette="warm ivory, oak brown, soft sky blue",
            lighting="crisp natural window daylight with soft shadow rolloff",
            settings=[
                SetDesign(
                    name="Sunlit Studio",
                    sections=["Verse 1"],
                    description="An airy sunlit wooden rehearsal room with tall clean windows.",
                    movement="Gentle camera stillness with natural breathing and light shifts.",
                )
            ],
        ),
        shots=[shot],
    )
    return manifest, shot


def test_locked_camera_motion_prompt_does_not_inject_haze_or_atmosphere() -> None:
    """Locked-camera keepalive must not inject 'drifting haze' or 'drifting atmosphere'."""
    for shot_type, chars in (
        (ShotType.PERFORMANCE, ["lead_vocal"]),
        (ShotType.BROLL, []),
    ):
        manifest, shot = _sample_manifest(
            motion_prompt=(
                "Static locked-off tripod shot; soft window light shifts across the floor."
            ),
            shot_type=shot_type,
            characters=chars,
        )
        composed = compose_motion_prompt(manifest, shot)
        lowered = composed.lower()
        assert "drifting haze" not in lowered
        assert "drifting atmosphere" not in lowered
        assert "smoke" not in lowered
        assert "fog" not in lowered


def test_intentional_smoke_or_fog_in_shot_motion_prompt_is_preserved() -> None:
    """Shots whose physical scene intentionally calls for smoke/fog keep it untouched."""
    manifest, shot = _sample_manifest(
        motion_prompt="Static locked-off shot as campfire smoke rises slowly past the lantern.",
        shot_type=ShotType.BROLL,
        characters=[],
    )
    composed = compose_motion_prompt(manifest, shot)
    assert "campfire smoke rises slowly" in composed.lower()


def test_planner_system_prompts_forbid_global_style_particulates_and_filler_fog() -> None:
    """Global bible style instructions warn against transient smoke/fog/haze bleed."""
    for prompt in (BIBLE_SYSTEM, VISUAL_BIBLE_SYSTEM):
        assert "transient weather or airborne particulates" in prompt
        assert "smoke, fog, haze, mist" in prompt

    assert "Never add smoke, fog, haze, or mist as generic cinematic filler" in SHOTS_SYSTEM
    assert "Do not add smoke, fog, or haze as generic filler" in VISUAL_SHOTS_SYSTEM
    assert "drifting fog" not in MIX_THEMES_SYSTEM


def test_video_qc_hard_floors_catch_warped_faces_and_artifacts() -> None:
    """Video QC defaults require >=0.70 artifacts/spec and >=0.65 character identity."""
    vqc = VideoQCConfig()
    assert vqc.vision_hard_min == 0.70
    assert vqc.vision_spec_hard_min == 0.70
    assert vqc.vision_character_hard_min == 0.65

    cfg = ProjectConfig()
    assert cfg.qc.video.vision_hard_min == 0.70
    assert cfg.qc.video.vision_spec_hard_min == 0.70
    assert cfg.qc.video.vision_character_hard_min == 0.65
