# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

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
    compose_still_prompt,
    filter_style_particulates,
    plate_prompt,
)


def _sample_manifest(
    *,
    motion_prompt: str,
    shot_type: ShotType,
    characters: list[str] | None = None,
    style: str = "grounded 35mm photographic realism, natural grain, soft highlight rolloff",
    set_description: str = "An airy sunlit wooden rehearsal room with tall clean windows.",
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
            style=style,
            palette="warm ivory, oak brown, soft sky blue",
            lighting="crisp natural window daylight with soft shadow rolloff",
            settings=[
                SetDesign(
                    name="Sunlit Studio",
                    sections=["Verse 1"],
                    description=set_description,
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


_HAZY_STYLE = (
    "cinematic 35mm film grain, shallow depth of field, atmospheric haze, "
    "backlit silhouettes, painterly chiaroscuro"
)


def test_filter_style_particulates_drops_particulate_clauses_on_clean_context() -> None:
    for style, expected in (
        (_HAZY_STYLE, "cinematic 35mm film grain, shallow depth of field, backlit silhouettes"),
        ("1920s period noir, smoky intimate chiaroscuro, natural grain", "1920s period noir"),
        ("cel-shaded anime look, misty pastel bloom. Bold ink outlines.", "cel-shaded anime look"),
        ("stop-motion puppet film; foggy miniature sets; tactile felt textures", "stop-motion"),
    ):
        filtered = filter_style_particulates(style, "Bright sunlit kitchen at noon.")
        assert filtered.startswith(expected)
        for word in ("haze", "smoky", "misty", "foggy"):
            assert word not in filtered.lower()


def test_filter_style_particulates_keeps_intentional_and_unrelated_words() -> None:
    # Local context names a real particulate source -> global style is left untouched.
    for context in (
        "Campfire smoke curls past the lantern.",
        "Stage hazer fills the club with haze.",
        "Low morning fog rolls over the harbor.",
        "Steam rises from the street grate.",
    ):
        assert filter_style_particulates(_HAZY_STYLE, context) == _HAZY_STYLE
    # Words that merely contain particulate substrings are not false positives.
    style = "steampunk brass workshop look, foggles-free crisp optics, mistral wind energy"
    assert filter_style_particulates(style, "clean daylight") == style
    assert filter_style_particulates("an alchemist's study, optimist warmth", "x") == (
        "an alchemist's study, optimist warmth"
    )
    # Compound particulate nouns in the local context still count as a real source.
    assert filter_style_particulates(_HAZY_STYLE, "woodsmoke curls from a hearth") == _HAZY_STYLE
    assert filter_style_particulates("", "anything") == ""


def test_hazy_global_style_is_scoped_out_of_clean_still_motion_and_plate_prompts() -> None:
    manifest, shot = _sample_manifest(
        motion_prompt="Slow push-in as soft window light shifts across the floor.",
        shot_type=ShotType.BROLL,
        style=_HAZY_STYLE,
    )
    for prompt in (
        compose_still_prompt(manifest, shot),
        compose_motion_prompt(manifest, shot),
        plate_prompt(manifest, "Sunlit Studio"),
    ):
        assert "haze" not in prompt.lower()
        assert "film grain" in prompt.lower()


def test_hazy_global_style_is_kept_when_the_set_has_a_real_source() -> None:
    manifest, shot = _sample_manifest(
        motion_prompt="Slow push-in as embers drift upward.",
        shot_type=ShotType.BROLL,
        style=_HAZY_STYLE,
        set_description="A torch-lit stone cellar where woodsmoke curls from a hearth.",
    )
    assert "atmospheric haze" in compose_still_prompt(manifest, shot).lower()
    assert "atmospheric haze" in compose_motion_prompt(manifest, shot).lower()
    assert "atmospheric haze" in plate_prompt(manifest, "Sunlit Studio").lower()
