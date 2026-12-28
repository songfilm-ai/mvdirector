# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Section speaker tags decide who sings; names in performance notes and diarized harmony don't."""

from __future__ import annotations

import pytest

from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    AudioSlice,
    Character,
    Shot,
    ShotType,
    VocalTurn,
)
from mvdirector.planning.planner import _resolve_shot_singers, _section_singers_for_shot

CAST = {
    "the_winder": Character(name="The Winder", appearance="old clockmaker"),
    "ned": Character(name="Ned", appearance="young apprentice"),
}


def _shot(section: str, start: float = 10.0, end: float = 13.0) -> Shot:
    return Shot(
        id="s049",
        index=48,
        start=start,
        end=end,
        type=ShotType.LIPSYNC,
        section=section,
        audio_slice=AudioSlice(path="assets/audio/s049.wav", start=start, end=end, head_handle=0.0),
        num_frames=73,
    )


def _analysis(voice: str, start: float = 10.0, end: float = 13.0) -> Analysis:
    return Analysis(
        duration=30.0,
        tempo_bpm=80.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        vocal_turns=[VocalTurn(start=start, end=end, voice=voice, median_f0_hz=120.0)],
    )


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        # A name in the performance notes after the first comma is direction, not a singer.
        ("Bridge: the Winder, turning gently to Ned, the music dimming", ["the_winder"]),
        ("Verse 1: the Winder, warm and low, sung softly", ["the_winder"]),
        # Every singer named in the speaker clause still counts.
        ("Chorus: the Winder and Ned, together", ["the_winder", "ned"]),
        ("[Duet: Ned & the Winder]", ["ned", "the_winder"]),
        # A name only in the section title, with the cue holding notes, still counts.
        ("Ned's Verse: softly, close to camera", ["ned"]),
    ],
)
def test_section_singers_come_from_the_speaker_clause(section, expected):
    assert _section_singers_for_shot(_shot(section), CAST) == expected


def test_diarized_both_does_not_add_a_listener_to_an_explicit_solo_tag():
    shot = _shot("Verse 1: the Winder, warm and low, sung softly, clear and close")
    assert _resolve_shot_singers(shot, _analysis(BOTH_VOICES), CAST) == ["the_winder"]


def test_diarized_both_still_upgrades_an_untagged_section_to_a_duet():
    shot = _shot("Chorus")
    assert _resolve_shot_singers(shot, _analysis(BOTH_VOICES), CAST) == ["the_winder", "ned"]


def test_resolve_section_vocalists_and_post_plan_validator_enforce_solo_and_unison_finales() -> (
    None
):
    from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
    from mvdirector.models import (
        Framing,
        LyricLine,
        Manifest,
        MotionFacts,
        RawPromptOverride,
        SetDesign,
        ShotSpec,
        TimeSpan,
        VisualBible,
        WardrobeState,
        shot_prose_fingerprint,
    )
    from mvdirector.planning import planner, prompt_lint, prompts
    from mvdirector.planning.planner import (
        ShotBatchReply,
        ShotCreative,
        resolve_section_vocalists,
        validate_manifest_vocalists,
    )

    trio_cast = {
        "aria": Character(
            name="Aria",
            appearance="Tall vocalist in a cobalt jacket.",
            wardrobe=[WardrobeState(id="base", description="Cobalt jacket.")],
        ),
        "bram": Character(
            name="Bram",
            appearance="Compact vocalist in a rust vest.",
            wardrobe=[WardrobeState(id="base", description="Rust vest.")],
        ),
        "claire": Character(
            name="Claire",
            appearance="Guitarist in a charcoal blazer.",
            wardrobe=[WardrobeState(id="base", description="Charcoal blazer.")],
        ),
    }

    # 1. Section headers resolve solo, duet, and full-cast unison/finale cues deterministically.
    assert resolve_section_vocalists(_shot("Verse 1: Aria"), trio_cast) == ["aria"]
    assert resolve_section_vocalists(_shot("Verse 2: Bram"), trio_cast) == ["bram"]
    assert resolve_section_vocalists(_shot("Final Chorus: Unison"), trio_cast) == [
        "aria",
        "bram",
        "claire",
    ]
    assert resolve_section_vocalists(
        _shot("Chorus: Full Band"),
        trio_cast,
        voice_map={"voice_1": "aria", "voice_2": "bram"},
    ) == ["aria", "bram", "claire"]
    # Explicit duet/both with 2 mapped diarized voices stays 2-person duet outside a finale.
    assert resolve_section_vocalists(
        _shot("Chorus: Duet"),
        trio_cast,
        voice_map={"voice_1": "aria", "voice_2": "bram"},
    ) == ["aria", "bram"]
    # Explicit solo finale is NOT expanded to unison.
    assert resolve_section_vocalists(_shot("Final Chorus: Claire"), trio_cast) == ["claire"]
    # Unlabeled / instrumental sections resolve empty without fabricating vocalists.
    assert resolve_section_vocalists(_shot("Instrumental"), trio_cast) == []
    assert resolve_section_vocalists(_shot("Bridge"), trio_cast) == []

    # 2. Standalone post-plan validator enforces solo binding, spillover guard, unison finale
    #    expansion, user locks, user raw overrides, and unlabeled/instrumental respect.
    s_solo_unmentioned = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Verse 1: Aria",
        setting="Hall",
        character="bram",  # wrong vocalist!
        characters=["bram", "aria"],  # extra silent co-star not named in scene
        singers=["bram", "aria"],  # wrong multi-singer bleed!
        still_prompt="Aria stands beneath warm tungsten lamps.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            still_scene="Aria stands beneath warm tungsten lamps.",
            motion_action="Aria delivers the verse gently.",
        ),
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
    )
    s_solo_named_listener = Shot(
        id="s002",
        index=1,
        start=4.0,
        end=8.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Verse 2: Bram",
        setting="Hall",
        character="bram",
        characters=["bram", "aria"],
        singers=["bram", "aria"],
        still_prompt="Bram stands beside Aria near the wooden rail.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            still_scene="Bram stands beside Aria near the wooden rail.",
            motion_action="Bram sings with steady poise.",
            motion_facts=MotionFacts(
                prose_hash=shot_prose_fingerprint(
                    "Bram stands beside Aria near the wooden rail.",
                    "Bram sings with steady poise.",
                ),
                people_visible=True,
                hands_in_frame=False,
            ),
        ),
        audio_slice=AudioSlice(path="a.wav", start=4.0, end=8.0, head_handle=0.0),
        num_frames=97,
    )
    s_solo_locked = Shot(
        id="s003",
        index=2,
        start=8.0,
        end=12.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Verse 1: Aria",
        setting="Hall",
        character="bram",
        characters=["bram", "claire"],
        singers=["bram"],
        user_locked_type=True,
        still_prompt="Bram and Claire share the spotlight.",
        audio_slice=AudioSlice(path="a.wav", start=8.0, end=12.0, head_handle=0.0),
        num_frames=97,
    )
    s_unlabeled = Shot(
        id="s004",
        index=3,
        start=12.0,
        end=16.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Bridge",
        setting="Hall",
        character="claire",
        characters=["claire", "aria"],
        singers=[],
        still_prompt="Claire stands beside Aria under dusk windows.",
        audio_slice=AudioSlice(path="a.wav", start=12.0, end=16.0, head_handle=0.0),
        num_frames=97,
    )
    s_instrumental = Shot(
        id="s005",
        index=4,
        start=16.0,
        end=20.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        section="Instrumental",
        setting="Hall",
        character="aria",
        characters=["aria", "bram"],
        singers=["aria"],  # stale singer on non-lipsync shot!
        audio_slice=AudioSlice(path="a.wav", start=16.0, end=20.0, head_handle=0.0),
        num_frames=97,
    )
    s_unison_finale = Shot(
        id="s006",
        index=5,
        start=20.0,
        end=24.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        section="Final Chorus: Unison",
        setting="Hall",
        character="aria",
        characters=["aria"],  # missing bram & claire on unison finale!
        singers=["aria"],
        character_wardrobes={"aria": "base"},
        still_prompt="Aria belts the final chorus beneath stage lights.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            still_scene="Aria belts the final chorus beneath stage lights.",
            motion_action="All singers lean into the refrain.",
        ),
        audio_slice=AudioSlice(path="a.wav", start=20.0, end=24.0, head_handle=0.0),
        num_frames=97,
    )
    s_raw_override = Shot(
        id="s007",
        index=6,
        start=24.0,
        end=28.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Verse 1: Aria",
        setting="Hall",
        character="aria",
        characters=["aria", "bram"],
        singers=["aria", "bram"],
        still_prompt="Custom raw scene with Aria and Bram.",
        raw_override=RawPromptOverride(
            still="Custom raw scene with Aria and Bram.", bypass_structured_render=True
        ),
        audio_slice=AudioSlice(path="a.wav", start=24.0, end=28.0, head_handle=0.0),
        num_frames=97,
    )

    manifest = Manifest(
        title="Trio Validator",
        duration=28.0,
        fps=24,
        characters=trio_cast,
        visual_bible=VisualBible(
            style="35mm live-action concert drama",
            settings=[SetDesign(name="Hall", description="Warm timber concert hall.")],
        ),
        shots=[
            s_solo_unmentioned,
            s_solo_named_listener,
            s_solo_locked,
            s_unlabeled,
            s_instrumental,
            s_unison_finale,
            s_raw_override,
        ],
    )

    notes = validate_manifest_vocalists(manifest)
    assert notes

    # s001: bound strictly to Aria + steered to single-performer framing.
    assert s_solo_unmentioned.singers == ["aria"]
    assert s_solo_unmentioned.character == "aria"
    assert s_solo_unmentioned.characters == ["aria"]

    # s002: bound to Bram + named listener Aria steered to side-profile listening staging,
    # keeping motion_facts fingerprint valid and non-facial lipsync check False.
    assert s_solo_named_listener.singers == ["bram"]
    assert s_solo_named_listener.character == "bram"
    assert s_solo_named_listener.characters == ["bram", "aria"]
    assert s_solo_named_listener.spec is not None
    assert "side profile" in s_solo_named_listener.spec.still_scene.lower()
    assert not planner.is_non_facial_lipsync_staging(
        s_solo_named_listener.camera_angle, s_solo_named_listener.still_prompt
    )
    assert s_solo_named_listener.spec.motion_facts is not None
    assert s_solo_named_listener.spec.motion_facts.prose_hash == shot_prose_fingerprint(
        s_solo_named_listener.spec.still_scene, s_solo_named_listener.spec.motion_action
    )
    assert (
        prompt_lint.lint_shot_prompts(
            manifest,
            s_solo_named_listener,
            still_prompt=prompts.compose_still_prompt(manifest, s_solo_named_listener),
            motion_prompt=prompts.compose_motion_prompt(manifest, s_solo_named_listener),
        )
        == []
    )

    # s003: user_locked_type preserves explicit cast & singers.
    assert s_solo_locked.characters == ["bram", "claire"]
    assert s_solo_locked.singers == ["bram"]

    # s004: unlabeled section preserves cast and binds only lead singer (no blind all-cast copy).
    assert s_unlabeled.characters == ["claire", "aria"]
    assert s_unlabeled.singers == ["claire"]

    # s005: instrumental / PERFORMANCE clears stale singers.
    assert s_instrumental.singers == []

    # s006: unison finale expands to full active cast and widens close_up -> medium_close.
    assert s_unison_finale.singers == ["aria", "bram", "claire"]
    assert s_unison_finale.characters == ["aria", "bram", "claire"]
    assert s_unison_finale.framing is Framing.MEDIUM_CLOSE
    assert set(s_unison_finale.character_wardrobes) == {"aria", "bram", "claire"}

    # s007: user raw_override never mutates raw still text, while still clamping solo spillover.
    assert s_raw_override.raw_override is not None
    assert s_raw_override.raw_override.still == "Custom raw scene with Aria and Bram."
    assert s_raw_override.singers == ["aria"]
    assert s_raw_override.characters == ["aria"]

    # Idempotency: a second validation pass makes zero further adjustments.
    assert validate_manifest_vocalists(manifest) == []

    # 3. End-to-end direct_manifest_shots integration + batch steering guidance check.
    captured_batch_prompts: list[str] = []

    class _TrioBatchLLM:
        def complete_json(self, *, system: str, content: list[dict], schema, **kwargs):
            del system, kwargs
            if schema is ShotBatchReply:
                captured_batch_prompts.append(
                    "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
                )
                return ShotBatchReply(
                    shots=[
                        ShotCreative(
                            id="s001",
                            type=ShotType.LIPSYNC,
                            framing=Framing.MEDIUM_CLOSE,
                            setting="Hall",
                            character="aria",
                            characters=["aria", "bram"],
                            still_scene="Aria stands beside Bram under warm lanterns.",
                            motion_action="Aria delivers the opening line.",
                        ),
                        ShotCreative(
                            id="s002",
                            type=ShotType.LIPSYNC,
                            framing=Framing.CLOSE_UP,
                            setting="Hall",
                            character="aria",
                            characters=["aria"],
                            still_scene="Aria belts the finale in bright stage light.",
                            motion_action="All three singers soar into the final refrain.",
                        ),
                    ]
                )
            return schema.model_validate({})

    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(17)],
        bars=[0.0, 2.0, 4.0, 6.0],
        bar_intensity=[0.45, 0.45, 0.90, 0.92],
        vocal_windows=[TimeSpan(start=0.0, end=8.0)],
        lyric_lines=[
            LyricLine(text="First solo line", start=0.0, end=4.0, section="Verse 1: Aria"),
            LyricLine(text="All together now", start=4.0, end=8.0, section="Final Chorus: Unison"),
        ],
    )
    e2e_manifest = Manifest(
        title="Trio E2E",
        duration=8.0,
        fps=24,
        characters=trio_cast,
        visual_bible=VisualBible(
            style="35mm live-action concert drama",
            settings=[SetDesign(name="Hall", description="Warm timber concert hall.")],
        ),
    )
    cfg = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=None),
        video=VideoConfig(min_clip_seconds=3.0, max_clip_seconds=4.0),
    )
    result = planner.direct_manifest_shots(
        e2e_manifest,
        cfg,
        analysis,
        "[Verse 1: Aria]\nFirst solo line\n[Final Chorus: Unison]\nAll together now\n",
        "Acoustic trio concert drama",
        _TrioBatchLLM(),  # type: ignore[arg-type]
    )
    assert captured_batch_prompts
    assert "solo verse: prefer single-performer framing" in captured_batch_prompts[0]
    assert "unison_finale=true" in captured_batch_prompts[0]
    sh1, sh2 = result.shots
    assert sh1.singers == ["aria"]
    assert sh1.spec is not None and "side profile" in sh1.spec.still_scene.lower()
    assert sh2.singers == ["aria", "bram", "claire"]
    assert sh2.characters == ["aria", "bram", "claire"]
    assert sh2.framing is Framing.MEDIUM_CLOSE

    # 4. Boundary: user_locked_type with empty cast never leaks unknown/phantom singers, and
    #    unison finale with diarized solo voice_1 still expands to full active cast (capped at 8).
    locked_empty = Shot(
        id="s_lock_empty",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Verse 1: Aria",
        character=None,
        characters=[],
        singers=["unknown_id"],
        user_locked_type=True,
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
    )
    diar_solo_finale = Shot(
        id="s_fin_diar",
        index=1,
        start=4.0,
        end=8.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Final Chorus: Unison",
        character="aria",
        characters=["aria"],
        singers=["aria"],
        audio_slice=AudioSlice(path="a.wav", start=4.0, end=8.0, head_handle=0.0),
        num_frames=97,
    )
    m_bound = Manifest(
        title="Boundaries",
        duration=8.0,
        fps=24,
        characters=trio_cast,
        shots=[locked_empty, diar_solo_finale],
    )
    diar_v1 = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        vocal_turns=[VocalTurn(start=4.0, end=8.0, voice="voice_1", median_f0_hz=200.0)],
    )
    bound_notes = validate_manifest_vocalists(
        m_bound, analysis=diar_v1, voice_map={"voice_1": "aria", "voice_2": "bram"}
    )
    assert bound_notes
    assert locked_empty.characters == []
    assert locked_empty.singers == []
    assert diar_solo_finale.singers == ["aria", "bram", "claire"]
    assert diar_solo_finale.characters == ["aria", "bram", "claire"]
    assert (
        validate_manifest_vocalists(
            m_bound, analysis=diar_v1, voice_map={"voice_1": "aria", "voice_2": "bram"}
        )
        == []
    )
