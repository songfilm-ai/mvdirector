# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Wave 2 (SF-115): structured ShotSpec/Character semantics and zero-dictionary matching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AudioSlice,
    CameraMove,
    Character,
    Framing,
    Manifest,
    MotionFacts,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
    motion_facts_rule_out_travel,
    shot_prose_fingerprint,
    update_shot_spec,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.resolver import resolve_shot_intent


def _make_shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.BROLL,
    framing: Framing = Framing.MEDIUM,
    still_scene: str = "",
    motion_action: str = "",
    spec_kwargs: dict[str, Any] | None = None,
) -> Shot:
    spec = ShotSpec(
        framing=framing,
        still_scene=still_scene,
        motion_action=motion_action,
        **(spec_kwargs or {}),
    )
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=shot_type,
        framing=framing,
        setting="Main Set",
        still_prompt=still_scene,
        motion_prompt=motion_action,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        spec=spec,
    )


def _make_manifest(shot: Shot, *, characters: dict[str, Character] | None = None) -> Manifest:
    return Manifest(
        title="Wave 2 Semantics Test",
        duration=8.0,
        fps=24,
        characters=characters or {},
        visual_bible=VisualBible(
            style="35mm documentary film with natural grain.",
            palette="Warm amber and cool slate tones.",
            settings=[
                SetDesign(
                    name="Main Set",
                    is_exterior=False,
                    description="Quiet wooden rehearsal room.",
                )
            ],
        ),
        shots=[shot],
    )


def test_shotspec_and_character_typed_semantics_validate_and_omit_defaults() -> None:
    default_spec = ShotSpec(still_scene="Empty timber hallway.")
    dumped = default_spec.model_dump()
    for omitted in (
        "contains_people",
        "subject_locomotion",
        "is_flashback",
        "lighting_change",
        "expected_open_mouth",
        "expected_oscillation",
        "expected_extra_faces",
        "ensemble_stage",
    ):
        assert omitted not in dumped

    populated = ShotSpec(
        still_scene="Singer under strobing stage lights with backing trio.",
        motion_action="Band sways in place to the driving kick.",
        contains_people=True,
        subject_locomotion="in_place",
        is_flashback=True,
        lighting_change="strobe",
        expected_open_mouth=True,
        expected_oscillation=True,
        expected_extra_faces=True,
        ensemble_stage=True,
    )
    round_trip = ShotSpec.model_validate_json(populated.model_dump_json())
    assert round_trip.contains_people is True
    assert round_trip.subject_locomotion == "in_place"
    assert round_trip.is_flashback is True
    assert round_trip.lighting_change == "strobe"
    assert round_trip.expected_open_mouth is True
    assert round_trip.expected_oscillation is True
    assert round_trip.expected_extra_faces is True
    assert round_trip.ensemble_stage is True

    # Strict bool/literal boundaries reject coerced strings and invalid values.
    for bad_payload in (
        {"contains_people": "yes"},
        {"is_flashback": "true"},
        {"expected_open_mouth": 1},
        {"expected_oscillation": "false"},
        {"expected_extra_faces": "yes"},
        {"ensemble_stage": 0},
        {"subject_locomotion": "flying"},
        {"lighting_change": "rainbow"},
    ):
        with pytest.raises(ValidationError):
            ShotSpec.model_validate(bad_payload)

    # Character fields sanitize, deduplicate, and omit when default.
    default_char = Character(name="Nadia", appearance="Woman in linen coat.")
    char_dumped = default_char.model_dump()
    assert "role_aliases" not in char_dumped
    assert "is_nonhuman_or_stylized" not in char_dumped

    stylized = Character(
        name="Automaton",
        appearance="Porcelain clockwork marionette.",
        role_aliases=["the puppet", "Puppet", "a clockwork dancer", ""],
        is_nonhuman_or_stylized=True,
    )
    assert stylized.role_aliases == ["puppet", "clockwork dancer"]
    assert stylized.is_nonhuman_or_stylized is True
    with pytest.raises(ValidationError):
        Character.model_validate({"name": "Bot", "is_nonhuman_or_stylized": "true"})


def test_contains_people_precedence_and_zero_dictionary_broll_homonyms() -> None:
    # 1. Explicit contains_people overrides both is_uninhabited and prose cues.
    shot_false = _make_shot(
        still_scene="Crowded boulevard with dancers and commuters.",
        spec_kwargs={"contains_people": False, "is_uninhabited": False},
    )
    res_false = resolve_shot_intent(_make_manifest(shot_false), shot_false, kind=AssetKind.STILL)
    assert res_false.is_uninhabited_broll is True

    shot_true = _make_shot(
        still_scene="Empty sunlit corridor with no people.",
        spec_kwargs={"contains_people": True, "is_uninhabited": True},
    )
    res_true = resolve_shot_intent(_make_manifest(shot_true), shot_true, kind=AssetKind.STILL)
    assert res_true.is_uninhabited_broll is False

    # 2. Fresh motion_facts.people_visible applies when contains_people/is_uninhabited are None.
    scene_text = "Quiet train station concourse in warm morning light."
    facts_visible = MotionFacts(
        prose_hash=shot_prose_fingerprint(scene_text, ""),
        people_visible=True,
    )
    shot_facts = _make_shot(still_scene=scene_text, spec_kwargs={"motion_facts": facts_visible})
    res_facts = resolve_shot_intent(_make_manifest(shot_facts), shot_facts, kind=AssetKind.STILL)
    assert res_facts.is_uninhabited_broll is False

    # 3. Unseen inanimate homonyms (never listed in any dictionary) stay uninhabited.
    for unseen_scene in (
        "Morning frost coats a brass sundial face beside wet gravel.",
        "Salt water laps around a weathered stone breakwater foot at dusk.",
        "A hollow rosewood mandolin body leans inside an empty rehearsal booth.",
        "A dark lighthouse silhouette and crane silhouettes rise above coastal fog.",
        "Soft dust gathers along a marble archway shoulder in afternoon light.",
    ):
        s = _make_shot(still_scene=unseen_scene)
        resolved = resolve_shot_intent(_make_manifest(s), s, kind=AssetKind.STILL)
        assert resolved.is_uninhabited_broll is True, unseen_scene


def test_subject_locomotion_precedence_and_stale_override_guard() -> None:
    # Typed stationary/in_place overrides prose homonyms like "running board" or "walking bass".
    stationary_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        still_scene="Singer leans by a vintage truck running board.",
        motion_action="Fingers tap a walking bass groove on the fender beside the running board.",
        spec_kwargs={
            "camera_move": CameraMove.STATIC,
            "subject_locomotion": "in_place",
        },
    )
    assert not prompts.is_locomotion_shot(stationary_shot)
    assert prompts.is_locked_off_non_locomotion_shot(stationary_shot)
    assert motion_facts_rule_out_travel(stationary_shot.spec)
    assert not prompts.is_high_drift_flf2v_candidate(stationary_shot)

    # Typed traveling activates locomotion/FLF2V even without English travel verbs.
    traveling_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        still_scene="Dancer glides across a sunlit courtyard.",
        motion_action="Crosses the sunlit plaza diagonally toward the archway.",
        spec_kwargs={
            "camera_move": CameraMove.STATIC,
            "subject_locomotion": "traveling",
        },
    )
    assert prompts.is_locomotion_shot(traveling_shot)
    assert not prompts.is_locked_off_non_locomotion_shot(traveling_shot)
    assert not motion_facts_rule_out_travel(traveling_shot.spec)
    assert prompts.is_high_drift_flf2v_candidate(traveling_shot)

    # Stale guard: overriding video prose to a travel action bypasses stale subject_locomotion.
    assert not motion_facts_rule_out_travel(
        stationary_shot.spec, "Performer sprints across the rooftop."
    )
    overridden = stationary_shot.model_copy(deep=True)
    overridden.video.prompt_override = "Performer runs quickly across the stage."
    assert prompts.is_locomotion_shot(overridden)
    assert not prompts.is_locked_off_non_locomotion_shot(overridden)


def test_character_role_aliases_and_zero_dictionary_title_matching() -> None:
    cast = {
        "lead": Character(
            name="Sora",
            appearance="Woman in cobalt jacket.",
            role_aliases=["night courier", "courier"],
        ),
        "char_2": Character(
            name="The Clockwork Cellist",
            appearance="Stylized brass figure.",
            is_nonhuman_or_stylized=True,
        ),
        "char_3": Character(
            name="The Velvet Anchor",
            appearance="Abstract stage persona.",
        ),
        "char_4": Character(
            name="The Silver Mist",
            appearance="Abstract stage persona.",
        ),
    }

    # Explicit multi-word and single-word role_aliases match unambiguously.
    assert planner._descriptive_role_mentions(
        "The night courier pauses beside the subway turnstile.", cast
    ) == ["lead"]
    assert planner._descriptive_role_mentions(
        "Past the courier's shoulder, the cellist raises a bow.", cast
    ) == ["lead", "char_2"]
    assert planner._broll_mentions_cast("Close on the courier pausing near the rail.", cast) == [
        "lead"
    ]
    assert not planner._is_empty_scene_prompt(
        "The courier leans quietly against the tiled wall under amber lamps.", cast
    )

    # Indefinite extras, negated mentions, and scenic inanimate titles do not false-trigger.
    assert planner._descriptive_role_mentions("A courier passes by in the distance.", cast) == []
    assert (
        planner._descriptive_role_mentions("Empty platform with no trace of the courier.", cast)
        == []
    )
    assert (
        planner._descriptive_role_mentions(
            "The anchor rests in rust while the mist drifts over cold stone.", cast
        )
        == []
    )

    # Shared role_aliases across two characters are treated as ambiguous and skipped.
    shared_cast = {
        "a": Character(name="Elena", appearance="Woman A.", role_aliases=["dancer"]),
        "b": Character(name="Mina", appearance="Woman B.", role_aliases=["dancer"]),
    }
    assert planner._descriptive_role_mentions("The dancer spins in warm light.", shared_cast) == []


def test_planner_e2e_wires_character_and_shotspec_semantics_and_cutaway_props() -> None:
    class _StubLLM:
        def complete_json(self, *args: Any, schema: Any, **_kw: Any) -> Any:
            if schema.__name__ == "ShotBatchReply":
                return schema.model_validate(
                    {
                        "shots": [
                            {
                                "id": "s001",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Main Set",
                                "still_scene": "The courier stands before a full band on stage.",
                                "motion_action": "Sways rhythmically under strobing warm lights.",
                                "camera_move": "static",
                                "face_visibility": "frontal",
                                "contains_people": True,
                                "subject_locomotion": "in_place",
                                "is_flashback": True,
                                "lighting_change": "strobe",
                                "expected_open_mouth": True,
                                "expected_oscillation": True,
                                "expected_extra_faces": True,
                                "ensemble_stage": True,
                            }
                        ]
                    }
                )
            return schema.model_validate({})

    shot = _make_shot(
        "s001",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_scene="Initial scene.",
    )
    manifest = _make_manifest(
        shot,
        characters={
            "lead": Character(
                name="Sora",
                appearance="Woman in cobalt jacket.",
                role_aliases=["courier"],
                wardrobe=[WardrobeState(id="base", description="Cobalt jacket.")],
            )
        },
    )
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[0.0, 2.0, 4.0, 6.0],
        bars=[0.0, 4.0],
        bar_intensity=[0.5, 0.7],
        vocal_windows=[],
    )
    out = planner.direct_manifest_shots(
        manifest,
        ProjectConfig(),
        analysis,
        "[Verse 1]\nLine one\n",
        "Indie rock live session.",
        _StubLLM(),  # type: ignore[arg-type]
    )
    directed = out.shots[0]
    assert directed.is_flashback is True
    assert directed.spec is not None
    assert directed.spec.is_flashback is True
    assert directed.spec.contains_people is True
    assert directed.spec.subject_locomotion == "in_place"
    assert directed.spec.lighting_change == "strobe"
    assert directed.spec.expected_open_mouth is True
    assert directed.spec.expected_oscillation is True
    assert directed.spec.expected_extra_faces is True
    assert directed.spec.ensemble_stage is True

    # update_shot_spec keeps shot.is_flashback synced one-way.
    update_shot_spec(directed, is_flashback=False)
    assert directed.is_flashback is False
    assert directed.spec.is_flashback is False

    # Declared PropDesign objects with inanimate body-part nouns work without dictionaries.
    broll = _make_shot("s002", shot_type=ShotType.BROLL, framing=Framing.CLOSE_UP)
    bible = VisualBible(
        settings=[SetDesign(name="Studio", is_exterior=False, description="Quiet wooden room.")],
        props=[PropDesign(id="chess_piece", name="Obsidian chess figure", sections=[])],
    )
    planner.apply_rule_based_cutaway(
        broll,
        bible,
        characters={"lead": Character(name="Sora", appearance="Woman in cobalt jacket.")},
        allow_bible_prop_lookup=True,
    )
    assert broll.props == ["chess_piece"]
    assert broll.spec is not None
    assert broll.spec.contains_people is False
    assert broll.spec.is_uninhabited is True
    assert broll.spec.subject_locomotion == "stationary"


def test_manifest_schema_includes_wave2_typed_semantic_fields() -> None:
    schema_path = Path(__file__).resolve().parent.parent / "schemas" / "manifest.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    defs = schema.get("$defs", {})
    shotspec_props = defs["ShotSpec"]["properties"]
    for field in (
        "contains_people",
        "subject_locomotion",
        "is_flashback",
        "lighting_change",
        "expected_open_mouth",
        "expected_oscillation",
        "expected_extra_faces",
        "ensemble_stage",
    ):
        assert field in shotspec_props, f"Missing ShotSpec.{field} in manifest.schema.json"

    char_props = defs["Character"]["properties"]
    assert "role_aliases" in char_props
    assert "is_nonhuman_or_stylized" in char_props


def test_wave2_adversarial_and_legacy_migration_boundaries() -> None:
    from mvdirector.planning.compiled import migrate_legacy_shot

    # Legacy flashback shot (spec=None) preserves is_flashback through migrate_legacy_shot.
    legacy = Shot(
        id="s099",
        index=0,
        start=0.0,
        end=3.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="Main Set",
        is_flashback=True,
        still_prompt="Warm sepia memory on the porch.",
        motion_prompt="Performer glances toward the horizon.",
        audio_slice=AudioSlice(path="assets/audio/s099.wav", start=0.0, end=3.0, head_handle=0.0),
        spec=None,
    )
    migrated = migrate_legacy_shot(legacy)
    assert migrated.is_flashback is True

    # Punctuation-only / regex-metacharacter role_aliases are stripped cleanly.
    char = Character(
        name="Sora",
        appearance="Woman in dark coat.",
        role_aliases=["...", "(a+)+", "!!!", "the courier", "a1", "night-watch"],
    )
    assert char.role_aliases == ["courier", "night-watch"]

    # Possessive clock's hands stays uninhabited and is not misread as hands_detail.
    clock_shot = _make_shot(
        still_scene="Close-up of a weathered brass clock's hands ticking in an empty hall."
    )
    resolved = resolve_shot_intent(_make_manifest(clock_shot), clock_shot, kind=AssetKind.STILL)
    assert resolved.is_uninhabited_broll is True
    assert not prompts.is_hands_detail_prompt(clock_shot.still_prompt)
