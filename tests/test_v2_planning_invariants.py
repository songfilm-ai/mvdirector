# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for v2.0 planning, manifest, and stationary-motion invariants."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector.llm.base import LLMClient
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotType,
    VideoStyle,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts

# ------------------------------------------------------------------ Helpers


def _make_manifest(**kwargs: Any) -> Manifest:
    defaults: dict[str, Any] = {"title": "Test Track", "duration": 60.0, "fps": 24}
    defaults.update(kwargs)
    return Manifest(**defaults)


def _make_character(name: str, *, appearance: str, age: str = "early 30s") -> Character:
    return Character(
        name=name,
        age=age,
        appearance=appearance,
        invariants="distinctive brass lapel pin",
        wardrobe=[WardrobeState(id="main", description="tailored linen jacket over dark shirt")],
    )


def _jsonb_style_sort(obj: Any) -> Any:
    """Mimic Postgres JSONB object key ordering (key length first, then bytewise lex)."""
    if isinstance(obj, dict):
        return {
            k: _jsonb_style_sort(obj[k])
            for k in sorted(obj.keys(), key=lambda key: (len(key), key))
        }
    if isinstance(obj, list):
        return [_jsonb_style_sort(item) for item in obj]
    return obj


class _StubBibleLLM(LLMClient):
    """Minimal generic LLM stub returning a scripted structured response."""

    def __init__(self, reply: Any) -> None:
        self._reply = reply

    def complete_json(self, system: str, content: list[Any], schema: type[Any]) -> Any:
        del system, content
        return schema.model_validate(self._reply)


# ------------------------------------------------------------------ Primary character persistence


class TestPrimaryCharacterPersistence:
    def test_survives_alphabetical_and_jsonb_key_reordering(self) -> None:
        manifest = _make_manifest(
            characters={
                "vocalist": _make_character("Lead Vocalist", appearance="warm alto singer"),
                "accordionist": _make_character("Stage Musician", appearance="quiet accompanist"),
                "drummer": _make_character("Band Percussionist", appearance="steady drummer"),
            }
        )
        assert manifest.primary_character == "vocalist"
        assert manifest.primary_character_id() == "vocalist"
        assert list(manifest.characters)[0] == "vocalist"

        # Round-trip through alphabetical sort_keys=True JSON serialization.
        alpha_json = json.dumps(manifest.model_dump(mode="json"), sort_keys=True)
        raw_alpha = json.loads(alpha_json)
        assert list(raw_alpha["characters"])[0] == "accordionist"
        assert raw_alpha["primary_character"] == "vocalist"

        reloaded_alpha = Manifest.model_validate_json(alpha_json)
        assert reloaded_alpha.primary_character == "vocalist"
        assert reloaded_alpha.primary_character_id() == "vocalist"
        assert list(reloaded_alpha.characters)[0] == "vocalist"
        assert reloaded_alpha.character.name == "Lead Vocalist"
        assert reloaded_alpha.character_for(None).name == "Lead Vocalist"
        assert reloaded_alpha.character_for("nonexistent").name == "Lead Vocalist"

        # Round-trip through Postgres JSONB-style ordering (shorter key "drummer" < "vocalist").
        jsonb_payload = _jsonb_style_sort(manifest.model_dump(mode="json"))
        assert list(jsonb_payload["characters"])[0] == "drummer"
        reloaded_jsonb = Manifest.model_validate(jsonb_payload)
        assert reloaded_jsonb.primary_character == "vocalist"
        assert list(reloaded_jsonb.characters)[0] == "vocalist"

        # Solo-vocal lip-sync resolution must assign the lead vocalist, never an accompanist.
        shot = Shot(
            id="s001",
            index=0,
            start=0.0,
            end=4.0,
            audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
            num_frames=96,
            section="Verse 1",
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
        )
        singers = planner._resolve_shot_singers(
            shot,
            analysis=None,
            characters=reloaded_jsonb.characters,
            solo_vocals=True,
        )
        assert singers == ["vocalist"]

    def test_legacy_manifest_without_primary_character_defaults_to_first_key(self) -> None:
        raw = {
            "title": "Legacy Duet",
            "duration": 90.0,
            "fps": 24,
            "characters": {
                "singer_a": _make_character("Singer A", appearance="baritone lead").model_dump(),
                "singer_b": _make_character("Singer B", appearance="soprano harmony").model_dump(),
            },
        }
        manifest = Manifest.model_validate(raw)
        assert manifest.primary_character == "singer_a"
        assert manifest.primary_character_id() == "singer_a"
        dumped = manifest.model_dump(mode="json")
        assert dumped["primary_character"] == "singer_a"
        assert "character" not in dumped

    def test_stale_or_empty_primary_character_falls_back_cleanly(self) -> None:
        manifest = _make_manifest(
            primary_character="deleted_role",
            characters={
                "lead": _make_character("Lead", appearance="frontperson"),
                "guest": _make_character("Guest", appearance="feature artist"),
            },
        )
        assert manifest.primary_character == "lead"
        assert manifest.primary_character_id() == "lead"

        blank_primary = _make_manifest(
            primary_character="   ",
            characters={
                "lead": _make_character("Lead", appearance="frontperson"),
                "guest": _make_character("Guest", appearance="feature artist"),
            },
        )
        assert blank_primary.primary_character == "lead"

    @pytest.mark.parametrize(
        "bad_value",
        ["../escape", "/etc/passwd", "bad\x00id", "lead; rm -rf /", 123, ["lead"]],
    )
    def test_invalid_primary_character_rejected(self, bad_value: Any) -> None:
        with pytest.raises(ValidationError, match="primary"):
            Manifest.model_validate(
                {
                    "title": "Security Boundary Track",
                    "duration": 60.0,
                    "fps": 24,
                    "primary_character": bad_value,
                }
            )

    def test_single_character_and_in_memory_mutations_stay_consistent(self) -> None:
        single = _make_manifest(
            character=_make_character("Solo Artist", appearance="acoustic guitarist")
        )
        assert single.primary_character is None
        assert single.primary_character_id() is None
        assert single.model_dump(mode="json")["primary_character"] is None

        # Mutate characters directly in memory and verify serializer heals primary_character.
        single.characters = {
            "z_lead": _make_character("Z Lead", appearance="frontwoman"),
            "a_keys": _make_character("A Keys", appearance="keyboardist"),
        }
        assert single.model_dump(mode="json")["primary_character"] == "z_lead"

        # Emptying characters clears primary_character on serialization.
        single.primary_character = "z_lead"
        single.characters = {}
        assert single.model_dump(mode="json")["primary_character"] is None

    def test_write_bible_sets_and_clears_primary_character(self) -> None:
        analysis = Analysis(
            duration=60.0,
            tempo_bpm=108.0,
            beats=[0.0, 0.55],
            bars=[0.0],
            bar_intensity=[0.7],
            vocal_windows=[],
        )
        manifest = _make_manifest()
        multi_reply = {
            "concept": "Two touring musicians travel across coastal towns.",
            "style": "Warm 35mm live-action cinema with natural grain.",
            "is_realistic_style": True,
            "palette": "warm amber, seafoam teal, weathered slate",
            "dominant_hues": ["amber", "teal", "slate"],
            "lighting": "golden afternoon sun",
            "lighting_polarity": "daylight",
            "camera_physics": "grounded tripod and gentle dolly",
            "visual_motifs": ["coastal pier", "brass compass"],
            "appearance": "woman in her late 20s with curly dark hair and bright jacket",
            "characters": [
                {
                    "id": "bassist",
                    "name": "Touring Bassist",
                    "age": "early 30s",
                    "appearance": "tall man with beard holding an upright bass",
                    "invariants": "leather strap",
                    "wardrobe": [{"id": "tour", "description": "flannel shirt and dark jeans"}],
                },
                {
                    "id": "vocalist",
                    "name": "Lead Vocalist",
                    "age": "late 20s",
                    "appearance": "woman in her late 20s with curly dark hair and bright jacket",
                    "invariants": "brass pendant",
                    "wardrobe": [{"id": "stage", "description": "ochre wool coat and scarf"}],
                },
            ],
            "settings": [
                {
                    "name": "Harbor Pier",
                    "sections": ["Verse 1"],
                    "description": "Sunlit timber pier overlooking calm ocean water.",
                    "is_exterior": True,
                    "lighting": "late afternoon golden sun",
                    "set_dressing": ["coiled mooring rope", "weathered wooden pilings"],
                }
            ],
            "props": [],
            "rules": ["Keep warm natural daylight across exterior shots."],
            "exclusions": ["modern smartphones"],
            "negative_prompt": "blurry, watermark, distorted hands",
        }
        planner._write_bible(
            manifest,
            "[Verse 1]\nSinging out across the harbor tide",
            "Indie folk-rock, 108 BPM, female lead vocal",
            _StubBibleLLM(multi_reply),
            analysis=analysis,
            solo_vocals=True,
        )
        assert manifest.primary_character == "vocalist"
        assert list(manifest.characters)[0] == "vocalist"
        # Survives JSONB/sort_keys reload.
        reloaded = Manifest.model_validate_json(
            json.dumps(manifest.model_dump(mode="json"), sort_keys=True)
        )
        assert reloaded.primary_character == "vocalist"
        assert list(reloaded.characters)[0] == "vocalist"

        # Re-planning with a single character clears stale multi-character state.
        single_reply = {**multi_reply, "characters": [multi_reply["characters"][1]]}
        planner._write_bible(
            manifest,
            "[Verse 1]\nSinging out across the harbor tide",
            "Indie folk-rock, 108 BPM, female lead vocal",
            _StubBibleLLM(single_reply),
            analysis=analysis,
            solo_vocals=True,
        )
        assert manifest.characters == {}
        assert manifest.primary_character is None
        assert manifest.character.name == "Lead Vocalist"

        # Re-planning with VideoStyle.VISUAL also clears stale multi-character state.
        manifest.characters = {"a": _make_character("A", appearance="singer")}
        manifest.primary_character = "a"
        planner._write_bible(
            manifest,
            "",
            "Ambient instrumental",
            _StubBibleLLM({**multi_reply, "characters": []}),
            analysis=analysis,
            video_style=VideoStyle.VISUAL,
        )
        assert manifest.characters == {}
        assert manifest.primary_character is None


# ------------------------------------------------------------------ Stationary lip-sync sanitizer


class TestStationaryLipsyncSanitizer:
    @pytest.mark.parametrize(
        ("text", "must_keep"),
        [
            ("Performer keeps eyes steady as marchers pass in soft focus.", "marchers"),
            ("She sings calmly while walkers cross the distant bridge.", "walkers"),
            ("He stands poised on the runway singing softly.", "runway"),
            ("She nods along the walkway as runners pass behind.", "walkway"),
            ("She nods along the walkway as runners pass behind.", "runners"),
            ("Head nodding in steady marching rhythm while singing.", "marching rhythm"),
            ("Swaying gently to a walking bassline with calm delivery.", "walking bassline"),
            ("Singing quietly beside running water in cool dusk light.", "running water"),
            ("Mist slowly drifts past the frosted glass while she sings.", "drifts"),
            ("A slow drift of smoke rises behind the microphone.", "slow drift of smoke"),
            ("His gaze briefly drifts toward the skylight.", "gaze briefly drifts"),
            ("He runs his fingers gently along the guitar neck while singing.", "runs his fingers"),
            ("Rain runs down the windowpane behind her.", "Rain runs"),
            ("Performer does not walk away; stands grounded singing softly.", "does not walk"),
            ("She sings calmly with no camera pan or tilt.", "no camera pan"),
            ("Singing with steady walking pace? She stands composed.", "walking pace?"),
            ("He sings at a brisk pace while holding the microphone.", "brisk pace"),
        ],
    )
    def test_preserves_non_locomotion_words_ambient_motion_and_negations(
        self, text: str, must_keep: str
    ) -> None:
        assert not prompts.has_camera_or_subject_travel(text)
        result = prompts.constrain_stationary_lipsync_motion(text)
        assert must_keep.lower() in result.lower()
        assert "sways subtly in place ers" not in result.lower()
        assert result.endswith("Steady locked-off camera.")

    @pytest.mark.parametrize(
        ("raw", "expected_present", "forbidden_substrings"),
        [
            (
                "Near-held frame with a slow weighted drift upward. She sings softly.",
                "She sings softly.",
                ["weighted drift", "near-held"],
            ),
            (
                "Nearly held frame with a subtle continuous lateral drift as he raps cleanly.",
                "He raps cleanly.",
                ["lateral drift", "nearly held"],
            ),
            (
                "Held frame with a gentle lifting drift while she holds the high note.",
                "She holds the high note.",
                ["lifting drift", "held frame"],
            ),
            (
                "Slow weighted drift upward as she belts the hook.",
                "She belts the hook.",
                ["weighted drift"],
            ),
            (
                "She sings into the lens. The camera backs away ahead of her.",
                "She sings into the lens.",
                ["backs away", "camera backs"],
            ),
            (
                "He sings steadily while the camera retreats down the aisle.",
                "He sings steadily.",
                ["retreats", "aisle"],
            ),
            (
                "He walks forward down the narrow corridor singing softly.",
                "He sways subtly in place, singing softly.",
                ["walks forward", "narrow corridor"],
            ),
            (
                "She is striding briskly across the bright stage.",
                "She is swaying subtly in place.",
                ["striding", "bright stage"],
            ),
            (
                "He backs away from the lens while singing calmly.",
                "He sways subtly in place while singing calmly.",
                ["backs away", "from the lens"],
            ),
            (
                "Through the mist she walks forward singing.",
                "Through the mist she sways subtly in place, singing.",
                ["walks forward"],
            ),
            (
                "He paces back and forth across the hallway while singing.",
                "He sways subtly in place while singing.",
                ["back and forth", "hallway"],
            ),
            (
                "Pacing the stage energetically while delivering the verse.",
                "Swaying subtly in place energetically while delivering the verse.",
                ["pacing", "the stage"],
            ),
            (
                "He strides forward through the doorway.",
                "He sways subtly in place.",
                ["strides", "doorway"],
            ),
            (
                "Striding down the avenue, she belts the refrain.",
                "Swaying subtly in place, she belts the refrain.",
                ["striding", "avenue"],
            ),
        ],
    )
    def test_strips_camera_travel_multi_modifier_drifts_and_locomotion(
        self,
        raw: str,
        expected_present: str,
        forbidden_substrings: list[str],
    ) -> None:
        assert prompts.has_camera_or_subject_travel(raw)
        constrained = prompts.constrain_stationary_lipsync_motion(raw)
        assert expected_present in constrained
        for banned in forbidden_substrings:
            assert banned.lower() not in constrained.lower()
        assert constrained.endswith("Steady locked-off camera.")
        assert not prompts.has_camera_or_subject_travel(constrained)

    def test_idempotent_and_handles_boundary_whitespace(self) -> None:
        once = prompts.constrain_stationary_lipsync_motion("He walks   ")
        assert once == "He sways subtly in place. Steady locked-off camera."
        twice = prompts.constrain_stationary_lipsync_motion(once)
        assert twice == once
        assert twice.count("Steady locked-off camera.") == 1

        only_camera = prompts.constrain_stationary_lipsync_motion(
            "The camera backs away down the street."
        )
        assert only_camera == "Performer sings naturally toward lens. Steady locked-off camera."


# ------------------------------------------------------------------ Prompts, plates, and schema


class TestPromptAndSchemaInvariants:
    def test_bible_system_compact_and_preserves_prop_cap_placeholder(self) -> None:
        word_count = len(prompts.BIBLE_SYSTEM.split())
        assert word_count < 600
        assert "up to 3 concrete, physically grounded hero props" in prompts.BIBLE_SYSTEM
        assert "ONE fixed time of day" in prompts.BIBLE_SYSTEM
        assert "ONE camera vantage" in prompts.BIBLE_SYSTEM
        assert "ONE locked apparent" in prompts.BIBLE_SYSTEM
        assert "lead vocalist FIRST" in prompts.BIBLE_SYSTEM

        no_props = prompts.bible_system_prompt(prompts.BIBLE_SYSTEM, max_props=0)
        assert "0 recurring hero objects" in no_props
        two_props = prompts.bible_system_prompt(prompts.BIBLE_SYSTEM, max_props=2)
        assert "up to 2 concrete, physically grounded hero props" in two_props

    def test_shots_system_framing_variation_and_setting_match(self) -> None:
        assert "varying framing scale across" in prompts.SHOTS_SYSTEM
        assert "Match each shot's setting" in prompts.SHOTS_SYSTEM

    def test_plate_prompt_vantage_driven_by_is_exterior(self) -> None:
        bible = VisualBible(
            style="35mm live-action cinema",
            palette="warm ochre and deep teal",
            lighting="crisp daylight",
            settings=[
                SetDesign(
                    name="Coastal Boulevard",
                    description="Wide avenue with parked transit coaches along the curb.",
                    is_exterior=True,
                    lighting="bright midday sun",
                ),
                SetDesign(
                    name="Recording Booth",
                    description="Wood-paneled studio room with acoustic baffling.",
                    is_exterior=False,
                    lighting="warm tungsten overhead",
                ),
                SetDesign(
                    name="Stone Courtyard",
                    description="Quiet paved terrace surrounded by archways.",
                    is_exterior=None,
                    lighting="overcast afternoon",
                ),
            ],
        )
        manifest = _make_manifest(visual_bible=bible)

        ext_prompt = prompts.plate_prompt(manifest, "Coastal Boulevard")
        assert "Exterior real-world camera vantage" in ext_prompt
        assert "complete enclosed vehicle hulls" in ext_prompt

        int_prompt = prompts.plate_prompt(manifest, "Recording Booth")
        assert (
            "Interior real-world camera vantage enclosed by solid walls and ceiling." in int_prompt
        )

        ambig_prompt = prompts.plate_prompt(manifest, "Stone Courtyard")
        assert "Single real-world camera vantage with intact architecture" in ambig_prompt

    def test_negative_prompts_and_panel_descriptions_enforce_invariants(self) -> None:
        for term in ("cutaway view", "cross-section", "dollhouse cutaway", "gutted vehicle"):
            assert term in prompts.PLATE_NEGATIVE
        assert "cropped feet in full-body panels" in prompts.SHEET_NEGATIVE
        for layout in ("grid", "columns", "row"):
            desc = prompts._PANEL_DESCRIPTIONS[layout].lower()
            assert "head-to-toe" in desc
            assert "footwear visible" in desc

    def test_llm_reply_and_manifest_schemas_carry_tight_descriptions(self) -> None:
        manifest_schema = Manifest.model_json_schema()
        assert "primary_character" in manifest_schema["properties"]
        assert "single locked apparent age" in Character.model_fields["age"].description.lower()
        assert "single-vantage" in SetDesign.model_fields["description"].description.lower()
        assert "one fixed time of day" in SetDesign.model_fields["lighting"].description.lower()
        assert "affirmative" in PropDesign.model_fields["description"].description.lower()

        char_reply_schema = planner.CharacterReply.model_json_schema()
        assert "description" in char_reply_schema["properties"]["age"]
        assert "description" in char_reply_schema["properties"]["name"]
        set_reply_schema = planner.SetReply.model_json_schema()
        assert "description" in set_reply_schema["properties"]["lighting"]
        assert "description" in set_reply_schema["properties"]["set_dressing"]
        prop_reply_schema = planner.PropReply.model_json_schema()
        assert "description" in prop_reply_schema["properties"]["description"]
