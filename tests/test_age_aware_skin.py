# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Skin-realism wording follows each character's age band instead of aging everyone."""

from __future__ import annotations

import pytest

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.age import AgeBand, age_band_from_text, character_age_band
from mvdirector.planning.planner import BibleReply, CharacterReply

_AGING_TOKENS = ("maximum pore detail", "individually visible pores", "uneven tone", "No smoothing")


@pytest.mark.parametrize(
    ("text", "band"),
    [
        ("19", AgeBand.YOUTH),
        ("early 20s", AgeBand.YOUTH),
        ("A 19-year-old woman with soft cheeks", AgeBand.YOUTH),
        ("An 18-19 year old student", AgeBand.YOUTH),
        ("teenage boy with a lanky build", AgeBand.YOUTH),
        ("late 20s", AgeBand.ADULT),
        ("in his mid-thirties", AgeBand.ADULT),
        ("32 years old", AgeBand.ADULT),
        ("a woman in her 40s", AgeBand.MATURE),
        ("middle-aged man with a grey beard", AgeBand.MATURE),
        ("tall, dark curly hair, brown eyes", AgeBand.UNKNOWN),
        ("18-19", AgeBand.YOUTH),
        ("aged 52, silver stubble", AgeBand.MATURE),
        ("young woman with freckles", AgeBand.YOUTH),
        # Regressions: durations, trailing numbers, and "anti-aging" are not ages.
        ("a voice honed over a career spanning 30 years", AgeBand.UNKNOWN),
        ("slim build, shoe size 38", AgeBand.UNKNOWN),
        ("glowing anti-aging serum look avoided", AgeBand.UNKNOWN),
        ("", AgeBand.UNKNOWN),
    ],
)
def test_age_band_from_text(text: str, band: AgeBand) -> None:
    assert age_band_from_text(text) is band


def test_explicit_age_overrides_appearance_cues() -> None:
    character = Character(age="19", appearance="weathered look, middle-aged posture")
    assert character_age_band(character) is AgeBand.YOUTH
    assert character_age_band(Character(appearance="a 45-year-old singer")) is AgeBand.MATURE
    assert character_age_band(None) is AgeBand.UNKNOWN


def _manifest(character: Character, *, style: str = "cinematic 35mm photography") -> Manifest:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        setting="studio",
        character="lead",
        singers=["lead"],
        still_prompt="Close-up of Mia singing, smooth radiant skin catching warm light.",
        motion_prompt="Mia sings with gentle head movement.",
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
    )
    return Manifest(
        title="Song",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style=style, settings=[SetDesign(name="studio", description="warm studio")]
        ),
        characters={"lead": character},
        shots=[shot],
    )


def _character(age: str, appearance: str = "long dark hair, brown eyes") -> Character:
    return Character(
        name="Mia",
        age=age,
        appearance=appearance,
        wardrobe=[WardrobeState(id="w1", description="denim jacket, black jeans, white sneakers")],
    )


@pytest.mark.parametrize("layout", ["grid", "columns"])
def test_youth_reference_sheet_drops_aging_skin_tokens(layout: str) -> None:
    manifest = _manifest(_character("19"))
    for prompt in (
        prompts.sheet_prompt(manifest, layout, character_id="lead"),
        prompts.state_sheet_prompt(manifest, "w1", layout, character_id="lead"),
        prompts.seed_sheet_prompt(manifest, layout, character_id="lead", include_grid_back=True),
    ):
        assert not any(token in prompt for token in _AGING_TOKENS), prompt
        assert "youthful age" in prompt


def test_mature_reference_sheet_keeps_detailed_texture() -> None:
    prompt = prompts.sheet_prompt(_manifest(_character("mid 40s")), "grid", character_id="lead")
    assert "maximum pore detail" in prompt
    assert "individually visible pores" in prompt


def test_unknown_age_sheet_is_age_neutral() -> None:
    prompt = prompts.sheet_prompt(_manifest(_character("")), "grid", character_id="lead")
    assert not any(token in prompt for token in _AGING_TOKENS)
    assert "true to the person's described age" in prompt


def test_youth_shot_prompts_map_glossy_skin_to_fresh_wording() -> None:
    youth = _manifest(_character("19"))
    adult = _manifest(_character("mid 40s"))
    still_youth = prompts.compose_still_prompt(youth, youth.shots[0])
    still_adult = prompts.compose_still_prompt(adult, adult.shots[0])
    assert "fresh clear natural skin" in still_youth
    assert "matte" not in still_youth.lower()
    assert "matte natural skin" in still_adult


def test_stylized_styles_are_untouched() -> None:
    text = "smooth radiant skin"
    assert prompts.sanitize_plastic_skin_words(text, style="anime cel-shaded", youthful=True) == (
        text
    )


def test_planner_replies_carry_age_into_characters() -> None:
    reply = CharacterReply.model_validate(
        {"id": "lead", "name": "Mia", "age": 19, "appearance": "long dark hair"}
    )
    assert reply.age == "19"
    bible = BibleReply.model_validate(
        {
            "age": None,
            "style": "s",
            "palette": "p",
            "lighting": "l",
            "negative_prompt": "",
            "settings": [],
        }
    )
    assert bible.age == ""


def test_bible_prompt_asks_for_age_and_rewrite_example_is_age_neutral() -> None:
    assert "- age: the apparent age" in prompts.BIBLE_SYSTEM
    assert "visible pores" not in prompts.REWRITE_CLEAN_SLATE_SYSTEM
