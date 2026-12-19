# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Skin-realism wording follows each character's age band instead of aging everyone."""

from __future__ import annotations

import pytest

from mvdirector.models import (
    Character,
)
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
