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
