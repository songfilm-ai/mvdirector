# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stationary lip-sync noun phrases survive locomotion scrubbing; speech verbs are vocal leaks."""

from __future__ import annotations

import pytest

from mvdirector.planning.prompt_lint import (
    find_closed_mouth_vocal_leak,
    scrub_closed_mouth_vocal_leaks,
)
from mvdirector.planning.prompts import (
    constrain_stationary_lipsync_motion,
    has_camera_or_subject_travel,
)


@pytest.mark.parametrize(
    "text",
    [
        "He grips the running board of the truck and sings.",
        "She sings beside a walking stick propped on the wall.",
        "He leans on a strolling cane and sings.",
        "She sings while rain streaks across a pacing clock face.",
        "He sings, perched on the crane above the crowd.",
    ],
)
def test_noun_phrase_travel_words_are_kept_verbatim(text: str) -> None:
    assert not has_camera_or_subject_travel(text)
    assert constrain_stationary_lipsync_motion(text).startswith(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("She walks toward the lens singing.", "She sways subtly in place, singing."),
        ("He strides forward and sings.", "He sways subtly in place and sings."),
        ("She breaks into a run, singing.", "She breaks into a gentle sway in place, singing."),
        ("She is running in place, singing.", "She is swaying subtly in place, singing."),
        ("He sings while marching in place.", "He sings while swaying subtly in place."),
    ],
)
def test_subject_locomotion_is_replaced_grammatically(text: str, expected: str) -> None:
    assert constrain_stationary_lipsync_motion(text).startswith(expected)


@pytest.mark.parametrize(
    "text",
    [
        "Slow dolly toward her as she sings.",
        "The camera trucks left as she sings.",
        "A slow push-in on her face. She sings.",
    ],
)
def test_camera_moves_are_still_stripped(text: str) -> None:
    assert has_camera_or_subject_travel(text)
    out = constrain_stationary_lipsync_motion(text)
    assert "dolly" not in out and "trucks" not in out and "push-in" not in out


@pytest.mark.parametrize(
    "text",
    [
        "She whispers softly to the camera, eyes half closed.",
        "He speaks the opening line into the mic.",
        "She is talking to her friend at the bar.",
        "He murmurs a prayer, head bowed.",
        "She utters a few words toward the lens.",
        "She whispers to him.",
    ],
)
def test_speech_verbs_are_closed_mouth_leaks(text: str) -> None:
    m = find_closed_mouth_vocal_leak(text)
    assert m is not None
    assert m.group(0).split()[0].lower() not in scrub_closed_mouth_vocal_leaks(text).lower()


@pytest.mark.parametrize(
    "text",
    [
        "The wind whispers through the pines as she stands still.",
        "Her eyes speak volumes as she holds the gaze.",
        "The room speaks of old money.",
        "Silk curtains whisper in the breeze.",
        "The radio talks quietly in the background.",
        "She stands silent, never speaking.",
        "He does not speak, jaw set.",
        "She stops talking and stares.",
        "Speakers hum behind her.",
    ],
)
def test_figurative_ambient_and_negated_speech_is_not_a_leak(text: str) -> None:
    assert find_closed_mouth_vocal_leak(text) is None
    assert scrub_closed_mouth_vocal_leaks(text) == text
