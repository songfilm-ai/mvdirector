# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Faceless performer-free PERFORMANCE shots become b-roll; marching/hip-instrument CUs widen."""

from __future__ import annotations

import pytest

from mvdirector.models import (
    AudioSlice,
    FaceVisibilityMode,
    Framing,
    Shot,
    ShotType,
    update_shot_spec,
)
from mvdirector.planning.planner import (
    detect_framing_contradictions,
    reconcile_empty_performance_shot,
    reconcile_shot_framing_from_prompt,
)


def _shot(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    still: str = "",
    motion: str = "",
    face: FaceVisibilityMode | None = None,
) -> Shot:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        num_frames=73,
        type=shot_type,
        framing=framing,
        setting="Stage",
        character="lead",
        characters=["lead"],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        wardrobe="main",
        lyrics="hold on",
        lock_mouth=shot_type is ShotType.PERFORMANCE,
        still_prompt=still,
        motion_prompt=motion,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=3.0, head_handle=0.0
        ),
    )
    if face is not None:
        update_shot_spec(shot, face_visibility=face)
    return shot


EMPTY_STILL = "Rain streaks down a fogged window above an abandoned neon-lit street at night."


def test_faceless_performance_without_performer_becomes_uninhabited_broll() -> None:
    shot = _shot(still=EMPTY_STILL, motion="Rain drips slowly.", face=FaceVisibilityMode.NONE)
    assert reconcile_empty_performance_shot(shot)
    assert shot.type is ShotType.BROLL
    assert shot.character is None and shot.characters == [] and shot.singers == []
    assert shot.wardrobe is None and shot.character_wardrobes == {}
    assert shot.lock_mouth is False
    assert shot.spec is not None and shot.spec.face_visibility is FaceVisibilityMode.NONE


@pytest.mark.parametrize(
    ("still", "motion"),
    [
        ("The singer stands at the fogged window above the street.", "Rain drips."),
        (EMPTY_STILL, "A figure steps into the doorway."),
        ("Dancers sway behind the fogged window above the street at night.", ""),
    ],
)
def test_performance_naming_a_performer_is_kept(still: str, motion: str) -> None:
    shot = _shot(still=still, motion=motion, face=FaceVisibilityMode.NONE)
    assert not reconcile_empty_performance_shot(shot)
    assert shot.type is ShotType.PERFORMANCE


def test_performance_with_visible_face_or_user_lock_is_kept() -> None:
    frontal = _shot(still=EMPTY_STILL, face=FaceVisibilityMode.FRONTAL)
    assert not reconcile_empty_performance_shot(frontal)
    locked = _shot(still=EMPTY_STILL, face=FaceVisibilityMode.NONE)
    locked.user_locked_type = True
    assert not reconcile_empty_performance_shot(locked)
    assert locked.type is ShotType.PERFORMANCE


@pytest.mark.parametrize(
    "still",
    [
        "The drummer marches down the parade route, sticks flying.",
        "She strums the guitar slung low at her hip under the stage lights.",
        "He is beating the bass drum strapped across his waist.",
        "The band parades through the plaza in formation.",
    ],
)
def test_performance_closeup_with_body_level_action_widens_to_medium(still: str) -> None:
    shot = _shot(framing=Framing.CLOSE_UP, still=still)
    assert "closeup_spatial_locomotion" in detect_framing_contradictions(shot)
    assert reconcile_shot_framing_from_prompt(shot) is Framing.MEDIUM


def test_lipsync_closeup_with_hip_instrument_widens_within_lipsync_widest() -> None:
    shot = _shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still="She sings while strumming the guitar slung at her hip.",
    )
    out = reconcile_shot_framing_from_prompt(shot, lipsync_widest=Framing.MEDIUM_CLOSE)
    assert out is Framing.MEDIUM_CLOSE


@pytest.mark.parametrize(
    "still",
    [
        "Close-up of the drummer's face as the band marches behind him.",
        "She sings softly, eyes closed, the marching band music swelling.",
        "He stands still, not marching, gaze fixed on the lens.",
    ],
)
def test_explicit_closeups_and_non_action_mentions_stay_tight(still: str) -> None:
    shot = _shot(framing=Framing.CLOSE_UP, still=still)
    assert reconcile_shot_framing_from_prompt(shot) is Framing.CLOSE_UP
