# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A smile the shot asks for is never penalized by the somber vocal-mood expression gate."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    SectionBeat,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.resolver import _resolve_somber_vocal_mood
from mvdirector.qc.vision import VisionJudge

GATE = "Expression register"


def _shot(*, still: str, motion: str, smile_intended: bool | None = None) -> Shot:
    spec_kwargs: dict[str, Any] = {
        "framing": Framing.MEDIUM_CLOSE,
        "face_visibility": FaceVisibilityMode.FRONTAL,
        "mouth_state": MouthStateMode.SINGING,
        "still_scene": still,
        "motion_action": motion,
    }
    if smile_intended is not None:
        spec_kwargs["smile_intended"] = smile_intended
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Verse 1",
        setting="Studio",
        lyrics="Hold the silence until morning comes",
        still_prompt=still,
        motion_prompt=motion,
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        spec=ShotSpec(**spec_kwargs),
    )


def _manifest(shot: Shot) -> Manifest:
    return Manifest(
        title="Somber smile",
        duration=16.0,
        fps=24,
        character=Character(
            name="Aria",
            appearance="Adult vocalist with dark hair",
            wardrobe=[WardrobeState(id="base", description="Charcoal wool coat")],
        ),
        visual_bible=VisualBible(
            style="35mm cinematic realism",
            interpretation=SongInterpretation(
                tone="Somber, reflective",
                section_beats=[SectionBeat(section="Verse 1", emotion="Somber grief")],
            ),
            settings=[SetDesign(name="Studio", description="Dim brick rehearsal room")],
        ),
        shots=[shot],
    )


@pytest.mark.parametrize(
    ("still", "motion"),
    [
        ("Aria stands by the brick wall, a faint smile on her lips.", "Aria sings softly."),
        ("Aria stands by the brick wall.", "Aria sings, smiling through tears."),
        ("Aria grins at the lens by the brick wall.", "Aria sings."),
    ],
)
def test_prompted_smile_disables_somber_gate(still: str, motion: str) -> None:
    shot = _shot(still=still, motion=motion)
    manifest = _manifest(shot)
    assert shot.spec is not None
    assert not _resolve_somber_vocal_mood(manifest, shot, shot.spec)
    assert not prompts.is_somber_vocal_mood(manifest, shot)
    for kind in (AssetKind.STILL, AssetKind.VIDEO):
        assert GATE not in VisionJudge.specification(shot, manifest, kind=kind)


def test_smile_intended_flag_disables_somber_gate() -> None:
    shot = _shot(still="Aria by the brick wall.", motion="Aria sings.", smile_intended=True)
    manifest = _manifest(shot)
    assert GATE not in VisionJudge.specification(shot, manifest, kind=AssetKind.STILL)


@pytest.mark.parametrize(
    "still",
    [
        "Aria stands by the brick wall, jaw set.",
        "Aria stands by the brick wall, no smile, eyes down.",
        "Aria stands by the brick wall without a toothy grin.",
    ],
)
def test_somber_gate_still_applies_without_a_requested_smile(still: str) -> None:
    shot = _shot(still=still, motion="Aria sings earnestly.")
    manifest = _manifest(shot)
    assert shot.spec is not None
    assert _resolve_somber_vocal_mood(manifest, shot, shot.spec)
    assert GATE in VisionJudge.specification(shot, manifest, kind=AssetKind.STILL)


@pytest.mark.parametrize(
    "still",
    [
        "Aria fights back a smile by the brick wall.",
        "Aria tries not to smile, the smile fades.",
    ],
)
def test_typed_smile_intended_false_beats_prose_that_mentions_a_smile(still: str) -> None:
    # The planner's typed fact decides; prose only mentions a smile it does not want.
    shot = _shot(still=still, motion="Aria sings earnestly.", smile_intended=False)
    manifest = _manifest(shot)
    assert shot.spec is not None
    assert _resolve_somber_vocal_mood(manifest, shot, shot.spec)
    assert not prompts.shot_requests_smile(shot)
    for kind in (AssetKind.STILL, AssetKind.VIDEO):
        assert GATE in VisionJudge.specification(shot, manifest, kind=kind)
