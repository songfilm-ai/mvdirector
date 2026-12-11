# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Motion prompts resolve one intent per shot, and no clause combination may contradict it.

The combinatorial sweep enumerates every shot shape the composer branches on and checks both the
clauses' self-declared assertions and plain-text invariants on the final prompt, so new clauses
cannot silently reintroduce contradictions such as "hard cuts" next to "locked single take".
"""

from __future__ import annotations

import itertools

import pytest

from mvdirector.config import VideoConfig
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    SubCutBlock,
    VideoRole,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.prompt_intent import (
    Axis,
    CameraMotion,
    Clause,
    CutMode,
    MotionIntent,
    MouthState,
    find_clause_conflicts,
)

_STATIC = "Locked-off static camera as rain streaks past the window and light flickers."
_MOVING = "Slow push-in as rain streaks past the window and light flickers."
_NEUTRAL = "Rain streaks past the window and light flickers across the wet glass."

_CUTS = [
    SubCutBlock(start_offset=0.0, end_offset=4.0, prompt="wide street reveal"),
    SubCutBlock(start_offset=4.0, end_offset=8.0, prompt="neon puddle reflection"),
]


def _manifest(shot: Shot) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style="cinematic 35mm photography with warm practical lighting",
            settings=[SetDesign(name="alley", description="rain-slicked brick alley at twilight")],
        ),
        characters={
            "lead": Character(name="Alex", appearance="tall musician in a denim jacket"),
            "friend": Character(name="Sam", appearance="drummer in a black hoodie"),
        },
        shots=[shot],
    )


def _shot(
    *,
    shot_type: ShotType,
    motion: str,
    duration: float,
    allow_cuts: bool = False,
    internal_cuts: bool = False,
    lock_mouth: bool = False,
    listener: bool = False,
    video_role: VideoRole | None = None,
) -> Shot:
    performer = shot_type is not ShotType.BROLL
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=duration,
        type=shot_type,
        framing=Framing.MEDIUM,
        setting="alley",
        character="lead" if performer else None,
        characters=["friend"] if (performer and listener) else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        still_prompt="Medium shot in a rain-slicked brick alley under sodium streetlights.",
        motion_prompt=motion,
        allow_cuts=allow_cuts,
        internal_cuts=list(_CUTS) if internal_cuts else [],
        lock_mouth=lock_mouth,
        video_role=video_role,
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=duration, head_handle=0.0),
        num_frames=max(25, int(round(duration * 24))),
    )


_CUT_PHRASES = ("Hard cuts between distinct camera angles", "[cut]")
_SINGLE_TAKE_PHRASES = (
    "Single continuous shot, no cuts.",
    "locked identically to the opening frame",
    "continuous camera drift",
    "Single unbroken physical arc",
    "one single smooth, continuous movement",
)
_LOCKED = "locked identically to the opening frame"
_DRIFT = "continuous camera drift"
_SINGING = "sings with clear, natural mouth movement"
_CLOSED_MOUTH = ("mouth relaxed and closed throughout", "mouths relaxed and closed throughout")


def _text_contradictions(prompt: str, *, previz: bool) -> list[str]:
    """Plain-text invariants, independent of the clauses' self-declared assertions."""
    problems: list[str] = []
    has_cuts = any(p in prompt for p in _CUT_PHRASES)
    if has_cuts:
        problems += [f"cuts + '{p}'" for p in _SINGLE_TAKE_PHRASES if p in prompt]
    if _LOCKED in prompt and _DRIFT in prompt:
        problems.append("locked camera + drift")
    if previz and _DRIFT in prompt:
        problems.append("previz owns camera + injected drift")
    if _SINGING in prompt and any(p in prompt for p in _CLOSED_MOUTH):
        problems.append("singing + mouth closed")
    if prompt.count("framing throughout.") > 1:
        problems.append("multiple framing locks")
    return problems


def test_combinatorial_motion_prompts_never_contradict() -> None:
    failures: list[str] = []
    cases = 0
    for (
        shot_type,
        motion,
        duration,
        allow_cuts,
        internal_cuts,
        supports_cuts,
        lock_mouth,
        previz,
        single_take,
        listener,
        video_role,
    ) in itertools.product(
        (ShotType.LIPSYNC, ShotType.PERFORMANCE, ShotType.BROLL),
        (_STATIC, _MOVING, _NEUTRAL),
        (1.2, 3.0, 8.0),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (None, VideoRole.DANCE_SEQUENCE),
    ):
        shot = _shot(
            shot_type=shot_type,
            motion=motion,
            duration=duration,
            allow_cuts=allow_cuts,
            internal_cuts=internal_cuts,
            lock_mouth=lock_mouth,
            listener=listener,
            video_role=video_role,
        )
        manifest = _manifest(shot)
        kwargs = {
            "video_config": VideoConfig(motion_single_take=single_take),
            "previz_attached": previz,
            "supports_internal_cuts": supports_cuts,
        }
        intent, clauses = prompts.compose_motion_clauses(manifest, shot, **kwargs)
        prompt = prompts.compose_motion_prompt(manifest, shot, **kwargs)
        cases += 1
        problems = [c.describe() for c in find_clause_conflicts(intent, clauses)]
        problems += _text_contradictions(prompt, previz=previz)
        if problems:
            label = (
                f"{shot_type.value} motion={motion[:12]!r} dur={duration} allow_cuts={allow_cuts} "
                f"internal={internal_cuts} supports={supports_cuts} lock_mouth={lock_mouth} "
                f"previz={previz} single_take={single_take} listener={listener} role={video_role}"
            )
            failures.append(f"{label}: {problems}")
    assert cases > 0
    assert not failures, f"{len(failures)}/{cases} contradictory prompts, e.g.:\n" + "\n".join(
        failures[:10]
    )


@pytest.mark.parametrize("motion", [_STATIC, _NEUTRAL])
def test_internal_cuts_without_allow_cuts_drop_single_take_camera_clauses(motion: str) -> None:
    """Regression: active internal cuts used to coexist with locked/drift single-take clauses."""
    shot = _shot(shot_type=ShotType.BROLL, motion=motion, duration=8.0, internal_cuts=True)
    prompt = prompts.compose_motion_prompt(_manifest(shot), shot, supports_internal_cuts=True)
    assert "[cut]" in prompt
    assert _LOCKED not in prompt
    assert _DRIFT not in prompt


@pytest.mark.parametrize(
    ("motion", "shot_type", "previz", "expected"),
    [
        (_STATIC, ShotType.BROLL, False, CameraMotion.LOCKED),
        (_MOVING, ShotType.BROLL, False, CameraMotion.MOVING),
        (_NEUTRAL, ShotType.BROLL, False, CameraMotion.DRIFT),
        (_NEUTRAL, ShotType.BROLL, True, CameraMotion.PREVIZ),
        (_STATIC, ShotType.BROLL, True, CameraMotion.LOCKED),
        (_NEUTRAL, ShotType.PERFORMANCE, False, CameraMotion.UNSPECIFIED),
    ],
)
def test_camera_precedence(
    motion: str, shot_type: ShotType, previz: bool, expected: CameraMotion
) -> None:
    shot = _shot(shot_type=shot_type, motion=motion, duration=4.0)
    intent = prompts.resolve_motion_intent(_manifest(shot), shot, previz_attached=previz)
    assert intent.camera is expected


def test_cuts_take_precedence_over_prose_camera() -> None:
    shot = _shot(shot_type=ShotType.BROLL, motion=_STATIC, duration=8.0, allow_cuts=True)
    intent = prompts.resolve_motion_intent(_manifest(shot), shot)
    assert intent.cut_mode is CutMode.CUTS
    assert intent.camera is CameraMotion.CUTS


def test_mouth_resolution() -> None:
    lipsync = _shot(shot_type=ShotType.LIPSYNC, motion=_NEUTRAL, duration=4.0, lock_mouth=True)
    closed = _shot(shot_type=ShotType.PERFORMANCE, motion=_NEUTRAL, duration=4.0, lock_mouth=True)
    broll = _shot(shot_type=ShotType.BROLL, motion=_NEUTRAL, duration=4.0, lock_mouth=True)
    assert prompts.resolve_motion_intent(_manifest(lipsync), lipsync).mouth is MouthState.SINGING
    assert prompts.resolve_motion_intent(_manifest(closed), closed).mouth is MouthState.CLOSED
    assert prompts.resolve_motion_intent(_manifest(broll), broll).mouth is MouthState.FREE


def test_find_clause_conflicts_reports_mismatched_assertions() -> None:
    intent = MotionIntent(
        cut_mode=CutMode.CUTS,
        camera=CameraMotion.CUTS,
        mouth=MouthState.FREE,
        framing=Framing.MEDIUM,
    )
    clauses = [
        Clause("Hard cuts.", {Axis.CUT_MODE: CutMode.CUTS}, source="hard_cuts"),
        Clause(
            "Locked camera.",
            {Axis.CAMERA: CameraMotion.LOCKED, Axis.CUT_MODE: CutMode.SINGLE_TAKE},
            source="locked_camera",
        ),
    ]
    conflicts = find_clause_conflicts(intent, clauses)
    assert {(c.axis, c.clause.source) for c in conflicts} == {
        (Axis.CAMERA, "locked_camera"),
        (Axis.CUT_MODE, "locked_camera"),
    }
    assert "locked_camera" in conflicts[0].describe()
