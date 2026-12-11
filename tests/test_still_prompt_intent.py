# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Still prompts resolve one intent per shot, and no clause combination may contradict it."""

from __future__ import annotations

import itertools

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.prompt_intent import FaceVisibility, find_clause_conflicts

_PROSE = {
    "plain": "Alex leans on a brick wall in the rain-slicked alley, sodium light on wet brick.",
    "silhouette": "Alex stands in silhouette against the bright alley mouth, backlit by fog.",
    "rear": "Rear view from behind Alex walking away down the alley toward the light.",
    "distant": "Wide shot of the empty alley, a distant tiny figure far down at the end of it.",
    "hands": "Close-up of Alex's hands gripping a microphone stand, knuckles wet with rain.",
    "tight": "Extreme close-up of Alex's face, rain on the eyelashes.",
}

_REAL_STYLE = "cinematic 35mm photography with warm practical lighting"
_STYLIZED_STYLE = "stop-motion puppet animation with felt textures and oversized heads"


def _manifest(shot: Shot, *, style: str) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style=style,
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
    framing: Framing,
    prose: str,
    video_role: VideoRole | None = None,
    camera_angle: str = "",
    listener: bool = False,
) -> Shot:
    performer = shot_type is not ShotType.BROLL
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=framing,
        setting="alley",
        camera_angle=camera_angle,
        character="lead" if performer else None,
        characters=["friend"] if (performer and listener) else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        still_prompt=prose,
        motion_prompt="Rain falls as light flickers.",
        video_role=video_role,
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
    )


_FACE_SHOWN = ("Face clearly visible", "faces clearly visible")
_FACE_HIDDEN = (
    "face out of view",
    "deeply shadowed on the front",
    "no tiny frontal face",
)
# Composer-owned framing phrases (never present in the planner prose above) -> framing scale.
_FRAMING_PHRASES = {
    "Tight close-up portrait": "close_up",
    "Close-up portrait with comfortable headroom": "close_up",
    "tight head-and-shoulders close-up": "close_up",
    "Chest-up medium close-up shot": "medium_close",
    "chest-up medium close-up, candid": "medium_close",
    "waist-up or knee-up medium framing": "medium_waist",
    "True wide environmental framing": "wide",
}


def _text_contradictions(prompt: str) -> list[str]:
    problems: list[str] = []
    if any(p in prompt for p in _FACE_SHOWN):
        problems += [f"face shown + '{p}'" for p in _FACE_HIDDEN if p in prompt]
    if "close-up facial features" in prompt and any(p in prompt for p in _FACE_HIDDEN):
        problems.append("face reference as close-up features + face hidden")
    if "feet clearly visible" in prompt and any(
        p in prompt for p in ("waist-up", "head-and-shoulders", "Chest-up", "chest-up")
    ):
        problems.append("full-body feet visible + cropped framing")
    scales = {scale for phrase, scale in _FRAMING_PHRASES.items() if phrase in prompt}
    if len(scales) > 1:
        problems.append(f"multiple framing scales {sorted(scales)}")
    return problems


def test_combinatorial_still_prompts_never_contradict() -> None:
    failures: list[str] = []
    cases = 0
    for (
        shot_type,
        framing,
        prose_key,
        video_role,
        style,
        camera_angle,
        refs,
        notation,
        listener,
    ) in itertools.product(
        (ShotType.LIPSYNC, ShotType.PERFORMANCE, ShotType.BROLL),
        tuple(Framing),
        tuple(_PROSE),
        (None, VideoRole.DANCE_SEQUENCE),
        (_REAL_STYLE, _STYLIZED_STYLE),
        ("", "high oblique"),
        (None, ["reference_image", "reference_face", "set_image"]),
        ("prose", "tags"),
        (False, True),
    ):
        shot = _shot(
            shot_type=shot_type,
            framing=framing,
            prose=_PROSE[prose_key],
            video_role=video_role,
            camera_angle=camera_angle,
            listener=listener,
        )
        manifest = _manifest(shot, style=style)
        kwargs = {"reference_notation": notation, "bound_references": refs}
        intent, clauses = prompts.compose_still_clauses(manifest, shot, **kwargs)
        prompt = prompts.compose_still_prompt(manifest, shot, **kwargs)
        cases += 1
        problems = [c.describe() for c in find_clause_conflicts(intent, clauses)]
        problems += _text_contradictions(prompt)
        if problems:
            failures.append(
                f"{shot_type.value} {framing.value} prose={prose_key} role={video_role} "
                f"stylized={style is _STYLIZED_STYLE} angle={camera_angle!r} refs={bool(refs)} "
                f"notation={notation} listener={listener}: {problems}"
            )
    assert cases > 0
    assert not failures, f"{len(failures)}/{cases} contradictory prompts, e.g.:\n" + "\n".join(
        failures[:10]
    )


def test_lipsync_silhouette_hides_face_and_cues_mouth_outline() -> None:
    shot = _shot(shot_type=ShotType.LIPSYNC, framing=Framing.MEDIUM, prose=_PROSE["silhouette"])
    manifest = _manifest(shot, style=_REAL_STYLE)
    intent = prompts.resolve_still_intent(manifest, shot)
    assert intent.face is FaceVisibility.HIDDEN
    assert intent.silhouette is True
    prompt = prompts.compose_still_prompt(manifest, shot)
    assert "Silhouette lighting:" in prompt
    assert "Face clearly visible" not in prompt
    assert "jaw and lips readable in the backlit silhouette outline" in prompt


def test_rear_view_lipsync_keeps_face_shown() -> None:
    shot = _shot(shot_type=ShotType.LIPSYNC, framing=Framing.MEDIUM, prose=_PROSE["rear"])
    manifest = _manifest(shot, style=_REAL_STYLE)
    assert prompts.resolve_still_intent(manifest, shot).face is FaceVisibility.SHOWN
    prompt = prompts.compose_still_prompt(manifest, shot)
    assert "Face clearly visible" in prompt
    assert "face out of view" not in prompt


def test_distant_lipsync_keeps_small_placement_without_hiding_face() -> None:
    shot = _shot(shot_type=ShotType.LIPSYNC, framing=Framing.WIDE, prose=_PROSE["distant"])
    prompt = prompts.compose_still_prompt(_manifest(shot, style=_REAL_STYLE), shot)
    assert "Distant background placement" in prompt
    assert "no tiny frontal face" not in prompt


def test_distant_performance_hides_face() -> None:
    shot = _shot(shot_type=ShotType.PERFORMANCE, framing=Framing.WIDE, prose=_PROSE["distant"])
    manifest = _manifest(shot, style=_REAL_STYLE)
    assert prompts.resolve_still_intent(manifest, shot).face is FaceVisibility.HIDDEN
    assert "no tiny frontal face" in prompts.compose_still_prompt(manifest, shot)


def test_rear_view_face_reference_describes_head_not_facial_features() -> None:
    shot = _shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM, prose=_PROSE["rear"])
    prompt = prompts.compose_still_prompt(
        _manifest(shot, style=_REAL_STYLE),
        shot,
        bound_references=["reference_image", "reference_face", "set_image"],
    )
    assert "face out of view" in prompt
    assert "close-up facial features" not in prompt
    assert "head shape and hair" in prompt


def test_medium_dance_uses_full_body_scale_note() -> None:
    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        prose=_PROSE["plain"],
        video_role=VideoRole.DANCE_SEQUENCE,
    )
    prompt = prompts.compose_still_prompt(_manifest(shot, style=_REAL_STYLE), shot)
    assert "Full-body dance framing" in prompt
    assert "full-body medium-wide framing from head to feet" in prompt
    assert "waist-up" not in prompt
