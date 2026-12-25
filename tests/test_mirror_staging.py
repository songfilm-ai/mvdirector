# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Typed mirror staging: paired optical prompts and a reflection-physics vision check."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MirrorDefect,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
    reflected_view,
)
from mvdirector.planning import prompts
from mvdirector.planning.glitch_guard import lint_shot_glitches
from mvdirector.planning.planner import ShotCreative
from mvdirector.qc.common import MIRROR_RESTAGE_FIX, vision_checks
from mvdirector.qc.vision import VisionVerdict, _build_shot_dynamic_spec

_MIRROR_SCENE = "She leans toward the dressing-room mirror, fixing an earring."


def _shot(
    *,
    mirror: bool,
    face: FaceVisibilityMode = FaceVisibilityMode.THREE_QUARTER,
    shot_type: ShotType = ShotType.PERFORMANCE,
) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=Framing.MEDIUM,
        section="Verse 1",
        setting="Dressing Room",
        still_prompt=_MIRROR_SCENE + " Her reflection in the mirror looks back at her.",
        motion_prompt="She slowly turns her head toward the mirror.",
        audio_slice=AudioSlice(path="assets/audio_slices/s001.wav", start=0, end=4, head_handle=0),
        num_frames=97,
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            face_visibility=face,
            still_scene=_MIRROR_SCENE,
            motion_action="She slowly turns her head toward the mirror.",
            mirror_staging=mirror,
        ),
    )


def _manifest(shot: Shot) -> Manifest:
    return Manifest(
        title="Mirror",
        duration=4.0,
        fps=24,
        character=Character(
            name="Ana",
            appearance="Short dark hair",
            wardrobe=[WardrobeState(id="base", description="Black satin dress")],
        ),
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Dressing Room",
                    description="A backstage dressing room with a bulb-framed wall mirror.",
                )
            ]
        ),
        shots=[shot],
    )


class _Judge:
    disabled_reason: str | None = None

    def __init__(self, verdict: VisionVerdict) -> None:
        self.verdict = verdict

    def judge(self, *_args: object, **_kwargs: object) -> VisionVerdict:
        return self.verdict


def _checks(shot: Shot, verdict: VisionVerdict, kind: AssetKind = AssetKind.STILL) -> dict:
    results = vision_checks(
        _Judge(verdict),  # type: ignore[arg-type]
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        shot,
        _manifest(shot),
        kind,
        hard_min=0.5,
        spec_hard_min=0.7,
        character_hard_min=0.4,
    )
    return {c.name: c for c in results}


def test_flag_is_strict_and_omitted_from_disk_when_false() -> None:
    assert "mirror_staging" not in ShotSpec().model_dump(mode="json")
    assert ShotSpec(mirror_staging=True).model_dump(mode="json")["mirror_staging"] is True
    with pytest.raises(ValidationError):
        ShotSpec.model_validate({"mirror_staging": "yes"})
    # The planner's LLM reply model coerces loose booleans.
    assert (
        ShotCreative.model_validate(
            {
                "id": "s001",
                "type": "performance",
                "setting": "Dressing Room",
                "mirror_staging": "true",
            }
        ).mirror_staging
        is True
    )


def test_reflected_view_follows_the_typed_pose() -> None:
    assert reflected_view(FaceVisibilityMode.REAR) == "their face, seen from the front"
    assert "three-quarter" in (reflected_view(FaceVisibilityMode.THREE_QUARTER) or "")
    assert "back of their head" in (reflected_view(FaceVisibilityMode.FRONTAL) or "")
    assert reflected_view(FaceVisibilityMode.HANDS_DETAIL) is None
    assert reflected_view(FaceVisibilityMode.NONE) is None


def test_still_and_motion_prompts_pair_the_reflection() -> None:
    shot = _shot(mirror=True, face=FaceVisibilityMode.REAR)
    m = _manifest(shot)
    still = prompts.compose_still_prompt(m, shot)
    motion = prompts.compose_motion_prompt(m, shot)
    assert "stands in front of the mirror, outside its frame" in still
    assert "their face, seen from the front" in still
    assert "moves exactly in sync with the performer" in motion

    plain = _shot(mirror=False)
    assert "Mirror staging" not in prompts.compose_still_prompt(_manifest(plain), plain)
    assert "in sync with the performer" not in prompts.compose_motion_prompt(
        _manifest(plain), plain
    )


def test_glitch_guard_keeps_a_deliberately_staged_mirror() -> None:
    rules = {f.rule_id for f in lint_shot_glitches(_shot(mirror=False))}
    assert "mirror_reflection_drift" in rules
    staged = {f.rule_id for f in lint_shot_glitches(_shot(mirror=True))}
    assert "mirror_reflection_drift" not in staged


def test_judge_spec_carries_the_mirror_rubric_only_when_staged() -> None:
    staged = _shot(mirror=True, face=FaceVisibilityMode.REAR)
    spec = _build_shot_dynamic_spec(staged, _manifest(staged), kind=AssetKind.STILL)
    assert "Mirror & reflection physics audit" in spec
    assert "their face, seen from the front" in spec
    assert "reflection_motion_decoupled" not in spec
    video_spec = _build_shot_dynamic_spec(staged, _manifest(staged), kind=AssetKind.VIDEO)
    assert "reflection_motion_decoupled" in video_spec
    plain = _shot(mirror=False)
    assert "Mirror & reflection" not in _build_shot_dynamic_spec(
        plain, _manifest(plain), kind=AssetKind.STILL
    )


def test_verdict_coerces_mirror_defects() -> None:
    verdict = VisionVerdict.model_validate(
        {
            "spec_match": 0.9,
            "artifact_free": 0.9,
            "mirror_defects": ["Missing Reflection", "subject-inside-mirror", "bogus", None],
        }
    )
    assert verdict.mirror_defects == [
        MirrorDefect.MISSING_REFLECTION,
        MirrorDefect.SUBJECT_INSIDE_MIRROR,
    ]
    assert VisionVerdict(spec_match=0.9, artifact_free=0.9).mirror_defects == []


def test_mirror_defect_fails_spec_as_structural_with_a_restage_hint() -> None:
    verdict = VisionVerdict(
        spec_match=0.95,
        artifact_free=0.95,
        character_match=0.95,
        mirror_defects=[MirrorDefect.MISSING_REFLECTION],
    )
    checks = _checks(_shot(mirror=True), verdict)
    spec = checks["vision_spec"]
    assert spec.status is CheckStatus.FAILED
    assert "Mirror physics: missing reflection" in spec.detail
    assert spec.metrics["structural_defect"] == 1.0
    assert spec.metrics["mirror_defect"] == 1.0
    assert spec.fix_hint == MIRROR_RESTAGE_FIX
    assert checks["vision_artifacts"].status is CheckStatus.PASSED


def test_mirror_defects_are_ignored_on_unstaged_shots_and_motion_only_on_video() -> None:
    verdict = VisionVerdict(
        spec_match=0.95,
        artifact_free=0.95,
        character_match=0.95,
        mirror_defects=[MirrorDefect.MISSING_REFLECTION],
    )
    assert _checks(_shot(mirror=False), verdict)["vision_spec"].status is CheckStatus.PASSED

    decoupled = VisionVerdict(
        spec_match=0.95,
        artifact_free=0.95,
        character_match=0.95,
        mirror_defects=[MirrorDefect.REFLECTION_MOTION_DECOUPLED],
    )
    staged = _shot(mirror=True)
    assert _checks(staged, decoupled)["vision_spec"].status is CheckStatus.PASSED
    assert _checks(staged, decoupled, AssetKind.VIDEO)["vision_spec"].status is CheckStatus.FAILED
