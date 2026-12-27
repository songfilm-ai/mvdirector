# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Typed mirror staging: paired optical prompts and a reflection-physics vision check."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.config import QCConfig
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MirrorDefect,
    MouthStateMode,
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
from mvdirector.planning.resolver import resolve_shot_intent
from mvdirector.qc.common import MIRROR_RESTAGE_FIX, vision_checks
from mvdirector.qc.scoring import aggregate
from mvdirector.qc.vision import VisionVerdict, _build_shot_dynamic_spec
from mvdirector.retry import _has_structural_still_failure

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


def _check_list(
    shot: Shot,
    verdict: VisionVerdict,
    kind: AssetKind = AssetKind.STILL,
    *,
    mirror_hard: bool = False,
) -> list:
    return vision_checks(
        _Judge(verdict),  # type: ignore[arg-type]
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        shot,
        _manifest(shot),
        kind,
        hard_min=0.5,
        spec_hard_min=0.7,
        character_hard_min=0.4,
        mirror_hard=mirror_hard,
    )


def _checks(
    shot: Shot,
    verdict: VisionVerdict,
    kind: AssetKind = AssetKind.STILL,
    *,
    mirror_hard: bool = False,
) -> dict:
    return {c.name: c for c in _check_list(shot, verdict, kind, mirror_hard=mirror_hard)}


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


def test_mirror_defect_is_advisory_by_default_and_hard_when_promoted() -> None:
    assert QCConfig().mirror_qc_hard is False
    verdict = VisionVerdict(
        spec_match=0.95,
        artifact_free=0.95,
        character_match=0.95,
        mirror_defects=[MirrorDefect.MISSING_REFLECTION],
    )
    # Default advisory mode: vision_spec passes; vision_mirror records weight=0, hard=False.
    advisory_results = _check_list(_shot(mirror=True), verdict)
    advisory = {c.name: c for c in advisory_results}
    assert advisory["vision_spec"].status is CheckStatus.PASSED
    assert advisory["vision_artifacts"].status is CheckStatus.PASSED
    mirror = advisory["vision_mirror"]
    assert mirror.status is CheckStatus.FAILED
    assert not mirror.hard and mirror.weight == 0.0
    assert "Mirror physics: missing reflection" in mirror.detail
    assert mirror.metrics["mirror_defect"] == 1.0
    assert "structural_defect" not in mirror.metrics
    assert mirror.fix_hint == MIRROR_RESTAGE_FIX
    assert aggregate(advisory_results, {}, 0.7).passed

    # Promoted hard mode: vision_mirror blocks as a structural failure with restage hint.
    hard_results = _check_list(_shot(mirror=True), verdict, mirror_hard=True)
    hard_checks = {c.name: c for c in hard_results}
    assert hard_checks["vision_spec"].status is CheckStatus.PASSED
    hard_mirror = hard_checks["vision_mirror"]
    assert hard_mirror.status is CheckStatus.FAILED
    assert hard_mirror.hard and hard_mirror.weight == 0.0
    assert hard_mirror.metrics["mirror_defect"] == 1.0
    assert hard_mirror.metrics["structural_defect"] == 1.0
    assert hard_mirror.fix_hint == MIRROR_RESTAGE_FIX
    assert _has_structural_still_failure([hard_mirror])
    assert not aggregate(hard_results, {}, 0.7).passed


def test_mirror_defects_are_ignored_on_unstaged_shots_and_motion_only_on_video() -> None:
    verdict = VisionVerdict(
        spec_match=0.95,
        artifact_free=0.95,
        character_match=0.95,
        mirror_defects=[MirrorDefect.MISSING_REFLECTION],
    )
    unstaged = _checks(_shot(mirror=False), verdict, mirror_hard=True)
    assert "vision_mirror" not in unstaged
    assert unstaged["vision_spec"].status is CheckStatus.PASSED

    decoupled = VisionVerdict(
        spec_match=0.95,
        artifact_free=0.95,
        character_match=0.95,
        mirror_defects=[MirrorDefect.REFLECTION_MOTION_DECOUPLED],
    )
    staged = _shot(mirror=True)
    assert _checks(staged, decoupled)["vision_mirror"].status is CheckStatus.PASSED
    video_advisory = _check_list(staged, decoupled, AssetKind.VIDEO)
    video_mirror = next(c for c in video_advisory if c.name == "vision_mirror")
    assert video_mirror.status is CheckStatus.FAILED and not video_mirror.hard
    assert aggregate(video_advisory, {}, 0.7).passed
    video_hard = _check_list(staged, decoupled, AssetKind.VIDEO, mirror_hard=True)
    assert not aggregate(video_hard, {}, 0.7).passed


def test_lipsync_frontal_face_visibility_guard_beats_mirror_rear_preference() -> None:
    rear_lipsync = _shot(mirror=True, face=FaceVisibilityMode.REAR, shot_type=ShotType.LIPSYNC)
    m = _manifest(rear_lipsync)
    resolved = resolve_shot_intent(m, rear_lipsync)
    assert resolved.face_visibility is FaceVisibilityMode.FRONTAL
    assert resolved.mouth_state is MouthStateMode.SINGING
    assert resolved.mirror_reflection_view == reflected_view(FaceVisibilityMode.FRONTAL)
    assert any(
        c.axis == "face_visibility" and c.clamped_to == FaceVisibilityMode.FRONTAL.value
        for c in resolved.clamps
    )
    still = prompts.compose_still_prompt(m, rear_lipsync)
    assert "back of their head and shoulders" in still
    assert "their face, seen from the front" not in still
    spec = _build_shot_dynamic_spec(rear_lipsync, m, kind=AssetKind.STILL)
    assert "back of their head and shoulders" in spec

    tq_lipsync = _shot(
        mirror=True, face=FaceVisibilityMode.THREE_QUARTER, shot_type=ShotType.LIPSYNC
    )
    resolved_tq = resolve_shot_intent(_manifest(tq_lipsync), tq_lipsync)
    assert resolved_tq.face_visibility is FaceVisibilityMode.THREE_QUARTER
    assert resolved_tq.mouth_state is MouthStateMode.SINGING
