# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Planner self-labels (``prompt_labels``) are audited against the plan and the composer intent."""

from __future__ import annotations

from typing import Any

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import glitch_guard, prompts
from mvdirector.planning.planner import ShotCreative
from mvdirector.planning.prompt_intent import PromptLabels

_PLAIN_STILL = "Alex leans on a brick wall in the alley, sodium light on wet brick."
_PLAIN_MOTION = "Alex shifts weight and glances up as rain streaks past the light."
_STATIC_MOTION = "Locked-off static camera as Alex shifts weight and rain streaks past the light."
_MOVING_MOTION = "Slow push-in as Alex shifts weight and rain streaks past the light."


def _shot(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    still: str = _PLAIN_STILL,
    motion: str = _PLAIN_MOTION,
    shot_id: str = "s001",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=framing,
        setting="alley",
        character="lead",
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        still_prompt=still,
        motion_prompt=motion,
        audio_slice=AudioSlice(path=f"audio/{shot_id}.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
    )


def _manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style="cinematic 35mm photography",
            settings=[SetDesign(name="alley", description="rain-slicked brick alley at twilight")],
        ),
        characters={"lead": Character(name="Alex", appearance="tall musician in a denim jacket")},
        shots=shots,
    )


def _rule_ids(manifest: Manifest, shot: Shot, labels: PromptLabels | None = None) -> set[str]:
    return {f.rule_id for f in glitch_guard.lint_shot_intent(manifest, shot, labels)}


def test_prompt_labels_parse_tolerantly() -> None:
    labels = PromptLabels.model_validate(
        {"still_framing": "Medium close-up", "face_visible": "yes", "camera": "Moving"}
    )
    assert labels.still_framing is Framing.MEDIUM_CLOSE
    assert labels.face_visible is None
    assert labels.camera == "moving"
    junk = PromptLabels.model_validate({"still_framing": "dutch", "camera": 3})
    assert junk.still_framing is None and junk.camera is None


def test_shot_creative_ignores_malformed_prompt_labels() -> None:
    base = {
        "id": "s001",
        "type": "performance",
        "setting": "alley",
        "still_prompt": _PLAIN_STILL,
        "motion_prompt": _PLAIN_MOTION,
    }
    assert ShotCreative.model_validate({**base, "prompt_labels": "wide"}).prompt_labels is None
    parsed = ShotCreative.model_validate({**base, "prompt_labels": {"camera": "locked"}})
    assert parsed.prompt_labels is not None and parsed.prompt_labels.camera == "locked"


def test_rear_view_lipsync_is_flagged_without_labels() -> None:
    shot = _shot(shot_type=ShotType.LIPSYNC, still="Rear view from behind Alex walking away.")
    assert _rule_ids(_manifest([shot]), shot) == {"lipsync_face_hidden"}


def test_silhouette_lipsync_is_a_supported_staging() -> None:
    shot = _shot(
        shot_type=ShotType.LIPSYNC, still="Alex sings as a dark backlit silhouette in a doorway."
    )
    assert _rule_ids(_manifest([shot]), shot) == set()


def test_lipsync_face_label_false_is_flagged() -> None:
    shot = _shot(shot_type=ShotType.LIPSYNC)
    labels = PromptLabels(face_visible=False)
    assert _rule_ids(_manifest([shot]), shot, labels) == {"lipsync_face_hidden"}


def test_framing_label_mismatch_ignores_adjacent_scales() -> None:
    shot = _shot(framing=Framing.CLOSE_UP)
    manifest = _manifest([shot])
    assert _rule_ids(manifest, shot, PromptLabels(still_framing=Framing.WIDE)) == {
        "framing_label_mismatch"
    }
    assert _rule_ids(manifest, shot, PromptLabels(still_framing=Framing.MEDIUM_CLOSE)) == set()
    assert _rule_ids(manifest, shot, PromptLabels(still_framing=Framing.CLOSE_UP)) == set()


def test_camera_label_mismatch_both_directions() -> None:
    static = _shot(motion=_STATIC_MOTION)
    moving = _shot(motion=_MOVING_MOTION)
    assert _rule_ids(_manifest([static]), static, PromptLabels(camera="moving")) == {
        "camera_label_mismatch"
    }
    assert _rule_ids(_manifest([moving]), moving, PromptLabels(camera="locked")) == {
        "camera_label_mismatch"
    }
    assert _rule_ids(_manifest([static]), static, PromptLabels(camera="locked")) == set()
    assert _rule_ids(_manifest([moving]), moving, PromptLabels(camera="moving")) == set()
    assert _rule_ids(_manifest([moving]), moving, PromptLabels(camera="unspecified")) == set()


def test_guard_rewrites_label_mismatch_and_clears_it() -> None:
    clean = _shot(shot_id="s001")
    drifted = _shot(shot_id="s002", motion=_STATIC_MOTION)
    manifest = _manifest([clean, drifted])
    labels = {"s001": PromptLabels(camera="unspecified"), "s002": PromptLabels(camera="moving")}

    class _FixLLM:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def complete_json(self, *, content: list[dict[str, Any]], schema: Any, **_: Any) -> Any:
            self.calls.append("\n".join(b.get("text", "") for b in content))
            return schema.model_validate(
                {"shots": [{"id": "s002", "still_prompt": "", "motion_prompt": _MOVING_MOTION}]}
            )

    llm = _FixLLM()
    report = glitch_guard.guard_manifest_glitches(manifest, llm=llm, prompt_labels=labels)  # type: ignore[arg-type]
    assert len(llm.calls) == 1
    assert "camera_label_mismatch" in llm.calls[0]
    assert "s001" not in llm.calls[0]
    assert report.rewritten_shot_ids == ["s002"]
    assert report.remaining_findings == []
    assert drifted.motion_prompt == _MOVING_MOTION
    assert prompts.resolve_motion_intent(manifest, drifted).camera.value == "moving"


def test_shot_system_prompts_document_labels_and_gate_single_take_on_allow_cuts() -> None:
    for system in (prompts.SHOTS_SYSTEM, prompts.VISUAL_SHOTS_SYSTEM):
        assert "prompt_labels" in system
        assert (
            "Unless you set\n  allow_cuts=true" in system
            or "Unless you set allow_cuts=true" in (system)
        )
        assert "Every shot MUST remain a single continuous take" not in system


def test_rewritten_shots_are_not_relinted_against_stale_labels() -> None:
    """Labels describe the pre-rewrite prose; a fixed shot must not stay in remaining_findings."""
    shot = _shot(framing=Framing.CLOSE_UP)
    manifest = _manifest([shot])
    labels = {"s001": PromptLabels(still_framing=Framing.WIDE)}

    class _FixingLLM:
        def complete_json(self, *, schema: type[Any], **_kwargs: Any) -> Any:
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "still_prompt": "Close-up of Alex's face against wet brick, sodium "
                            "light catching the rain on his cheek.",
                            "motion_prompt": "",
                        }
                    ]
                }
            )

    report = glitch_guard.guard_manifest_glitches(
        manifest,
        llm=_FixingLLM(),  # type: ignore[arg-type]
        prompt_labels=labels,
    )
    assert {f.rule_id for f in report.findings} == {"framing_label_mismatch"}
    assert report.rewritten_shot_ids == ["s001"]
    assert report.remaining_findings == []
