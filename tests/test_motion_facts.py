# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Planner-reported typed motion facts drive guards instead of prose word lists."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.models import (
    ActionZone,
    AudioSlice,
    CameraMove,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MotionFacts,
    MouthStateMode,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SubjectTravel,
    VisualBible,
    VocalDynamics,
    WardrobeState,
    current_motion_facts,
    motion_facts_rule_out_travel,
    shot_prose_fingerprint,
    update_shot_spec,
)
from mvdirector.planning import planner
from mvdirector.planning.glitch_guard import lint_shot_intent
from mvdirector.planning.prompt_intent import MotionFactsReply
from mvdirector.planning.prompt_repair import _apply_stationary_lipsync_constraint
from mvdirector.planning.renderer import render_motion_prompt_with_report
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent

STILL = "The singer stands at the edge of the stage under a single spotlight."
MOTION = "He leans on the running board of the old truck and sings to the lens."


def _shot(
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.CLOSE_UP,
    still: str = STILL,
    motion: str = MOTION,
    face: FaceVisibilityMode = FaceVisibilityMode.FRONTAL,
    lock_mouth: bool = False,
    **facts: Any,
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
        lyrics="hold on" if shot_type is ShotType.LIPSYNC else "",
        lock_mouth=lock_mouth,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=3.0, head_handle=0.0
        ),
    )
    update_shot_spec(
        shot,
        framing=framing,
        face_visibility=face,
        mouth_state=(
            MouthStateMode.SINGING if shot_type is ShotType.LIPSYNC else MouthStateMode.CLOSED
        ),
        still_scene=still,
        motion_action=motion,
    )
    if facts:
        assert shot.spec is not None
        stamped = MotionFactsReply.model_validate(facts).to_facts(
            shot.spec.still_scene, shot.spec.motion_action
        )
        update_shot_spec(shot, motion_facts=stamped)
    return shot


def _manifest(shot: Shot) -> Manifest:
    return Manifest(
        title="Song",
        duration=60.0,
        fps=24,
        character=Character(
            name="Lead",
            appearance="Lean performer with short dark hair.",
            invariants="freckles across the nose",
            hand_invariants="small silver ring on the right hand",
            wardrobe=[WardrobeState(id="main", description="black denim jacket")],
        ),
        visual_bible=VisualBible(
            style="35mm live action",
            settings=[SetDesign(name="Stage", description="Small club stage")],
        ),
        shots=[shot],
    )


# --- reply parsing, stamping and staleness ----------------------------------------------------


def test_reply_tolerates_malformed_values_and_stamps_prose() -> None:
    reply = MotionFactsReply.model_validate(
        {"action_zone": "Full Body", "travel": "walks", "hands_in_frame": "true", "speaks": 3}
    )
    assert reply.action_zone == "full_body"
    assert reply.travel is None  # unknown value is unreported, never a failed batch
    assert reply.hands_in_frame is True
    assert reply.speaks is None
    facts = reply.to_facts("a", "b")
    assert facts is not None
    assert facts.prose_hash == shot_prose_fingerprint("a", "b")
    assert facts.action_zone is ActionZone.FULL_BODY


def test_empty_reply_stamps_nothing() -> None:
    assert MotionFactsReply().to_facts("a", "b") is None


def test_fingerprint_ignores_whitespace_and_case_only() -> None:
    assert shot_prose_fingerprint(" A  b ", "C") == shot_prose_fingerprint("a b", "c")
    assert shot_prose_fingerprint("a b", "c") != shot_prose_fingerprint("a b", "c d")


def test_facts_round_trip_and_old_specs_still_load() -> None:
    spec = ShotSpec(
        still_scene="x",
        motion_action="y",
        motion_facts=MotionFacts(prose_hash=shot_prose_fingerprint("x", "y"), speaks=False),
    )
    data = spec.model_dump(mode="json")
    assert data["motion_facts"] == {"prose_hash": spec.motion_facts.prose_hash, "speaks": False}
    assert ShotSpec.model_validate(data) == spec
    assert "motion_facts" not in ShotSpec(still_scene="x").model_dump(mode="json")


def test_prose_edit_retires_facts() -> None:
    shot = _shot(travel="none")
    assert current_motion_facts(shot.spec) is not None
    update_shot_spec(shot, motion_action="He sprints down the street.")
    assert current_motion_facts(shot.spec) is None
    assert not motion_facts_rule_out_travel(shot.spec)


def test_character_serializer_omits_empty_hand_invariants() -> None:
    assert "hand_invariants" not in Character(appearance="x").model_dump(mode="json")
    with_marks = Character(appearance="x", hand_invariants="ring").model_dump(mode="json")
    assert with_marks["hand_invariants"] == "ring"
    assert Character(appearance="x", invariants="a", hand_invariants="b.").all_invariants == "a; b"


def test_apply_creative_stamps_facts_against_stored_prose() -> None:
    shot = _shot(still="", motion="")
    creative = planner.ShotCreative(
        id="s001",
        type=ShotType.LIPSYNC,
        setting="Stage",
        framing=Framing.CLOSE_UP,
        still_scene=STILL,
        motion_action=MOTION,
        motion_facts={"travel": "none", "hands_in_frame": False},
    )
    bible = VisualBible(style="35mm", settings=[SetDesign(name="Stage", description="club")])
    planner._apply_creative(shot, creative, bible)
    facts = current_motion_facts(shot.spec)
    assert facts is not None
    assert facts.travel is SubjectTravel.NONE
    assert facts.hands_in_frame is False


# --- #255: empty performance shot and body-level action framing -------------------------------


def test_performance_reporting_nobody_in_frame_becomes_uninhabited_broll() -> None:
    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still="Rain streaks down a fogged window above an empty neon street.",
        motion="Rain drips slowly.",
        face=FaceVisibilityMode.NONE,
        people_visible=False,
    )
    assert planner.reconcile_empty_performance_shot(shot)
    assert shot.type is ShotType.BROLL
    assert shot.lock_mouth is False and shot.characters == []
    assert shot.spec is not None and shot.spec.is_uninhabited is True


@pytest.mark.parametrize(
    "facts",
    [{}, {"people_visible": True}],
    ids=["no-facts", "people-visible"],
)
def test_performance_is_kept_without_a_no_people_fact(facts: dict[str, Any]) -> None:
    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still="Rain streaks down a fogged window.",
        motion="Rain drips slowly.",
        face=FaceVisibilityMode.NONE,
        **facts,
    )
    assert not planner.reconcile_empty_performance_shot(shot)
    assert shot.type is ShotType.PERFORMANCE


@pytest.mark.parametrize(
    ("shot_type", "zone", "expected"),
    [
        (ShotType.PERFORMANCE, "waist", Framing.MEDIUM),
        (ShotType.PERFORMANCE, "full_body", Framing.MEDIUM),
        (ShotType.LIPSYNC, "full_body", Framing.MEDIUM_CLOSE),
        (ShotType.PERFORMANCE, "upper_body", Framing.CLOSE_UP),
        (ShotType.PERFORMANCE, "hands", Framing.CLOSE_UP),
    ],
)
def test_close_up_widens_to_fit_reported_action_zone(
    shot_type: ShotType, zone: str, expected: Framing
) -> None:
    shot = _shot(
        shot_type=shot_type,
        still="The drummer plays a snare.",
        motion="Sticks strike the snare drum.",
        action_zone=zone,
    )
    planner.reconcile_shot_framing_from_prompt(
        shot, lipsync_widest=Framing.MEDIUM_CLOSE if shot_type is ShotType.LIPSYNC else None
    )
    assert shot.framing is expected


def test_stale_or_missing_zone_never_widens() -> None:
    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        still="The drummer plays a snare.",
        motion="Sticks strike the snare.",
        action_zone="waist",
    )
    update_shot_spec(shot, motion_action="Sticks rest on the snare.")
    planner.reconcile_shot_framing_from_prompt(shot)
    assert shot.framing is Framing.CLOSE_UP


def test_coverage_take_keeps_required_framing() -> None:
    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        still="The drummer plays a snare.",
        motion="Sticks strike the snare.",
        action_zone="full_body",
    )
    shot.coverage_group = "g1"
    planner.reconcile_shot_framing_from_prompt(shot)
    assert shot.framing is Framing.CLOSE_UP


# --- #254: stationary lip-sync travel and closed-mouth speech ---------------------------------


def test_travel_fact_skips_word_list_constraint_on_stationary_lipsync() -> None:
    shot = _shot(travel="none")
    _apply_stationary_lipsync_constraint(shot)
    assert shot.spec is not None
    assert shot.spec.motion_action == MOTION
    assert shot.spec.camera_move is CameraMove.STATIC


def test_reported_travel_keeps_legacy_constraint_in_charge() -> None:
    shot = _shot(motion="He walks across the stage while singing.", travel="travels")
    assert not motion_facts_rule_out_travel(shot.spec)
    _apply_stationary_lipsync_constraint(shot)
    assert shot.spec is not None and "walks across" not in shot.spec.motion_action


def test_travel_fact_does_not_cover_other_rendered_prose() -> None:
    shot = _shot(travel="none")
    assert motion_facts_rule_out_travel(shot.spec, MOTION)
    assert not motion_facts_rule_out_travel(shot.spec, "He runs to the door.")


def test_closed_mouth_speech_fact_routes_to_rewrite() -> None:
    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        motion="She whispers something to her friend.",
        lock_mouth=True,
        speaks=True,
    )
    rules = {f.rule_id for f in lint_shot_intent(_manifest(shot), shot)}
    assert "closed_mouth_speech" in rules


def test_speech_on_open_mouth_shot_or_without_facts_is_not_flagged() -> None:
    singing = _shot(speaks=True)
    legacy = _shot(shot_type=ShotType.PERFORMANCE, lock_mouth=True)
    for shot in (singing, legacy):
        rules = {f.rule_id for f in lint_shot_intent(_manifest(shot), shot)}
        assert "closed_mouth_speech" not in rules


# --- #256: tight vocal hands, gestures and head drive ------------------------------------------


def _resolve(shot: Shot) -> Any:
    return resolve_shot_intent(
        _manifest(shot), shot, context=ResolveContext(pin_character_details=True)
    )


def test_hands_out_of_frame_drops_hand_marks_and_composes_hands() -> None:
    shot = _shot(motion="He sings softly to the lens.", hands_in_frame=False)
    resolved = _resolve(shot)
    assert resolved.characters[0].invariants == "freckles across the nose"
    text = render_motion_prompt_with_report(resolved)[0]
    assert "Hands relaxed, out of frame." in text
    assert "silver ring" not in text


@pytest.mark.parametrize("facts", [{}, {"hands_in_frame": True}], ids=["legacy", "hands"])
def test_hand_marks_stay_when_hands_may_show(facts: dict[str, Any]) -> None:
    shot = _shot(motion="He sings softly to the lens.", **facts)
    resolved = _resolve(shot)
    assert "silver ring" in resolved.characters[0].invariants
    text = render_motion_prompt_with_report(resolved)[0]
    assert "Hands relaxed, out of frame." not in text


def test_head_moving_action_drops_stacked_head_drive() -> None:
    shot = _shot(motion="He nods hard on every downbeat.", head_moves=True)
    shot.vocal_dynamics = VocalDynamics(delivery_regime="belt", intensity=0.9)
    text = render_motion_prompt_with_report(_resolve(shot))[0]
    assert "belts in sync" in text and "head drive" not in text


def test_rhythmic_gesture_on_tight_vocal_frame_routes_to_rewrite() -> None:
    shot = _shot(motion="He chops his hand on every beat.", rhythmic_gesture=True)
    rules = {f.rule_id for f in lint_shot_intent(_manifest(shot), shot)}
    assert "tight_vocal_rhythmic_gesture" in rules
    wide = _shot(framing=Framing.MEDIUM, rhythmic_gesture=True)
    assert "tight_vocal_rhythmic_gesture" not in {
        f.rule_id for f in lint_shot_intent(_manifest(wide), wide)
    }
