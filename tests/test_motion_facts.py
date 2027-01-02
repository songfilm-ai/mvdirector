# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Planner-reported typed motion facts drive guards instead of prose word lists."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.config import ProjectConfig, RetryConfig
from mvdirector.models import (
    ActionZone,
    AssetKind,
    Attempt,
    AudioSlice,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MotionFacts,
    MouthStateMode,
    QCReport,
    RetryStrategy,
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
from mvdirector.planning import planner, prompts
from mvdirector.planning.glitch_guard import lint_shot_intent, rewrite_flagged_shots
from mvdirector.planning.prompt_intent import MotionFactsReply
from mvdirector.planning.prompt_repair import (
    _apply_stationary_lipsync_constraint,
    repair_manifest_prompts,
)
from mvdirector.planning.renderer import render_motion_prompt_with_report
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent
from mvdirector.planning.telemetry import PromptQualityEvent
from mvdirector.retry import RetryAction, RetryPolicy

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
        {
            "action_zone": "Full Body",
            "travel": "walks",
            "hands_in_frame": "true",
            "speaks": 3,
            "complex_prop_or_timing": "true",
        }
    )
    assert reply.action_zone == "full_body"
    assert reply.travel is None  # unknown value is unreported, never a failed batch
    assert reply.hands_in_frame is True
    assert reply.speaks is None
    assert reply.complex_prop_or_timing is True
    facts = reply.to_facts("a", "b")
    assert facts is not None
    assert facts.prose_hash == shot_prose_fingerprint("a", "b")
    assert facts.action_zone is ActionZone.FULL_BODY
    assert facts.complex_prop_or_timing is True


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


# --- Re-stamping motion_facts across rewrite/repair/retry paths --------------------------------


class _StubLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def complete_json(self, *, system: str, content: Any, schema: Any, **kwargs: Any) -> Any:
        return schema.model_validate(self._payload)


def test_glitch_guard_rewrite_restamps_motion_facts_and_tolerates_malformed() -> None:
    rewritten_motion = "He leans by the running board and sings softly."
    shot = _shot(motion="He chops his hand on every beat.", rhythmic_gesture=True)
    manifest = _manifest(shot)
    findings = lint_shot_intent(manifest, shot)
    assert findings

    llm = _StubLLM(
        {
            "shots": [
                {
                    "id": shot.id,
                    "still_prompt": STILL,
                    "motion_prompt": rewritten_motion,
                    "motion_facts": {
                        "travel": "none",
                        "hands_in_frame": False,
                        "rhythmic_gesture": False,
                    },
                }
            ]
        }
    )
    rewritten_ids = rewrite_flagged_shots([(shot, findings)], llm)  # type: ignore[arg-type]
    assert rewritten_ids == [shot.id]
    facts = current_motion_facts(shot.spec)
    assert facts is not None
    assert facts.prose_hash == shot_prose_fingerprint(STILL, rewritten_motion)
    assert facts.travel is SubjectTravel.NONE
    assert facts.hands_in_frame is False
    # Re-stamped travel=none keeps the rewritten shot off the legacy word-list scrubber.
    _apply_stationary_lipsync_constraint(shot)
    assert shot.spec is not None and shot.spec.motion_action == rewritten_motion

    # Missing or malformed motion_facts stays backward-compatible and retires old facts cleanly.
    shot2 = _shot(motion="He chops his hand on every beat.", rhythmic_gesture=True)
    findings2 = lint_shot_intent(_manifest(shot2), shot2)
    malformed_llm = _StubLLM(
        {
            "shots": [
                {
                    "id": shot2.id,
                    "still_prompt": STILL,
                    "motion_prompt": "He sings calmly without hand motion.",
                    "motion_facts": "not-an-object",
                }
            ]
        }
    )
    assert rewrite_flagged_shots([(shot2, findings2)], malformed_llm) == [shot2.id]  # type: ignore[arg-type]
    assert current_motion_facts(shot2.spec) is None


def test_prompt_repair_pass_b_keeps_fresh_motion_facts_off_legacy_scrubber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewritten_motion = "He leans on the running board and sings calmly."
    shot = _shot(motion="He chops his hand on every beat.", rhythmic_gesture=True)
    manifest = _manifest(shot)
    cfg = ProjectConfig()
    monkeypatch.setattr(planner, "_shot_profile_supports_camera_motion", lambda *a, **kw: False)

    llm = _StubLLM(
        {
            "shots": [
                {
                    "id": shot.id,
                    "still_prompt": STILL,
                    "motion_prompt": rewritten_motion,
                    "motion_facts": {
                        "travel": "none",
                        "hands_in_frame": False,
                        "rhythmic_gesture": False,
                    },
                }
            ]
        }
    )
    report = repair_manifest_prompts(manifest, config=cfg, llm=llm)  # type: ignore[arg-type]
    assert shot.id in report.pass_b_repaired_shot_ids
    assert shot.spec is not None
    assert shot.spec.motion_action == rewritten_motion
    facts = current_motion_facts(shot.spec)
    assert facts is not None
    assert facts.travel is SubjectTravel.NONE
    assert facts.prose_hash == shot_prose_fingerprint(STILL, rewritten_motion)


def test_retry_rewrite_restamps_motion_facts_and_skips_legacy_scrubber() -> None:
    shot = _shot(motion="He sings softly to the lens.", travel="none")
    manifest = _manifest(shot)
    shot.video.attempts.append(
        Attempt(
            number=1,
            seed=1,
            prompt="He sings softly to the lens.",
            strategy=RetryStrategy.INITIAL,
            qc=QCReport(
                passed=False,
                score=0.4,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        detail="Expression felt stiff.",
                        fix_hint="Soften vocal delivery.",
                    )
                ],
            ),
        )
    )
    rewritten = "He rests on the running board and sings gently."
    llm = _StubLLM(
        {
            "motion_action": rewritten,
            "motion_facts": {"travel": "none", "hands_in_frame": False},
            "reason": "relax delivery",
        }
    )
    policy = RetryPolicy(
        RetryConfig(strategies=[RetryStrategy.REWRITE_PROMPT]),
        project_seed=42,
        llm=llm,  # type: ignore[arg-type]
    )
    caps = ProfileCapabilities(modality="video", supports_camera_motion=False)
    plan = policy.prepare(
        shot,
        AssetKind.VIDEO,
        manifest=manifest,
        capabilities=caps,
    )
    assert plan is not None and plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.prompt_override == rewritten
    assert shot.spec is not None and shot.spec.motion_facts is not None
    assert shot.spec.motion_facts.prose_hash == shot_prose_fingerprint(STILL, rewritten)

    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        context=ResolveContext(capabilities=caps, pin_character_details=True),
    )
    assert resolved.motion_facts is not None
    assert resolved.motion_facts.travel is SubjectTravel.NONE
    assert resolved.motion_facts.hands_in_frame is False
    # Legacy word-list scrubber did not rewrite "running board".
    assert "running board" in resolved.motion_action
    assert "sways subtly in place" not in resolved.motion_action
    assert "silver ring" not in resolved.characters[0].invariants


def test_retry_action_tolerates_missing_or_malformed_motion_facts() -> None:
    parsed_missing = RetryAction.model_validate({"motion_action": "He nods softly."})
    assert parsed_missing.motion_facts is None
    parsed_bad = RetryAction.model_validate(
        {"motion_action": "He nods softly.", "motion_facts": ["bad"]}
    )
    assert parsed_bad.motion_facts is None
    parsed_unknown = RetryAction.model_validate(
        {"motion_action": "He nods softly.", "motion_facts": {"travel": "teleports"}}
    )
    assert parsed_unknown.motion_facts is not None
    assert parsed_unknown.motion_facts.to_facts(STILL, "He nods softly.") is None


# --- Log-only telemetry for motion_facts vs legacy travel disagreements -----------------------


def test_travel_fact_bypass_logs_disagreement_without_altering_behavior(
    caplog: pytest.LogCaptureFixture,
) -> None:
    prompts.reset_travel_fact_disagreement_count()
    events: list[PromptQualityEvent] = []
    # Prose trips the legacy travel detector ("walks toward") while motion_facts claims travel=none.
    shot = _shot(motion="He walks toward the camera while singing.", travel="none")
    with caplog.at_level(logging.INFO, logger="mvdirector.planning.prompts"):
        _apply_stationary_lipsync_constraint(shot, prompt_event_sink=events.append)

    # Behavior unchanged: legacy scrubber was still bypassed.
    assert shot.spec is not None
    assert shot.spec.motion_action == "He walks toward the camera while singing."
    assert prompts.get_travel_fact_disagreement_count() == 1
    assert any(
        "motion_facts travel disagreement (log-only)" in rec.message for rec in caplog.records
    )
    assert len(events) == 1
    assert events[0].rule_or_check == "motion_facts_travel_disagreement"
    assert events[0].before_value == "none"
    assert events[0].after_value == "legacy_travel_detected"
    assert events[0].action_taken == "reported"

    # Non-disagreeing stationary prose does not log or increment the counter.
    clean_shot = _shot(motion="He sings softly to the lens.", travel="none")
    _apply_stationary_lipsync_constraint(clean_shot, prompt_event_sink=events.append)
    assert prompts.get_travel_fact_disagreement_count() == 1
    assert len(events) == 1


# --- SF-222: actor_contact & state_change typed facts -----------------------------------------


def test_actor_contact_and_state_change_round_trip_and_strict_validation() -> None:
    from pydantic import ValidationError

    fp = shot_prose_fingerprint("Two dancers at a cafe table.", "She hands him a jacket.")
    facts = MotionFacts(prose_hash=fp, actor_contact=True, state_change=False)
    spec = ShotSpec(
        still_scene="Two dancers at a cafe table.",
        motion_action="She hands him a jacket.",
        motion_facts=facts,
    )
    dumped = spec.model_dump(mode="json")
    assert dumped["motion_facts"] == {
        "prose_hash": fp,
        "actor_contact": True,
        "state_change": False,
    }
    assert ShotSpec.model_validate(dumped) == spec

    # Unset fields stay omitted so existing serialized manifests stay compact.
    minimal = MotionFacts(prose_hash=fp).model_dump(mode="json")
    assert "actor_contact" not in minimal
    assert "state_change" not in minimal

    # StrictModel must reject non-boolean values on both fields.
    for field in ("actor_contact", "state_change"):
        for bad in ("true", "false", 1, 0, ["yes"]):
            with pytest.raises(ValidationError):
                MotionFacts.model_validate({"prose_hash": fp, field: bad})


def test_reply_tolerates_and_stamps_actor_contact_and_state_change() -> None:
    reply = MotionFactsReply.model_validate({"actor_contact": "true", "state_change": "FALSE"})
    assert reply.actor_contact is True
    assert reply.state_change is False
    facts = reply.to_facts("Scene A", "Action B")
    assert facts is not None
    assert facts.actor_contact is True
    assert facts.state_change is False
    assert facts.prose_hash == shot_prose_fingerprint("Scene A", "Action B")

    malformed = MotionFactsReply.model_validate({"actor_contact": "maybe", "state_change": 2})
    assert malformed.actor_contact is None
    assert malformed.state_change is None
    assert malformed.to_facts("Scene A", "Action B") is None


def test_apply_creative_and_prompt_instructions_cover_actor_contact_and_state_change() -> None:
    shot = _shot(still="", motion="")
    creative = planner.ShotCreative(
        id="s001",
        type=ShotType.PERFORMANCE,
        setting="Stage",
        framing=Framing.MEDIUM,
        still_scene="Two performers stand by a rain-slicked curb.",
        motion_action="One helps the other off with an overcoat.",
        motion_facts={"actor_contact": True, "state_change": True},
    )
    bible = VisualBible(style="35mm", settings=[SetDesign(name="Stage", description="street")])
    planner._apply_creative(shot, creative, bible)
    facts = current_motion_facts(shot.spec)
    assert facts is not None
    assert facts.actor_contact is True
    assert facts.state_change is True

    # Prompt instructions advertise both fields to planners and rewriters.
    from mvdirector.planning import glitch_guard

    for text in (
        prompts.SHOTS_SYSTEM,
        prompts.VISUAL_SHOTS_SYSTEM,
        prompts.REWRITE_SYSTEM,
        prompts.REWRITE_CLEAN_SLATE_SYSTEM,
        glitch_guard._GLITCH_REWRITE_SYSTEM,
    ):
        assert "actor_contact" in text
        assert "state_change" in text

    # 1:1 parity between MotionFacts and MotionFactsReply (and all rewrite prompts list every fact).
    reply_fields = set(MotionFactsReply.model_fields)
    assert set(MotionFacts.model_fields) - {"prose_hash"} == reply_fields
    for rewrite_prompt in (
        prompts.REWRITE_SYSTEM,
        prompts.REWRITE_CLEAN_SLATE_SYSTEM,
        glitch_guard._GLITCH_REWRITE_SYSTEM,
    ):
        missing = sorted(field for field in reply_fields if field not in rewrite_prompt)
        assert not missing, f"Rewrite prompt missing MotionFactsReply fields: {missing}"

    # Committed schema exposes both fields on MotionFacts.
    import json
    from pathlib import Path

    schema_path = Path(__file__).resolve().parent.parent / "schemas" / "manifest.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    mf_props = schema["$defs"]["MotionFacts"]["properties"]
    assert "actor_contact" in mf_props
    assert "state_change" in mf_props


def test_shot_prose_fingerprint_and_to_facts_tolerate_unpaired_surrogates() -> None:
    fp = shot_prose_fingerprint("Broken \ud800 surrogate", "She hands him a jacket.")
    assert len(fp) == 16
    facts = MotionFactsReply(actor_contact=True, state_change=False).to_facts(
        "Broken \ud800 surrogate", "She hands him a jacket."
    )
    assert facts is not None
    assert facts.prose_hash == fp
    assert facts.actor_contact is True
    assert facts.state_change is False


def test_glitch_rewrite_stamps_actor_contact_and_state_change_against_sanitized_prose() -> None:
    from mvdirector.planning.glitch_guard import GlitchFinding

    shot = _shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still="Two friends stand by a cafe window.",
        motion="She whips the camera 360 degrees around the room.",
    )
    findings = [
        GlitchFinding(
            shot_id=shot.id,
            field="motion_prompt",
            rule_id="unreliable_camera_move",
            matched="whips the camera 360",
            reason="Unreliable camera move.",
            rewrite_guidance="Use one steady motion beat.",
        )
    ]
    sanitizing_llm = _StubLLM(
        {
            "shots": [
                {
                    "id": shot.id,
                    "still_prompt": shot.still_prompt,
                    # Control/zero-width chars stripped by ShotSpec._clean_prose.
                    "motion_prompt": "She pauses\x00 and\u200b sets the cup down calmly.",
                    "motion_facts": {"actor_contact": False, "state_change": True},
                }
            ]
        }
    )
    rewritten = rewrite_flagged_shots([(shot, findings)], sanitizing_llm)  # type: ignore[arg-type]
    assert rewritten == [shot.id]
    facts = current_motion_facts(shot.spec)
    assert facts is not None
    assert facts.actor_contact is False
    assert facts.state_change is True

    # Prose longer than 480 chars (bounded by ShotSpec._clean_prose) must also stay fresh.
    overlong_llm = _StubLLM(
        {
            "shots": [
                {
                    "id": shot.id,
                    "still_prompt": shot.still_prompt,
                    "motion_prompt": "She slowly steadies the cup on the counter. " * 15,
                    "motion_facts": {"actor_contact": False, "state_change": False},
                }
            ]
        }
    )
    rewritten_long = rewrite_flagged_shots([(shot, findings)], overlong_llm)  # type: ignore[arg-type]
    assert rewritten_long == [shot.id]
    facts_long = current_motion_facts(shot.spec)
    assert facts_long is not None
    assert facts_long.actor_contact is False
    assert facts_long.state_change is False
