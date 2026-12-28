# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Comprehensive tests for Sprint 2 mvdirector v2.0 compiler (Decide -> Resolve -> Render)."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.bench.canary_corpus import CANARY_TRACKS, build_canary_manifest
from mvdirector.bench.prompt_lint import lint_shot_prompts
from mvdirector.bench.prompt_snapshots import snapshot_corpus
from mvdirector.comfy.profiles import ProfileCapabilities, PromptDialectSpec
from mvdirector.config import RetryConfig
from mvdirector.models import (
    AudioSlice,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    RawPromptOverride,
    RuleProposal,
    Shot,
    ShotSpec,
    ShotType,
)
from mvdirector.planning import prompts
from mvdirector.planning.renderer import (
    render_motion_prompt,
    render_negative_prompt,
    render_still_prompt,
)
from mvdirector.planning.resolver import (
    PRIORITY_SECTION_ARC,
    PRIORITY_USER,
    PromptOverlay,
    ResolveContext,
    resolve_shot_intent,
    validate_rule_proposal,
)
from mvdirector.retry import RetryPolicy


def test_v2_compiler_achieves_zero_lint_errors_across_entire_15_song_canary_corpus() -> None:
    snap = snapshot_corpus(version="v2_canary_check", include_typed_fields=True)
    assert snap.summary["manifests"] == 15
    assert snap.summary["total_shots"] == 90
    assert snap.summary["error_count"] == 0, snap.summary
    assert snap.summary["warning_count"] == 0, snap.summary
    assert snap.summary["gothic_tracks"] == 3
    assert snap.summary["gothic_errors"] == 0
    assert snap.summary["held_out_tracks"] == 5
    assert snap.summary["held_out_errors"] == 0
    assert float(snap.summary["still_words_max"]) <= 150
    assert float(snap.summary["motion_words_max"]) <= 70


def test_tier0_hard_constraints_clamp_user_overrides_and_explain_reason() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    lip_shot = manifest.shots[1]  # LIPSYNC
    user_wide = PromptOverlay(
        source="user_edit",
        priority=PRIORITY_USER,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.REAR,
        camera_move=CameraMove.ORBIT,
    )
    stationary_caps = ProfileCapabilities(modality="video", supports_camera_motion=False)
    resolved = resolve_shot_intent(
        manifest,
        lip_shot,
        overlays=[user_wide],
        context=ResolveContext(capabilities=stationary_caps),
    )
    assert resolved.framing is Framing.MEDIUM_CLOSE
    assert resolved.face_visibility is FaceVisibilityMode.FRONTAL
    assert resolved.camera_move is CameraMove.STATIC
    assert len(resolved.clamps) == 3
    by_axis = {c.axis: c for c in resolved.clamps}
    assert by_axis["framing"].constraint == "lipsync_framing_floor"
    assert "Lip-Sync" in by_axis["framing"].reason
    assert by_axis["camera_move"].constraint == "model_capabilities"


def test_raw_override_never_bypasses_tier0_content_safety() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[0].model_copy(
        update={
            "raw_override": RawPromptOverride(
                still="UNSAFE_TEST_TOKEN custom scene",
                bypass_structured_render=True,
            )
        }
    )

    def _reject_unsafe(text: str) -> None:
        if "UNSAFE_TEST_TOKEN" in text:
            raise ValueError("blocked by content safety")

    with pytest.raises(ValueError, match="blocked by content safety"):
        resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(content_safety_checker=_reject_unsafe),
        )


def test_exterior_set_never_inherits_indoor_candle_lighting_while_gothic_interior_keeps_it() -> (
    None
):
    manifest = build_canary_manifest(CANARY_TRACKS[8], include_typed_fields=False)  # gothic waltz
    # Force bible lighting to indoor candles and leave set.lighting empty so exterior guard runs.
    manifest.visual_bible.lighting = "warm indoor candlelight and flickering chandelier"
    manifest.visual_bible.settings[0].is_exterior = True
    manifest.visual_bible.settings[0].lighting = ""
    manifest.visual_bible.settings[1].is_exterior = False
    manifest.visual_bible.settings[1].lighting = ""

    ext_shot = manifest.shots[0]  # Misty Stone Courtyard (exterior)
    int_shot = manifest.shots[1]  # Candlelit Conservatory (interior)

    ext_still = prompts.compose_still_prompt(manifest, ext_shot)
    int_still = prompts.compose_still_prompt(manifest, int_shot)

    assert "candlelight" not in ext_still.lower()
    assert "chandelier" not in ext_still.lower()
    assert "candlelight" in int_still.lower()


def test_diegetic_text_suppresses_no_text_overlays_in_frame_suffix_and_negatives() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[5], include_typed_fields=True)
    shot = manifest.shots[0].model_copy(
        update={
            "spec": ShotSpec(
                framing=Framing.WIDE,
                still_scene="Neon marquee glowing above the street entrance.",
                diegetic_text="OPEN LATE",
            )
        }
    )
    dialect = PromptDialectSpec(
        frame_suffix=(
            "Single {aspect} cinematic film still (no borders, no split panels, no text overlays)."
        ),
        suppress_no_text_when_diegetic=True,
        negative_style="keywords",
    )
    resolved = resolve_shot_intent(manifest, shot, context=ResolveContext(dialect=dialect))
    still_p = render_still_prompt(resolved, dialect=dialect, aspect="16:9")
    neg_p = render_negative_prompt(resolved, dialect=dialect)

    assert '"OPEN LATE"' in still_p
    assert "no text overlays" not in still_p.lower()
    assert "text overlay" not in neg_p.lower()
    assert lint_shot_prompts(manifest, shot, still_prompt=still_p, motion_prompt="") == []


def test_dialect_field_order_weak_at_and_lyric_safe_motion_avoid_push_in_in() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[2], include_typed_fields=True)
    shot = manifest.shots[4].model_copy(
        update={
            "spec": ShotSpec(
                framing=Framing.WIDE,
                camera_move=CameraMove.ORBIT,
                still_scene="Performer crosses the stage floor.",
                motion_action="Performer executes a rapid spin and tosses the strap.",
            )
        }
    )
    dialect = PromptDialectSpec(
        field_order=["style", "framing", "scene"],
        weak_at=["rapid_spin", "fine_hand_object_handoff"],
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
    )
    lyric_safe = PromptOverlay(
        source="lyric_safe", priority=PRIORITY_SECTION_ARC, lyric_safe_motion=True
    )
    resolved = resolve_shot_intent(
        manifest, shot, overlays=[lyric_safe], context=ResolveContext(dialect=dialect)
    )
    assert resolved.camera_move is CameraMove.SLOW_PUSH_IN
    still_p = render_still_prompt(resolved, dialect=dialect)
    motion_p = render_motion_prompt(resolved, dialect=dialect)

    assert still_p.startswith("Style:")
    assert "push-in-in" not in motion_p.lower()
    assert "rapid spin" not in motion_p.lower()
    assert "controlled quarter-turn" in motion_p.lower()
    assert "holds steadily" in motion_p.lower()


def test_section_scoped_rules_never_leak_across_sections() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    manifest.visual_bible.section_rules = {
        "chorus": ["Emphasize kinetic sunlit sparkle across moving surfaces."],
        "verse": ["Keep backgrounds calm and uncluttered behind lead."],
    }
    verse_resolved = resolve_shot_intent(manifest, manifest.shots[1])  # section="verse"
    chorus_resolved = resolve_shot_intent(manifest, manifest.shots[3])  # section="chorus"

    assert any("uncluttered" in r for r in verse_resolved.active_rules)
    assert all("kinetic sunlit sparkle" not in r for r in verse_resolved.active_rules)
    assert any("kinetic sunlit sparkle" in r for r in chorus_resolved.active_rules)
    assert all("uncluttered" not in r for r in chorus_resolved.active_rules)


def test_prose_axis_trespass_rule_flags_contradicting_spec_prose() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[1], include_typed_fields=True)
    bad_shot = manifest.shots[2].model_copy(
        update={
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                camera_move=CameraMove.STATIC,
                still_scene="Wide shot of the microphone resting on concrete.",
                motion_action="Camera orbits swiftly while singing open-mouthed lyrics.",
            )
        }
    )
    issues = lint_shot_prompts(manifest, bad_shot, still_prompt="", motion_prompt="")
    rules = [i.rule for i in issues]
    assert rules.count("prose_axis_trespass") >= 2


def test_budgeted_qc_retry_enforces_field_cap_shot_cap_cost_cap_and_cycle_guard() -> None:
    from mvdirector.models import (
        AssetKind,
        Attempt,
        CheckResult,
        CheckStatus,
        QCReport,
        RetryStrategy,
    )
    from mvdirector.retry import RetryAction

    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[1]
    shot.type = ShotType.PERFORMANCE
    shot.framing = Framing.MEDIUM
    if shot.spec is not None:
        shot.spec = shot.spec.model_copy(update={"framing": Framing.MEDIUM})

    actions = [
        RetryAction(framing=Framing.CLOSE_UP),
        RetryAction(framing=Framing.MEDIUM_CLOSE),
        RetryAction(drop_plate=True),
        RetryAction(still_scene="Performer stands calmly beside warm stage lamps."),
    ]
    idx = 0

    class _SeqLLM:
        def complete_json(self, *, system: str, content: Any, schema: Any) -> Any:
            nonlocal idx
            del system, content, schema
            act = actions[min(idx, len(actions) - 1)]
            idx += 1
            return act

    policy = RetryPolicy(
        RetryConfig(
            strategies=[RetryStrategy.REWRITE_PROMPT],
            max_edits_per_field=2,
            max_qc_retries_per_shot=3,
            max_qc_cost_per_shot_usd=0.50,
            in_place_repair=False,
        ),
        project_seed=42,
        llm=_SeqLLM(),  # type: ignore[arg-type]
    )

    def _add_fail(num: int) -> None:
        shot.still.attempts.append(
            Attempt(
                number=num,
                strategy=RetryStrategy.INITIAL if num == 1 else RetryStrategy.REWRITE_PROMPT,
                seed=num,
                prompt="p",
                path=f"a{num}.png",
                qc=QCReport(
                    passed=False,
                    score=0.4,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="framing off",
                        )
                    ],
                ),
            )
        )

    _add_fail(1)
    p1 = policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.15)
    assert p1.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.still.retry_override is not None
    assert shot.still.retry_override.framing is Framing.CLOSE_UP
    policy.record_qc_retry_cost(shot, 0.15)

    # Cycle guard rejects reverting to already-applied (retry_override.framing=close_up).
    ok_cycle, msg_cycle = policy.can_apply_structural_edit(
        shot, "retry_override.framing", "close_up"
    )
    assert ok_cycle is False
    assert "Cycle guard" in msg_cycle

    # Second distinct framing edit succeeds (hits max_edits_per_field=2).
    _add_fail(2)
    policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.15)
    assert shot.still.retry_override.framing is Framing.MEDIUM_CLOSE
    policy.record_qc_retry_cost(shot, 0.15)
    ok_field_cap, msg_field = policy.can_apply_structural_edit(
        shot, "retry_override.framing", "wide"
    )
    assert ok_field_cap is False
    assert "max_edits_per_field" in msg_field

    # Cost cap blocks edit exceeding $0.50 cumulative.
    ok_cost, msg_cost = policy.can_apply_structural_edit(
        shot, "retry_override.drop_plate", "true", estimated_cost_usd=0.25
    )
    assert ok_cost is False
    assert "max_qc_cost_per_shot_usd" in msg_cost

    # Third total edit within cost cap succeeds -> hits max_qc_retries_per_shot=3.
    _add_fail(3)
    policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.10)
    assert shot.still.retry_override.drop_plate is True
    policy.record_qc_retry_cost(shot, 0.10)
    ok_shot_cap, msg_shot = policy.can_apply_structural_edit(
        shot, "still_scene", "New scene", estimated_cost_usd=0.05
    )
    assert ok_shot_cap is False
    assert "max_qc_retries_per_shot" in msg_shot

    # Fourth attempt falls back to NEW_SEED without mutating state.
    _add_fail(4)
    p4 = policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.05)
    assert p4.strategy is RetryStrategy.NEW_SEED


def test_system_prompts_are_compact_and_debiased() -> None:
    assert len(prompts.BIBLE_SYSTEM.split()) < 600
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert len(prompts.AUDIO_LISTEN_SYSTEM.split()) < 200
    # Verify zero vendor/model names in core prompts (model-agnostic OSS rule).
    for name in ("ltx", "wan", "flux", "claude", "chatgpt", "gemini", "kling", "qwen"):
        assert name not in prompts.BIBLE_SYSTEM.lower()
        assert name not in prompts.SHOTS_SYSTEM.lower()
        assert name not in prompts.AUDIO_LISTEN_SYSTEM.lower()


def test_rule_proposal_validation_gates_bad_rules() -> None:
    good = RuleProposal(
        scope="section",
        target="chorus",
        category="lighting",
        directive="Keep outdoor daylight crisp with natural sky bounce.",
    )
    ok, errs = validate_rule_proposal(good)
    assert ok is True and errs == []

    bad = RuleProposal(
        scope="section",
        target="",
        category="composition",
        directive="[PIN:x] " + "word " * 40,
    )
    ok_bad, errs_bad = validate_rule_proposal(bad)
    assert ok_bad is False
    assert len(errs_bad) >= 2


def test_tier0_content_safety_screens_all_overlays_and_active_rules() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[1]  # LIPSYNC so beat_rest_note is active too
    shot.spec = ShotSpec(
        framing=Framing.MEDIUM_CLOSE,
        still_scene="Lead stands near the sunny terrace rail.",
        motion_action="Lead nods smoothly to the groove.",
    )

    def _reject_banned(text: str) -> None:
        if "FORBIDDEN_PAYLOAD" in text:
            raise ValueError("Blocked by Tier 0 safety")

    overlay_cases = [
        PromptOverlay(
            source="ov", priority=PRIORITY_SECTION_ARC, style_override="FORBIDDEN_PAYLOAD"
        ),
        PromptOverlay(
            source="ov", priority=PRIORITY_SECTION_ARC, character_demeanor="FORBIDDEN_PAYLOAD"
        ),
        PromptOverlay(
            source="ov", priority=PRIORITY_SECTION_ARC, lighting_note="FORBIDDEN_PAYLOAD"
        ),
        PromptOverlay(
            source="ov", priority=PRIORITY_SECTION_ARC, beat_rest_note="FORBIDDEN_PAYLOAD"
        ),
    ]
    for ov in overlay_cases:
        with pytest.raises(ValueError, match="Tier 0 safety"):
            resolve_shot_intent(
                manifest,
                shot,
                overlays=[ov],
                context=ResolveContext(content_safety_checker=_reject_banned),
            )

    with pytest.raises(ValueError, match="Tier 0 safety"):
        resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(
                extra_learned_rules=("Always include FORBIDDEN_PAYLOAD",),
                content_safety_checker=_reject_banned,
            ),
        )

    bad_atm_shot = shot.model_copy(deep=True)
    assert bad_atm_shot.spec is not None
    bad_atm_shot.spec.atmosphere_cue = "FORBIDDEN_PAYLOAD drifting overhead"
    with pytest.raises(ValueError, match="Tier 0 safety"):
        resolve_shot_intent(
            manifest,
            bad_atm_shot,
            context=ResolveContext(content_safety_checker=_reject_banned),
        )


def test_rule_based_cutaway_and_fallback_populate_clean_shot_spec() -> None:
    from mvdirector.planning.planner import _apply_rule_based, apply_rule_based_cutaway

    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    broll = Shot(
        id="s_broll",
        index=1,
        start=4.0,
        end=8.0,
        audio_slice=AudioSlice(path="audio/s_broll.wav", start=4.0, end=8.0, head_handle=0.0),
        num_frames=96,
        section="verse",
        type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        intensity=0.5,
        setting=manifest.visual_bible.settings[0].name,
    )
    apply_rule_based_cutaway(broll, bible=manifest.visual_bible)
    assert broll.spec is not None
    assert broll.spec.camera_move is CameraMove.SLOW_PUSH_IN
    assert broll.spec.face_visibility is FaceVisibilityMode.NONE
    assert "push-in" not in broll.spec.motion_action.lower()
    resolved = resolve_shot_intent(manifest, broll, context=ResolveContext())
    still = render_still_prompt(resolved)
    motion = render_motion_prompt(resolved)
    assert motion.lower().count("push-in") == 1
    assert lint_shot_prompts(manifest, broll, still_prompt=still, motion_prompt=motion) == []

    perf = broll.model_copy(update={"id": "s_perf", "type": ShotType.PERFORMANCE, "spec": None})
    _apply_rule_based(perf, bible=manifest.visual_bible)
    assert perf.spec is not None
    assert perf.spec.still_scene
    assert perf.spec.motion_action
    perf_res = resolve_shot_intent(manifest, perf, context=ResolveContext())
    perf_issues = lint_shot_prompts(
        manifest,
        perf,
        still_prompt=render_still_prompt(perf_res),
        motion_prompt=render_motion_prompt(perf_res),
    )
    assert perf_issues == []


def test_planner_strips_prose_axis_trespass_into_clean_shot_spec() -> None:
    from mvdirector.planning.planner import _clean_spec_motion_action, _clean_spec_still_scene

    assert _clean_spec_still_scene("Medium close-up of a violinist smiling by sunlit windows.") == (
        "A violinist smiling by sunlit windows."
    )
    assert _clean_spec_still_scene("Wide establishing shot, rain-slicked harbor pier at dawn.") == (
        "Rain-slicked harbor pier at dawn."
    )
    # Normal scene prose without framing keywords passes through untouched.
    clean_scene = "Two dancers trade quick footwork across the chalk-marked courtyard."
    assert _clean_spec_still_scene(clean_scene) == clean_scene

    cleaned_motion = _clean_spec_motion_action(
        "The drummer leans forward into the snare roll while the camera orbits smoothly. "
        "Mouth closed, not singing."
    )
    assert "camera orbits" not in cleaned_motion.lower()
    assert "mouth closed" not in cleaned_motion.lower()
    assert "drummer leans forward" in cleaned_motion.lower()

    # Pure camera-only prose degrades to safe physical fallback rather than empty string.
    assert _clean_spec_motion_action("Slow push-in. Static camera.") == (
        "Natural, subtle movement in frame."
    )


def test_vocal_closeups_and_guidance_emit_zero_chin_collar_face_hand_prohibitions() -> None:
    import re

    from mvdirector.audio.genre import DIRECTING_SPECS
    from mvdirector.models import MotionFacts, shot_prose_fingerprint, update_shot_spec
    from mvdirector.planning import glitch_guard, planner, prompt_lint, prompt_repair
    from mvdirector.planning.renderer import _CLOSEUP_LOWER_BODY_STAGING_RE

    forbidden_re = re.compile(
        r"\b(?:"
        r"below[- ]?(?:the\s+)?(?:chin|collar)(?:\s+(?:height|level))?"
        r"|no\s+hands?\s+(?:near|at|by|touching)\s+(?:the\s+)?(?:face|chin|collar|mouth)"
        r"|hands?\s+(?:near|away\s+from)\s+(?:the\s+)?(?:face|chin|collar)"
        r"|keep\s+hands?[^.;\n]{0,35}\b(?:chin|collar|face)\b"
        r")\b",
        re.IGNORECASE,
    )

    # 1. Compiled still and motion prompts across all canary genres/styles on vocal close-ups.
    for track in CANARY_TRACKS:
        manifest = build_canary_manifest(track, include_typed_fields=True)
        for shot in manifest.shots:
            if shot.type is not ShotType.LIPSYNC:
                continue
            for framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
                for hands_in_frame in (False, True):
                    probe = shot.model_copy(deep=True)
                    probe.framing = framing
                    assert probe.spec is not None
                    probe.spec.framing = framing
                    probe.spec.face_visibility = FaceVisibilityMode.FRONTAL
                    probe.spec.motion_facts = MotionFacts(
                        prose_hash=shot_prose_fingerprint(
                            probe.spec.still_scene, probe.spec.motion_action
                        ),
                        people_visible=True,
                        action_zone="face",
                        hands_in_frame=hands_in_frame,
                        head_moves=False,
                        rhythmic_gesture=False,
                        travel="none",
                        speaks=True,
                    )
                    resolved = resolve_shot_intent(manifest, probe, context=ResolveContext())
                    still = render_still_prompt(resolved)
                    motion = render_motion_prompt(resolved)
                    assert not forbidden_re.search(still), f"{track.id} {shot.id} still: {still}"
                    assert not forbidden_re.search(motion), f"{track.id} {shot.id} motion: {motion}"
                    if hands_in_frame:
                        assert "hands relaxed, out of frame" not in motion.lower()
                    else:
                        assert "hands relaxed, out of frame" in motion.lower()

    # 2. Turnaround sheet prompts (grid, row, derived, state, seed) use affirmative posture cues.
    base_manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    for layout in ("grid", "row"):
        for text in (
            prompts.sheet_prompt(base_manifest, layout),
            prompts.derived_sheet_prompt(base_manifest, layout),
            prompts.state_sheet_prompt(
                base_manifest, base_manifest.character.wardrobe[0].id, layout
            ),
            prompts.seed_sheet_prompt(base_manifest, layout, include_grid_back=False),
        ):
            assert not forbidden_re.search(text), f"{layout}: {text}"
            assert "arms relaxed at sides, hands out of frame" in text.lower()

    # 3. Genre directing specs carry zero chin/collar/face-hand prohibitions and avoid
    # close-up lower-body/waist-prop lint clashes on lip-sync delivery guidance.
    for genre_name, spec in DIRECTING_SPECS.items():
        combined = f"{spec.performance_energy} {spec.lipsync_delivery}"
        assert not forbidden_re.search(combined), f"{genre_name}: {combined}"
        assert not _CLOSEUP_LOWER_BODY_STAGING_RE.search(spec.lipsync_delivery), genre_name
        assert not prompt_lint._CLOSEUP_WAIST_PROP_RE.search(spec.lipsync_delivery), genre_name
    assert "out of frame" in DIRECTING_SPECS["hiphop"].performance_energy.lower()
    assert "hands relaxed at the sides out of frame" in (
        DIRECTING_SPECS["hiphop"].lipsync_delivery.lower()
    )

    # 4. Glitch guard lipsync_mouth_obstruction rewrite guidance is strictly affirmative and
    # must not instruct close-up rewrites to emit lower-body/waist-prop lint triggers.
    mouth_rule = next(
        r for r in glitch_guard.GLITCH_RULES if r.rule_id == "lipsync_mouth_obstruction"
    )
    assert not forbidden_re.search(mouth_rule.rewrite_guidance)
    assert "hands relaxed at the sides out of frame" in mouth_rule.rewrite_guidance.lower()
    assert not _CLOSEUP_LOWER_BODY_STAGING_RE.search(mouth_rule.rewrite_guidance)
    assert not prompt_lint._CLOSEUP_WAIST_PROP_RE.search(mouth_rule.rewrite_guidance)

    # 5. End-to-end Pass B repair accepts a close-up rewrite following mouth-obstruction guidance.
    repair_manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    repair_shot = next(s for s in repair_manifest.shots if s.type is ShotType.LIPSYNC)
    update_shot_spec(
        repair_shot,
        framing=Framing.CLOSE_UP,
        still_scene="Lead covers her mouth with one hand while turning away from the lens.",
        motion_action="Lead sings into the beat.",
    )
    repair_manifest.shots = [repair_shot]

    class _RewriteFollowingGuidanceLLM:
        def complete_json(self, *, system: str, content: object, schema: Any, **kwargs: Any) -> Any:
            del system, content, kwargs
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": repair_shot.id,
                            "still_prompt": (
                                "Lead faces the camera in a clear open portrait, "
                                "hands relaxed at the sides out of frame."
                            ),
                            "motion_prompt": (
                                "Lead sings directly to camera with hands relaxed at the sides "
                                "out of frame."
                            ),
                        }
                    ]
                }
            )

    repair_report = prompt_repair.repair_manifest_prompts(
        repair_manifest,
        llm=_RewriteFollowingGuidanceLLM(),  # type: ignore[arg-type]
        include_bible=False,
        include_asset_prompts=False,
    )
    assert repair_report.pass_b_repaired_shot_ids == [repair_shot.id]
    assert repair_report.pass_b_rolled_back_shot_ids == []

    # 6. Rapid vocal delivery + hip-hop batch guidance uses affirmative lower-frame posture cues.
    captured_prompts: list[str] = []

    class _CaptureLLM:
        def complete_json(self, *, system: str, content: list[dict[str, object]], schema, **kwargs):
            del system, kwargs
            captured_prompts.append(
                "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
            )
            return schema.model_validate({"shots": []})

    rapid_manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    rapid_shot = next(s for s in rapid_manifest.shots if s.type is ShotType.LIPSYNC)
    rapid_shot.lyrics = (
        "running through the static every millisecond spitting rhythm automatic tonight"
    )
    rapid_shot.end = rapid_shot.start + 3.0
    planner._ask_for_batch(
        rapid_manifest,
        [rapid_shot],
        0,
        None,
        None,
        _CaptureLLM(),  # type: ignore[arg-type]
        style_text="high-energy hiphop rap performance",
    )
    assert len(captured_prompts) == 1
    batch_prompt = captured_prompts[0]
    assert "RAPID VOCAL DELIVERY GUIDANCE" in batch_prompt
    assert not forbidden_re.search(batch_prompt)
    assert "hands relaxed at the sides out of frame" in batch_prompt.lower()
    rapid_line = next(
        line for line in batch_prompt.splitlines() if "RAPID VOCAL DELIVERY GUIDANCE" in line
    )
    assert not _CLOSEUP_LOWER_BODY_STAGING_RE.search(rapid_line)
    assert not prompt_lint._CLOSEUP_WAIST_PROP_RE.search(rapid_line)
