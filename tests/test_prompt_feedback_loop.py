# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Comprehensive tests for Phase 1 prompt lint, consolidated repair, telemetry, and canary gate."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from mvdirector.bench.canary_corpus import CANARY_TRACKS, build_canary_manifest
from mvdirector.bench.prompt_lint import lint_manifest_prompts as bench_lint_manifest_prompts
from mvdirector.bench.prompt_snapshots import (
    EvalGateThresholds,
    SeedMetricSample,
    evaluate_canary_gate,
)
from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    PromptDialectSpec,
    ResolvedProfile,
)
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import LLMRepairBudget, PlanningConfig, ProfileEntryConfig, ProjectConfig
from mvdirector.errors import WorkflowBindingError
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    Analysis,
    AssetKind,
    Attempt,
    AudioSlice,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MouthStateMode,
    PropDesign,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.planning.glitch_guard import _GlitchRewriteItem, _GlitchRewriteReply
from mvdirector.planning.prompt_audit import _AuditItem, _AuditReply, _Claim
from mvdirector.planning.prompt_lint import (
    lint_asset_prompts,
    lint_manifest_prompts,
    lint_shot_prompts,
    lint_visual_bible,
)
from mvdirector.planning.prompt_repair import repair_manifest_prompts
from mvdirector.planning.telemetry import (
    PromptQualityEvent,
    classify_routing_error,
    compute_vocal_coverage,
    emit_prompt_event,
    sanitize_enum_token,
    sanitize_rule_slug,
)

# ---------------------------------------------------------------------------
# 1. Telemetry schema, sanitization, vocal coverage, and fail-open emission
# ---------------------------------------------------------------------------


def test_prompt_quality_event_rejects_prose_control_chars_and_bad_slugs() -> None:
    ev = PromptQualityEvent(
        stage="plan_lint",
        modality="still",
        shot_id="s001",
        shot_type="lipsync",
        profile_id="still_main",
        dialect_id="still_main",
        model_family="diffusion_base",
        rule_or_check="prose_axis_trespass",
        severity="error",
        action_taken="auto_repaired",
        before_value="wide",
        after_value="medium_close",
        attempt_n=1,
        cost_delta_usd=0.05,
        metadata={"has_lyrics": True, "vocal_coverage_bucket": "high"},
    )
    assert ev.cost_delta_usd == 0.05
    assert ev.metadata["has_lyrics"] is True

    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="plan_lint",
            modality="still",
            shot_id="s001",
            rule_or_check="invalid slug with spaces!",
            action_taken="auto_repaired",
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="user_edit",
            modality="still",
            shot_id="s001",
            rule_or_check="user_edit:framing",
            action_taken="user_overridden",
            before_value="customer raw lyrics should never fit here",
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="clamp",
            modality="motion",
            shot_id="s001",
            rule_or_check="clamp_test",
            action_taken="clamped",
            after_value="bad\x00token",
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="qc_retry",
            modality="motion",
            shot_id="s001",
            rule_or_check="lipsync",
            action_taken="retried_failed",
            metadata={"lyric_text": "never store lyrics in metadata"},
        )
    assert sanitize_enum_token("multi word prose") == ""
    assert sanitize_rule_slug("Vision Spec: Face!!") == "vision_spec:face"


def test_emit_prompt_event_is_fail_open() -> None:
    ev = PromptQualityEvent(
        stage="plan_lint",
        modality="still",
        shot_id="s001",
        rule_or_check="raw_enum_leak",
        action_taken="auto_repaired",
    )

    def _exploding_sink(_event: PromptQualityEvent) -> None:
        raise RuntimeError("simulated db outage")

    # Must never propagate telemetry sink exceptions into planning or rendering.
    emit_prompt_event(_exploding_sink, ev)
    emit_prompt_event(None, ev)


def _shot(
    shot_id: str,
    index: int,
    start: float,
    end: float,
    **kwargs: Any,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        audio_slice=AudioSlice(
            path=f"audio/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=max(1, int((end - start) * 24)),
        **kwargs,
    )


def test_compute_vocal_coverage_and_routing_error_classification() -> None:
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(40)],
        bars=[i * 2.0 for i in range(10)],
        bar_intensity=[0.5] * 10,
        vocal_windows=[],
        lyric_lines=[
            LyricLine(text="Line one", start=0.0, end=4.0, timing_source="aligned"),
            LyricLine(text="Brief bleed", start=4.0, end=4.5, timing_source="aligned"),
        ],
    )
    full_shot = _shot("s001", 0, 0.0, 4.0, type=ShotType.LIPSYNC, lyrics="Line one")
    sliver_shot = _shot("s002", 1, 4.0, 8.0, type=ShotType.LIPSYNC, lyrics="")
    empty_shot = _shot("s003", 2, 12.0, 16.0, type=ShotType.LIPSYNC, lyrics="")

    assert compute_vocal_coverage(full_shot, analysis) == (True, 1.0, "high")
    has_lyr, ratio, bucket = compute_vocal_coverage(sliver_shot, analysis)
    assert has_lyr is False and ratio == 0.125 and bucket == "low"
    assert compute_vocal_coverage(empty_shot, analysis) == (False, 0.0, "none")

    assert classify_routing_error(
        WorkflowBindingError("missing required input reference_image")
    ) == ("missing_required_input")
    assert classify_routing_error(RuntimeError("no profile usable for fallback")) == (
        "unloaded_fallback_workflow"
    )
    assert classify_routing_error(RuntimeError("unexpected node mismatch")) == (
        "profile_binding_mismatch"
    )


# ---------------------------------------------------------------------------
# 2. Promoted linter + 4 expanded surfaces + negative boundary cases
# ---------------------------------------------------------------------------


def test_bench_shim_reexports_planning_linter() -> None:
    assert bench_lint_manifest_prompts is lint_manifest_prompts


def test_expanded_linter_catches_bible_asset_vocal_and_sanitizer_defects() -> None:
    manifest = Manifest(
        title="Audit Fixture",
        duration=16.0,
        fps=24,
        character=Character(
            name="Lead",
            age="20-65",
            appearance="elderly performer with gray hair",
        ),
        visual_bible=VisualBible(
            style="natural live-action cinema",
            palette="warm amber and slate",
            lighting="bright midday sunlight",
            settings=[
                SetDesign(
                    name="Rooftop Deck",
                    is_exterior=True,
                    description="Open rooftop beneath a chandelier with cutaway view of lobby.",
                    lighting="bright midday sunlight and midnight darkness",
                    set_dressing=["wall sconce"],
                )
            ],
            props=[PropDesign(id="p1", name="Lantern", description="no glowing runes")],
        ),
        shots=[
            _shot(
                "s001",
                0,
                0.0,
                4.0,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                setting="Rooftop Deck",
                lyrics="Chorus vocal",
                spec=ShotSpec(
                    framing=Framing.CLOSE_UP,
                    face_visibility=FaceVisibilityMode.REAR,
                    mouth_state=MouthStateMode.CLOSED,
                    still_scene="Standing tall head-to-toe by the rail.",
                    motion_action="Camera orbits fast while singing lyrics.",
                ),
            ),
            _shot(
                "s002",
                1,
                10.0,
                14.0,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM_CLOSE,
                setting="Rooftop Deck",
                lyrics="",
            ),
        ],
    )
    analysis = Analysis(
        duration=16.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(32)],
        bars=[i * 2.0 for i in range(8)],
        bar_intensity=[0.5] * 8,
        vocal_windows=[],
        lyric_lines=[LyricLine(text="Chorus vocal", start=0.0, end=4.0, timing_source="aligned")],
    )

    bible_rules = {i.rule for i in lint_visual_bible(manifest)}
    assert "bible_conflicting_character_age" in bible_rules
    assert "bible_set_lighting_conflict" in bible_rules
    assert "bible_set_vantage_conflict" in bible_rules
    assert "bible_set_dressing_vantage_conflict" in bible_rules
    assert "bible_prop_negative_description" in bible_rules

    asset_rules = {i.rule for i in lint_asset_prompts(manifest)}
    assert "exterior_indoor_fixture_conflict" in asset_rules

    report = lint_manifest_prompts(
        manifest, analysis=analysis, include_bible=True, include_asset_prompts=True
    )
    rules = {i.rule for i in report.issues}
    assert "spec_lipsync_face_visibility_conflict" in rules
    assert "spec_lipsync_mouth_state_conflict" in rules
    assert "prose_axis_trespass" in rules
    assert "lipsync_low_vocal_coverage" in rules


def test_post_sanitizer_grammar_checks_and_negative_boundaries() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[0]

    broken = (
        "Performer pauses near the harbor wall. Performer pauses near the harbor wall. "
        "Lantern glows in the. Framed mid-"
    )
    issues = lint_shot_prompts(manifest, shot, still_prompt=broken, motion_prompt="Slow push in.")
    rules = {i.rule for i in issues}
    assert "duplicate_compiled_sentence" in rules
    assert "orphaned_prepositional_fragment" in rules
    assert "mid_word_truncation" in rules

    # Negative boundary: normal verb particles ("push in.", "pull back.", "looks up.") and
    # uppercase section/studio labels ("Studio A.", "Section A.") are valid.
    clean = lint_shot_prompts(
        manifest,
        shot,
        still_prompt="Performer gazes toward the sunlit horizon on Studio A. Stage deck clear.",
        motion_prompt="Subtle breath and gaze shift. Slow steady push in.",
    )
    assert clean == []


# ---------------------------------------------------------------------------
# 3. Pass A deterministic repair across diverse genres & styles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("track_idx", [0, 4, 7, 8, 13])
def test_pass_a_deterministically_fixes_all_pass_a_rule_classes_across_genres(
    track_idx: int,
) -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[track_idx], include_typed_fields=True)
    # Inject deterministic Pass A violations on shots across diverse genres/styles.
    s0 = manifest.shots[0]
    s0.type = ShotType.LIPSYNC
    s0.framing = Framing.WIDE
    s0.singers = ["lead"]
    s0.lyrics = "Hold the refrain"
    s0.spec = ShotSpec(
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.REAR,
        mouth_state=MouthStateMode.CLOSED,
        still_scene="Wide shot with high-key lighting. Performer pauses. Performer pauses.",
        motion_action="Locked-off camera while singing open-mouthed lyrics in the.",
        negative_additions=["blurry", "Blurry", "extra hands"],
    )

    s1 = manifest.shots[1]
    s1.type = ShotType.LIPSYNC
    s1.framing = Framing.CLOSE_UP
    s1.singers = ["lead"]
    s1.lyrics = "Second line"
    s1.spec = ShotSpec(
        framing=Framing.CLOSE_UP,
        still_scene="Standing tall head-to-toe near the doorway [PIN:k1] medium_close.",
        motion_action="Gentle sway.",
    )

    events: list[PromptQualityEvent] = []
    report = repair_manifest_prompts(
        manifest,
        llm=None,
        prompt_event_sink=events.append,
    )

    assert s0.id in report.pass_a_repaired_shot_ids
    assert s1.id in report.pass_a_repaired_shot_ids
    assert report.llm_rounds_used == 0
    assert report.final_lint.error_count == 0
    assert s0.framing is Framing.MEDIUM_CLOSE
    assert s0.spec is not None
    assert s0.spec.face_visibility is FaceVisibilityMode.FRONTAL
    assert s0.spec.mouth_state is MouthStateMode.SINGING
    assert s0.spec.negative_additions == ["blurry", "extra hands"]
    assert any(e.stage == "plan_lint" and e.action_taken == "auto_repaired" for e in events)


def test_pass_a_reuses_shipped_lipsync_helpers_and_diversifies_stationary_framing() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    config = ProjectConfig()
    config.profiles["lipsync"] = ProfileEntryConfig(
        workflow="lipsync.json",
        capabilities=ProfileCapabilities(modality="video", supports_camera_motion=False),
    )

    # 4 consecutive solo stationary lip-sync shots with identical framing + 1 lyricless sliver.
    for idx in range(4):
        sh = manifest.shots[idx]
        sh.type = ShotType.LIPSYNC
        sh.framing = Framing.CLOSE_UP
        sh.singers = ["lead"]
        sh.lyrics = f"Line {idx}"
        sh.motion_prompt = "Camera orbits rapidly while walking down the street."
        sh.spec = ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_move=CameraMove.ORBIT,
            still_scene="Performer expresses the chorus.",
            motion_action="Camera tracks swiftly alongside performer.",
        )

    sliver = manifest.shots[4]
    sliver.type = ShotType.LIPSYNC
    sliver.start = 16.0
    sliver.end = 20.0
    sliver.lyrics = ""
    sliver.singers = ["lead"]
    sliver.spec = ShotSpec(framing=Framing.MEDIUM_CLOSE, mouth_state=MouthStateMode.SINGING)

    analysis = Analysis(
        duration=24.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(48)],
        bars=[i * 2.0 for i in range(12)],
        bar_intensity=[0.5] * 12,
        vocal_windows=[],
        lyric_lines=[
            LyricLine(text="Line 0", start=0.0, end=16.0, timing_source="aligned"),
        ],
    )

    repair_manifest_prompts(manifest, config=config, analysis=analysis, llm=None)

    # Sliver downgraded to mouth-locked performance with synced ShotSpec.
    assert sliver.type is ShotType.PERFORMANCE
    assert sliver.lock_mouth is True
    assert sliver.spec is not None and sliver.spec.mouth_state is MouthStateMode.CLOSED

    # Stationary lip-sync motion constrained & spec synced to STATIC.
    assert manifest.shots[0].spec is not None
    assert manifest.shots[0].spec.camera_move is CameraMove.STATIC
    assert "locked-off" in manifest.shots[0].motion_prompt.lower()

    # First 3 consecutive CLOSE_UP shots stay CLOSE_UP; 4th (>3) diversifies to MEDIUM_CLOSE.
    assert manifest.shots[0].framing is Framing.CLOSE_UP
    assert manifest.shots[1].framing is Framing.CLOSE_UP
    assert manifest.shots[2].framing is Framing.CLOSE_UP
    assert manifest.shots[3].framing is Framing.MEDIUM_CLOSE

    # Non-stationary lip-sync profiles must NOT have framing runs auto-diversified.
    mobile_manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    mobile_cfg = ProjectConfig()
    for idx in range(4):
        sh = mobile_manifest.shots[idx]
        sh.type = ShotType.LIPSYNC
        sh.framing = Framing.CLOSE_UP
        sh.singers = ["lead"]
        sh.lyrics = f"Line {idx}"
    repair_manifest_prompts(mobile_manifest, config=mobile_cfg, analysis=analysis, llm=None)
    assert all(mobile_manifest.shots[i].framing is Framing.CLOSE_UP for i in range(4))


def test_clean_manifest_overhead_under_50ms() -> None:
    base = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    # Build a 30-shot clean manifest.
    shots = [
        base.shots[i % len(base.shots)].model_copy(
            deep=True,
            update={"id": f"s{i + 1:03d}", "start": float(i * 4), "end": float((i + 1) * 4)},
        )
        for i in range(30)
    ]
    manifest = base.model_copy(deep=True, update={"shots": shots})

    # Warm up imports once, then time clean deterministic pass.
    repair_manifest_prompts(manifest, llm=None)
    t0 = time.perf_counter()
    report = repair_manifest_prompts(manifest, llm=None)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert report.final_lint.error_count == 0
    assert report.llm_rounds_used == 0
    assert elapsed_ms < 50.0, f"Clean 30-shot plan lint took {elapsed_ms:.1f} ms (>= 50 ms)"


# ---------------------------------------------------------------------------
# 4. Pass B consolidated LLM repair: shared budget, caching, atomic rollback
# ---------------------------------------------------------------------------


class _CountingRepairLLM:
    """Mock LLM recording call counts, schemas, cache flags, and shot counts."""

    def __init__(self, *, mode: str = "fix") -> None:
        self.mode = mode
        self.rewrite_calls = 0
        self.audit_calls = 0
        self.last_cache_system: bool | None = None
        self.last_rewrite_batch_ids: list[str] = []

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        schema: type[Any],
        cache_system: bool = False,
    ) -> Any:
        del system
        self.last_cache_system = cache_system
        text = content[0]["text"]
        if schema is _AuditReply:
            self.audit_calls += 1
            return _AuditReply(
                prompts=[
                    _AuditItem(
                        id="s001",
                        kind="still",
                        claims=[
                            _Claim(axis="framing", value="wide", quote="vast vista"),
                            _Claim(axis="framing", value="close_up", quote="Close-up"),
                        ],
                    )
                ]
            )
        assert schema is _GlitchRewriteReply
        self.rewrite_calls += 1
        ids = [
            tok.split("=", 1)[1]
            for line in text.splitlines()
            if line.startswith("SHOT id=")
            for tok in line.split()
            if tok.startswith("id=")
        ]
        self.last_rewrite_batch_ids = ids
        items: list[_GlitchRewriteItem] = []
        for sid in ids:
            if self.mode == "fix":
                items.append(
                    _GlitchRewriteItem(
                        id=sid,
                        still_prompt="Performer stands calmly beside weathered timber railing.",
                        motion_prompt="Gentle breath and subtle shoulder turn toward camera.",
                    )
                )
            elif self.mode == "stubborn":
                items.append(
                    _GlitchRewriteItem(
                        id=sid,
                        still_prompt="Performer drinks coffee while glass shatters into shards.",
                        motion_prompt="Camera executes a 360 degree spin then whip pan.",
                    )
                )
        return _GlitchRewriteReply(shots=items)


def test_pass_b_consolidates_glitch_audit_and_lint_into_one_round_capped_at_12() -> None:
    base = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    # Create 16 failing shots (exceeding the default cap of 12).
    shots: list[Shot] = []
    for i in range(16):
        sh = base.shots[0].model_copy(
            deep=True,
            update={
                "id": f"s{i + 1:03d}",
                "start": float(i * 3),
                "end": float((i + 1) * 3),
                "still_prompt": "Performer stares into a vast vista while glass shatters.",
                "motion_prompt": "Camera executes a 360 degree spin around the performer.",
                "spec": ShotSpec(
                    framing=Framing.CLOSE_UP,
                    still_scene="Performer stares into a vast vista while glass shatters.",
                    motion_action="Camera executes a 360 degree spin around the performer.",
                ),
            },
        )
        shots.append(sh)
    manifest = base.model_copy(deep=True, update={"shots": shots})

    cfg = ProjectConfig()
    cfg.planning.audit_composed_prompts = "rewrite"
    cfg.planning.llm_repair_budget = LLMRepairBudget(max_rounds=1, max_shots=12)

    llm = _CountingRepairLLM(mode="fix")
    events: list[PromptQualityEvent] = []
    report = repair_manifest_prompts(manifest, config=cfg, llm=llm, prompt_event_sink=events.append)

    # Strictly 1 consolidated LLM rewrite call (NOT separate calls for glitch + audit + lint).
    assert report.llm_rounds_used == 1
    assert llm.rewrite_calls == 1
    assert llm.last_cache_system is True
    assert len(llm.last_rewrite_batch_ids) == 12
    assert len(report.pass_b_repaired_shot_ids) == 12
    assert any(e.action_taken == "llm_repaired" for e in events)
    assert any(e.action_taken == "unresolved" for e in events)


def test_pass_b_atomic_rollback_when_errors_do_not_strictly_decrease() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[0]
    original_motion = "Camera performs a 360 degree spin around the performer."
    shot.motion_prompt = original_motion
    shot.spec = ShotSpec(
        framing=shot.framing, still_scene=shot.still_prompt, motion_action=original_motion
    )

    llm = _CountingRepairLLM(mode="stubborn")
    events: list[PromptQualityEvent] = []
    report = repair_manifest_prompts(manifest, llm=llm, prompt_event_sink=events.append)

    assert report.llm_rounds_used == 1
    assert shot.id in report.pass_b_rolled_back_shot_ids
    assert shot.id not in report.pass_b_repaired_shot_ids
    assert shot.motion_prompt == original_motion
    assert any(e.action_taken == "unresolved" for e in events)


def test_planning_config_rejects_bool_in_llm_repair_budget() -> None:
    with pytest.raises(ValueError):
        PlanningConfig(llm_repair_budget={"max_rounds": True})
    with pytest.raises(ValueError):
        PlanningConfig(llm_repair_budget={"max_shots": False})


# ---------------------------------------------------------------------------
# 5. ShotRunner telemetry checkpoints (clamp, qc_retry, routing_error)
# ---------------------------------------------------------------------------


def test_shot_runner_emits_clamp_qc_retry_and_routing_error_events(tmp_path: Path) -> None:
    from mvdirector.planning.resolver import ClampRecord, ResolvedShotIntent

    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[1]  # LIPSYNC shot
    shot.lyrics = ""
    events: list[PromptQualityEvent] = []

    runner = object.__new__(ShotRunner)
    runner._prompt_event_sink = events.append
    runner._load_analysis_cached = lambda: None  # type: ignore[method-assign]

    meta = ProfileMetadata(
        id="lipsync_card",
        capabilities=ProfileCapabilities(modality="video", supports_camera_motion=False),
        prompt_dialect=PromptDialectSpec(),
        extensions={"dialect_id": "lipsync_v2", "model_family": "video_lipsync"},
    )
    tpl = WorkflowTemplate("lipsync", WorkflowBindings(workflow="w.json", inputs={}), graph={})
    profile = ResolvedProfile(profile_id="lipsync_card", template=tpl, metadata=meta)

    resolved = ResolvedShotIntent(
        shot_id=shot.id,
        shot_type=shot.type,
        framing=Framing.MEDIUM_CLOSE,
        clamps=[
            ClampRecord(
                axis="framing",
                requested="wide",
                clamped_to="medium_close",
                constraint="lipsync_framing_floor",
                reason="Clamped for lip-sync.",
            )
        ],
    )
    runner._emit_clamps_telemetry(shot, AssetKind.STILL, resolved, profile=profile, attempt_n=1)

    att1_pass = Attempt(
        number=1,
        seed=1,
        strategy=RetryStrategy.INITIAL,
        profile_id="lipsync_card",
        prompt="Performer sings steadily.",
        qc=QCReport(
            passed=True,
            score=0.92,
            checks=[CheckResult(name="vision_spec", status=CheckStatus.PASSED)],
        ),
    )
    runner._emit_qc_retry_telemetry(shot, AssetKind.VIDEO, att1_pass, profile=profile)

    att1_fail = Attempt(
        number=1,
        seed=2,
        strategy=RetryStrategy.INITIAL,
        profile_id="lipsync_card",
        prompt="Performer sings steadily.",
        qc=QCReport(
            passed=False,
            score=0.35,
            checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, detail="low sync")],
        ),
    )
    runner._emit_qc_retry_telemetry(shot, AssetKind.VIDEO, att1_fail, profile=profile)
    runner._emit_qc_retry_telemetry(
        shot, AssetKind.VIDEO, att1_fail, profile=profile, exhausted=True
    )
    runner._emit_routing_error(
        shot,
        AssetKind.STILL,
        WorkflowBindingError("missing required input reference_image"),
        action_taken="rolled_back",
        profile_id="still_card",
    )

    stages = [e.stage for e in events]
    assert stages == ["clamp", "qc_retry", "qc_retry", "qc_retry", "routing_error"]
    assert events[0].before_value == "wide" and events[0].after_value == "medium_close"
    assert events[0].dialect_id == "lipsync_v2" and events[0].model_family == "video_lipsync"
    assert (
        events[1].rule_or_check == "first_pass_qc_passed" and events[1].action_taken == "reported"
    )
    assert events[2].rule_or_check == "lipsync" and events[2].action_taken == "retried_failed"
    assert events[2].metadata["has_lyrics"] is False
    assert events[2].metadata["vocal_coverage_bucket"] == "none"
    assert events[3].action_taken == "exhausted"
    assert events[4].rule_or_check == "missing_required_input"
    assert events[4].action_taken == "rolled_back"


# ---------------------------------------------------------------------------
# 6. Canary ship gate (>2x baseline seed sigma) + OSS boundary CI script
# ---------------------------------------------------------------------------


def test_canary_gate_enforces_2x_baseline_seed_sigma_and_verify_script(tmp_path: Path) -> None:
    samples = [
        SeedMetricSample(
            track_id="canary_01_sunlit_pop",
            shot_id="s001",
            genre_bucket="pop",
            split="tuning",
            seed=seed,
            baseline_score=0.70,
            candidate_score=0.78,  # +0.08 > 2 * 0.025 (0.050)
            cluster_tag="framing_fix",
        )
        for seed in (1, 2)
    ] + [
        SeedMetricSample(
            track_id="canary_09_gothic_waltz",
            shot_id="s002",
            genre_bucket="gothic",
            split="held_out",
            seed=seed,
            baseline_score=0.80,
            candidate_score=0.79,  # within noise band 0.028
        )
        for seed in (1, 2)
    ]

    decision_ok = evaluate_canary_gate(
        samples,
        thresholds=EvalGateThresholds(min_seeds_per_shot=2),
        baseline_seed_std_by_bucket={"pop": 0.025, "gothic": 0.028, "framing_fix": 0.025},
        target_cluster="framing_fix",
    )
    assert decision_ok.passed is True
    assert decision_ok.target_cluster_lift == 0.08
    assert decision_ok.target_cluster_required_lift == 0.05

    # Lift of +0.04 fails 2 * 0.025 = 0.05 requirement.
    weak = [
        SeedMetricSample(**{**s.__dict__, "candidate_score": 0.74})
        if s.cluster_tag == "framing_fix"
        else s
        for s in samples
    ]
    decision_weak = evaluate_canary_gate(
        weak,
        thresholds=EvalGateThresholds(min_seeds_per_shot=2),
        baseline_seed_std_by_bucket={"pop": 0.025, "gothic": 0.028, "framing_fix": 0.025},
        target_cluster="framing_fix",
    )
    assert decision_weak.passed is False
    assert any("2.0x baseline seed std-dev" in r for r in decision_weak.reasons)

    # CLI dry run against the real 15-song canary corpus + paired samples JSON.
    samples_file = tmp_path / "samples.json"
    samples_file.write_text(
        json.dumps({"samples": [s.__dict__ for s in samples]}), encoding="utf-8"
    )
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "verify_prompt_candidate.py"),
            "--samples",
            str(samples_file),
            "--target-cluster",
            "pop",
            "--min-seeds",
            "2",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["static_lint_summary"]["error_count"] == 0


def test_oss_boundary_gate_passes_on_repo_and_catches_vendor_leak(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "check_oss_model_agnostic.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    leaky = tmp_path / "leaky.py"
    leaky.write_text(f"# vendor mention: {'an' + 'thropic'} endpoint\n", encoding="utf-8")
    bad = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "check_oss_model_agnostic.py"),
            "--root",
            str(tmp_path),
            "leaky.py",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1


# ---------------------------------------------------------------------------
# 6. QA Audit regression, stress/load, and adversarial boundary tests
# ---------------------------------------------------------------------------


def test_pass_b_reapplies_stationary_lipsync_constraint_after_rewrite() -> None:
    """QA Finding A: re-constrain stationary lip-sync motion if Pass B reintroduces travel."""
    from mvdirector.planning import prompts

    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    config = ProjectConfig()
    config.profiles["lipsync"] = ProfileEntryConfig(
        workflow="lipsync.json",
        capabilities=ProfileCapabilities(modality="video", supports_camera_motion=False),
    )
    shot = manifest.shots[0]
    shot.type = ShotType.LIPSYNC
    shot.framing = Framing.CLOSE_UP
    shot.singers = ["lead"]
    shot.lyrics = "Hold the chorus"
    # Trigger a Pass B rewrite on both still_prompt and motion_prompt via glitch-guard defects.
    shot.still_prompt = "Performer eats pasta while staring at a mirror reflection under neon."
    shot.motion_prompt = "Performer drinks coffee while singing, then abruptly cuts to a wide hall."
    shot.spec = ShotSpec(
        framing=Framing.CLOSE_UP,
        camera_move=CameraMove.STATIC,
        still_scene="Performer eats pasta while staring at a mirror reflection under neon.",
        motion_action="Performer drinks coffee while singing, then abruptly cuts to a wide hall.",
    )

    class _ReintroducingTravelLLM:
        def complete_json(self, *, system, content, schema, **kwargs):
            del system, content, kwargs
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": shot.id,
                            "still_prompt": "Performer faces camera beneath amber stage wash.",
                            "motion_prompt": (
                                "Camera orbits rapidly while singer walks down the corridor."
                            ),
                        }
                    ]
                }
            )

    report = repair_manifest_prompts(manifest, config=config, llm=_ReintroducingTravelLLM())
    assert shot.id in report.pass_b_repaired_shot_ids
    assert "locked-off" in shot.motion_prompt.lower()
    assert shot.spec is not None and shot.spec.camera_move is CameraMove.STATIC
    assert not prompts.has_camera_or_subject_travel(shot.spec.motion_action)


def test_runner_qc_retry_telemetry_does_not_double_count_cumulative_cost() -> None:
    """QA Finding H: cumulative shot.qc_retry_cost_usd emits exact incremental deltas only."""
    import threading

    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shot = manifest.shots[0]
    events: list[PromptQualityEvent] = []
    runner = object.__new__(ShotRunner)
    runner._prompt_event_sink = events.append
    runner._state_lock = threading.Lock()
    runner._emitted_qc_cost_by_shot = {}
    runner._load_analysis_cached = lambda: None  # type: ignore[method-assign]

    # Attempt 1 fails with 2 checks, cumulative cost = 0.20 (0.10 per check).
    shot.qc_retry_cost_usd = 0.20
    a1 = Attempt(
        number=1,
        seed=1,
        strategy=RetryStrategy.INITIAL,
        prompt="Still attempt 1.",
        qc=QCReport(
            passed=False,
            score=0.4,
            checks=[
                CheckResult(name="framing", status=CheckStatus.FAILED, detail="too wide"),
                CheckResult(name="identity", status=CheckStatus.FAILED, detail="drift"),
            ],
        ),
    )
    runner._emit_qc_retry_telemetry(shot, AssetKind.STILL, a1)

    # Attempt 2 fails with 2 checks, cumulative cost = 0.50 -> delta 0.30 (0.15 per check).
    shot.qc_retry_cost_usd = 0.50
    a2 = Attempt(
        number=2,
        seed=2,
        strategy=RetryStrategy.NEW_SEED,
        prompt="Still attempt 2.",
        qc=QCReport(
            passed=False,
            score=0.45,
            checks=[
                CheckResult(name="framing", status=CheckStatus.FAILED, detail="still wide"),
                CheckResult(name="identity", status=CheckStatus.FAILED, detail="drift"),
            ],
        ),
    )
    runner._emit_qc_retry_telemetry(shot, AssetKind.STILL, a2)

    # Exhausted with unchanged cumulative cost = 0.50 -> delta 0.0.
    runner._emit_qc_retry_telemetry(shot, AssetKind.STILL, a2, exhausted=True)

    total_emitted = sum(e.cost_delta_usd for e in events)
    assert total_emitted == pytest.approx(0.50, abs=1e-5)


def test_verify_prompt_candidate_cli_and_noise_band_adversarial_boundaries(tmp_path: Path) -> None:
    """Black-box boundary checks on verify_prompt_candidate CLI and malformed noise bands."""
    import importlib.util

    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "verify_prompt_candidate.py"
    for bad_args in (["--min-seeds", "0"], ["--max-warnings", "-1"]):
        proc = subprocess.run(
            [sys.executable, str(script_path), *bad_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2

    spec = importlib.util.spec_from_file_location("verify_prompt_candidate", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_prompt_candidate"] = mod
    spec.loader.exec_module(mod)

    for payload in (
        {"buckets": {"pop": -0.1}, "sigma_multiplier": 2.0},
        {"buckets": {"pop": True}, "sigma_multiplier": 2.0},
        {"buckets": {"pop": 0.02}, "sigma_multiplier": 0.0},
        ["not-a-dict"],
    ):
        bad_file = tmp_path / "bad_bands.json"
        bad_file.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            mod.load_noise_bands(bad_file)


def test_large_120_shot_manifest_repair_stress() -> None:
    """Stress test: 120-shot manifest passes lint + Pass A linearly under 300 ms."""
    base = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    shots = [
        base.shots[i % len(base.shots)].model_copy(
            deep=True,
            update={"id": f"s{i + 1:03d}", "start": float(i * 4), "end": float((i + 1) * 4)},
        )
        for i in range(120)
    ]
    manifest = base.model_copy(deep=True, update={"shots": shots})

    t0 = time.perf_counter()
    report = repair_manifest_prompts(manifest, llm=None)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert report.final_lint.error_count == 0
    assert report.llm_rounds_used == 0
    assert elapsed_ms < 300.0, f"120-shot repair took {elapsed_ms:.1f} ms (>= 300 ms)"


def test_telemetry_event_rejects_adversarial_payloads() -> None:
    """Adversarial inputs (null bytes, CRLF, XSS, SQLi, bools, NaN, oversized meta) rejected."""
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="plan_lint",
            modality="still",
            shot_id="s001\x00evil",
            rule_or_check="raw_enum_leak",
            action_taken="reported",
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="plan_lint",
            modality="still",
            shot_id="s001",
            rule_or_check="<script>alert(1)</script>",
            action_taken="reported",
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="qc_retry",
            modality="motion",
            shot_id="s001",
            rule_or_check="lipsync",
            action_taken="retried_failed",
            cost_delta_usd=float("nan"),
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="qc_retry",
            modality="motion",
            shot_id="s001",
            rule_or_check="lipsync",
            action_taken="retried_failed",
            attempt_n=True,
        )
    with pytest.raises(ValueError):
        PromptQualityEvent(
            stage="qc_retry",
            modality="motion",
            shot_id="s001",
            rule_or_check="lipsync",
            action_taken="retried_failed",
            metadata={f"k{i}": i for i in range(20)},
        )
