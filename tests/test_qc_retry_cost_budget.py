# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and integration tests for per-shot QC retry cost budgets and structural edit guards."""

from __future__ import annotations

import math
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest

from mvdirector import api as mvd_api
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import (
    ProfileEntryConfig,
    ProfileEscalationRule,
    RetryConfig,
    RoutingConfig,
    RoutingRuleConfig,
)
from mvdirector.errors import ComfyTimeoutError
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    QCReport,
    ReferenceSet,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning.telemetry import PromptQualityEvent
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy
from tests.conftest import FakeComfy, write_workflows
from tests.test_pipeline import ScriptedGate


def _make_manifest(
    project: Project,
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    max_attempts: int = 4,
    still_passed: bool = False,
    sample_png: bytes | None = None,
) -> Manifest:
    audio_rel = "audio/s001.wav"
    audio_path = project.path(audio_rel)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    shot = Shot(
        id="s001",
        index=0,
        start=4.0,
        end=8.0,
        audio_slice=AudioSlice(path=audio_rel, start=4.0, end=8.0, head_handle=0.0),
        num_frames=17,
        section="Verse 1",
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE,
        intensity=0.5,
        setting="Main Stage",
        character="lead",
        characters=["lead"],
        wardrobe="default",
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        still_prompt="Performer stands under warm stage lights.",
        motion_prompt="Performer sways steadily with the rhythm.",
    )
    shot.still.attempts_allowed = max_attempts
    shot.video.attempts_allowed = max_attempts
    if still_passed:
        still_rel = "shots/s001/still_01.png"
        still_abs = project.path(still_rel)
        still_abs.parent.mkdir(parents=True, exist_ok=True)
        still_abs.write_bytes(sample_png or b"\x89PNG\r\n\x1a\n")
        shot.still.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.still_prompt,
                path=still_rel,
                qc=QCReport(passed=True, score=0.9, checks=[]),
            )
        )
        shot.still.status = AssetStatus.PASSED
        shot.still.selected_attempt = 1

    ref_rel = "assets/reference/lead_front.png"
    ref_abs = project.path(ref_rel)
    ref_abs.parent.mkdir(parents=True, exist_ok=True)
    ref_abs.write_bytes(sample_png or b"\x89PNG\r\n\x1a\n")
    lead_ref = ReferenceSet(sheet=ref_rel, panels={"front": ref_rel})
    lead_char = Character(
        name="Lead",
        appearance="Tall singer in dark jacket.",
        wardrobe=[WardrobeState(id="default", description="Dark jacket.")],
        references={"default": lead_ref},
    )

    manifest = Manifest(
        title="Test Track",
        duration=24.0,
        fps=24,
        visual_bible=VisualBible(
            style="Cinematic 35mm film grain.",
            palette="amber and indigo",
            lighting="Warm directional key.",
            settings=[SetDesign(name="Main Stage", description="Empty theater stage.")],
        ),
        character=lead_char,
        characters={"lead": lead_char},
        shots=[shot],
    )
    project.save_manifest(manifest)
    return manifest


def _load_templates(project: Project) -> dict[str, WorkflowTemplate]:
    return {
        name: WorkflowTemplate.load(name, project.path("workflows") / rel)
        for name, rel in project.config.comfy.workflows.items()
    }


def _make_runner(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    *,
    image_gate: Any = None,
    video_gate: Any = None,
    llm: Any = None,
    budget_limit: int = 20,
    max_concurrency: int = 1,
    router: ProfileRouter | None = None,
    attempt_cost_estimator: Any = None,
    prompt_event_sink: Any = None,
) -> tuple[ShotRunner, RunBudget]:
    templates = _load_templates(project)
    gates = QualityGates(
        image=image_gate or ScriptedGate([True]),  # type: ignore[arg-type]
        video=video_gate or ScriptedGate([True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=llm)
    budget = RunBudget(budget_limit)
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        policy,
        templates,
        budget,
        max_concurrency=max_concurrency,
        router=router,
        attempt_cost_estimator=attempt_cost_estimator,
        prompt_event_sink=prompt_event_sink,
    )
    return runner, budget


class _FailingCheckGate:
    """Deterministic QC gate emitting custom hard CheckResult outcomes per call."""

    def __init__(self, reports: list[QCReport]) -> None:
        self._reports = list(reports)
        self.calls = 0

    def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
        del args, kwargs
        idx = min(self.calls, len(self._reports) - 1)
        self.calls += 1
        return self._reports[idx]


class _CountingRewriteLLM:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def complete_json(self, *, system: str, content: Any, schema: Any) -> Any:
        del system, content
        text = self._replies[min(self.calls, len(self._replies) - 1)]
        self.calls += 1
        return schema(still_scene=text, motion_action=text)


# --------------------------------------------------------------------------- RetryPolicy unit tests


def test_can_afford_qc_retry_and_structural_edit_reject_nonfinite_and_reached_cap(
    project: Project,
) -> None:
    manifest = _make_manifest(project)
    shot = manifest.shots[0]
    policy = RetryPolicy(
        RetryConfig(max_qc_cost_per_shot_usd=0.50, max_edits_per_field=2),
        project_seed=1,
        llm=None,
    )

    # Exact fit from 0.0 -> 0.50 is allowed.
    ok, _ = policy.can_afford_qc_retry(shot, estimated_cost_usd=0.50)
    assert ok is True

    # Invalid/non-finite/bool values never bypass the cost cap.
    for bad in (math.nan, math.inf, -math.inf, -0.01, True, False):
        ok_bad, msg_bad = policy.can_afford_qc_retry(shot, estimated_cost_usd=bad)  # type: ignore[arg-type]
        assert ok_bad is False
        assert "finite non-negative" in msg_bad
        ok_edit, _ = policy.can_apply_structural_edit(
            shot,
            "framing",
            "close_up",
            estimated_cost_usd=bad,  # type: ignore[arg-type]
        )
        assert ok_edit is False

    # Recording spend up to exact cap blocks subsequent retries even when next estimate is 0.0.
    assert policy.record_qc_retry_cost(shot, math.nan) == 0.0
    assert policy.record_qc_retry_cost(shot, -0.2) == 0.0
    assert policy.record_qc_retry_cost(shot, True) == 0.0  # type: ignore[arg-type]
    assert policy.record_qc_retry_cost(shot, 0.50) == 0.50
    assert shot.qc_retry_cost_usd == 0.50

    ok_at_cap, msg_at_cap = policy.can_afford_qc_retry(shot, estimated_cost_usd=0.0)
    assert ok_at_cap is False
    assert "max_qc_cost_per_shot_usd" in msg_at_cap
    ok_edit_at_cap, _ = policy.can_apply_structural_edit(
        shot, "framing", "close_up", estimated_cost_usd=0.0
    )
    assert ok_edit_at_cap is False


def test_prepare_gates_autonomous_rewrite_with_structural_edit_caps_and_cycle_guard(
    project: Project,
) -> None:
    manifest = _make_manifest(project)
    shot = manifest.shots[0]
    llm = _CountingRewriteLLM(
        [
            "Rewrite one: steady subject posture under warm amber key light.",
            "Rewrite one: steady subject posture under warm amber key light.",  # duplicate -> guard
            "Rewrite two: balanced centered subject posture with relaxed shoulders.",
            "Rewrite three: should be blocked after max_edits_per_field=2.",
        ]
    )
    policy = RetryPolicy(
        RetryConfig(
            strategies=[RetryStrategy.REWRITE_PROMPT],
            max_edits_per_field=2,
            max_qc_retries_per_shot=4,
            max_qc_cost_per_shot_usd=0.50,
            in_place_repair=False,
        ),
        project_seed=7,
        llm=llm,  # type: ignore[arg-type]
    )

    def _append_fail(num: int, strategy: RetryStrategy) -> None:
        shot.still.attempts.append(
            Attempt(
                number=num,
                strategy=strategy,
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
                            fix_hint="Keep framing steady.",
                        )
                    ],
                ),
            )
        )

    _append_fail(1, RetryStrategy.INITIAL)

    # Preview must not invoke LLM or mutate shot state.
    preview = policy.preview_plan(shot, AssetKind.STILL, can_repair=False)
    assert preview.strategy is RetryStrategy.REWRITE_PROMPT
    assert llm.calls == 0
    assert shot.field_edit_counts == {}

    # Rewrite #1 succeeds and records count + fingerprint (without mutating qc_retry_cost_usd).
    plan1 = policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.20)
    assert plan1.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.field_edit_counts == {"still_scene": 1}
    assert len(shot.applied_edit_fingerprints) == 1
    assert shot.qc_retry_cost_usd == 0.0
    assert (
        shot.still.prompt_override
        == "Rewrite one: steady subject posture under warm amber key light."
    )

    # Rewrite #2 produces identical prompt -> cycle guard refuses to burn edit count or overwrite.
    _append_fail(2, RetryStrategy.REWRITE_PROMPT)
    shot.still.prompt_override = "Sentinel before duplicate"
    policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.20)
    assert shot.field_edit_counts == {"still_scene": 1}
    assert shot.still.prompt_override == "Sentinel before duplicate"

    # Distinct rewrite #2 succeeds and reaches max_edits_per_field=2.
    _append_fail(3, RetryStrategy.REWRITE_PROMPT)
    policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.20)
    assert shot.field_edit_counts == {"still_scene": 2}
    assert shot.still.prompt_override == (
        "Rewrite two: balanced centered subject posture with relaxed shoulders."
    )

    # Rewrite #3 exceeds max_edits_per_field=2 for still_scene -> blocked -> NEW_SEED.
    _append_fail(4, RetryStrategy.REWRITE_PROMPT)
    plan_capped = policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=0.20)
    assert plan_capped.strategy is RetryStrategy.NEW_SEED
    assert shot.field_edit_counts == {"still_scene": 2}
    calls_before_note = llm.calls

    # Explicit human director_note bypasses autonomous structural caps.
    shot.still.director_note = "Make lighting warmer and tighter."
    plan_note = policy.prepare(shot, AssetKind.STILL, can_repair=False, estimated_cost_usd=10.0)
    assert plan_note.strategy is RetryStrategy.REWRITE_PROMPT
    assert llm.calls == calls_before_note + 1


# --------------------------------------------------------------------------- ShotRunner integration


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_paid_attempt_exceeding_cost_cap_runs_initial_only_and_stops_pre_dispatch(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
    max_concurrency: int,
) -> None:
    """A high-cost workflow (> max_qc_cost_per_shot_usd) still gets Attempt 1, then 0 retries."""
    project.config.retry.max_attempts = 4
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=4)
    llm = _CountingRewriteLLM(["Should never run on cost-blocked retry."])

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, budget = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([False, False, False, False]),
            llm=llm,
            max_concurrency=max_concurrency,
            attempt_cost_estimator=lambda shot, kind, attempt, profile: 1.20,
        )
        runner.run([AssetKind.STILL])

    shot = manifest.shots[0]
    assert len(shot.still.attempts) == 1
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.exhausted_reason == "qc_cost_limit"
    assert shot.still.selected_attempt == 1
    assert shot.qc_retry_cost_usd == 0.0
    assert budget.used == 1
    assert llm.calls == 0

    reloaded = project.load_manifest()
    assert reloaded.shots[0].still.exhausted_reason == "qc_cost_limit"


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_cumulative_retry_cost_persists_and_caps_multi_retry_loop(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
    max_concurrency: int,
) -> None:
    """At $0.40/attempt and $0.75 cap, Attempt 1 + Retry 2 run; Retry 3 ($0.80 projected) stops."""
    project.config.retry.max_attempts = 5
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=5)

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, budget = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([False, False, False, False, False]),
            max_concurrency=max_concurrency,
            attempt_cost_estimator=lambda shot, kind, attempt, profile: 0.40,
            prompt_event_sink=None,  # Must work even when telemetry sink is absent!
        )
        runner.run([AssetKind.STILL])

    shot = manifest.shots[0]
    assert len(shot.still.attempts) == 2
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.exhausted_reason == "qc_cost_limit"
    assert shot.qc_retry_cost_usd == pytest.approx(0.40, abs=1e-6)
    assert budget.used == 2

    reloaded = project.load_manifest()
    assert reloaded.shots[0].qc_retry_cost_usd == pytest.approx(0.40, abs=1e-6)
    assert reloaded.shots[0].still.exhausted_reason == "qc_cost_limit"


def test_post_render_measured_cost_stops_subsequent_retries_at_cap(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Estimators relying on measured render_seconds (0 pre-render) stop once spent reaches cap."""
    project.config.retry.max_attempts = 5
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=5)

    def _render_seconds_estimator(
        shot: Shot, kind: AssetKind, attempt: Attempt, profile: Any
    ) -> float:
        del shot, kind, profile
        # Provisional pre-dispatch attempt has render_seconds=None; completed attempts carry >0.
        if attempt.render_seconds is None:
            return 0.0
        return 0.40

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, _ = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([False, False, False, False, False]),
            attempt_cost_estimator=_render_seconds_estimator,
        )
        runner.run([AssetKind.STILL])

    shot = manifest.shots[0]
    # Attempt 1 (initial: $0.00 retry spend), Retry 2 (+$0.40 -> $0.40), Retry 3 (+$0.40 -> $0.80),
    # Retry 4 blocked pre-dispatch because spent ($0.80) >= cap ($0.75).
    assert len(shot.still.attempts) == 3
    assert shot.qc_retry_cost_usd == pytest.approx(0.80, abs=1e-6)
    assert shot.still.exhausted_reason == "qc_cost_limit"


def test_still_retry_spend_does_not_block_initial_video_but_gates_video_retries(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Video Attempt 1 always renders even if still retries already reached the shot's cost cap."""
    project.config.retry.max_attempts = 4
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=4)

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, _ = _make_runner(
            project,
            manifest,
            comfy,
            # Still fails Attempt 1, passes Retry 2 ($0.75); Video fails Attempt 1.
            image_gate=ScriptedGate([False, True]),
            video_gate=ScriptedGate([False, False, False]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: (
                0.75 if kind is AssetKind.STILL else 0.25
            ),
        )
        runner.run([AssetKind.STILL, AssetKind.VIDEO])

    shot = manifest.shots[0]
    assert shot.still.status is AssetStatus.PASSED
    assert len(shot.still.attempts) == 2
    assert shot.qc_retry_cost_usd == pytest.approx(0.75, abs=1e-6)
    # Initial video rendered, but Video Retry 2 was blocked by the shot's exhausted $0.75 ceiling.
    assert len(shot.video.attempts) == 1
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "qc_cost_limit"


def test_transient_infra_error_on_attempt_1_does_not_bill_or_block_first_real_render(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """A network/timeout failure on Attempt 1 must not consume cost cap or block Attempt 2."""
    project.config.retry.max_attempts = 3
    project.config.retry.max_qc_cost_per_shot_usd = 0.50
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=3)

    fake = FakeComfy(sample_png, sample_mp4)
    call_count = 0

    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        orig_wait = comfy.wait

        def _flaky_wait(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ComfyTimeoutError(30.0, prompt_id="p1")
            return orig_wait(*args, **kwargs)

        comfy.wait = _flaky_wait  # type: ignore[method-assign]
        runner, _ = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([True]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: 1.50,
        )
        runner.run([AssetKind.STILL])

    shot = manifest.shots[0]
    assert shot.still.status is AssetStatus.PASSED
    assert len(shot.still.attempts) == 2
    assert shot.still.attempts[0].error is not None
    assert shot.still.attempts[1].error is None
    assert shot.qc_retry_cost_usd == 0.0


def test_explicit_human_reject_and_repair_bypass_initial_cost_block(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Human reject/repair always runs its requested attempt; follow-up auto retries stay capped."""
    project.config.retry.max_attempts = 3
    project.config.retry.max_qc_cost_per_shot_usd = 0.50
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=3, still_passed=True, sample_png=sample_png)
    shot = manifest.shots[0]
    shot.qc_retry_cost_usd = 0.90  # Already above $0.50 from prior run

    # 1. Explicit repair_still (pending_strategy=REPAIR_STILL) runs even when spent > cap.
    shot.still.reset(extra_attempts=2)
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.repair_source_attempt = 1

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, _ = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([False, False]),
            attempt_cost_estimator=lambda *_: 0.40,
        )
        runner.run([AssetKind.STILL])

    # Repair attempt ran (attempt 2), then autonomous attempt 3 was blocked by qc_cost_limit.
    assert len(shot.still.attempts) == 2
    assert shot.still.attempts[-1].strategy is RetryStrategy.REPAIR_STILL
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.exhausted_reason == "qc_cost_limit"
    assert shot.qc_retry_cost_usd == pytest.approx(1.30, abs=1e-6)

    # 2. Explicit review.reject(..., attempts=2) runs its first redo attempt, then caps auto retry.
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="v1",
            path="shots/s001/video_01.mp4",
            qc=QCReport(passed=True, score=0.85, checks=[]),
        )
    )
    shot.video.status = AssetStatus.PASSED
    shot.video.selected_attempt = 1
    review_policy.reject(
        manifest,
        shot.id,
        "Tighter framing on chorus.",
        AssetKind.VIDEO,
        project.config,
        attempts=2,
    )

    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner2, _ = _make_runner(
            project,
            manifest,
            comfy,
            video_gate=ScriptedGate([False, False]),
            attempt_cost_estimator=lambda *_: 0.40,
        )
        runner2.run([AssetKind.VIDEO])

    assert len(shot.video.attempts) == 2  # Original attempt 1 + user redo attempt 2
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "qc_cost_limit"


def test_unaffordable_escalation_is_skipped_in_favor_of_affordable_primary_retry(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """When an escalation profile exceeds max_qc_cost_per_shot_usd, cheaper primary retries run."""
    write_workflows(
        project.path("workflows"),
        {
            "t2i": ".png",
            "still": ".png",
            "primary_vid": ".mp4",
            "premium_vid": ".mp4",
        },
    )
    project.config.comfy.workflows = {
        "t2i": "t2i.bindings.json",
        "still": "still.bindings.json",
        "primary_vid": "primary_vid.bindings.json",
        "premium_vid": "premium_vid.bindings.json",
    }
    project.config.profiles = {
        "still": ProfileEntryConfig(workflow="still.bindings.json"),
        "primary_vid": ProfileEntryConfig(workflow="primary_vid.bindings.json"),
        "premium_vid": ProfileEntryConfig(workflow="premium_vid.bindings.json"),
    }
    project.config.routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(modality="image", profile="still"),
            RoutingRuleConfig(modality="video", profile="primary_vid"),
        ]
    )
    project.config.retry.max_attempts = 3
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="primary_vid",
            on_failed_checks=["vision_spec"],
            to_profiles=["premium_vid"],
            min_failures=1,
        )
    ]
    manifest = _make_manifest(project, max_attempts=3, still_passed=True, sample_png=sample_png)
    templates = _load_templates(project)
    router = ProfileRouter(
        ProfileRouter.from_templates(templates, project.config).profiles,
        routing=project.config.routing,
        has_explicit_profiles=True,
    )

    fail_vision = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, detail="off")
        ],
    )
    pass_vision = QCReport(passed=True, score=0.90, checks=[])

    def _tiered_cost(shot: Shot, kind: AssetKind, attempt: Attempt, profile: Any) -> float:
        del shot, kind
        pid = getattr(profile, "profile_id", None) or attempt.profile_id or ""
        return 1.25 if pid == "premium_vid" else 0.25

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, _ = _make_runner(
            project,
            manifest,
            comfy,
            video_gate=_FailingCheckGate([fail_vision, pass_vision]),
            router=router,
            attempt_cost_estimator=_tiered_cost,
        )
        runner.run([AssetKind.VIDEO])

    shot = manifest.shots[0]
    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 2
    assert [a.profile_id for a in shot.video.attempts] == ["primary_vid", "primary_vid"]
    assert shot.video.attempts[1].strategy is not RetryStrategy.ESCALATE_PROFILE
    assert shot.qc_retry_cost_usd == pytest.approx(0.25, abs=1e-6)


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_cost_cap_suppresses_automatic_still_restart_and_lipsync_fallback(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
    max_concurrency: int,
) -> None:
    """Unaffordable still restarts and lip-sync fallbacks never exceed max_qc_cost_per_shot_usd."""
    project.config.retry.max_attempts = 3
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.restart_still_on_character_fail = True
    project.config.retry.restart_still_on_frame1_defect = True
    project.config.retry.keep_still_on_video_fail = False
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "broll"
    project.config.retry.keep_vision_passing_lipsync = False

    manifest = _make_manifest(
        project,
        shot_type=ShotType.LIPSYNC,
        max_attempts=3,
        still_passed=True,
        sample_png=sample_png,
    )
    char_fail = QCReport(
        passed=False,
        score=0.30,
        checks=[
            CheckResult(
                name="vision_character",
                status=CheckStatus.FAILED,
                hard=True,
                detail="wrong face",
            ),
            CheckResult(
                name="lipsync",
                status=CheckStatus.FAILED,
                hard=True,
                detail="out of sync",
            ),
        ],
    )

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, budget = _make_runner(
            project,
            manifest,
            comfy,
            video_gate=_FailingCheckGate([char_fail, char_fail]),
            max_concurrency=max_concurrency,
            attempt_cost_estimator=lambda shot, kind, attempt, profile: (
                0.05 if kind is AssetKind.STILL else 0.90
            ),
        )
        runner.run([AssetKind.VIDEO])

    shot = manifest.shots[0]
    assert shot.still_restarts == 0
    assert shot.still.status is AssetStatus.PASSED
    assert len(shot.still.attempts) == 1
    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None
    assert len(shot.video.attempts) == 1
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "qc_cost_limit"
    assert budget.used == 1


def test_lipsync_fallback_after_max_attempts_respects_remaining_cost_budget(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Exhausting max_attempts must not trigger a fallback conversion exceeding remaining budget."""
    project.config.retry.max_attempts = 2
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "performance"
    project.config.retry.keep_vision_passing_lipsync = False

    manifest = _make_manifest(
        project,
        shot_type=ShotType.LIPSYNC,
        max_attempts=2,
        still_passed=True,
        sample_png=sample_png,
    )
    ls_fail = QCReport(
        passed=False,
        score=0.40,
        checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, detail="bad")],
    )

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, budget = _make_runner(
            project,
            manifest,
            comfy,
            video_gate=_FailingCheckGate([ls_fail, ls_fail, ls_fail]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: 0.50,
        )
        runner.run([AssetKind.VIDEO])

    shot = manifest.shots[0]
    # Attempt 1 ($0 retry), Retry 2 ($0.50 retry -> max_attempts=2 exhausted).
    # Performance fallback would add $0.50 -> $1.00 > $0.75, so fallback is skipped cleanly.
    assert len(shot.video.attempts) == 2
    assert shot.type is ShotType.LIPSYNC
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.qc_retry_cost_usd == pytest.approx(0.50, abs=1e-6)
    assert budget.used == 2


def test_telemetry_emits_exact_deltas_and_resumed_run_does_not_re_emit_prior_spend(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Cost telemetry never double-counts across retries, exhaustion, or a resumed runner."""
    project.config.retry.max_attempts = 4
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=4)
    events_run1: list[PromptQualityEvent] = []

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner1, _ = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([False, False, False]),
            attempt_cost_estimator=lambda *_: 0.40,
            prompt_event_sink=events_run1.append,
        )
        runner1.run([AssetKind.STILL])

    # Run 1: Attempt 1 failed ($0.40 attribution) + Retry 2 failed ($0.40 accrued) + exhausted ($0).
    failed_events = [e for e in events_run1 if e.action_taken == "retried_failed"]
    exhausted_events = [e for e in events_run1 if e.action_taken == "exhausted"]
    assert sum(e.cost_delta_usd for e in failed_events) == pytest.approx(0.80, abs=1e-5)
    assert sum(e.cost_delta_usd for e in exhausted_events) == pytest.approx(0.0, abs=1e-5)

    # Run 2 (resumed from persisted manifest after raising cap and granting 1 extra attempt):
    # _emitted_qc_cost_by_shot is seeded from persisted shot.qc_retry_cost_usd ($0.40), so
    # Retry 3 emits only its own incremental $0.40, NOT the prior run's $0.40.
    reloaded = project.load_manifest()
    assert reloaded.shots[0].qc_retry_cost_usd == pytest.approx(0.40, abs=1e-6)
    reloaded.shots[0].still.status = AssetStatus.PENDING
    reloaded.shots[0].still.attempts_allowed = 3
    project.config.retry.max_qc_cost_per_shot_usd = 1.50
    events_run2: list[PromptQualityEvent] = []

    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner2, _ = _make_runner(
            project,
            reloaded,
            comfy,
            image_gate=ScriptedGate([True]),
            attempt_cost_estimator=lambda *_: 0.40,
            prompt_event_sink=events_run2.append,
        )
        runner2.run([AssetKind.STILL])

    assert reloaded.shots[0].still.status is AssetStatus.PASSED
    assert reloaded.shots[0].qc_retry_cost_usd == pytest.approx(0.80, abs=1e-6)
    assert [e.cost_delta_usd for e in events_run2] == [pytest.approx(0.40, abs=1e-5)]


def test_keep_still_false_restart_respects_cost_cap_and_allows_when_affordable(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Exhausted video with keep_still_on_video_fail=False restarts only when within cost cap."""
    project.config.retry.max_attempts = 2
    project.config.retry.keep_still_on_video_fail = False
    project.config.retry.max_still_restarts = 1
    project.config.retry.restart_still_on_character_fail = False
    project.config.retry.restart_still_on_frame1_defect = False
    project.config.retry.in_place_repair = False

    # Case 1: $0.50 video + $0.10 still -> after Video Retry 2 ($0.50 spent), restart needs $0.60
    # ($1.10 > $0.75 cap) -> restart suppressed, still stays PASSED, video exhausted.
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    manifest_blocked = _make_manifest(
        project, max_attempts=2, still_passed=True, sample_png=sample_png
    )
    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner_blocked, _ = _make_runner(
            project,
            manifest_blocked,
            comfy,
            video_gate=ScriptedGate([False, False]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: (
                0.10 if kind is AssetKind.STILL else 0.50
            ),
        )
        runner_blocked.run([AssetKind.VIDEO])

    s_blocked = manifest_blocked.shots[0]
    assert s_blocked.still_restarts == 0
    assert s_blocked.still.status is AssetStatus.PASSED
    assert s_blocked.video.status is AssetStatus.EXHAUSTED
    assert s_blocked.qc_retry_cost_usd == pytest.approx(0.50, abs=1e-6)

    # Case 2: Raise cap to $1.50 -> restart ($0.10 still + $0.50 video = $0.60 -> $1.10 <= $1.50)
    # is permitted and resets still + video cleanly.
    project.config.retry.max_qc_cost_per_shot_usd = 1.50
    manifest_ok = _make_manifest(project, max_attempts=2, still_passed=True, sample_png=sample_png)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner_ok, _ = _make_runner(
            project,
            manifest_ok,
            comfy,
            video_gate=ScriptedGate([False, False]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: (
                0.10 if kind is AssetKind.STILL else 0.50
            ),
        )
        runner_ok.run([AssetKind.VIDEO])

    s_ok = manifest_ok.shots[0]
    assert s_ok.still_restarts == 1
    assert s_ok.still.status is AssetStatus.PENDING
    assert s_ok.video.status is AssetStatus.PENDING


def test_smart_cutaway_rescue_respects_cost_cap_and_zero_cost_vision_keep_still_works(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Smart cutaway rescue stops when unaffordable, while $0 vision-passing keep still applies."""
    # 1. Smart cutaway rescue on an advisory pass must NOT run if cutaway exceeds cost cap.
    project.config.retry.max_attempts = 2
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.smart_cutaway_rescue = True
    project.config.retry.smart_cutaway_max_correlation = 0.30
    manifest_cutaway = _make_manifest(
        project,
        shot_type=ShotType.LIPSYNC,
        max_attempts=2,
        still_passed=True,
        sample_png=sample_png,
    )
    advisory_pass = QCReport(
        passed=True,
        score=0.80,
        checks=[
            CheckResult(
                name="lipsync",
                status=CheckStatus.FAILED,
                hard=False,
                score=0.10,
                metrics={"correlation": 0.05},
            )
        ],
    )
    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner_cutaway, budget_cutaway = _make_runner(
            project,
            manifest_cutaway,
            comfy,
            video_gate=_FailingCheckGate([advisory_pass]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: (
                0.10 if kind is AssetKind.STILL else 0.80
            ),
        )
        runner_cutaway.run([AssetKind.VIDEO])

    s_cut = manifest_cutaway.shots[0]
    assert s_cut.type is ShotType.LIPSYNC
    assert s_cut.video.status is AssetStatus.PASSED
    assert budget_cutaway.used == 1

    # 2. When qc_cost_limit hits on a singing shot whose Attempt 1 passed vision and failed only
    # lip-sync, zero-cost keep_vision_passing_lipsync still keeps Attempt 1 without spending more.
    project.config.retry.smart_cutaway_rescue = False
    project.config.retry.keep_vision_passing_lipsync = True
    project.config.retry.lipsync_fallback = True
    manifest_keep = _make_manifest(
        project,
        shot_type=ShotType.LIPSYNC,
        max_attempts=3,
        still_passed=True,
        sample_png=sample_png,
    )
    vision_ok_lipsync_fail = QCReport(
        passed=False,
        score=0.72,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, hard=True, score=0.90),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.25),
        ],
    )
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner_keep, budget_keep = _make_runner(
            project,
            manifest_keep,
            comfy,
            video_gate=_FailingCheckGate([vision_ok_lipsync_fail]),
            attempt_cost_estimator=lambda *_: 1.10,
        )
        runner_keep.run([AssetKind.VIDEO])

    s_keep = manifest_keep.shots[0]
    assert s_keep.type is ShotType.LIPSYNC
    assert s_keep.video.status is AssetStatus.EXHAUSTED
    assert s_keep.video.selected_attempt == 1
    assert budget_keep.used == 1


# --------------------------------------------------------------------------- QA Audit: Black-Box,
# Stress & Adversarial Tests


@pytest.mark.parametrize("hold_project_lock", [True, False])
def test_blackbox_api_generate_enforces_cost_cap_end_to_end(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
    monkeypatch: pytest.MonkeyPatch,
    hold_project_lock: bool,
) -> None:
    """Black-box public api.generate(..., attempt_cost_estimator=...) enforces cost cap.

    Runs both with the project lock held and in lock-free mode, where retry spend reaches the
    manifest through field-level merges instead of whole-manifest saves.
    """
    from contextlib import contextmanager

    import yaml

    project.config.retry.max_attempts = 4
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False
    (project.root / "project.yaml").write_text(
        yaml.safe_dump(project.config.model_dump(mode="json"))
    )
    _make_manifest(project, max_attempts=4)
    fake = FakeComfy(sample_png, sample_mp4)

    class _FakeProvider:
        @contextmanager
        def lease(self, proj: Project) -> Any:
            with ComfyClient(proj.config.comfy, transport=fake.transport()) as client:
                yield client

    monkeypatch.setattr(
        mvd_api,
        "build_quality_gates",
        lambda *a, **kw: QualityGates(
            image=ScriptedGate([False, False, False, False]),  # type: ignore[arg-type]
            video=ScriptedGate([True]),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
    )

    events: list[PromptQualityEvent] = []
    result = mvd_api.generate(
        project.root,
        [AssetKind.STILL],
        skip_preflight=True,
        comfy_provider=_FakeProvider(),  # type: ignore[arg-type]
        attempt_cost_estimator=lambda shot, kind, attempt, profile: 0.40,
        prompt_event_sink=events.append,
        hold_project_lock=hold_project_lock,
    )
    assert result.budget_message is None
    reloaded = project.load_manifest()
    shot = reloaded.shots[0]
    assert len(shot.still.attempts) == 2
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.exhausted_reason == "qc_cost_limit"
    assert shot.qc_retry_cost_usd == pytest.approx(0.40, abs=1e-6)
    assert sum(e.cost_delta_usd for e in events if e.action_taken == "exhausted") == 0.0


def test_stress_high_concurrency_per_shot_cost_isolation_and_exact_telemetry(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """24 concurrent shots across 6 workers stay isolated, deadlock-free, and within cost cap."""
    project.config.retry.max_attempts = 5
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.in_place_repair = False

    base_manifest = _make_manifest(project, max_attempts=5)
    template_shot = base_manifest.shots[0]
    shots: list[Shot] = []
    for idx in range(24):
        sid = f"s{idx:03d}"
        s = template_shot.model_copy(
            deep=True,
            update={
                "id": sid,
                "index": idx,
                "start": float(idx),
                "end": float(idx + 1),
            },
        )
        shots.append(s)
    base_manifest.shots = shots
    project.save_manifest(base_manifest)

    class _PerShotGate:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._counts: dict[str, int] = {}

        def evaluate(self, path: Any, shot: Shot, *args: Any, **kwargs: Any) -> QCReport:
            del path, args, kwargs
            with self._lock:
                n = self._counts.get(shot.id, 0) + 1
                self._counts[shot.id] = n
            # Even-indexed shots pass on Retry 2; odd-indexed shots always fail until cost-capped.
            passed = (shot.index % 2 == 0) and (n >= 2)
            return QCReport(
                passed=passed,
                score=0.9 if passed else 0.35,
                checks=[]
                if passed
                else [CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True)],
            )

    events: list[PromptQualityEvent] = []
    ev_lock = threading.Lock()

    def _sink(ev: PromptQualityEvent) -> None:
        with ev_lock:
            events.append(ev)

    def _cost_by_shot(shot: Shot, kind: AssetKind, attempt: Attempt, profile: Any) -> float:
        del kind, attempt, profile
        # Half of failing odd shots cost $0.90 (> cap -> 0 retries); half cost $0.35 (2 retries).
        if shot.index % 4 == 1:
            return 0.90
        return 0.35

    fake = FakeComfy(sample_png, sample_mp4)
    t0 = time.monotonic()
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, _ = _make_runner(
            project,
            base_manifest,
            comfy,
            image_gate=_PerShotGate(),
            budget_limit=200,
            max_concurrency=6,
            attempt_cost_estimator=_cost_by_shot,
            prompt_event_sink=_sink,
        )
        runner.run([AssetKind.STILL])
    elapsed = time.monotonic() - t0
    assert elapsed < 15.0

    for shot in base_manifest.shots:
        assert shot.qc_retry_cost_usd <= 0.75 + 1e-6
        if shot.index % 2 == 0:
            assert shot.still.status is AssetStatus.PASSED
            assert len(shot.still.attempts) == 2
            assert shot.qc_retry_cost_usd == pytest.approx(0.35, abs=1e-6)
        elif shot.index % 4 == 1:
            assert shot.still.status is AssetStatus.EXHAUSTED
            assert shot.still.exhausted_reason == "qc_cost_limit"
            assert len(shot.still.attempts) == 1
            assert shot.qc_retry_cost_usd == 0.0
        else:
            assert shot.still.status is AssetStatus.EXHAUSTED
            assert shot.still.exhausted_reason == "qc_cost_limit"
            # Attempt 1 ($0) + Retry 2 ($0.35) + Retry 3 ($0.70); Retry 4 ($1.05 > $0.75) blocked.
            assert len(shot.still.attempts) == 3
            assert shot.qc_retry_cost_usd == pytest.approx(0.70, abs=1e-6)

    exhausted_cost = sum(e.cost_delta_usd for e in events if e.action_taken == "exhausted")
    assert exhausted_cost == 0.0


def test_adversarial_float_overflow_whitespace_cycle_and_oversized_fingerprint(
    project: Project,
) -> None:
    """Adversarial inputs cannot overflow floats, bypass cycles via spacing, or bloat manifest."""
    manifest = _make_manifest(project)
    shot = manifest.shots[0]
    policy = RetryPolicy(
        RetryConfig(
            strategies=[RetryStrategy.REWRITE_PROMPT],
            max_edits_per_field=4,
            max_qc_retries_per_shot=4,
            max_qc_cost_per_shot_usd=0.75,
            in_place_repair=False,
        ),
        project_seed=1,
        llm=None,
    )

    # 1. Float overflow: 1e308 + 1e308 -> inf must never raise OverflowError or persist inf.
    assert policy.record_qc_retry_cost(shot, 1e308) == 1e308
    assert policy.record_qc_retry_cost(shot, 1e308) == 0.0
    assert math.isfinite(shot.qc_retry_cost_usd)
    ok_ov, _ = policy.can_afford_qc_retry(shot, estimated_cost_usd=1e308)
    assert ok_ov is False

    # Reset cost to test structural edit guards cleanly.
    shot.qc_retry_cost_usd = 0.0

    # 2. Empty / whitespace / non-string field_name or new_value rejected cleanly.
    for bad_field, bad_val in (
        ("", "close_up"),
        ("   ", "close_up"),
        ("framing", ""),
        ("framing", "   \n\t  "),
        (123, "close_up"),
        ("framing", None),
    ):
        ok_bad, _ = policy.can_apply_structural_edit(shot, bad_field, bad_val)  # type: ignore[arg-type]
        assert ok_bad is False

    # 3. Whitespace-jitter duplicate rejected by cycle guard; >160 char prose uses bounded sha256.
    long_prose = (
        "Performers gather calmly beneath warm golden street lanterns along rain-slicked "
        "cobblestones while amber window reflections shimmer gently across damp weathered brick "
        "arches and twilight mist drifts softly between old wrought-iron railings."
    )
    assert 160 < len(long_prose) < 400 and len(long_prose.split()) <= 40
    long_jitter = long_prose.replace(" ", "   ", 5)

    llm = _CountingRewriteLLM([long_prose, long_jitter])
    policy_llm = RetryPolicy(
        RetryConfig(
            strategies=[RetryStrategy.REWRITE_PROMPT],
            max_edits_per_field=4,
            max_qc_retries_per_shot=4,
            max_qc_cost_per_shot_usd=0.75,
            in_place_repair=False,
        ),
        project_seed=1,
        llm=llm,  # type: ignore[arg-type]
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="base",
            path="a1.png",
            qc=QCReport(
                passed=False,
                score=0.3,
                checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True)],
            ),
        )
    )
    policy_llm.prepare(shot, AssetKind.STILL, can_repair=False)
    assert shot.field_edit_counts == {"still_scene": 1}
    assert len(shot.applied_edit_fingerprints) == 1
    # Bounded sha256 fingerprint prevents 100KB+ manifest bloat.
    assert len(shot.applied_edit_fingerprints[0]) < 40
    assert "sha256:" in shot.applied_edit_fingerprints[0]

    shot.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="r1",
            path="a2.png",
            qc=QCReport(
                passed=False,
                score=0.3,
                checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True)],
            ),
        )
    )
    shot.still.prompt_override = "sentinel"
    policy_llm.prepare(shot, AssetKind.STILL, can_repair=False)
    # Jittered duplicate blocked by cycle guard -> edit count and override untouched.
    assert shot.field_edit_counts == {"still_scene": 1}
    assert shot.still.prompt_override == "sentinel"


def test_adversarial_still_restart_cannot_overshoot_cap_after_still_retries_spend_budget(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """If restarted still burns budget across retries, replacement video is blocked before cap."""
    project.config.retry.max_attempts = 4
    project.config.retry.max_qc_cost_per_shot_usd = 0.75
    project.config.retry.restart_still_on_character_fail = True
    project.config.retry.max_still_restarts = 1
    project.config.retry.in_place_repair = False

    manifest = _make_manifest(project, max_attempts=4, still_passed=True, sample_png=sample_png)
    char_fail = QCReport(
        passed=False,
        score=0.30,
        checks=[
            CheckResult(
                name="vision_character", status=CheckStatus.FAILED, hard=True, detail="mismatch"
            )
        ],
    )

    # Video Attempt 1 ($0.50) fails vision_character -> restart approved (0.10 + 0.50 = 0.60).
    # Restarted still fails twice (+$0.10 each) then passes on 3rd try (+$0.10) -> spent = $0.30.
    # Now replacement video ($0.50) projects $0.80 > $0.75 -> MUST be blocked pre-dispatch!
    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        runner, budget = _make_runner(
            project,
            manifest,
            comfy,
            image_gate=ScriptedGate([False, False, True]),
            video_gate=_FailingCheckGate([char_fail, QCReport(passed=True, score=0.9, checks=[])]),
            attempt_cost_estimator=lambda shot, kind, attempt, profile: (
                0.10 if kind is AssetKind.STILL else 0.50
            ),
        )
        runner.run([AssetKind.VIDEO])

    shot = manifest.shots[0]
    assert shot.still_restarts == 1
    assert shot.still.status is AssetStatus.PASSED
    assert shot.qc_retry_cost_usd == pytest.approx(0.30, abs=1e-6)
    assert len(shot.video.attempts) == 1  # Replacement video ($0.50 -> $0.80) was blocked!
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "qc_cost_limit"
    assert budget.used == 4  # 1 video + 3 restarted stills


def test_custom_mock_policy_still_enforces_cost_cap_safely(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
) -> None:
    """Injecting a MagicMock policy must not crash preview_plan or bypass cost cap enforcement."""
    project.config.retry.max_attempts = 3
    project.config.retry.max_qc_cost_per_shot_usd = 0.50
    project.config.retry.in_place_repair = False
    manifest = _make_manifest(project, max_attempts=3)

    mock_policy = MagicMock()
    mock_policy.prepare.side_effect = RetryPolicy(
        project.config.retry, project.config.seed, llm=None
    ).prepare
    mock_policy.is_plateaued.return_value = False
    mock_policy.can_repair_still.return_value = False

    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        templates = _load_templates(project)
        gates = QualityGates(
            image=ScriptedGate([False, False, False]),  # type: ignore[arg-type]
            video=ScriptedGate([True]),  # type: ignore[arg-type]
            face_analyzer=None,
        )
        runner = ShotRunner(
            project,
            manifest,
            comfy,
            gates,
            mock_policy,
            templates,
            RunBudget(10),
            attempt_cost_estimator=lambda *_: 0.80,
        )
        runner.run([AssetKind.STILL])

    shot = manifest.shots[0]
    assert len(shot.still.attempts) == 1
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.exhausted_reason == "qc_cost_limit"
