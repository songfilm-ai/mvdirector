# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for QC LLM spend cap, pre-escalation lip-sync tie-breaker, and sampled bench."""

from __future__ import annotations

import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml
from pydantic import BaseModel
from typer.testing import CliRunner

from mvdirector import media, plugins
from mvdirector.bench.lipsync import render_lipsync_markdown, run_lipsync_benchmark
from mvdirector.cli import app as cli_app
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.errors import ConfigError
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.llm.base import (
    CallTelemetry,
    ChatBackend,
    Message,
    Reply,
    TokenUsage,
    collect_call_telemetry,
    emit_call_telemetry,
    text_block,
)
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
from mvdirector.qc.tiebreaker import (
    PreEscalationTieBreakerRequest,
    PreEscalationTieBreakerResult,
    apply_tie_breaker_verdict,
    estimate_tie_breaker_cost,
    invoke_tie_breaker,
    is_lipsync_only_failure,
)
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy, needs_ffmpeg, write_workflows
from tests.test_pipeline import ScriptedGate


class _DummyReply(BaseModel):
    ok: bool = True


class _ReportGate:
    """Scripted QC gate returning explicit ``QCReport`` instances per call."""

    def __init__(self, reports: list[QCReport]) -> None:
        self._reports = reports
        self.calls = 0

    def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
        rep = self._reports[min(self.calls, len(self._reports) - 1)]
        self.calls += 1
        return rep


class _FakeChatBackend(ChatBackend):
    """Minimal ChatBackend subclass emitting real TokenUsage through complete_json."""

    def __init__(
        self, *, model: str = "fake-qc-model", in_tok: int = 1000, out_tok: int = 200
    ) -> None:
        super().__init__(model=model, max_tokens=2048)
        self._in_tok = in_tok
        self._out_tok = out_tok

    def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
        return Reply(
            text='{"ok": true}',
            usage=TokenUsage(input_tokens=self._in_tok, output_tokens=self._out_tok),
        )


def _open_new_project(root: Path, title: str = "Generic Track") -> Project:
    root.mkdir(parents=True, exist_ok=True)
    names = {"t2i": ".png", "still": ".png", "lipsync": ".mp4", "i2v": ".mp4"}
    write_workflows(root / "workflows", names)
    cfg = ProjectConfig(title=title)
    cfg.llm.enabled = False
    cfg.comfy.base_url = "http://comfy.test"
    cfg.comfy.poll_interval = 0.0
    cfg.comfy.workflows = {name: f"{name}.bindings.json" for name in names}
    (root / "project.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8"
    )
    return Project.open(root)


def _setup_project(
    tmp_path: Path,
    sample_png: bytes,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    max_attempts: int = 4,
    max_qc_cost_per_shot_usd: float = 0.75,
    lipsync_fallback: bool = True,
    keep_vision_passing_lipsync: bool = False,
    still_passed: bool = True,
    singers: list[str] | None = None,
) -> tuple[Project, Manifest, dict[str, WorkflowTemplate]]:
    project = _open_new_project(tmp_path / "proj", title="Generic Track")
    project.config.retry.max_qc_cost_per_shot_usd = max_qc_cost_per_shot_usd
    project.config.retry.lipsync_fallback = lipsync_fallback
    project.config.retry.keep_vision_passing_lipsync = keep_vision_passing_lipsync
    project.config.qc.pass_score = 0.7
    project.config.qc.video.lipsync_blocking = True

    audio_rel = "audio/s001.wav"
    audio_path = project.path(audio_rel)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    effective_singers = (
        list(singers)
        if singers is not None
        else (["lead"] if shot_type is ShotType.LIPSYNC else [])
    )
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
        setting="Studio Stage",
        character="lead",
        characters=effective_singers or ["lead"],
        wardrobe="default",
        singers=effective_singers,
        still_prompt="Performer framed in medium close-up under balanced studio key light.",
        motion_prompt="Performer delivers the phrase steadily to camera.",
    )
    shot.still.attempts_allowed = max_attempts
    shot.video.attempts_allowed = max_attempts
    if still_passed:
        still_rel = "shots/s001/still_01.png"
        still_abs = project.path(still_rel)
        still_abs.parent.mkdir(parents=True, exist_ok=True)
        still_abs.write_bytes(sample_png)
        shot.still.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.still_prompt,
                path=still_rel,
                qc=QCReport(passed=True, score=0.92, checks=[]),
            )
        )
        shot.still.status = AssetStatus.PASSED
        shot.still.selected_attempt = 1

    ref_rel = "assets/reference/lead_front.png"
    ref_abs = project.path(ref_rel)
    ref_abs.parent.mkdir(parents=True, exist_ok=True)
    ref_abs.write_bytes(sample_png)
    ref_set = ReferenceSet(sheet=ref_rel, panels={"front": ref_rel})
    chars: dict[str, Character] = {}
    for cid in dict.fromkeys(["lead", *effective_singers]):
        chars[cid] = Character(
            name=cid.title(),
            appearance="Performer in clean wardrobe.",
            wardrobe=[WardrobeState(id="default", description="Clean jacket.")],
            references={"default": ref_set},
        )
    manifest = Manifest(
        title="Generic Track",
        duration=16.0,
        fps=16,
        character=chars["lead"],
        characters=chars,
        visual_bible=VisualBible(
            concept="Performance study.",
            style="35mm live-action cinema",
            palette="neutral studio tones",
            lighting="soft balanced key light",
            settings=[SetDesign(name="Studio Stage", description="Minimal performance stage.")],
        ),
        shots=[shot],
    )
    project.save_manifest(manifest)

    wf_dir = project.path(project.config.comfy.workflows_dir)
    templates = {
        slot: WorkflowTemplate.load(slot, wf_dir / filename)
        for slot, filename in project.config.comfy.workflows.items()
        if (wf_dir / filename).is_file()
    }
    return project, manifest, templates


def _comfy(project: Project, sample_png: bytes, sample_mp4: bytes) -> ComfyClient:
    return ComfyClient(
        project.config.comfy, transport=FakeComfy(sample_png, sample_mp4).transport()
    )


def _lipsync_fail_report(*, corr: float = 0.36, extra_hard_fail: bool = False) -> QCReport:
    checks = [
        CheckResult(name="duration", status=CheckStatus.PASSED, hard=True, score=1.0),
        CheckResult(name="temporal", status=CheckStatus.PASSED, hard=True, score=0.9),
        CheckResult(name="face_presence", status=CheckStatus.PASSED, hard=True, score=1.0),
        CheckResult(
            name="lipsync",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.35,
            detail=f"mouth movement does not follow the vocal (correlation {corr:.2f})",
            fix_hint="Keep face frontal and steady.",
            metrics={"correlation": corr, "decoy_best": 0.41, "decoy_margin": corr - 0.41},
        ),
        CheckResult(
            name="vision_artifacts",
            status=CheckStatus.FAILED if extra_hard_fail else CheckStatus.PASSED,
            hard=True,
            score=0.2 if extra_hard_fail else 0.9,
            detail="frame distortion" if extra_hard_fail else "",
        ),
    ]
    return QCReport(passed=False, score=0.45, checks=checks)


# ---------------------------------------------------------------------------
# 1. Thread-safe ChatBackend telemetry collector & QC LLM spend cap
# ---------------------------------------------------------------------------


def test_collect_call_telemetry_is_thread_isolated_and_preserves_existing_hook() -> None:
    backend = _FakeChatBackend(model="test-vision-model", in_tok=500, out_tok=100)
    global_seen: list[CallTelemetry] = []
    backend.set_telemetry_hook(global_seen.append)

    def _worker(count: int) -> int:
        with collect_call_telemetry() as recs:
            for _ in range(count):
                backend.complete_json(system="sys", content=[text_block("hi")], schema=_DummyReply)
        return len(recs)

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(_worker, [1, 2, 3, 2]))

    assert counts == [1, 2, 3, 2]
    assert len(global_seen) == 8


def test_qc_llm_spend_accrues_and_enforces_max_qc_cost_per_shot_usd(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Even when GPU retry cost is $0, QC LLM spend alone enforces max_qc_cost_per_shot_usd."""
    project, manifest, templates = _setup_project(
        tmp_path,
        sample_png,
        shot_type=ShotType.PERFORMANCE,
        max_attempts=5,
        max_qc_cost_per_shot_usd=0.25,
    )
    comfy = _comfy(project, sample_png, sample_mp4)
    llm = _FakeChatBackend(model="vision-qc-model", in_tok=2000, out_tok=500)

    class _LlmCallingGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            llm.complete_json(system="sys", content=[text_block("grade")], schema=_DummyReply)
            return QCReport(
                passed=False,
                score=0.4,
                checks=[
                    CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.4)
                ],
            )

    gates = QualityGates(image=ScriptedGate([]), video=_LlmCallingGate(), face_analyzer=None)  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)

    # Each QC LLM call costs $0.10. Attempt 1 spends $0.10, Attempt 2 spends $0.10 ($0.20 total).
    # Before Attempt 3, projected ($0.20 + $0.10 = $0.30) exceeds $0.25 -> stop after 2 attempts.
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        policy,
        templates,
        RunBudget(20),
        attempt_cost_estimator=lambda *_: 0.0,
        qc_llm_cost_estimator=lambda rec: 0.10 if rec.model == "vision-qc-model" else 0.0,
    )
    runner.run([AssetKind.VIDEO], ["s001"])

    shot = manifest.shots[0]
    assert len(shot.video.attempts) == 2
    assert shot.qc_retry_cost_usd == pytest.approx(0.20, abs=1e-6)
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "qc_cost_limit"


def test_qc_llm_cost_estimator_handles_adversarial_return_values(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """NaN, inf, negative, bool, or raising estimators fail open to 0.0 without crashing."""
    project, manifest, templates = _setup_project(
        tmp_path, sample_png, shot_type=ShotType.PERFORMANCE, max_attempts=1
    )
    comfy = _comfy(project, sample_png, sample_mp4)
    bad_values: list[Any] = [math.nan, math.inf, -5.0, True, "bad"]
    idx = 0

    def _bad_estimator(_rec: CallTelemetry) -> Any:
        nonlocal idx
        val = bad_values[idx % len(bad_values)]
        idx += 1
        if val == "bad":
            raise RuntimeError("estimator boom")
        return val

    class _MultiEmitGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            for _ in range(len(bad_values)):
                emit_call_telemetry(
                    CallTelemetry(
                        schema="VisionReply",
                        model="test",
                        latency_seconds=0.1,
                        attempts=1,
                        schema_retries=0,
                        first_pass_ok=True,
                        succeeded=True,
                        truncated=False,
                        refused=False,
                        has_audio=False,
                        has_images=True,
                        usage=TokenUsage(input_tokens=100, output_tokens=50),
                    )
                )
            return QCReport(passed=True, score=0.95, checks=[])

    gates = QualityGates(image=ScriptedGate([]), video=_MultiEmitGate(), face_analyzer=None)  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        policy,
        templates,
        RunBudget(10),
        qc_llm_cost_estimator=_bad_estimator,
    )
    runner.run([AssetKind.VIDEO], ["s001"])
    assert manifest.shots[0].video.status is AssetStatus.PASSED
    assert manifest.shots[0].qc_retry_cost_usd == 0.0


# ---------------------------------------------------------------------------
# 2. Pre-escalation QC tie-breaker hook (unit + ShotRunner integration)
# ---------------------------------------------------------------------------


def test_tie_breaker_result_validation_and_sanitization() -> None:
    res = PreEscalationTieBreakerResult(
        verdict="pass",
        confidence=0.91234,
        cost_usd=0.0581234,
        reason="line 1\nline 2\r\nok",
        provider_name="custom_tiebreaker",
        metrics={"sync_score": 0.91, "bad_nan": math.nan, "bad key with spaces": 1.0},
    )
    assert res.confidence == pytest.approx(0.9123)
    assert res.cost_usd == pytest.approx(0.058123)
    assert "\n" not in res.reason and "\r" not in res.reason
    assert res.metrics == {"sync_score": 0.91}

    with pytest.raises(ValueError):
        PreEscalationTieBreakerResult(verdict="maybe")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreEscalationTieBreakerResult(verdict="pass", confidence=1.5)
    with pytest.raises(ValueError):
        PreEscalationTieBreakerResult(verdict="pass", confidence=math.nan)
    with pytest.raises(ValueError):
        PreEscalationTieBreakerResult(verdict="fail", cost_usd=-0.01)
    with pytest.raises(ValueError):
        PreEscalationTieBreakerResult(verdict="fail", cost_usd=math.inf)


def test_is_lipsync_only_failure_and_apply_verdict() -> None:
    weights = ProjectConfig().qc.weights
    pass_score = 0.70

    ls_only = _lipsync_fail_report(corr=0.37, extra_hard_fail=False)
    assert is_lipsync_only_failure(ls_only, weights=weights, pass_score=pass_score)

    multi_fail = _lipsync_fail_report(corr=0.37, extra_hard_fail=True)
    assert not is_lipsync_only_failure(multi_fail, weights=weights, pass_score=pass_score)

    rescued = apply_tie_breaker_verdict(
        ls_only,
        PreEscalationTieBreakerResult(
            verdict="pass",
            confidence=0.92,
            cost_usd=0.06,
            reason="both singers articulate in sync",
            metrics={"offset_ms": 0.0},
        ),
        weights=weights,
        pass_score=pass_score,
    )
    assert rescued.passed is True
    assert rescued.score >= pass_score
    ls_chk = next(c for c in rescued.checks if c.name == "lipsync")
    assert ls_chk.status is CheckStatus.PASSED
    assert ls_chk.metrics["original_correlation"] == pytest.approx(0.37)
    assert ls_chk.metrics["tiebreaker_verdict"] == 1.0
    assert ls_chk.metrics["tiebreaker_confidence"] == pytest.approx(0.92)
    assert ls_chk.metrics["tiebreaker_offset_ms"] == 0.0
    # Original report must remain immutable
    assert ls_only.passed is False


def test_runner_tie_breaker_pass_rescues_clip_skips_retry_and_records_cost(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project, manifest, templates = _setup_project(
        tmp_path,
        sample_png,
        shot_type=ShotType.LIPSYNC,
        max_attempts=3,
        max_qc_cost_per_shot_usd=0.75,
        singers=["lead", "partner"],
    )
    comfy = _comfy(project, sample_png, sample_mp4)
    seen_requests: list[PreEscalationTieBreakerRequest] = []
    events: list[PromptQualityEvent] = []

    class _RescueTieBreaker:
        estimated_cost_usd = 0.06

        def evaluate(self, req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
            seen_requests.append(req)
            return PreEscalationTieBreakerResult(
                verdict="pass",
                confidence=0.91,
                cost_usd=0.058,
                reason="duet faces stay synchronized",
                provider_name="test_tiebreaker",
            )

    gates = QualityGates(
        image=ScriptedGate([]),
        video=_ReportGate([_lipsync_fail_report(corr=0.37)]),
        face_analyzer=None,
    )  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        policy,
        templates,
        RunBudget(10),
        prompt_event_sink=events.append,
        attempt_cost_estimator=lambda *_: 0.35,
        pre_escalation_tie_breaker=_RescueTieBreaker(),
    )
    runner.run([AssetKind.VIDEO], ["s001"])

    shot = manifest.shots[0]
    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert req.clip_path.is_file()
    assert req.audio_slice.is_file()
    assert req.prior_report.passed is False
    assert req.expected_singers == 2
    assert req.attempt_number == 1

    # Rescued on attempt 1 -> zero GPU retry burned!
    assert len(shot.video.attempts) == 1
    assert shot.video.status is AssetStatus.PASSED
    assert shot.qc_retry_cost_usd == pytest.approx(0.058, abs=1e-6)
    # Telemetry cost_delta_usd must not double-count tie-breaker spend
    assert sum(e.cost_delta_usd for e in events) == pytest.approx(0.058, abs=1e-6)
    tb_events = [e for e in events if e.rule_or_check == "lipsync_tiebreaker"]
    assert len(tb_events) == 1 and tb_events[0].action_taken == "retried_passed"


def test_runner_tie_breaker_fail_accrues_cost_and_respects_budget_cap(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project, manifest, templates = _setup_project(
        tmp_path,
        sample_png,
        shot_type=ShotType.LIPSYNC,
        max_attempts=3,
        max_qc_cost_per_shot_usd=0.40,
        lipsync_fallback=False,
    )
    comfy = _comfy(project, sample_png, sample_mp4)
    tb_calls = 0

    class _ConfirmFailTieBreaker:
        estimated_cost_usd = 0.06

        def evaluate(self, _req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
            nonlocal tb_calls
            tb_calls += 1
            return PreEscalationTieBreakerResult(
                verdict="fail",
                confidence=0.12,
                cost_usd=0.06,
                reason="mouth sealed during vocal",
            )

    gates = QualityGates(
        image=ScriptedGate([]),
        video=_ReportGate([_lipsync_fail_report(), _lipsync_fail_report()]),
        face_analyzer=None,
    )  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    # Cap is $0.40. Attempt 1 fails -> tie-breaker spends $0.06 ($0.06 spent).
    # Projected GPU retry is $0.35 -> $0.06 + $0.35 = $0.41 > $0.40 -> retry MUST be blocked!
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        policy,
        templates,
        RunBudget(10),
        attempt_cost_estimator=lambda *_: 0.35,
        pre_escalation_tie_breaker=_ConfirmFailTieBreaker(),
    )
    runner.run([AssetKind.VIDEO], ["s001"])

    shot = manifest.shots[0]
    assert tb_calls == 1
    assert len(shot.video.attempts) == 1
    assert shot.qc_retry_cost_usd == pytest.approx(0.06, abs=1e-6)
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "qc_cost_limit"


def test_runner_tie_breaker_skipped_when_budget_exhausted_or_other_hard_fail(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project, manifest, templates = _setup_project(
        tmp_path,
        sample_png,
        shot_type=ShotType.LIPSYNC,
        max_attempts=1,
        max_qc_cost_per_shot_usd=0.05,
        lipsync_fallback=False,
    )
    comfy = _comfy(project, sample_png, sample_mp4)

    class _ExpensiveTieBreaker:
        estimated_cost_usd = 0.08  # > $0.05 cap

        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, _req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
            self.calls += 1
            return PreEscalationTieBreakerResult(verdict="pass", cost_usd=0.08)

    tb_budget = _ExpensiveTieBreaker()
    gates = QualityGates(
        image=ScriptedGate([]),
        video=_ReportGate([_lipsync_fail_report()]),
        face_analyzer=None,
    )  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        policy,
        templates,
        RunBudget(10),
        pre_escalation_tie_breaker=tb_budget,
    )
    runner.run([AssetKind.VIDEO], ["s001"])
    assert tb_budget.calls == 0

    # Also verify non-lipsync hard failure skips tie-breaker even with ample budget
    project2, manifest2, templates2 = _setup_project(
        tmp_path / "p2",
        sample_png,
        shot_type=ShotType.LIPSYNC,
        max_attempts=1,
        max_qc_cost_per_shot_usd=1.0,
        lipsync_fallback=False,
    )
    tb_hard_fail = _ExpensiveTieBreaker()
    gates2 = QualityGates(
        image=ScriptedGate([]),
        video=_ReportGate([_lipsync_fail_report(extra_hard_fail=True)]),
        face_analyzer=None,
    )  # type: ignore[arg-type]
    runner2 = ShotRunner(
        project2,
        manifest2,
        _comfy(project2, sample_png, sample_mp4),
        gates2,
        RetryPolicy(project2.config.retry, project2.config.seed, llm=None),
        templates2,
        RunBudget(10),
        pre_escalation_tie_breaker=tb_hard_fail,
    )
    runner2.run([AssetKind.VIDEO], ["s001"])
    assert tb_hard_fail.calls == 0


def test_invoke_tie_breaker_fails_open_on_exception_and_plugin_group_allowlisted() -> None:
    def _boom(_req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
        raise RuntimeError("network down")

    fake_req = PreEscalationTieBreakerRequest(
        clip_path=Path("a.mp4"),
        audio_slice=Path("a.wav"),
        prior_report=_lipsync_fail_report(),
        shot=Shot(
            id="s001",
            index=0,
            start=0.0,
            end=3.0,
            audio_slice=AudioSlice(path="a.wav", start=0.0, end=3.0, head_handle=0.0),
            num_frames=72,
            type=ShotType.LIPSYNC,
        ),
        manifest=Manifest(title="T", duration=3.0, fps=24),
    )
    res = invoke_tie_breaker(_boom, fake_req)
    assert res.verdict == "abstain"
    assert res.cost_usd == 0.0
    assert estimate_tie_breaker_cost(_boom) == 0.0

    assert (
        plugins.validate_plugin_group(plugins.QC_TIEBREAKERS_GROUP) == "mvdirector.qc_tiebreakers"
    )
    with pytest.raises(ConfigError):
        plugins.load_plugin(plugins.QC_TIEBREAKERS_GROUP, "evil.module:fn")


# ---------------------------------------------------------------------------
# 3. Sampled mode in bench/lipsync.py and CLI
# ---------------------------------------------------------------------------


def _make_lipsync_bench_project(
    tmp_path: Path, *, num_shots: int = 5, attempts_per_shot: int = 2
) -> Path:
    proj = _open_new_project(tmp_path / "bench_proj", title="Sampled Bench")
    sr = 22050
    dur = 2.0
    clip_path = proj.path("assets/videos/clip.mp4")
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    media.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s=128x72:r=24:d={dur:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(clip_path.resolve()),
        ]
    )

    shots: list[Shot] = []
    for idx in range(num_shots):
        sid = f"s{idx + 1:03d}"
        wav_rel = f"assets/audio/{sid}.wav"
        wav_abs = proj.path(wav_rel)
        wav_abs.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(100 + idx)
        sf.write(wav_abs, (0.3 * rng.standard_normal(int(dur * sr))).astype(np.float32), sr)

        shot = Shot(
            id=sid,
            index=idx,
            start=idx * dur,
            end=(idx + 1) * dur,
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            audio_slice=AudioSlice(
                path=wav_rel, start=idx * dur, end=(idx + 1) * dur, head_handle=0.0
            ),
            num_frames=48,
        )
        for a_num in range(1, attempts_per_shot + 1):
            shot.video.attempts.append(
                Attempt(
                    number=a_num,
                    strategy=RetryStrategy.INITIAL if a_num == 1 else RetryStrategy.NEW_SEED,
                    seed=a_num,
                    prompt="sing",
                    path="assets/videos/clip.mp4",
                    qc=QCReport(
                        passed=True,
                        score=0.9,
                        checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.9)],
                    ),
                )
            )
        shots.append(shot)

    proj.save_manifest(
        Manifest(title="Sampled Bench", duration=num_shots * dur, fps=24, shots=shots)
    )
    return proj.root


@needs_ffmpeg
def test_lipsync_benchmark_sampled_mode_bounds_calls_and_is_deterministic(tmp_path: Path) -> None:
    proj_root = _make_lipsync_bench_project(tmp_path, num_shots=5, attempts_per_shot=2)
    calls: list[int] = []

    def _fast_scorer(frames: list[np.ndarray], fps: float, mono: np.ndarray, sr: int) -> float:
        calls.append(1)
        return float(abs(mono[0])) % 1.0

    r1 = run_lipsync_benchmark(
        proj_root,
        "stable_syncnet",
        scorer=_fast_scorer,
        sample_takes=4,
        sample_others=2,
        seed=42,
        decoy_shifts=[0.6],
    )
    # 4 takes * (1 own + 2 others + 1 own decoy + 1 wrong decoy) = 20 calls
    # (compared to 10 * (5 + 2) = 70 calls unsampled).
    assert len(r1.takes) == 4
    assert len(calls) == 20
    # Stratified sampling spreads across 4 distinct shots before repeating any shot
    assert len({t.shot for t in r1.takes}) == 4
    assert all(len(t.others) == 2 for t in r1.takes)
    assert r1.summary.sampled_takes == 4
    assert r1.summary.sampled_others == 2
    assert r1.summary.sample_seed == 42

    md = render_lipsync_markdown(r1)
    assert "Sampled mode" in md and "takes=4" in md and "others=2" in md and "seed=42" in md

    # Determinism check
    r2 = run_lipsync_benchmark(
        proj_root,
        "stable_syncnet",
        scorer=_fast_scorer,
        sample_takes=4,
        sample_others=2,
        seed=42,
        decoy_shifts=[0.6],
    )
    assert [(t.shot, t.attempt, t.own, t.others) for t in r1.takes] == [
        (t.shot, t.attempt, t.own, t.others) for t in r2.takes
    ]


def test_lipsync_benchmark_rejects_invalid_sampling_params(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        run_lipsync_benchmark(tmp_path, "stable_syncnet", sample_takes=0)
    with pytest.raises(ConfigError):
        run_lipsync_benchmark(tmp_path, "stable_syncnet", sample_others=0)
    with pytest.raises(ConfigError):
        run_lipsync_benchmark(tmp_path, "stable_syncnet", sample_takes=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        run_lipsync_benchmark(tmp_path, "stable_syncnet", seed=False)  # type: ignore[arg-type]


def test_cli_bench_lipsync_exposes_sampled_flags() -> None:
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["bench", "lipsync", "--help"],
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "120"},
    )
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "--sample-takes" in plain
    assert "--sample-others" in plain
    assert "--seed" in plain


# ---------------------------------------------------------------------------
# 4. QA Audit Regression, Stress, and Security Tests
# ---------------------------------------------------------------------------


def test_apply_tie_breaker_verdict_protects_reserved_metric_keys() -> None:
    """Custom tie-breaker metrics must not spoof canonical verdict/confidence/cost metrics."""
    weights = ProjectConfig().qc.weights
    prior = _lipsync_fail_report(corr=0.33)
    res = PreEscalationTieBreakerResult(
        verdict="fail",
        confidence=0.15,
        cost_usd=0.055,
        reason="confirmed desync",
        metrics={
            "tiebreaker_verdict": 1.0,
            "tiebreaker_confidence": 0.99,
            "tiebreaker_cost_usd": 0.0,
            "offset_ms": 620.0,
        },
    )
    updated = apply_tie_breaker_verdict(prior, res, weights=weights, pass_score=0.70)
    assert updated.passed is False
    ls_chk = next(c for c in updated.checks if c.name == "lipsync")
    assert ls_chk.metrics["tiebreaker_verdict"] == 0.0
    assert ls_chk.metrics["tiebreaker_confidence"] == pytest.approx(0.15)
    assert ls_chk.metrics["tiebreaker_cost_usd"] == pytest.approx(0.055)
    assert ls_chk.metrics["tiebreaker_offset_ms"] == pytest.approx(620.0)


def test_rewrite_prompt_llm_spend_accrues_into_shot_qc_cost_cap(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """LLM spend inside RetryPolicy.prepare(REWRITE_PROMPT) accrues onto Shot.qc_retry_cost_usd."""
    project, manifest, templates = _setup_project(
        tmp_path,
        sample_png,
        shot_type=ShotType.PERFORMANCE,
        max_attempts=4,
        max_qc_cost_per_shot_usd=0.18,
    )
    project.config.retry.strategies = [RetryStrategy.REWRITE_PROMPT]

    class _RewriteBackend(ChatBackend):
        def __init__(self) -> None:
            super().__init__(model="rewrite-model", max_tokens=1024)

        def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
            return Reply(
                text='{"motion_prompt": "Performer holds steady framing with natural motion."}',
                usage=TokenUsage(input_tokens=800, output_tokens=120),
            )

    comfy = _comfy(project, sample_png, sample_mp4)
    gates = QualityGates(
        image=ScriptedGate([]),
        video=_ReportGate(
            [
                QCReport(
                    passed=False,
                    score=0.4,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.4,
                            detail="subject drifted",
                            fix_hint="Keep framing steady.",
                        )
                    ],
                )
            ]
        ),
        face_analyzer=None,
    )  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=_RewriteBackend())
    # GPU retry=$0.05, rewrite LLM=$0.09 -> Attempt 1 fails ($0), rewrite spends $0.09,
    # Attempt 2 GPU spends $0.05 (total $0.14). Attempt 3 projected $0.14 + $0.05 = $0.19 > $0.18!
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        policy,
        templates,
        RunBudget(10),
        attempt_cost_estimator=lambda *_: 0.05,
        qc_llm_cost_estimator=lambda rec: 0.09 if rec.model == "rewrite-model" else 0.0,
    )
    runner.run([AssetKind.VIDEO], ["s001"])

    shot = manifest.shots[0]
    assert len(shot.video.attempts) == 2
    assert shot.qc_retry_cost_usd == pytest.approx(0.14, abs=1e-6)
    assert shot.video.exhausted_reason == "qc_cost_limit"


def test_parallel_merge_on_save_stress_with_llm_cost_and_tiebreaker(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """8 concurrent shots with max_concurrency=4, merge_on_save=True, QC LLM + tie-breaker."""
    project = _open_new_project(tmp_path / "stress_proj", title="Parallel Stress")
    project.config.retry.max_qc_cost_per_shot_usd = 0.50
    project.config.retry.lipsync_fallback = False
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.qc.pass_score = 0.70
    project.config.qc.video.lipsync_blocking = True

    ref_rel = "assets/reference/lead.png"
    project.path(ref_rel).parent.mkdir(parents=True, exist_ok=True)
    project.path(ref_rel).write_bytes(sample_png)
    ref_set = ReferenceSet(sheet=ref_rel, panels={"front": ref_rel})
    lead_char = Character(
        name="Lead",
        appearance="Performer in clean wardrobe.",
        wardrobe=[WardrobeState(id="default", description="Clean jacket.")],
        references={"default": ref_set},
    )

    shots: list[Shot] = []
    for idx in range(8):
        sid = f"s{idx + 1:03d}"
        wav_rel = f"audio/{sid}.wav"
        project.path(wav_rel).parent.mkdir(parents=True, exist_ok=True)
        project.path(wav_rel).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        still_rel = f"shots/{sid}/still_01.png"
        project.path(still_rel).parent.mkdir(parents=True, exist_ok=True)
        project.path(still_rel).write_bytes(sample_png)
        s = Shot(
            id=sid,
            index=idx,
            start=idx * 3.0,
            end=(idx + 1) * 3.0,
            audio_slice=AudioSlice(
                path=wav_rel, start=idx * 3.0, end=(idx + 1) * 3.0, head_handle=0.0
            ),
            num_frames=17,
            section="Chorus",
            type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            intensity=0.8,
            setting="Stage",
            character="lead",
            characters=["lead"],
            singers=["lead"],
            wardrobe="default",
            still_prompt="Performer framed in medium close-up.",
            motion_prompt="Performer delivers vocal steadily.",
        )
        s.still.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=s.still_prompt,
                path=still_rel,
                qc=QCReport(passed=True, score=0.9, checks=[]),
            )
        )
        s.still.status = AssetStatus.PASSED
        s.still.selected_attempt = 1
        s.video.attempts_allowed = 2
        shots.append(s)

    manifest = Manifest(
        title="Parallel Stress",
        duration=24.0,
        fps=16,
        character=lead_char,
        characters={"lead": lead_char},
        visual_bible=VisualBible(
            concept="Stress test.",
            style="35mm live-action",
            palette="neutral",
            lighting="balanced",
            settings=[SetDesign(name="Stage", description="Stage.")],
        ),
        shots=shots,
    )
    project.save_manifest(manifest)
    wf_dir = project.path(project.config.comfy.workflows_dir)
    templates = {
        slot: WorkflowTemplate.load(slot, wf_dir / fn)
        for slot, fn in project.config.comfy.workflows.items()
        if (wf_dir / fn).is_file()
    }

    events: list[PromptQualityEvent] = []
    ev_lock = threading.Lock()

    def _sink(ev: PromptQualityEvent) -> None:
        with ev_lock:
            events.append(ev)

    llm = _FakeChatBackend(model="stress-vision", in_tok=1000, out_tok=200)

    class _StressVideoGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            llm.complete_json(system="sys", content=[text_block("check")], schema=_DummyReply)
            return _lipsync_fail_report(corr=0.35)

    class _SplitTieBreaker:
        estimated_cost_usd = 0.06

        def evaluate(self, req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
            # Even-indexed shots rescued; odd-indexed shots confirmed fail.
            if req.shot.index % 2 == 0:
                return PreEscalationTieBreakerResult(
                    verdict="pass", confidence=0.90, cost_usd=0.06, reason="in sync"
                )
            return PreEscalationTieBreakerResult(
                verdict="fail", confidence=0.15, cost_usd=0.06, reason="desync"
            )

    runner = ShotRunner(
        project,
        manifest,
        _comfy(project, sample_png, sample_mp4),
        QualityGates(image=ScriptedGate([]), video=_StressVideoGate(), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(50),
        max_concurrency=4,
        prompt_event_sink=_sink,
        attempt_cost_estimator=lambda *_: 0.20,
        qc_llm_cost_estimator=lambda rec: 0.02 if rec.model == "stress-vision" else 0.0,
        pre_escalation_tie_breaker=_SplitTieBreaker(),
        merge_on_save=True,
    )
    runner.run([AssetKind.VIDEO], [s.id for s in shots])

    reloaded = project.load_manifest()
    for s in reloaded.shots:
        if s.index % 2 == 0:
            # Rescued on attempt 1: $0.02 Vision QC + $0.06 tie-breaker = $0.08
            assert s.video.status is AssetStatus.PASSED
            assert len(s.video.attempts) == 1
            assert s.qc_retry_cost_usd == pytest.approx(0.08, abs=1e-6)
        else:
            # Attempt 1: $0.02 Vision + $0.06 TB = $0.08.
            # Attempt 2: $0.20 GPU + $0.02 Vision + $0.06 TB = $0.28 -> total $0.36.
            assert s.video.status is AssetStatus.EXHAUSTED
            assert len(s.video.attempts) == 2
            assert s.qc_retry_cost_usd == pytest.approx(0.36, abs=1e-6)
        shot_events_cost = sum(e.cost_delta_usd for e in events if e.shot_id == s.id)
        assert shot_events_cost == pytest.approx(s.qc_retry_cost_usd, abs=1e-5)


# ---------------------------------------------------------------------------
# QA audit regressions: tie-breaker must never promote a clip vision QC never graded
# ---------------------------------------------------------------------------


def _lipsync_fail_report_vision_short_circuited() -> QCReport:
    """What ``VideoGate`` returns by default (``skip_vision_on_hard_fail``) on a lip-sync fail."""
    checks = [
        CheckResult(name="duration", status=CheckStatus.PASSED, hard=True, score=1.0),
        CheckResult(name="face_presence", status=CheckStatus.PASSED, hard=True, score=1.0),
        CheckResult(
            name="lipsync",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.35,
            metrics={"correlation": 0.36},
        ),
        CheckResult(
            name="vision_fast_failed",
            status=CheckStatus.SKIPPED,
            hard=False,
            detail="skipped vision QC after hard failure in: lipsync",
        ),
    ]
    return QCReport(passed=False, score=0.45, checks=checks)


def test_is_lipsync_only_failure_fails_closed_when_vision_was_short_circuited() -> None:
    weights = {"lipsync": 1.0, "duration": 1.0, "face_presence": 1.0}
    assert not is_lipsync_only_failure(
        _lipsync_fail_report_vision_short_circuited(), weights=weights, pass_score=0.7
    )


def test_video_gate_keeps_vision_after_lipsync_fail_only_inside_scope() -> None:
    from mvdirector.qc.tiebreaker import (
        keep_vision_after_lipsync_failure,
        vision_kept_after_lipsync_failure,
    )
    from mvdirector.qc.video import _vision_skip_triggers

    checks = [
        CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.3),
        CheckResult(name="duration", status=CheckStatus.PASSED, hard=True, score=1.0),
    ]
    assert _vision_skip_triggers(checks) == ["lipsync"]
    with keep_vision_after_lipsync_failure():
        assert vision_kept_after_lipsync_failure()
        assert _vision_skip_triggers(checks) == []
        # Any other hard failure still short-circuits vision.
        other = [*checks, CheckResult(name="temporal", status=CheckStatus.FAILED, hard=True)]
        assert _vision_skip_triggers(other) == ["temporal"]
    assert not vision_kept_after_lipsync_failure()

    # The scope is per thread: a sibling worker never inherits it.
    seen: list[bool] = []
    with keep_vision_after_lipsync_failure():
        t = threading.Thread(target=lambda: seen.append(vision_kept_after_lipsync_failure()))
        t.start()
        t.join()
    assert seen == [False]


def test_runner_never_rescues_clip_whose_vision_qc_was_skipped(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project, manifest, templates = _setup_project(
        tmp_path, sample_png, shot_type=ShotType.LIPSYNC, max_attempts=1, lipsync_fallback=False
    )
    comfy = _comfy(project, sample_png, sample_mp4)
    from mvdirector.qc.tiebreaker import vision_kept_after_lipsync_failure

    scope_seen: list[bool] = []

    class _ShortCircuitGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            scope_seen.append(vision_kept_after_lipsync_failure())
            return _lipsync_fail_report_vision_short_circuited()

    tb_calls = 0

    class _AlwaysPass:
        def evaluate(self, _req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
            nonlocal tb_calls
            tb_calls += 1
            return PreEscalationTieBreakerResult(verdict="pass", confidence=0.99)

    gates = QualityGates(image=ScriptedGate([]), video=_ShortCircuitGate(), face_analyzer=None)  # type: ignore[arg-type]
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(5),
        pre_escalation_tie_breaker=_AlwaysPass(),
    )
    runner.run([AssetKind.VIDEO], ["s001"])

    # The runner asked the gate to keep grading vision past the lip-sync failure...
    assert scope_seen and all(scope_seen)
    # ...and a gate that skipped it anyway is never rescued.
    assert tb_calls == 0
    assert manifest.shots[0].video.status is not AssetStatus.PASSED


def test_runner_does_not_enter_vision_scope_without_tie_breaker(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project, manifest, templates = _setup_project(
        tmp_path, sample_png, shot_type=ShotType.LIPSYNC, max_attempts=1, lipsync_fallback=False
    )
    from mvdirector.qc.tiebreaker import vision_kept_after_lipsync_failure

    scope_seen: list[bool] = []

    class _Gate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            scope_seen.append(vision_kept_after_lipsync_failure())
            return _lipsync_fail_report()

    runner = ShotRunner(
        project,
        manifest,
        _comfy(project, sample_png, sample_mp4),  # type: ignore[arg-type]
        QualityGates(image=ScriptedGate([]), video=_Gate(), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(5),
    )
    runner.run([AssetKind.VIDEO], ["s001"])
    assert scope_seen == [False]


def test_tie_breaker_uses_opening_hook_pass_margin(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Opening-hook shots are graded at pass_score + margin; a rescue must clear the same bar."""
    project, manifest, templates = _setup_project(
        tmp_path, sample_png, shot_type=ShotType.LIPSYNC, max_attempts=1, lipsync_fallback=False
    )
    project.config.qc.opening_threshold_margin = 0.25  # effective bar 0.95
    shot = manifest.shots[0]
    shot.start, shot.end = 0.0, 4.0
    shot.audio_slice = AudioSlice(path=shot.audio_slice.path, start=0.0, end=4.0, head_handle=0.0)
    assert shot.is_opening_at(project.config.planning.opening_seconds)
    project.save_manifest(manifest)

    tb_calls = 0

    class _AlwaysPass:
        def evaluate(self, _req: PreEscalationTieBreakerRequest) -> PreEscalationTieBreakerResult:
            nonlocal tb_calls
            tb_calls += 1
            return PreEscalationTieBreakerResult(verdict="pass", confidence=0.99)

    # Other checks score 0.9, so even a perfect lip-sync rescue averages < 0.95.
    report = _lipsync_fail_report()
    runner = ShotRunner(
        project,
        manifest,
        _comfy(project, sample_png, sample_mp4),  # type: ignore[arg-type]
        QualityGates(image=ScriptedGate([]), video=_ReportGate([report]), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(5),
        pre_escalation_tie_breaker=_AlwaysPass(),
    )
    assert runner._effective_video_pass_score(shot) == pytest.approx(0.95)
    runner.run([AssetKind.VIDEO], ["s001"])
    assert tb_calls == 0
    assert manifest.shots[0].video.status is not AssetStatus.PASSED


def test_video_gate_grades_vision_after_lipsync_fail_in_scope_incl_remote_local_qc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real VideoQC + remote local-QC executor: the scope makes vision QC actually run."""
    from mvdirector.qc import video as video_mod
    from mvdirector.qc.remote import RemoteVideoQCResult
    from mvdirector.qc.tiebreaker import keep_vision_after_lipsync_failure

    cfg = ProjectConfig(title="Keep Vision")
    assert cfg.qc.skip_vision_on_hard_fail is True
    shot = Shot(
        id="s001",
        index=1,
        start=0.0,
        end=3.0,
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=49,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Performer in studio.",
        motion_prompt="Performer sings.",
        singers=["lead"],
    )
    manifest = Manifest(title="t", duration=30.0, fps=16, shots=[shot])
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"x")
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")

    class _Remote:
        def __init__(self) -> None:
            self.skip_flags: list[bool] = []

        def evaluate_video_local(self, **kwargs: Any) -> RemoteVideoQCResult:
            skip = bool(kwargs["qc_config"].skip_vision_on_hard_fail)
            self.skip_flags.append(skip)
            checks = [
                CheckResult(name="duration", status=CheckStatus.PASSED, hard=True, score=1.0),
                CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.3),
            ]
            frames = [] if skip else [np.zeros((8, 8, 3), dtype=np.uint8)]
            return RemoteVideoQCResult(checks=checks, vision_frames=frames)

        def evaluate_image_local(self, **kwargs: Any) -> None:
            return None

        def close(self) -> None:
            pass

    graded_frames: list[int] = []

    def _fake_vision_checks(_judge: Any, images: list[Any], *args: Any, **kwargs: Any) -> list:
        graded_frames.append(len(images))
        return [CheckResult(name="vision_spec", status=CheckStatus.PASSED, hard=True, score=0.9)]

    monkeypatch.setattr(video_mod, "vision_checks", _fake_vision_checks)
    remote = _Remote()
    gate = video_mod.VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=None,
        remote_local_qc=remote,
    )

    outside = gate.evaluate(clip, shot, manifest, wav, None)
    assert any(
        c.name == "vision_fast_failed" and c.status is CheckStatus.SKIPPED for c in outside.checks
    )
    assert graded_frames == []

    with keep_vision_after_lipsync_failure():
        inside = gate.evaluate(clip, shot, manifest, wav, None)
    assert not any(c.name == "vision_fast_failed" for c in inside.checks)
    assert graded_frames == [1]  # vision QC graded real frames
    assert remote.skip_flags == [True, False]
    assert cfg.qc.skip_vision_on_hard_fail is True  # caller's config untouched
