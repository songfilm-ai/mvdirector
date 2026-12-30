# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for lip-sync background-lock prompts, drift classification, and fallback guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.client import ComfyClient
from mvdirector.errors import ComfyJobError
from mvdirector.generation import reference
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    DefectTag,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    TimeSpan,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import (
    RetryPolicy,
    classify_video_lipsync_failure,
    detect_model_limit,
    is_advisory_check,
    is_background_drift_failure,
)
from tests.conftest import FakeComfy


def _make_shot(
    shot_id: str,
    idx: int,
    start: float,
    end: float,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    singers: list[str] | None = None,
    motion_prompt: str = "Subtle head tilt and natural expression as she delivers the phrase.",
    still_prompt: str = "Medium close-up of a vocalist in warm interior lighting.",
    allow_cuts: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=idx,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        setting="Studio Room",
        character="lead" if shot_type is not ShotType.BROLL else None,
        characters=["lead"] if shot_type is not ShotType.BROLL else [],
        singers=list(singers)
        if singers is not None
        else (["lead"] if shot_type is ShotType.LIPSYNC else []),
        wardrobe="default" if shot_type is not ShotType.BROLL else None,
        lyrics="hold the light" if shot_type is ShotType.LIPSYNC else "",
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        allow_cuts=allow_cuts,
        requires_audio_input=shot_type is ShotType.LIPSYNC,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=73,
        still=AssetState(attempts_allowed=4),
        video=AssetState(attempts_allowed=4),
    )


def _make_manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Generalized Vocal Test",
        duration=max((s.end for s in shots), default=8.0),
        fps=24,
        characters={
            "lead": Character(
                name="Mara",
                appearance="Vocalist in dark jacket.",
                wardrobe=[WardrobeState(id="default", description="Dark tailored jacket.")],
            )
        },
        visual_bible=VisualBible(
            style="Naturalistic cinema",
            palette="Warm amber and slate",
            lighting="Soft directional key light",
            settings=[SetDesign(name="Studio Room", description="Quiet wooden room.")],
        ),
        shots=shots,
    )


def test_classify_video_lipsync_failure_distinguishes_background_drift_from_mouth_sync() -> None:
    """Background drift vs lip-sync tracking vs mixed vs unrelated defects classify cleanly."""
    drift_qc = QCReport(
        passed=False,
        score=0.42,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.40,
                hard=True,
                detail="An unrequested car drove into the background behind the singer.",
                fix_hint="Keep the background street empty and locked to frame 1.",
                defect_tags=[DefectTag.BACKGROUND_DRIFT],
            ),
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.78, hard=True),
        ],
    )
    assert is_background_drift_failure(drift_qc) is True
    assert classify_video_lipsync_failure(drift_qc) == "background_drift"

    mouth_qc = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.82, hard=True),
            CheckResult(
                name="lipsync",
                status=CheckStatus.FAILED,
                score=0.12,
                hard=True,
                detail="Low audio-mouth correlation; mouth remained mostly closed.",
            ),
        ],
    )
    assert is_background_drift_failure(mouth_qc) is False
    assert classify_video_lipsync_failure(mouth_qc) == "lipsync_tracking"

    mixed_qc = QCReport(
        passed=False,
        score=0.25,
        checks=[
            CheckResult(
                name="vision_artifacts",
                status=CheckStatus.FAILED,
                score=0.35,
                hard=True,
                detail="Extraneous figure appeared in the background mid-clip.",
                defect_tags=[DefectTag.BACKGROUND_DRIFT],
            ),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    assert classify_video_lipsync_failure(mixed_qc) == "mixed"

    blur_qc = QCReport(
        passed=False,
        score=0.48,
        checks=[CheckResult(name="blur", status=CheckStatus.FAILED, score=0.20, hard=True)],
    )
    assert classify_video_lipsync_failure(blur_qc) == "other"


def test_retry_policy_rewrites_with_strict_background_lock_before_model_limit() -> None:
    """Background drift triggers strict background-lock rewrite retry before Model Limit stops."""
    from mvdirector.config import RetryConfig
    from mvdirector.models import Attempt

    shot = _make_shot("s001", 0, 0.0, 3.0)
    manifest = _make_manifest([shot])
    del manifest

    drift_qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.42,
                hard=True,
                detail="New pedestrian entered the background hallway not present in frame 1.",
                fix_hint="Lock the background hallway.",
                defect_tags=[DefectTag.BACKGROUND_DRIFT],
            )
        ],
    )
    cfg = RetryConfig(
        max_attempts=4,
        strategies=[
            RetryStrategy.NEW_SEED,
            RetryStrategy.REWRITE_PROMPT,
            RetryStrategy.ADJUST_PARAMS,
        ],
    )
    policy = RetryPolicy(cfg, 123, llm=None)

    # Attempt 1 failed with background drift -> Attempt 2 triggers REWRITE_PROMPT with strict lock
    # even if an earlier rewrite had already run without strict lock.
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="Subtle delivery.",
            qc=drift_qc,
        )
    ]
    assert detect_model_limit(shot.video) is None
    plan2 = policy.prepare(shot, AssetKind.VIDEO)
    assert plan2.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.prompt_override is not None
    assert prompts.strict_background_lock_for("") in shot.video.prompt_override

    # Attempt 2 also used the strict background lock and still drifted -> ModelLimitInfo triggers.
    shot.video.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=plan2.seed,
            prompt=shot.video.prompt_override,
            qc=drift_qc,
        )
    )
    limit = detect_model_limit(shot.video)
    assert limit is not None
    assert limit.category == "background_drift"
    assert limit.label == "Model Limit"


class _ScriptedReportsGate:
    def __init__(self, reports: list[QCReport]) -> None:
        self._reports = list(reports)
        self.calls = 0

    def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
        rep = self._reports[min(self.calls, len(self._reports) - 1)]
        self.calls += 1
        return rep.model_copy(deep=True)


def test_runner_retries_background_drift_and_never_demotes_lead_vocal_to_closed_mouth(
    project: Project, tmp_path: Path, sample_png: bytes
) -> None:
    """Lead-vocal LIPSYNC recovers via strict background-lock or prefers broll/Model Limit."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    # 1. Background drift on attempt 1 retries with strict background-lock rewrite and recovers.
    project.config.retry.max_attempts = 4
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "performance"

    s1 = _make_shot("s001", 0, 0.0, 3.0)
    manifest1 = _make_manifest([s1])
    reference.lock_reference(project, manifest1, portrait)
    project.save_manifest(manifest1)
    project.save_analysis(
        Analysis(
            duration=3.0,
            tempo_bpm=120.0,
            beats=[0.5, 1.0, 1.5, 2.0, 2.5],
            bars=[0.5, 2.5],
            bar_intensity=[0.7, 0.7],
            vocal_windows=[TimeSpan(start=0.0, end=3.0)],
        )
    )

    drift_qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.42,
                hard=True,
                detail="Unrequested vehicle drove into the background mid-shot.",
                fix_hint="Lock the background setting completely.",
                defect_tags=[DefectTag.BACKGROUND_DRIFT],
            ),
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.80, hard=True),
        ],
    )
    pass_qc = QCReport(passed=True, score=0.92, checks=[])

    fake = FakeComfy(png=sample_png, mp4=b"video")
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner1 = ShotRunner(
        project,
        manifest1,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([drift_qc, pass_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
    )
    runner1.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])
    assert s1.type is ShotType.LIPSYNC
    assert s1.video.status is AssetStatus.PASSED
    assert s1.video.attempts[1].strategy is RetryStrategy.REWRITE_PROMPT
    assert "Strict background lock:" in s1.video.attempts[1].prompt

    # 2. Persistent background drift exhausts as ModelLimit (background_drift), NOT PERFORMANCE.
    s2 = _make_shot("s001", 0, 0.0, 3.0)
    manifest2 = _make_manifest([s2])
    reference.lock_reference(project, manifest2, portrait)
    project.save_manifest(manifest2)
    runner2 = ShotRunner(
        project,
        manifest2,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([drift_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
    )
    runner2.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])
    assert s2.type is ShotType.LIPSYNC
    assert s2.fallback_from is None
    assert s2.video.status is AssetStatus.EXHAUSTED
    assert s2.video.exhausted_reason == "model_limit"
    assert s2.video.model_limit is not None
    assert s2.video.model_limit.category == "background_drift"

    # 3. Under lipsync_fallback_mode='broll', lead-vocal lip-sync tracking failure prefers b-roll.
    mouth_qc = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.40, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    project.config.retry.lipsync_fallback_mode = "broll"
    s3 = _make_shot("s001", 0, 0.0, 3.0)
    s3.video = AssetState(attempts_allowed=2)
    manifest3 = _make_manifest([s3])
    reference.lock_reference(project, manifest3, portrait)
    project.save_manifest(manifest3)
    project.config.retry.max_attempts = 2
    runner3 = ShotRunner(
        project,
        manifest3,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([mouth_qc, mouth_qc, pass_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
    )
    runner3.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])
    assert s3.type is ShotType.BROLL
    assert s3.fallback_from is ShotType.LIPSYNC
    assert s3.video.status is AssetStatus.PASSED

    # 4. When cutaway cap blocks b-roll, lead-vocal LIPSYNC stops with lipsync_tracking ModelLimit
    # instead of silently shipping closed-mouth PERFORMANCE.
    b1 = _make_shot("b001", 0, 0.0, 2.0, shot_type=ShotType.BROLL)
    b2 = _make_shot("b002", 1, 2.0, 4.0, shot_type=ShotType.BROLL)
    s4 = _make_shot("s003", 2, 4.0, 7.0, shot_type=ShotType.LIPSYNC)
    manifest4 = _make_manifest([b1, b2, s4])
    reference.lock_reference(project, manifest4, portrait)
    project.save_manifest(manifest4)
    project.save_analysis(
        Analysis(
            duration=7.0,
            tempo_bpm=120.0,
            beats=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
            bars=[0.5, 2.5, 4.5],
            bar_intensity=[0.6, 0.7, 0.8],
            vocal_windows=[TimeSpan(start=4.0, end=7.0)],
        )
    )
    runner4 = ShotRunner(
        project,
        manifest4,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([mouth_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
    )
    runner4.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s003"])
    assert s4.type is ShotType.LIPSYNC
    assert s4.fallback_from is None
    assert s4.video.status is AssetStatus.EXHAUSTED
    assert s4.video.exhausted_reason == "model_limit"
    assert s4.video.model_limit is not None
    assert s4.video.model_limit.category == "lipsync_tracking"


def test_background_drift_retry_on_moving_shot_never_freezes_requested_travel() -> None:
    """Drift retries on a dolly/walking lipsync shot must ban intruders without a camera freeze."""
    from mvdirector.config import RetryConfig
    from mvdirector.models import Attempt

    shot = _make_shot(
        "s013",
        0,
        0.0,
        4.0,
        shot_type=ShotType.LIPSYNC,
        motion_prompt="Slow dolly push-in as the singer walks toward the lens, singing.",
    )
    drift_qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.42,
                hard=True,
                detail="New pedestrian entered the background hallway not present in frame 1.",
                fix_hint="Lock the background hallway.",
                defect_tags=[DefectTag.BACKGROUND_DRIFT],
            )
        ],
    )
    policy = RetryPolicy(
        RetryConfig(
            max_attempts=4,
            strategies=[RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT],
        ),
        123,
        llm=None,
    )
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.motion_prompt,
            qc=drift_qc,
        )
    ]
    plan = policy.prepare(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    override = shot.video.prompt_override or ""
    assert prompts.strict_background_lock_for(shot.motion_prompt) in override
    assert prompts.strict_background_lock_for("") not in override
    assert "confine all motion strictly to facial" not in override
    # Shares the loop-breaker marker so a second drift still escalates to Model Limit.
    shot.video.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=plan.seed,
            prompt=override,
            qc=drift_qc,
        )
    )
    limit = detect_model_limit(shot.video)
    assert limit is not None and limit.category == "background_drift"


# ------------------------------------------------------------------ SF-33 guardrails


def _seed_passed_still(project: Project, shot: Shot, sample_png: bytes) -> None:
    rel = f"assets/stills/{shot.id}_001.png"
    dest = project.path(rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(sample_png)
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=2,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.still_prompt,
                path=rel,
                qc=QCReport(passed=True, score=0.95, checks=[]),
            )
        ],
    )


class _FailingVideoComfy(ComfyClient):
    """ComfyClient test double that fails video renders with scripted errors."""

    def __init__(
        self,
        config: Any,
        transport: Any,
        *,
        video_errors: list[str | None],
    ) -> None:
        import threading

        super().__init__(config, transport=transport, sleep=lambda _: None)
        self._video_errors = list(video_errors)
        self._lock = threading.Lock()
        self.video_calls = 0

    def run(
        self,
        graph: dict[str, Any],
        output: Any,
        destination: Path,
        **kwargs: Any,
    ) -> Path:
        if destination.suffix == ".mp4":
            with self._lock:
                idx = min(self.video_calls, len(self._video_errors) - 1)
                err = self._video_errors[idx]
                self.video_calls += 1
            if err is not None:
                raise ComfyJobError(err)
        return super().run(graph, output, destination, **kwargs)


@pytest.mark.parametrize("max_concurrency", [1, 2])
@pytest.mark.parametrize("fallback_mode", ["performance", "broll"])
@pytest.mark.parametrize(
    ("error_sequence", "max_attempts"),
    [
        (["HTTP 503 Service Unavailable: backend worker busy"], 2),
        (["endpoint error A: invalid graph", "endpoint error B: worker reset"], 2),
    ],
)
def test_infra_errors_never_trigger_lipsync_fallback_conversion(
    project: Project,
    tmp_path: Path,
    sample_png: bytes,
    max_concurrency: int,
    fallback_mode: str,
    error_sequence: list[str],
    max_attempts: int,
) -> None:
    """Exhausting attempts via pure infra/endpoint errors never converts LIPSYNC shots (SF-33)."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    project.config.retry.max_attempts = max_attempts
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = fallback_mode
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True

    shot = _make_shot("s001", 0, 0.0, 3.0)
    shot.video = AssetState(attempts_allowed=max_attempts)
    _seed_passed_still(project, shot, sample_png)
    manifest = _make_manifest([shot])
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    fake = FakeComfy(png=sample_png, mp4=b"video")
    comfy = _FailingVideoComfy(project.config.comfy, fake.transport(), video_errors=error_sequence)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    pass_qc = QCReport(passed=True, score=0.92, checks=[])
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([pass_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.selected_attempt is None
    assert shot.video.suggested_rescue is None
    assert all(a.error is not None and a.qc is None for a in shot.video.attempts)
    assert runner._can_fall_back_from_lipsync(shot) is False
    assert runner._fall_back_from_lipsync(shot, shot.video) is False


@pytest.mark.parametrize("max_concurrency", [1, 2])
@pytest.mark.parametrize("lock_mode", ["reviewer_approved", "user_locked_type"])
def test_creator_locked_infra_exhaustion_omits_spurious_suggested_rescue(
    project: Project,
    tmp_path: Path,
    sample_png: bytes,
    max_concurrency: int,
    lock_mode: str,
) -> None:
    """Creator-locked infra exhaustions must not emit spurious conversion-blocked rescue hints."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    project.config.retry.max_attempts = 2
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "performance"
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True

    shot = _make_shot("s001", 0, 0.0, 3.0)
    shot.video = AssetState(attempts_allowed=2)
    _seed_passed_still(project, shot, sample_png)
    if lock_mode == "reviewer_approved":
        shot.still.reviewer_approved = True
        shot.still.reviewer_approved_attempt = 1
        shot.still.reviewer_approved_shot_type = ShotType.LIPSYNC
    else:
        shot.user_locked_type = True

    manifest = _make_manifest([shot])
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    fake = FakeComfy(png=sample_png, mp4=b"video")
    comfy = _FailingVideoComfy(
        project.config.comfy,
        fake.transport(),
        video_errors=["HTTP 503 Service Unavailable: backend worker busy"],
    )
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    pass_qc = QCReport(passed=True, score=0.92, checks=[])
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([pass_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.suggested_rescue is None
    assert shot.video.exhausted_reason is None
    assert all(a.error is not None and a.qc is None for a in shot.video.attempts)


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_reviewer_reset_then_infra_errors_never_converts_using_stale_failed_clip(
    project: Project, tmp_path: Path, sample_png: bytes, max_concurrency: int
) -> None:
    """After a reset cycle advances strategy_reset_through, pure infra errors must not convert."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    project.config.retry.max_attempts = 2
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "performance"
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True

    shot = _make_shot("s001", 0, 0.0, 3.0)
    _seed_passed_still(project, shot, sample_png)
    shot.video = AssetState(
        attempts_allowed=3,
        strategy_reset_through=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.motion_prompt,
                path="assets/videos/s001_001.mp4",
                qc=QCReport(
                    passed=False,
                    score=0.25,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True)],
                ),
            )
        ],
    )
    manifest = _make_manifest([shot])
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    fake = FakeComfy(png=sample_png, mp4=b"video")
    comfy = _FailingVideoComfy(
        project.config.comfy,
        fake.transport(),
        video_errors=["HTTP 503 Service Unavailable: worker unreachable"],
    )
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        QualityGates(
            image=_ScriptedReportsGate([QCReport(passed=True, score=0.9, checks=[])]),
            video=_ScriptedReportsGate([QCReport(passed=False, score=0.2, checks=[])]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert runner._can_fall_back_from_lipsync(shot) is False


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_evaluated_failed_clip_mixed_with_infra_error_still_triggers_fallback(
    project: Project, tmp_path: Path, sample_png: bytes, max_concurrency: int
) -> None:
    """When at least one clip was produced & QC-failed in the current pass, fallback still runs."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    project.config.retry.max_attempts = 1
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "performance"
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True

    shot = _make_shot("s001", 0, 0.0, 3.0)
    shot.video = AssetState(attempts_allowed=1)
    _seed_passed_still(project, shot, sample_png)
    manifest = _make_manifest([shot])
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    fake = FakeComfy(png=sample_png, mp4=b"video")
    # Attempt 1: transient 503; Attempt 2: renders & fails QC (exhausts attempts_allowed=1);
    # Attempt 3 (post-fallback PERFORMANCE pass): renders & passes QC.
    comfy = _FailingVideoComfy(
        project.config.comfy,
        fake.transport(),
        video_errors=["HTTP 503 Service Unavailable", None, None],
    )
    mouth_fail = QCReport(
        passed=False,
        score=0.30,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.40, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    pass_qc = QCReport(passed=True, score=0.92, checks=[])
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate([mouth_fail, pass_qc]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.PERFORMANCE
    assert shot.fallback_from is ShotType.LIPSYNC
    assert shot.video.status is AssetStatus.PASSED


def test_advisory_lipsync_omits_fix_hint_and_never_leaks_into_prompt_rewrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Advisory lipsync checks omit fix_hint and are excluded from retry prompt rewrites (SF-33)."""
    import wave

    import numpy as np

    from mvdirector import media
    from mvdirector.config import ProjectConfig, RetryConfig
    from mvdirector.qc.lipsync import SyncMeasurement
    from mvdirector.qc.video import VideoQC
    from mvdirector.retry import _is_prompt_failure_check, is_conditioning_or_structural_failure

    # 1. Producer check: VideoQC._lipsync_checks omits fix_hint when advisory (blocking=False)
    #    and attaches fix_hint when blocking=True.
    audio_path = tmp_path / "vocal.wav"
    t = np.linspace(0.0, 3.0, 48000, endpoint=False)
    tone = (12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    with wave.open(str(audio_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(tone.tobytes())

    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=128, height=72, fps=24.0, duration=3.0, has_audio=True),
    )
    frames = [np.full((64, 64, 3), 80 + i, dtype=np.uint8) for i in range(72)]
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: frames)

    class _WeakScorer:
        def score(self, *_a: Any, **_kw: Any) -> SyncMeasurement:
            return SyncMeasurement(correlation=0.18, lag_frames=0, face_presence=1.0)

    shot = _make_shot("s001", 0, 0.0, 3.0)
    manifest = _make_manifest([shot])
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")

    cfg_adv = ProjectConfig()
    cfg_adv.video.width, cfg_adv.video.height = 128, 72
    cfg_adv.qc.video.lipsync_blocking = False
    rep_adv = VideoQC(
        cfg_adv.qc, cfg_adv.video, None, None, None, lipsync_scorer=_WeakScorer()
    ).evaluate(clip, shot, manifest, audio_path, None)
    ls_adv = next(c for c in rep_adv.checks if c.name == "lipsync")
    assert ls_adv.status is CheckStatus.FAILED
    assert ls_adv.hard is False
    assert ls_adv.score is None
    assert ls_adv.detail  # diagnostic detail kept for review audit
    assert ls_adv.fix_hint is None
    assert is_advisory_check(ls_adv) is True
    assert _is_prompt_failure_check(ls_adv) is False

    cfg_blk = ProjectConfig()
    cfg_blk.video.width, cfg_blk.video.height = 128, 72
    cfg_blk.qc.video.lipsync_blocking = True
    rep_blk = VideoQC(
        cfg_blk.qc, cfg_blk.video, None, None, None, lipsync_scorer=_WeakScorer()
    ).evaluate(clip, shot, manifest, audio_path, None)
    ls_blk = next(c for c in rep_blk.checks if c.name == "lipsync")
    assert ls_blk.status is CheckStatus.FAILED
    assert ls_blk.hard is True
    assert ls_blk.fix_hint is not None
    assert is_advisory_check(ls_blk) is False

    # 2. Consumer check: RetryPolicy._propose_retry_action excludes advisory checks (even with
    #    synthetic detail + fix_hint) from both LLM prompts and deterministic fallback rewrites.
    advisory_ls = CheckResult(
        name="lipsync",
        status=CheckStatus.FAILED,
        hard=False,
        score=None,
        detail="mouth movement does not follow the vocal (correlation 0.18)",
        fix_hint="Keep the face frontal with the mouth unobstructed and simplify camera motion.",
    )
    advisory_prop = CheckResult(
        name="vision_prop_drift",
        status=CheckStatus.FAILED,
        hard=False,
        weight=0.0,
        score=None,
        detail="Hero prop drift: pocket watch",
        fix_hint="Match the pocket watch to its reference silhouette.",
    )
    real_defect = CheckResult(
        name="vision_artifacts",
        status=CheckStatus.FAILED,
        hard=True,
        score=0.35,
        detail="warped fingers on left hand",
        fix_hint="Keep both hands relaxed at the sides.",
    )
    mixed_report = QCReport(
        passed=False,
        score=0.40,
        checks=[real_defect, advisory_ls, advisory_prop],
    )

    class _CapturingLLM:
        def __init__(self) -> None:
            self.requests: list[str] = []

        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system
            self.requests.append(
                "\n".join(b["text"] for b in content if isinstance(b, dict) and "text" in b)
            )
            return schema(motion_action="Natural steady posture with hands relaxed.")

    llm = _CapturingLLM()
    policy = RetryPolicy(
        RetryConfig(strategies=[RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT]),
        project_seed=42,
        llm=llm,  # type: ignore[arg-type]
    )
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.motion_prompt,
            qc=mixed_report,
        )
    ]
    # Advisory lipsync must NOT jump Attempt 2 straight to REWRITE_PROMPT when real failure is
    # vision_artifacts (not a prompt-failure check).
    assert policy.preview_plan(shot, AssetKind.VIDEO).strategy is RetryStrategy.NEW_SEED

    policy._propose_retry_action(shot, AssetKind.VIDEO, shot.video)
    assert len(llm.requests) == 1
    req = llm.requests[0]
    assert "vision_artifacts: warped fingers on left hand" in req
    assert "Keep both hands relaxed at the sides." in req
    assert "mouth movement does not follow the vocal" not in req
    assert "simplify camera motion" not in req
    assert "Hero prop drift" not in req
    assert "pocket watch" not in req

    # Deterministic fallback (llm=None) also ignores advisory hints.
    det_policy = RetryPolicy(
        RetryConfig(strategies=[RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT]),
        project_seed=42,
        llm=None,
    )
    det_action = det_policy._propose_retry_action(shot, AssetKind.VIDEO, shot.video)
    assert det_action.motion_action is not None
    assert "hands relaxed" in det_action.motion_action.lower()
    assert "simplify camera motion" not in det_action.motion_action.lower()
    assert "pocket watch" not in det_action.motion_action.lower()

    # 3. Positive boundaries:
    #    (a) blocking lipsync (hard=True) alongside another hard defect flows into rewrite LLM;
    #    (b) soft scored non-advisory failure (sharpness, weight=1.0, score=0.25) also flows in.
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.motion_prompt,
            qc=QCReport(passed=False, score=0.40, checks=[real_defect, ls_blk]),
        )
    ]
    llm.requests.clear()
    policy._propose_retry_action(shot, AssetKind.VIDEO, shot.video)
    assert len(llm.requests) == 1
    assert "vision_artifacts: warped fingers on left hand" in llm.requests[0]
    assert "lipsync: mouth movement does not follow the vocal" in llm.requests[0]
    assert (ls_blk.fix_hint or "") in llm.requests[0]

    scored_blur = CheckResult(
        name="sharpness",
        status=CheckStatus.FAILED,
        hard=False,
        weight=1.0,
        score=0.25,
        detail="image is blurry",
        fix_hint="Render crisp focus across the primary subject.",
    )
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.motion_prompt,
            qc=QCReport(passed=False, score=0.45, checks=[scored_blur, advisory_ls]),
        )
    ]
    llm.requests.clear()
    policy._propose_retry_action(shot, AssetKind.VIDEO, shot.video)
    assert len(llm.requests) == 1
    assert "sharpness: image is blurry" in llm.requests[0]
    assert "Render crisp focus across the primary subject." in llm.requests[0]
    assert "mouth movement does not follow the vocal" not in llm.requests[0]

    # 4. Adversarial boundary: non-finite / negative / bool score & weight are treated as advisory,
    #    and prompt-injection payloads on advisory checks never reach rewrite LLM or fallback.
    for bad_check in (
        CheckResult.model_construct(
            name="soft_nan", status=CheckStatus.FAILED, hard=False, score=float("nan"), weight=1.0
        ),
        CheckResult.model_construct(
            name="soft_neg_w", status=CheckStatus.FAILED, hard=False, score=0.4, weight=-1.0
        ),
        CheckResult.model_construct(
            name="soft_bool_s", status=CheckStatus.FAILED, hard=False, score=True, weight=1.0
        ),
        CheckResult.model_construct(
            name="soft_bool_w", status=CheckStatus.FAILED, hard=False, score=0.4, weight=True
        ),
    ):
        assert is_advisory_check(bad_check) is True

    # Advisory checks carrying conditioning/structural wording or metrics must not preempt NEW_SEED.
    advisory_conditioning = CheckResult(
        name="vision_prop_drift",
        status=CheckStatus.FAILED,
        hard=False,
        weight=0.0,
        score=None,
        detail="Duplicate hero prop contradicts plate geometry.",
        fix_hint="Remove the duplicate hero prop.",
        metrics={"conditioning_defect": 1.0},
    )
    advisory_cond_report = QCReport(
        passed=False,
        score=0.40,
        checks=[real_defect, advisory_conditioning],
    )
    assert is_conditioning_or_structural_failure(advisory_cond_report, AssetKind.VIDEO) is False
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.motion_prompt,
            qc=advisory_cond_report,
        )
    ]
    assert policy.preview_plan(shot, AssetKind.VIDEO).strategy is RetryStrategy.NEW_SEED


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_broll_cutaway_still_failure_falls_back_to_performance_when_max_broll_share_set(
    project: Project, tmp_path: Path, sample_png: bytes, max_concurrency: int
) -> None:
    """Cutaway-still exhaustion under max_broll_share!=None falls back to PERFORMANCE in seq/par."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    project.config.retry.max_attempts = 1
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "broll"
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True
    project.config.planning.max_broll_share = 0.5

    s1 = _make_shot("s001", 0, 0.0, 3.0)
    s1.video = AssetState(attempts_allowed=1)
    s2 = _make_shot("s002", 1, 3.0, 6.0, shot_type=ShotType.PERFORMANCE)
    s2.video = AssetState(attempts_allowed=1)
    _seed_passed_still(project, s1, sample_png)
    _seed_passed_still(project, s2, sample_png)
    manifest = _make_manifest([s1, s2])
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    mouth_fail = QCReport(
        passed=False,
        score=0.30,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.35, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    still_fail = QCReport(
        passed=False,
        score=0.20,
        checks=[CheckResult(name="no_people", status=CheckStatus.FAILED, score=0.0, hard=True)],
    )
    pass_qc = QCReport(passed=True, score=0.92, checks=[])

    class _TypeAwareVideoGate:
        def evaluate(self, _path: Path, shot: Shot, *_a: Any, **_kw: Any) -> QCReport:
            return mouth_fail.model_copy(deep=True) if shot.type is ShotType.LIPSYNC else pass_qc

    fake = FakeComfy(png=sample_png, mp4=b"video")
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([still_fail]),
            video=_TypeAwareVideoGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert s1.type is ShotType.PERFORMANCE
    assert s1.fallback_from is ShotType.LIPSYNC
    assert s1.video.status is AssetStatus.PASSED


def test_parallel_broll_fallback_cap_race_never_leaks_to_performance(
    project: Project, tmp_path: Path, sample_png: bytes
) -> None:
    """Concurrent broll fallbacks under max_broll_share=None honor 2-cutaway cap without leak."""
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)

    project.config.retry.max_attempts = 1
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "broll"
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True
    project.config.planning.max_broll_share = None

    shots = [_make_shot(f"s{i:03d}", i, i * 3.0, (i + 1) * 3.0) for i in range(6)]
    for s in shots:
        s.video = AssetState(attempts_allowed=1)
        _seed_passed_still(project, s, sample_png)
    manifest = _make_manifest(shots)
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    mouth_fail = QCReport(
        passed=False,
        score=0.30,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.35, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    pass_qc = QCReport(passed=True, score=0.92, checks=[])

    class _TypeAwareVideoGate:
        def evaluate(self, _path: Path, shot: Shot, *_a: Any, **_kw: Any) -> QCReport:
            return mouth_fail.model_copy(deep=True) if shot.type is ShotType.LIPSYNC else pass_qc

    fake = FakeComfy(png=sample_png, mp4=b"video")
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_TypeAwareVideoGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(50),
        max_concurrency=4,
    )
    runner.run([AssetKind.VIDEO])

    run_len = 0
    for s in shots:
        assert s.type is not ShotType.PERFORMANCE
        if s.type is ShotType.BROLL:
            run_len += 1
            assert run_len <= 2
            assert s.video.status is AssetStatus.PASSED
        else:
            run_len = 0
            assert s.type is ShotType.LIPSYNC
            assert s.video.status is AssetStatus.EXHAUSTED
            assert s.video.model_limit is not None
            assert s.video.model_limit.category == "lipsync_tracking"
