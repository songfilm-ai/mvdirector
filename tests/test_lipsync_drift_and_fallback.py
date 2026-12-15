# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for lip-sync background-lock prompts, drift classification, and fallback guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.client import ComfyClient
from mvdirector.generation import reference
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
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


def test_compose_motion_prompt_locks_background_on_lipsync_shots_without_conflict() -> None:
    """Lip-sync motion prompts lock background environment while preserving non-lipsync shots."""
    ls_shot = _make_shot("s001", 0, 0.0, 3.0, shot_type=ShotType.LIPSYNC)
    perf_shot = _make_shot("s002", 1, 3.0, 6.0, shot_type=ShotType.PERFORMANCE)
    broll_shot = _make_shot(
        "s003",
        2,
        6.0,
        9.0,
        shot_type=ShotType.BROLL,
        motion_prompt="Soft shadows drift across the empty floor.",
    )
    crowd_ls = _make_shot(
        "s004",
        3,
        9.0,
        12.0,
        shot_type=ShotType.LIPSYNC,
        motion_prompt="Pedestrians walking behind the singer along the avenue.",
    )
    strict_ls = _make_shot("s005", 4, 12.0, 15.0, shot_type=ShotType.LIPSYNC)
    strict_ls.video.prompt_override = f"Steady framing. {prompts.LIPSYNC_STRICT_BACKGROUND_LOCK}"

    manifest = _make_manifest([ls_shot, perf_shot, broll_shot, crowd_ls, strict_ls])

    ls_prompt = prompts.compose_motion_prompt(manifest, ls_shot)
    assert prompts.LIPSYNC_BACKGROUND_LOCK in ls_prompt
    assert "locked identically to the opening frame" not in ls_prompt

    # Negative boundary cases: non-lipsync, explicit background motion, or already strict-locked.
    assert prompts.LIPSYNC_BACKGROUND_LOCK not in prompts.compose_motion_prompt(manifest, perf_shot)
    assert prompts.LIPSYNC_BACKGROUND_LOCK not in prompts.compose_motion_prompt(
        manifest, broll_shot
    )
    assert prompts.LIPSYNC_BACKGROUND_LOCK not in prompts.compose_motion_prompt(manifest, crowd_ls)
    strict_prompt = prompts.compose_motion_prompt(manifest, strict_ls)
    assert strict_prompt.lower().count("background lock:") == 1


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
    assert prompts.LIPSYNC_STRICT_BACKGROUND_LOCK in shot.video.prompt_override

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
    assert prompts.LIPSYNC_STRICT_BACKGROUND_LOCK in s1.video.attempts[1].prompt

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

    # 3. Lead-vocal lip-sync tracking failure prefers b-roll cutaway (not closed-mouth PERFORMANCE).
    mouth_qc = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.40, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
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


@pytest.mark.parametrize(
    "motion_prompt",
    [
        "The singer walks toward the camera along a sunlit sidewalk while the camera tracks back.",
        "One continuous slow dolly pullback reveals the empty hallway as the vocalist sings.",
        "The camera makes a smooth push-in toward the performer's face during the chorus.",
        "The performer descends the stone stairs singing while the camera glides downward.",
        "Slow crane rise above the stage as the singer delivers the sustained final note.",
        "The camera slowly glides laterally across the wet cobblestones as she sings.",
        "She sings with no hesitation as she walks toward the lens.",
        "Without breaking eye contact, the camera dollies in on her face.",
    ],
)
def test_moving_lipsync_shots_use_continuity_guard_instead_of_background_lock(
    motion_prompt: str,
) -> None:
    moving_ls = _make_shot(
        "s010",
        0,
        0.0,
        4.0,
        shot_type=ShotType.LIPSYNC,
        motion_prompt=motion_prompt,
    )
    manifest = _make_manifest([moving_ls])
    composed = prompts.compose_motion_prompt(manifest, moving_ls)
    assert prompts.LIPSYNC_BACKGROUND_LOCK not in composed
    assert prompts.LIPSYNC_MOVING_SHOT_GUARD in composed


def test_static_lipsync_shots_still_keep_background_lock() -> None:
    static_ls = _make_shot(
        "s011",
        0,
        0.0,
        4.0,
        shot_type=ShotType.LIPSYNC,
        motion_prompt=(
            "The camera holds steady as the vocalist breathes deeply and sways gently on the pulse "
            "while thin smoke drifts past the warm lamp."
        ),
    )
    manifest = _make_manifest([static_ls])
    composed = prompts.compose_motion_prompt(manifest, static_ls)
    assert prompts.LIPSYNC_BACKGROUND_LOCK in composed
    assert prompts.LIPSYNC_MOVING_SHOT_GUARD not in composed


@pytest.mark.parametrize(
    "motion_prompt",
    [
        "The camera holds steady with no dolly or push-in as she sings.",
        "Locked-off camera, no tracking shot; mascara runs down her cheek as she sings.",
        "Rain runs down the window behind the singer while she sings softly.",
        "Darkness descends over the stage while she holds the note.",
        "She sings softly, never walking, as the camera never moves.",
        "The singer sways and sings without stepping forward.",
    ],
)
def test_negated_or_non_subject_motion_keeps_static_background_lock(motion_prompt: str) -> None:
    assert not prompts.has_camera_or_subject_travel(motion_prompt)
    shot = _make_shot("s012", 0, 0.0, 4.0, shot_type=ShotType.LIPSYNC, motion_prompt=motion_prompt)
    composed = prompts.compose_motion_prompt(_make_manifest([shot]), shot)
    assert prompts.LIPSYNC_BACKGROUND_LOCK in composed
    assert prompts.LIPSYNC_MOVING_SHOT_GUARD not in composed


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
    assert prompts.LIPSYNC_STRICT_MOVING_BACKGROUND_LOCK in override
    assert prompts.LIPSYNC_STRICT_BACKGROUND_LOCK not in override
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
