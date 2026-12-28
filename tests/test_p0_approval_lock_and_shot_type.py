# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for P0 approval lock, creator shot-type lock, and render provenance (PR-W1.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector import report as report_mod
from mvdirector.comfy.client import ComfyClient
from mvdirector.config import ProjectConfig
from mvdirector.generation import reference
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    APPROVAL_SCHEMA_VERSION,
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    ProjectMode,
    QCReport,
    RescueSuggestion,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    TimeSpan,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import mix_planner, planner
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy
from tests.conftest import FakeComfy


class _ScriptedReportsGate:
    def __init__(self, reports: list[QCReport]) -> None:
        self._reports = list(reports)
        self.calls = 0

    def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
        rep = self._reports[min(self.calls, len(self._reports) - 1)]
        self.calls += 1
        return rep.model_copy(deep=True)


def _make_shot(
    shot_id: str,
    idx: int,
    start: float,
    end: float,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    user_locked_type: bool = False,
    still_approved: bool = False,
    still_accepted: bool = False,
    attempts_allowed: int = 2,
) -> Shot:
    still_state = AssetState(
        status=AssetStatus.PASSED if (still_approved or still_accepted) else AssetStatus.PENDING,
        attempts_allowed=4,
        selected_attempt=1 if (still_approved or still_accepted) else None,
        reviewer_approved=still_approved,
        accepted_by_reviewer=still_accepted,
        reviewer_approved_attempt=1 if (still_approved or still_accepted) else None,
        reviewer_approved_shot_type=shot_type if (still_approved or still_accepted) else None,
        attempts=(
            [
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=42,
                    prompt="Vocalist in warm studio lighting.",
                    path=f"assets/stills/{shot_id}_001.png",
                    qc=QCReport(passed=True, score=0.90),
                    rendered_shot_type=shot_type,
                )
            ]
            if (still_approved or still_accepted)
            else []
        ),
    )
    return Shot(
        id=shot_id,
        index=idx,
        start=start,
        end=end,
        type=shot_type,
        user_locked_type=user_locked_type,
        framing=Framing.MEDIUM_CLOSE,
        setting="Rehearsal Room",
        character="lead" if shot_type is not ShotType.BROLL else None,
        characters=["lead"] if shot_type is not ShotType.BROLL else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        wardrobe="default" if shot_type is not ShotType.BROLL else None,
        lyrics="singing the chorus line" if shot_type is ShotType.LIPSYNC else "",
        still_prompt="Medium close-up of a vocalist in warm studio lighting.",
        motion_prompt="Natural head phrasing while delivering the vocal line.",
        requires_audio_input=shot_type is ShotType.LIPSYNC,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=73,
        still=still_state,
        video=AssetState(attempts_allowed=attempts_allowed),
    )


def _make_manifest(shots: list[Shot], *, approval_schema_version: int = 1) -> Manifest:
    return Manifest(
        approval_schema_version=approval_schema_version,
        title="Approval Lock Test Track",
        duration=max((s.end for s in shots), default=8.0),
        fps=24,
        characters={
            "lead": Character(
                name="Vocalist",
                appearance="Performer in dark tailored jacket.",
                wardrobe=[WardrobeState(id="default", description="Dark tailored jacket.")],
            )
        },
        visual_bible=VisualBible(
            style="Naturalistic music video",
            palette="Warm tungsten and slate",
            lighting="Directional key light",
            settings=[SetDesign(name="Rehearsal Room", description="Quiet wooden room.")],
        ),
        shots=shots,
    )


def _setup_runner_project(
    project: Project,
    tmp_path: Path,
    sample_png: bytes,
    shots: list[Shot],
    *,
    video_reports: list[QCReport],
    lipsync_fallback_mode: str = "broll",
    smart_cutaway_rescue: bool = False,
    max_attempts: int = 2,
    max_workers: int = 1,
) -> tuple[Manifest, ShotRunner]:
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)
    project.config.retry.max_attempts = max_attempts
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = lipsync_fallback_mode
    project.config.retry.smart_cutaway_rescue = smart_cutaway_rescue
    project.config.retry.keep_vision_passing_lipsync = False
    project.config.retry.keep_still_on_video_fail = True
    project.config.comfy.max_concurrency = max_workers

    manifest = _make_manifest(shots)
    reference.lock_reference(project, manifest, portrait)
    for shot in shots:
        for att in shot.still.attempts:
            if att.path:
                dest = project.path(att.path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(sample_png)
    project.save_manifest(manifest)
    project.save_analysis(
        Analysis(
            duration=manifest.duration,
            tempo_bpm=120.0,
            beats=[i * 0.5 for i in range(1, int(manifest.duration * 2) + 1)],
            bars=[0.5, 2.5],
            bar_intensity=[0.7, 0.7],
            vocal_windows=[TimeSpan(start=0.0, end=manifest.duration)],
        )
    )

    pass_qc = QCReport(passed=True, score=0.92, checks=[])
    fake = FakeComfy(png=sample_png, mp4=b"video")
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScriptedReportsGate([pass_qc]),
            video=_ScriptedReportsGate(video_reports),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
    )
    return manifest, runner


# ------------------------------------------------------------------ model & schema invariants


def test_model_fields_validate_strictly_and_serialize_cleanly() -> None:
    """New P0 fields reject wrong types, omit defaults on dump, and clear cleanly on reset()."""
    with pytest.raises(ValidationError):
        AssetState(reviewer_approved_attempt=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AssetState(reviewer_approved_attempt=0)
    with pytest.raises(ValidationError):
        Manifest(title="Bad", duration=4.0, fps=24, approval_schema_version=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        _make_shot("s001", 0, 0.0, 3.0, user_locked_type="yes")  # type: ignore[arg-type]

    default_shot = _make_shot("s001", 0, 0.0, 3.0)
    dumped_shot = default_shot.model_dump(mode="json")
    assert "user_locked_type" not in dumped_shot
    assert "reviewer_approved_attempt" not in dumped_shot["still"]
    assert "reviewer_approved_shot_type" not in dumped_shot["still"]
    assert "suggested_rescue" not in dumped_shot["video"]

    legacy_manifest = Manifest(title="Legacy", duration=4.0, fps=24)
    assert legacy_manifest.approval_schema_version == 0
    assert "approval_schema_version" not in legacy_manifest.model_dump(mode="json")

    v1_manifest = Manifest(
        title="Current",
        duration=4.0,
        fps=24,
        approval_schema_version=APPROVAL_SCHEMA_VERSION,
    )
    assert v1_manifest.model_dump(mode="json")["approval_schema_version"] == 1

    # AssetState.reset() clears all approval and rescue fields atomically.
    state = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=2,
        reviewer_approved=True,
        accepted_by_reviewer=True,
        reviewer_approved_attempt=2,
        reviewer_approved_shot_type=ShotType.LIPSYNC,
        suggested_rescue=RescueSuggestion(
            blocked_by="reviewer_approved_still",
            suggested_options=["keep_best_take"],
            recommended="keep_best_take",
            reason="Locked",
        ),
        attempts=[
            Attempt(
                number=2,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                rendered_shot_type=ShotType.LIPSYNC,
            )
        ],
    )
    state.reset(2)
    assert state.reviewer_approved is False
    assert state.accepted_by_reviewer is False
    assert state.is_reviewer_approved is False
    assert state.reviewer_approved_attempt is None
    assert state.reviewer_approved_shot_type is None
    assert state.suggested_rescue is None


def test_planners_stamp_approval_schema_version_on_new_manifests() -> None:
    """Both standard and mix planners initialize new manifests at APPROVAL_SCHEMA_VERSION."""
    analysis = Analysis(
        duration=12.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(1, 24)],
        bars=[0.5, 2.5, 4.5, 6.5, 8.5, 10.5],
        bar_intensity=[0.5, 0.6, 0.7, 0.8, 0.6, 0.5],
        vocal_windows=[],
    )
    std_cfg = ProjectConfig(title="Standard Track")
    std_manifest = planner.build_manifest(std_cfg, analysis, "", "", llm=None)
    assert std_manifest.approval_schema_version == APPROVAL_SCHEMA_VERSION

    mix_cfg = ProjectConfig(title="Mix Track", mode=ProjectMode.MIX)
    mix_manifest = mix_planner.build_mix_manifest(mix_cfg, analysis, "", llm=None)
    assert mix_manifest.approval_schema_version == APPROVAL_SCHEMA_VERSION


def test_review_policy_populates_approval_binding_without_skewing_first_pass_metrics() -> None:
    """Approving a PASSED asset records attempt+shot_type while keeping passed_first_try intact."""
    shot = _make_shot("s001", 0, 0.0, 3.0)
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="still",
                path="assets/stills/s001_001.png",
                qc=QCReport(passed=True, score=0.91),
                rendered_shot_type=ShotType.LIPSYNC,
            )
        ],
    )
    manifest = _make_manifest([shot])
    review_policy.approve(manifest, "s001", stills_only=True)

    assert shot.still.reviewer_approved is True
    assert shot.still.accepted_by_reviewer is False
    assert shot.still.is_reviewer_approved is True
    assert shot.still.reviewer_approved_attempt == 1
    assert shot.still.reviewer_approved_shot_type is ShotType.LIPSYNC

    summary = report_mod.summarize(manifest)
    assert summary.stills.passed_first_try == 1
    assert summary.stills.accepted_by_reviewer == 0

    # Accept exhausted still records both accepted_by_reviewer and reviewer_approved bindings.
    shot2 = _make_shot("s002", 1, 3.0, 6.0, shot_type=ShotType.PERFORMANCE)
    shot2.still = AssetState(
        status=AssetStatus.EXHAUSTED,
        selected_attempt=2,
        attempts=[
            Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1"),
            Attempt(
                number=2,
                strategy=RetryStrategy.NEW_SEED,
                seed=2,
                prompt="p2",
                path="assets/stills/s002_002.png",
                qc=QCReport(passed=False, score=0.55),
                rendered_shot_type=ShotType.PERFORMANCE,
            ),
        ],
    )
    manifest2 = _make_manifest([shot2])
    review_policy.accept_still(manifest2, "s002")
    assert shot2.still.status is AssetStatus.PASSED
    assert shot2.still.accepted_by_reviewer is True
    assert shot2.still.reviewer_approved is True
    assert shot2.still.reviewer_approved_attempt == 2
    assert shot2.still.reviewer_approved_shot_type is ShotType.PERFORMANCE


# ------------------------------------------------------------------ runner conversion guards


@pytest.mark.parametrize("max_workers", [1, 2])
@pytest.mark.parametrize(
    ("still_approved", "still_accepted", "user_locked_type", "expected_blocked_by"),
    [
        (True, False, False, "reviewer_approved_still"),
        (False, True, False, "reviewer_approved_still"),
        (False, False, True, "user_locked_type"),
        (True, False, True, "both"),
    ],
)
def test_runner_never_converts_creator_locked_lipsync_shot_and_emits_rescue_hint(
    project: Project,
    tmp_path: Path,
    sample_png: bytes,
    max_workers: int,
    still_approved: bool,
    still_accepted: bool,
    user_locked_type: bool,
    expected_blocked_by: str,
) -> None:
    """Approved stills and type-locked shots never silently convert to BROLL or PERFORMANCE."""
    mouth_fail = QCReport(
        passed=False,
        score=0.41,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.45, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.12, hard=True),
        ],
    )
    shot = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        shot_type=ShotType.LIPSYNC,
        still_approved=still_approved,
        still_accepted=still_accepted,
        user_locked_type=user_locked_type,
        attempts_allowed=2,
    )
    manifest, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[mouth_fail],
        lipsync_fallback_mode="broll",
        max_attempts=2,
        max_workers=max_workers,
    )
    kinds = (
        [AssetKind.VIDEO]
        if (still_approved or still_accepted)
        else [AssetKind.STILL, AssetKind.VIDEO]
    )
    runner.run(kinds, shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.selected_attempt is not None
    assert shot.video.suggested_rescue is not None
    assert shot.video.suggested_rescue.blocked_by == expected_blocked_by
    assert "keep_best_take" in shot.video.suggested_rescue.suggested_options
    assert "switch_to_performance" in shot.video.suggested_rescue.suggested_options
    assert "convert_to_cutaway" in shot.video.suggested_rescue.suggested_options
    assert shot.video.suggested_rescue.recommended == "keep_best_take"
    # Every rendered video attempt carries immutable render-time provenance.
    assert all(a.rendered_shot_type is ShotType.LIPSYNC for a in shot.video.attempts)
    # Approved still was never overwritten or reset.
    if still_approved or still_accepted:
        assert len(shot.still.attempts) == 1
        assert shot.still.is_reviewer_approved is True

    # Round-trips cleanly through manifest.json.
    reloaded = project.load_manifest()
    reloaded_shot = reloaded.shot("s001")
    assert reloaded_shot.video.suggested_rescue == shot.video.suggested_rescue
    assert reloaded_shot.video.attempts[0].rendered_shot_type is ShotType.LIPSYNC
    assert reloaded.approval_schema_version == manifest.approval_schema_version


@pytest.mark.parametrize("max_workers", [1, 2])
def test_runner_blocks_weak_lipsync_cutaway_rescue_on_approved_still(
    project: Project, tmp_path: Path, sample_png: bytes, max_workers: int
) -> None:
    """smart_cutaway_rescue never replaces a reviewer-approved still on a weak passed take."""
    weak_pass = QCReport(
        passed=True,
        score=0.76,
        checks=[
            CheckResult(
                name="lipsync",
                status=CheckStatus.PASSED,
                score=0.55,
                metrics={"correlation": 0.15},
            )
        ],
    )
    shot = _make_shot("s001", 0, 0.0, 3.0, still_approved=True, attempts_allowed=2)
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[weak_pass],
        smart_cutaway_rescue=True,
        max_workers=max_workers,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None
    assert shot.video.status is AssetStatus.PASSED
    assert shot.video.suggested_rescue is None
    assert len(shot.still.attempts) == 1


@pytest.mark.parametrize("max_workers", [1, 2])
def test_unapproved_unlocked_lead_vocal_lipsync_uses_cutaway_in_broll_mode(
    project: Project, tmp_path: Path, sample_png: bytes, max_workers: int
) -> None:
    """Unapproved autopilot lead-vocal shots convert to BROLL when lipsync_fallback_mode='broll'."""
    mouth_fail = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.40, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    pass_qc = QCReport(passed=True, score=0.90, checks=[])
    shot = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        still_approved=False,
        user_locked_type=False,
        attempts_allowed=2,
    )
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[mouth_fail, mouth_fail, pass_qc],
        lipsync_fallback_mode="broll",
        max_attempts=2,
        max_workers=max_workers,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.BROLL
    assert shot.fallback_from is ShotType.LIPSYNC
    assert shot.video.status is AssetStatus.PASSED
    assert shot.video.attempts[-1].rendered_shot_type is ShotType.BROLL


@pytest.mark.parametrize("max_workers", [1, 2])
@pytest.mark.parametrize(
    ("fallback_mode", "max_broll_share"),
    [
        ("performance", None),
        ("performance", 0.0),
        ("broll", 0.0),
    ],
)
def test_unapproved_lead_vocal_lipsync_respects_performance_fallback_mode(
    project: Project,
    tmp_path: Path,
    sample_png: bytes,
    max_workers: int,
    fallback_mode: str,
    max_broll_share: float | None,
) -> None:
    """Unapproved Autopilot lead-vocal shots fall back to PERFORMANCE, never BROLL (SF-56)."""
    mouth_fail = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, score=0.40, hard=True),
            CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.10, hard=True),
        ],
    )
    pass_qc = QCReport(passed=True, score=0.90, checks=[])
    shot = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        still_approved=False,
        user_locked_type=False,
        attempts_allowed=2,
    )
    project.config.planning.max_broll_share = max_broll_share
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[mouth_fail, mouth_fail, pass_qc],
        lipsync_fallback_mode=fallback_mode,
        max_attempts=2,
        max_workers=max_workers,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.PERFORMANCE
    assert shot.fallback_from is ShotType.LIPSYNC
    assert shot.lock_mouth is True
    assert shot.singers == []
    assert shot.character == "lead"
    assert shot.still.status is AssetStatus.PASSED
    assert len(shot.still.attempts) == 1
    assert shot.video.status is AssetStatus.PASSED
    assert shot.video.attempts[-1].rendered_shot_type is ShotType.PERFORMANCE


def test_direct_conversion_helpers_refuse_locked_shots(
    project: Project, tmp_path: Path, sample_png: bytes
) -> None:
    """Direct calls to _begin_cutaway_rescue and _fall_back_to_performance refuse locked shots."""
    shot = _make_shot("s001", 0, 0.0, 3.0, still_approved=True)
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[QCReport(passed=True, score=0.9)],
    )
    assert runner._can_become_cutaway(shot) is False
    assert runner._can_fall_back_from_lipsync(shot) is False
    assert runner._begin_cutaway_rescue(shot, shot.video, on_fail="exhaust") is None
    assert runner._fall_back_to_performance(shot, shot.video) is False
    assert shot.type is ShotType.LIPSYNC
    assert shot.fallback_from is None


def test_keep_vision_passing_singing_take_attaches_rescue_hint_when_locked(
    project: Project, tmp_path: Path, sample_png: bytes
) -> None:
    """Vision-passing lipsync-only failure on a locked shot still attaches suggested_rescue."""
    lipsync_only_fail = QCReport(
        passed=False,
        score=0.72,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.90, hard=True),
            CheckResult(
                name="lipsync",
                status=CheckStatus.FAILED,
                score=0.10,
                hard=True,
                metrics={"correlation": 0.25},
            ),
        ],
    )
    shot = _make_shot("s001", 0, 0.0, 3.0, still_approved=True, attempts_allowed=1)
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[lipsync_only_fail],
        lipsync_fallback_mode="broll",
        max_attempts=1,
    )
    project.config.retry.keep_vision_passing_lipsync = True
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.selected_attempt == 1
    assert shot.video.model_limit is None
    assert shot.video.exhausted_reason is None
    assert shot.video.suggested_rescue is not None
    assert shot.video.suggested_rescue.blocked_by == "reviewer_approved_still"
    assert shot.video.suggested_rescue.recommended == "keep_best_take"


def test_non_conversion_exhaustions_never_attach_false_suggested_rescue(
    project: Project, tmp_path: Path, sample_png: bytes
) -> None:
    """Non-conversion exhaustions (frame1_defect, vision_unverified, qc_cost_limit) emit no hint."""
    shot = _make_shot("s001", 0, 0.0, 3.0, still_approved=True, attempts_allowed=2)
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[QCReport(passed=False, score=0.3)],
    )
    for flag_kwargs, expected_reason in (
        ({"approved_frame1_defect": True}, "approved_frame1_defect"),
        ({"vision_unverified": True}, "vision_unverified"),
        ({"qc_cost_limit": True}, "qc_cost_limit"),
    ):
        shot.video.status = AssetStatus.PENDING
        shot.video.suggested_rescue = None
        runner._mark_exhausted(shot, AssetKind.VIDEO, shot.video, **flag_kwargs)
        assert shot.video.exhausted_reason == expected_reason
        assert shot.video.suggested_rescue is None


@pytest.mark.parametrize("max_workers", [1, 2])
def test_qc_cost_limit_with_vision_passing_lipsync_never_attaches_rescue_hint(
    project: Project, tmp_path: Path, sample_png: bytes, max_workers: int
) -> None:
    """Cost-cap bailout on both serial and parallel paths must not attach suggested_rescue."""
    lipsync_only_fail = QCReport(
        passed=False,
        score=0.72,
        checks=[
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.90, hard=True),
            CheckResult(
                name="lipsync",
                status=CheckStatus.FAILED,
                score=0.10,
                hard=True,
                metrics={"correlation": 0.25},
            ),
        ],
    )
    shot = _make_shot("s001", 0, 0.0, 3.0, still_approved=True, attempts_allowed=3)
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="motion",
            path="assets/videos/s001_001.mp4",
            qc=lipsync_only_fail,
            rendered_shot_type=ShotType.LIPSYNC,
        )
    )
    shot.qc_retry_cost_usd = 0.99
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[lipsync_only_fail],
        lipsync_fallback_mode="broll",
        max_attempts=3,
        max_workers=max_workers,
    )
    project.config.retry.keep_vision_passing_lipsync = True
    project.config.retry.max_qc_cost_per_shot_usd = 0.05
    runner.run([AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.type is ShotType.LIPSYNC
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert len(shot.video.attempts) == 1
    assert shot.video.selected_attempt == 1
    assert shot.video.suggested_rescue is None


def test_build_suggested_rescue_edge_cases_without_best_or_conversion_workflows(
    project: Project, tmp_path: Path, sample_png: bytes
) -> None:
    """_build_suggested_rescue omits keep_best_take when best=None and returns None if no routes."""
    shot = _make_shot("s001", 0, 0.0, 3.0, still_approved=True, attempts_allowed=1)
    _, runner = _setup_runner_project(
        project,
        tmp_path,
        sample_png,
        [shot],
        video_reports=[QCReport(passed=False, score=0.2)],
        lipsync_fallback_mode="performance",
    )
    hint = runner._build_suggested_rescue(shot, AssetKind.VIDEO, shot.video, best=None)
    assert hint is not None
    assert "keep_best_take" not in hint.suggested_options
    assert hint.recommended == "switch_to_performance"

    # With no non-lipsync conversion workflows configured, no conversion was blocked.
    runner._router = None
    runner._templates.pop("i2v", None)
    assert runner._build_suggested_rescue(shot, AssetKind.VIDEO, shot.video, best=None) is None


def test_rescue_suggestion_validation_and_asset_state_clear_approval() -> None:
    """RescueSuggestion validates options; clear_approval wipes approval and rescue metadata."""
    with pytest.raises(ValidationError):
        RescueSuggestion(
            blocked_by="user_locked_type",
            suggested_options=[],
            recommended="keep_best_take",
        )
    with pytest.raises(ValidationError):
        RescueSuggestion(
            blocked_by="user_locked_type",
            suggested_options=["convert_to_cutaway"],
            recommended="keep_best_take",
        )
    with pytest.raises(ValidationError):
        RescueSuggestion(
            blocked_by="user_locked_type",
            suggested_options=["keep_best_take", "keep_best_take"],
            recommended="keep_best_take",
        )

    state = AssetState(
        status=AssetStatus.EXHAUSTED,
        selected_attempt=1,
        accepted_by_reviewer=True,
        reviewer_approved=True,
        reviewer_approved_attempt=1,
        reviewer_approved_shot_type=ShotType.LIPSYNC,
        exhausted_reason="creator_locked_conversion",
        suggested_rescue=RescueSuggestion(
            blocked_by="reviewer_approved_still",
            suggested_options=["keep_best_take", "switch_to_performance"],
            recommended="keep_best_take",
        ),
    )
    state.clear_approval()
    assert state.accepted_by_reviewer is False
    assert state.reviewer_approved is False
    assert state.reviewer_approved_attempt is None
    assert state.reviewer_approved_shot_type is None
    assert state.exhausted_reason is None
    assert state.model_limit is None
    assert state.suggested_rescue is None


def test_manifest_schema_includes_new_p0_fields() -> None:
    """Committed manifest.schema.json reflects all new PR-W1.1 model fields."""
    schema_path = Path(__file__).resolve().parents[1] / "schemas" / "manifest.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert "approval_schema_version" in schema["properties"]
    assert "user_locked_type" in schema["$defs"]["Shot"]["properties"]
    assert "rendered_shot_type" in schema["$defs"]["Attempt"]["properties"]
    asset_props = schema["$defs"]["AssetState"]["properties"]
    for key in ("reviewer_approved_attempt", "reviewer_approved_shot_type", "suggested_rescue"):
        assert key in asset_props
