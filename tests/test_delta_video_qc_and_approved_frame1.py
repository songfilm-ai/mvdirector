# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for PR 1: delta-only video QC, empty-cast lipsync spec, approved Frame-1
short-circuit, and marginal vision_spec soft-pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import ProjectConfig, VideoQCConfig
from mvdirector.generation.runner import RunBudget, ShotRunner, _is_approved_frame1_only_failure
from mvdirector.models import (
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
    VisualBible,
)
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.remote import RemoteVideoQCResult
from mvdirector.qc.video import VideoQC, _maybe_soften_marginal_video_spec
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate


class _FakeVisionLLM:
    def __init__(self, verdict: VisionVerdict) -> None:
        self.verdict = verdict
        self.content: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        self.content = content
        return self.verdict


class _FixedVideoGate:
    def __init__(self, report: QCReport) -> None:
        self._report = report
        self.calls = 0

    def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
        del args, kwargs
        self.calls += 1
        return self._report


def _make_multi_cast_manifest(*, shot_type: ShotType = ShotType.LIPSYNC) -> tuple[Manifest, Shot]:
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE,
        section="Chorus 1",
        setting="Jazz Lounge",
        characters=[],
        singers=[],
        still_prompt="Performer at a brass microphone in a dimly lit jazz lounge.",
        motion_prompt="Performer sings directly into the lens with subtle head movement.",
        still=AssetState(status=AssetStatus.PASSED, selected_attempt=1, accepted_by_reviewer=False),
        video=AssetState(attempts_allowed=4),
    )
    manifest = Manifest(
        title="Midnight Brass",
        duration=180.0,
        fps=24,
        characters={
            "lead_a": Character(name="Aria", appearance="Silver blazer"),
            "lead_b": Character(name="Bram", appearance="Charcoal trench coat"),
        },
        visual_bible=VisualBible(
            concept="Late-night acoustic session",
            style="35mm cinematic grain",
            palette="amber and indigo",
            lighting="warm tungsten key",
            exclusions=["readable signage", "modern logos"],
            rules=["No overlaid text or watermarks"],
            settings=[SetDesign(name="Jazz Lounge", description="Wood-paneled club with lamps")],
        ),
        shots=[shot],
    )
    return manifest, shot


def test_empty_cast_lipsync_shot_in_multi_character_song_never_emits_non_singing_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, shot = _make_multi_cast_manifest(shot_type=ShotType.LIPSYNC)
    spec = VisionJudge.specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "Non-singing performance — mouths closed" not in spec

    # Even if singing_characters resolves empty, LIPSYNC never emits closed-mouth non-singing.
    monkeypatch.setattr(Manifest, "singing_characters", lambda _self, _s: [])
    empty_singing_spec = VisionJudge.specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "Non-singing performance — mouths closed" not in empty_singing_spec
    assert "Active singing/lip-sync shot" in empty_singing_spec

    # Negative boundary: genuine non-singing performance shot STILL enforces mouths closed.
    _, perf_shot = _make_multi_cast_manifest(shot_type=ShotType.PERFORMANCE)
    perf_spec = VisionJudge.specification(perf_shot, manifest, kind=AssetKind.VIDEO)
    assert "Non-singing performance — mouths closed, nobody singing." in perf_spec


def test_approved_frame1_video_uses_delta_only_spec() -> None:
    manifest, shot = _make_multi_cast_manifest(shot_type=ShotType.LIPSYNC)

    # Still audit keeps full static exclusions & strict no-text audit.
    still_spec = VisionJudge.specification(shot, manifest, kind=AssetKind.STILL)
    assert "Must NOT appear in frame (hard fail if visible): readable signage" in still_spec
    assert "Strict no-text / no-logo audit:" in still_spec

    # Unapproved video keeps strict audit (allowing autopilot still-restart on frame1_defect).
    unapproved_video_spec = VisionJudge.specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "Must NOT appear in frame (hard fail if visible):" in unapproved_video_spec
    assert "Strict no-text / no-logo audit:" in unapproved_video_spec

    # Reviewer-approved Frame 1 switches video QC to temporal delta-only framing.
    shot.still.accepted_by_reviewer = True
    shot.characters = ["lead_a", "lead_b"]
    approved_video_spec = VisionJudge.specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "Approved Frame 1 baseline (locked" in approved_video_spec
    assert "Temporal exclusions (frames 2 -> N only" in approved_video_spec
    assert "Temporal overlay audit (frames 2 -> N only):" in approved_video_spec
    assert "Temporal cast parity (frames 2 -> N only):" in approved_video_spec
    assert "EXACTLY 2 distinct named performers" not in approved_video_spec
    assert "Must NOT appear in frame (hard fail if visible):" not in approved_video_spec
    assert "Strict no-text / no-logo audit:" not in approved_video_spec

    # CONTINUE handoff shots must not treat shot.still as an approved Frame 1 baseline.
    from mvdirector.models import ContinuityMode

    shot.continuity = ContinuityMode.CONTINUE
    continue_spec = VisionJudge.specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "Approved Frame 1 baseline (locked" not in continue_spec


def test_is_approved_frame1_only_failure_short_circuits_only_true_approved_frame1_defects() -> None:
    _, shot = _make_multi_cast_manifest(shot_type=ShotType.LIPSYNC)
    shot.still.accepted_by_reviewer = True

    def _attempt(checks: list[CheckResult], *, passed: bool = False) -> Attempt:
        return Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=42,
            prompt="motion",
            qc=QCReport(passed=passed, score=0.55, checks=checks),
        )

    f1_only = _attempt(
        [
            CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.88),
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.35,
                detail="Background signage present in Frame 1",
                metrics={"vision_spec": 0.35, "frame1_defect": 1.0},
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, f1_only) is True
    assert _is_approved_frame1_only_failure(shot, AssetKind.STILL, f1_only) is False

    # Fixable mechanical/lipsync failure alongside frame1_defect MUST keep retrying.
    f1_plus_lipsync = _attempt(
        [
            CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.10),
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.35,
                metrics={"vision_spec": 0.35, "frame1_defect": 1.0},
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, f1_plus_lipsync) is False

    # Unverified vision outage must NOT trigger Frame-1 short-circuit.
    unverified = _attempt(
        [
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=None,
                metrics={"vision_unverified": 1.0, "frame1_defect": 1.0},
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, unverified) is False

    # Temporal artifact failure (not Frame 1) must NOT short-circuit.
    temporal_vision = _attempt(
        [
            CheckResult(
                name="vision_artifacts",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.30,
                detail="Face melts into blurry ghost in frame 4",
                metrics={"vision_artifacts": 0.30},
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, temporal_vision) is False

    # Direction-beat miss/reversal alongside frame1_defect MUST keep retrying.
    f1_plus_beat = _attempt(
        [
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.40,
                detail="Background signage in frame 1",
                metrics={"vision_spec": 0.40, "frame1_defect": 1.0, "beats_missed": 1.0},
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, f1_plus_beat) is False

    # Mixed Frame-1 + temporal failure (without explicit flag or with temporal contrast) retries.
    mixed_regex = _attempt(
        [
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.40,
                detail=(
                    "Forbidden poster visible in frame 1; Face melts into blurry ghost in frame 4."
                ),
                metrics={"vision_spec": 0.40},
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, mixed_regex) is False

    mixed_contrast = _attempt(
        [
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.40,
                detail="Background plaque in frame 1; Hand morphs after frame 1.",
                metrics={"vision_spec": 0.40, "frame1_defect": 1.0},
                present_in_frame1=True,
                defect_tags=[DefectTag.TEXT_ARTIFACT, DefectTag.DURATION_MOTION],
            ),
        ]
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, mixed_contrast) is False

    # Unapproved still must NOT short-circuit (so autopilot still-restart can run).
    shot.still.accepted_by_reviewer = False
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, f1_only) is False


def test_marginal_video_spec_soft_pass_end_to_end_and_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = {"temporal": 1.0, "lipsync": 3.0, "vision_spec": 2.0, "vision_artifacts": 2.0}
    manifest, shot = _make_multi_cast_manifest(shot_type=ShotType.LIPSYNC)
    shot.start = 20.0
    shot.end = 24.0
    cfg = ProjectConfig()
    dummy_frame = np.zeros((32, 32, 3), dtype=np.uint8)

    def _run_video_qc(verdict: VisionVerdict, *, lipsync_passed: bool = True) -> QCReport:
        llm = _FakeVisionLLM(verdict)
        judge = VisionJudge(llm)  # type: ignore[arg-type]
        vqc = VideoQC(cfg.qc, cfg.video, None, None, judge)
        local_checks = [
            CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="duration", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="temporal", status=CheckStatus.PASSED, hard=False, score=0.95),
            CheckResult(
                name="lipsync",
                status=CheckStatus.PASSED if lipsync_passed else CheckStatus.FAILED,
                hard=True,
                score=0.88 if lipsync_passed else 0.10,
            ),
        ]
        monkeypatch.setattr(
            vqc,
            "evaluate_local_checks",
            lambda *a, **kw: RemoteVideoQCResult(
                checks=local_checks,
                vision_frames=[dummy_frame, dummy_frame],
                early_technical_fail=False,
            ),
        )
        return vqc.evaluate(tmp_path / "clip.mp4", shot, manifest, tmp_path / "s01.wav", None)

    # Marginal vision_spec (0.64) with healthy lipsync/temporal/artifacts passes end-to-end.
    report_pass = _run_video_qc(
        VisionVerdict(spec_match=0.64, artifact_free=0.88, character_match=0.86)
    )
    assert report_pass.passed is True
    spec_chk = next(c for c in report_pass.checks if c.name == "vision_spec")
    assert spec_chk.status is CheckStatus.PASSED
    assert spec_chk.hard is False
    assert spec_chk.metrics.get("soft_passed_marginal_spec") == 1.0

    # Below soft-pass floor (0.58 < 0.60) MUST still fail.
    report_low = _run_video_qc(
        VisionVerdict(spec_match=0.58, artifact_free=0.95, character_match=0.95)
    )
    assert report_low.passed is False

    # Failed lipsync blocks marginal vision_spec soft-pass.
    report_bad_sync = _run_video_qc(
        VisionVerdict(spec_match=0.66, artifact_free=0.92, character_match=0.90),
        lipsync_passed=False,
    )
    assert report_bad_sync.passed is False

    # Explicit missed/reversed direction beats (capped to 0.65) MUST NOT be softened to PASS.
    from mvdirector.qc.vision import DirectionBeatCheck

    report_missed_beat = _run_video_qc(
        VisionVerdict(
            spec_match=0.82,
            artifact_free=0.92,
            character_match=0.90,
            direction_beats=[
                DirectionBeatCheck(
                    aspect="primary_action",
                    requested="raises guitar overhead",
                    observed="arms stayed lowered",
                    status="missed",
                )
            ],
        )
    )
    assert report_missed_beat.passed is False

    # Frame-1 defect blocks marginal vision_spec soft-pass.
    checks_f1 = [
        CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.90),
        CheckResult(
            name="vision_spec",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.65,
            metrics={"vision_spec": 0.65, "frame1_defect": 1.0},
        ),
    ]
    _maybe_soften_marginal_video_spec(
        checks_f1,
        effective_spec_min=0.70,
        effective_soft_min=0.60,
        weights=weights,
        pass_score=0.70,
    )
    assert checks_f1[-1].status is CheckStatus.FAILED

    # Config rejects boolean values on vision_spec_soft_pass_min.
    assert VideoQCConfig().vision_spec_soft_pass_min == pytest.approx(0.60)
    with pytest.raises(ValueError, match="not a boolean"):
        ProjectConfig.model_validate({"qc": {"video": {"vision_spec_soft_pass_min": True}}})


@pytest.mark.parametrize("max_concurrency", [1, 2])
@pytest.mark.parametrize("keep_still", [True, False])
def test_runner_short_circuits_approved_frame1_video_retries_end_to_end(
    project: Project,
    sample_png: bytes,
    sample_mp4: bytes,
    max_concurrency: int,
    keep_still: bool,
) -> None:
    """Composed ShotRunner stops after 1 video attempt on an approved Frame-1 defect,
    preserving the approved still even when keep_still_on_video_fail=False.
    """
    project.config.retry.max_attempts = 4
    project.config.retry.lipsync_fallback = True
    project.config.retry.keep_still_on_video_fail = keep_still
    templates = {
        name: WorkflowTemplate.load(name, project.path("workflows") / rel)
        for name, rel in project.config.comfy.workflows.items()
    }

    manifest, shot = _make_multi_cast_manifest(shot_type=ShotType.LIPSYNC)
    audio_abs = project.path(shot.audio_slice.path)
    audio_abs.parent.mkdir(parents=True, exist_ok=True)
    audio_abs.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    still_rel = "assets/stills/s01_a01.png"
    still_abs = project.path(still_rel)
    still_abs.parent.mkdir(parents=True, exist_ok=True)
    still_abs.write_bytes(sample_png)
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        accepted_by_reviewer=True,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=7,
                prompt=shot.still_prompt,
                path=still_rel,
                qc=QCReport(passed=True, score=0.92, checks=[]),
            )
        ],
    )
    shot.video = AssetState(attempts_allowed=4)
    project.save_manifest(manifest)

    f1_report = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.90),
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.35,
                detail="Background signage present in Frame 1.",
                metrics={"vision_spec": 0.35, "frame1_defect": 1.0},
            ),
        ],
    )
    video_gate = _FixedVideoGate(f1_report)
    fake = FakeComfy(sample_png, sample_mp4)
    with ComfyClient(project.config.comfy, transport=fake.transport()) as comfy:
        gates = QualityGates(
            image=ScriptedGate([True]),  # type: ignore[arg-type]
            video=video_gate,  # type: ignore[arg-type]
            face_analyzer=None,
        )
        runner = ShotRunner(
            project,
            manifest,
            comfy,
            gates,
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            templates,
            RunBudget(20),
            max_concurrency=max_concurrency,
        )
        runner.run([AssetKind.VIDEO])

    # Must stop after 1 video attempt — never burn Attempts 2-4, never wipe approved still,
    # and never convert a reviewer-approved singing shot into b-roll!
    assert len(shot.video.attempts) == 1
    assert video_gate.calls == 1
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.exhausted_reason == "approved_frame1_defect"
    assert shot.still.status is AssetStatus.PASSED
    assert shot.still.accepted_by_reviewer is True
    assert shot.still_restarts == 0
    assert shot.type is ShotType.LIPSYNC


def test_qc_passed_still_reviewer_approved_triggers_delta_qc_and_short_circuit() -> None:
    """Approving a QC-passed still sets reviewer_approved (not accepted_by_reviewer) and enables
    delta-only video QC plus approved Frame-1 short-circuiting without skewing report tallies."""
    from mvdirector.review import policy as review_policy

    manifest, shot = _make_multi_cast_manifest(shot_type=ShotType.LIPSYNC)
    shot.characters = ["lead_a"]
    shot.singers = ["lead_a"]
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        accepted_by_reviewer=False,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.still_prompt,
                path="assets/stills/s01_01.png",
                qc=QCReport(passed=True, score=0.93, checks=[]),
            )
        ],
    )

    review_policy.approve(manifest, shot.id, stills_only=True)
    assert shot.still.reviewer_approved is True
    assert shot.still.accepted_by_reviewer is False
    assert shot.still.is_reviewer_approved is True

    video_spec = VisionJudge.specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "Approved Frame 1 baseline (locked" in video_spec
    assert "Temporal exclusions (frames 2 -> N only" in video_spec

    attempt = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=2,
        prompt=shot.motion_prompt,
        qc=QCReport(
            passed=False,
            score=0.35,
            checks=[
                CheckResult(
                    name="vision_spec",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.35,
                    detail="Static background banner visible in Frame 1.",
                    metrics={"frame1_defect": 1.0},
                )
            ],
        ),
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, attempt) is True

    # Resetting the still clears reviewer_approved so a regenerated still must be re-approved.
    shot.still.reset(4)
    assert shot.still.reviewer_approved is False
    assert shot.still.is_reviewer_approved is False
