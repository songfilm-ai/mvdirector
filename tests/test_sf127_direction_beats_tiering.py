# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for SF-127: tiered Vision QC direction_beats,
Frame-1 gaze_or_pose inheritance, and planner director-guidance prompt hygiene.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector import calibrate
from mvdirector.bench.vision_qc import QCItemVerdict, evaluate_hard_gate
from mvdirector.config import ProjectConfig, QCConfig
from mvdirector.generation.runner import _is_approved_frame1_only_failure
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    DefectTag,
    Framing,
    Manifest,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.qc.common import vision_checks
from mvdirector.qc.scoring import aggregate
from mvdirector.qc.video import (
    RemoteVideoQCResult,
    VideoQC,
    _maybe_salvage_grade_only_video_spec,
    _maybe_soften_marginal_video_spec,
)
from mvdirector.qc.vision import (
    _DIRECTION_BEATS_RUBRIC,
    _VIDEO_OBSERVER_NOTE,
    _VIDEO_SCOPE_NOTE,
    DirectionBeatCheck,
    VisionJudge,
    VisionVerdict,
    direction_beat_is_hard,
    evaluate_direction_beats,
)


class _StubVisionLLM:
    def __init__(self, verdict: VisionVerdict) -> None:
        self._verdict = verdict

    def complete_json(self, system: str, content: Any, schema: Any) -> Any:
        return self._verdict


def _make_manifest(
    *,
    style: str = "35mm indie live-action drama",
    ensemble: bool = False,
) -> Manifest:
    chars = {
        "lead": Character(name="Elena", appearance="vocalist in tailored wool coat"),
    }
    if ensemble:
        chars["co_lead"] = Character(name="Marcus", appearance="co-lead in slate jacket")
    return Manifest(
        title="Generic Visual Direction Study",
        duration=16.0,
        fps=24,
        characters=chars,
        visual_bible=VisualBible(
            style=style,
            lighting="soft practical key light",
            settings=[SetDesign(name="Rehearsal Hall", description="Warm timber studio room")],
        ),
    )


def _make_shot(
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    approved_still: bool = False,
    continuity: ContinuityMode = ContinuityMode.CUT,
    look_direction: str = "camera",
) -> Shot:
    still_state = AssetState(
        status=AssetStatus.PASSED if approved_still else AssetStatus.PENDING,
        selected_attempt=1 if approved_still else None,
        accepted_by_reviewer=approved_still,
    )
    return Shot(
        id="s004",
        index=3,
        start=6.0,
        end=10.0,
        type=shot_type,
        framing=framing,
        continuity=continuity,
        setting="Rehearsal Hall",
        character="lead",
        characters=["lead"],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        look_direction=look_direction,  # type: ignore[arg-type]
        still_prompt="Elena stands centered in warm tungsten key light looking forward.",
        motion_prompt="Sings with steady composed posture and natural vocal phrasing.",
        audio_slice=AudioSlice(path="assets/audio/s004.wav", start=6.0, end=10.0, head_handle=0.0),
        num_frames=97,
        still=still_state,
    )


def _dummy_png(tmp_path: Path, name: str = "frame.png") -> Path:
    path = tmp_path / name
    Image.new("RGB", (64, 64), (110, 120, 130)).save(path)
    return path


# ---------------------------------------------------------------------------
# 1. Typed severity tiering: soft vs. hard direction_beats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("aspect", ["gaze_or_pose", "primary_action"])
@pytest.mark.parametrize("status", ["missed", "reversed"])
@pytest.mark.parametrize("kind", [AssetKind.STILL, AssetKind.VIDEO])
def test_soft_acting_beats_apply_bounded_penalty_without_hard_cap(
    aspect: str,
    status: str,
    kind: AssetKind,
) -> None:
    """Soft gaze_or_pose / primary_action misses never hard-cap an otherwise passing take."""
    verdict = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.93,
        character_match=0.91,
        issues=[],
        direction_beats=[
            DirectionBeatCheck(
                aspect=aspect,  # type: ignore[arg-type]
                requested="subtle eyeline hold with relaxed shoulders",
                observed="brief downward glance mid-phrase",
                status=status,  # type: ignore[arg-type]
                severity="soft",
            )
        ],
    )
    eff_score, issues, metrics = evaluate_direction_beats(
        verdict, kind=kind, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert eff_score == pytest.approx(0.85)  # 0.88 - 0.03 bounded advisory penalty
    assert eff_score >= 0.70
    assert metrics["beats_checked"] == 1.0
    assert metrics["beats_missed"] == 0.0
    assert metrics["beats_reversed"] == 0.0
    assert metrics["beats_hard_failed"] == 0.0
    assert metrics["beats_soft_failed"] == 1.0
    assert metrics[f"beats_soft_{status}"] == 1.0
    assert metrics[f"beats_failed_{aspect}"] == 0.0
    assert metrics[f"beats_soft_failed_{aspect}"] == 1.0
    assert any(f"{aspect} {status} (soft)" in issue for issue in issues)


def test_soft_penalty_never_pushes_marginal_passing_take_below_hard_min_and_is_bounded() -> None:
    """Bounded penalty caps at 0.06 and floors passing takes at spec_hard_min."""
    soft_beats = [
        DirectionBeatCheck(
            aspect="gaze_or_pose",
            requested="unbroken lens eyeline",
            observed="glanced slightly off-axis",
            status="missed",
            severity="soft",
        ),
        DirectionBeatCheck(
            aspect="primary_action",
            requested="subtle shoulder lean",
            observed="remained upright",
            status="missed",
            severity="soft",
        ),
        DirectionBeatCheck(
            aspect="gaze_or_pose",
            requested="chin level",
            observed="chin dipped slightly",
            status="reversed",
            severity="soft",
        ),
    ]
    # Passing score right near threshold (0.71 >= 0.70): must stay >= 0.70 (no hard failure).
    near_bar = VisionVerdict(
        spec_match=0.71, artifact_free=0.92, character_match=0.90, direction_beats=soft_beats[:1]
    )
    score_near, _, _ = evaluate_direction_beats(
        near_bar, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert score_near == pytest.approx(0.70)

    # 3 soft beats cap total penalty at 0.06 (not 0.09).
    three_soft = VisionVerdict(
        spec_match=0.90, artifact_free=0.92, character_match=0.90, direction_beats=soft_beats
    )
    score_three, _, metrics = evaluate_direction_beats(
        three_soft, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert score_three == pytest.approx(0.84)
    assert metrics["beats_soft_failed"] == 3.0
    assert metrics["beats_hard_failed"] == 0.0


@pytest.mark.parametrize("aspect", ["mouth_state", "camera_move", "prop_or_framing"])
@pytest.mark.parametrize("judge_severity", ["hard", "soft", None])
def test_hard_production_aspects_always_hard_cap_even_if_judge_emits_soft(
    aspect: str,
    judge_severity: str | None,
) -> None:
    """mouth_state, supported camera_move, and prop_or_framing are always hard failures."""
    beat = DirectionBeatCheck(
        aspect=aspect,  # type: ignore[arg-type]
        requested="explicit continuity requirement",
        observed="clear continuity violation",
        status="reversed",
        severity=judge_severity,  # type: ignore[arg-type]
    )
    assert direction_beat_is_hard(beat, kind=AssetKind.VIDEO, supports_camera_motion=True) is True
    verdict = VisionVerdict(
        spec_match=0.92, artifact_free=0.94, character_match=0.92, direction_beats=[beat]
    )
    score, issues, metrics = evaluate_direction_beats(
        verdict, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=True
    )
    assert score == pytest.approx(0.65)  # spec_hard_min - 0.05
    assert metrics["beats_hard_failed"] == 1.0
    assert metrics["beats_reversed"] == 1.0
    assert metrics["beats_soft_failed"] == 0.0
    assert any(f"{aspect} reversed" in issue and "(soft)" not in issue for issue in issues)


@pytest.mark.parametrize("aspect", ["primary_action", "gaze_or_pose"])
def test_explicit_hard_severity_on_action_or_gaze_still_hard_fails(aspect: str) -> None:
    """Major action contradictions and structural facing reversals (severity='hard') hard-fail."""
    verdict = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.92,
        character_match=0.90,
        direction_beats=[
            DirectionBeatCheck(
                aspect=aspect,  # type: ignore[arg-type]
                requested="facing camera frontal",
                observed="turned completely back-to-camera",
                status="reversed",
                severity="hard",
            )
        ],
    )
    score, _, metrics = evaluate_direction_beats(
        verdict, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert score < 0.70
    assert metrics["beats_hard_failed"] == 1.0
    assert metrics["beats_reversed"] == 1.0
    assert metrics["beats_soft_failed"] == 0.0


def test_compliant_take_outranks_soft_miss_take_while_both_pass_best_attempt_selection(
    tmp_path: Path,
) -> None:
    """End-to-end vision_checks + aggregate + AssetState.best_attempt ranking."""
    png = _dummy_png(tmp_path)
    manifest = _make_manifest(style="Stylized painted animation", ensemble=True)
    shot = _make_shot(approved_still=True)
    weights = QCConfig().weights

    soft_verdict = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.92,
        character_match=0.91,
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="steady camera eyeline",
                observed="brief glance down during breath",
                status="missed",
                severity="soft",
            )
        ],
    )
    clean_verdict = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.92,
        character_match=0.91,
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="steady camera eyeline",
                observed="maintained steady eyeline throughout",
                status="matched",
                severity="soft",
            )
        ],
    )
    soft_checks = vision_checks(
        VisionJudge(_StubVisionLLM(soft_verdict)),  # type: ignore[arg-type]
        [png, png],
        shot,
        manifest,
        AssetKind.VIDEO,
        hard_min=0.70,
        character_hard_min=0.65,
        spec_hard_min=0.70,
        supports_camera_motion=False,
    )
    clean_checks = vision_checks(
        VisionJudge(_StubVisionLLM(clean_verdict)),  # type: ignore[arg-type]
        [png, png],
        shot,
        manifest,
        AssetKind.VIDEO,
        hard_min=0.70,
        character_hard_min=0.65,
        spec_hard_min=0.70,
        supports_camera_motion=False,
    )
    soft_report = aggregate(soft_checks, weights, pass_score=0.70)
    clean_report = aggregate(clean_checks, weights, pass_score=0.70)

    # Soft-miss take PASSES cleanly without retry exhaustion, with advisory note surfaced.
    assert soft_report.passed is True
    assert clean_report.passed is True
    soft_spec = next(c for c in soft_checks if c.name == "vision_spec")
    assert soft_spec.status is CheckStatus.PASSED
    assert "gaze_or_pose missed (soft)" in soft_spec.detail
    assert soft_spec.metrics["beats_soft_failed"] == 1.0
    assert soft_spec.metrics["beats_hard_failed"] == 0.0

    # Compliant take strictly outranks soft-miss take in best-attempt selection.
    assert clean_report.score > soft_report.score
    state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.mp4",
                qc=soft_report,
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.NEW_SEED,
                seed=2,
                prompt="p",
                path="a2.mp4",
                qc=clean_report,
            ),
        ]
    )
    best = state.best_attempt()
    assert best is not None and best.number == 2


# ---------------------------------------------------------------------------
# 2. Legacy / stub backwards compatibility & downstream gate parity
# ---------------------------------------------------------------------------


def test_legacy_omitted_severity_backwards_compatibility_and_normalization() -> None:
    """Omitting severity stays backwards-compatible; stationary video gaze_or_pose miss is soft."""
    parsed = VisionVerdict.model_validate(
        {
            "spec_match": 0.86,
            "artifact_free": 0.90,
            "direction_beats": [
                {
                    "aspect": "gaze_or_pose",
                    "requested": "chin tilted up",
                    "observed": "neutral chin",
                    "status": "missed",
                    # severity omitted (legacy judge)
                },
                {
                    "aspect": "primary_action",
                    "requested": "subtle head nod",
                    "observed": "minimal movement",
                    "status": "missed",
                    "severity": "  SOFT ",
                },
                {
                    "aspect": "prop_or_framing",
                    "requested": "guitar held in frame",
                    "observed": "guitar missing",
                    "status": "missed",
                    "severity": "bogus_value",  # coerces cleanly to None without dropping beat
                },
                {
                    "aspect": "gaze_or_pose",
                    "requested": "looking left",
                    "observed": "looking right in frame 1",
                    "status": "reversed",
                    "present_in_frame1": "yes",
                },
            ],
        }
    )
    assert len(parsed.direction_beats) == 4
    assert parsed.direction_beats[0].severity is None
    assert parsed.direction_beats[1].severity == "soft"
    assert parsed.direction_beats[2].severity is None
    assert parsed.direction_beats[3].present_in_frame1 is True

    # Stationary audio-driven video: legacy omitted-severity missed gaze_or_pose defaults to soft.
    assert (
        direction_beat_is_hard(
            parsed.direction_beats[0], kind=AssetKind.VIDEO, supports_camera_motion=False
        )
        is False
    )
    # Still QC or camera-capable video: legacy omitted-severity gaze_or_pose stays hard.
    assert (
        direction_beat_is_hard(
            parsed.direction_beats[0], kind=AssetKind.STILL, supports_camera_motion=True
        )
        is True
    )
    assert (
        direction_beat_is_hard(
            parsed.direction_beats[0], kind=AssetKind.VIDEO, supports_camera_motion=True
        )
        is True
    )


def test_soft_beats_do_not_block_grade_salvage_soft_pass_frame1_short_circuit_or_bench_gate() -> (
    None
):
    """Downstream gates check hard beat counts only; soft beats never cause false blocks."""
    weights = QCConfig().weights

    # 1. Grade salvage allowed when only soft beat failed alongside grade_only_mismatch.
    salvage_checks = [
        CheckResult(
            name="vision_spec",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.60,
            metrics={
                "vision_spec": 0.60,
                "grade_only_mismatch": 1.0,
                "spec_min": 0.70,
                "beats_missed": 0.0,
                "beats_reversed": 0.0,
                "beats_soft_failed": 1.0,
            },
        )
    ]
    _maybe_salvage_grade_only_video_spec(
        salvage_checks, max_margin=0.20, weights=weights, pass_score=0.0
    )
    assert any(c.name == "salvage_by_grade" for c in salvage_checks)

    # 2. Marginal video spec soft-pass allowed with soft beat (blocked by hard beat).
    marginal_checks = [
        CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.90),
        CheckResult(
            name="vision_spec",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.64,
            metrics={
                "vision_spec": 0.64,
                "beats_missed": 0.0,
                "beats_reversed": 0.0,
                "beats_soft_failed": 1.0,
            },
        ),
    ]
    _maybe_soften_marginal_video_spec(
        marginal_checks,
        effective_spec_min=0.70,
        effective_soft_min=0.60,
        weights=weights,
        pass_score=0.70,
    )
    assert marginal_checks[-1].status is CheckStatus.PASSED

    # 3. Approved-Frame-1 retry short-circuit allowed with soft beat (blocked by hard beat).
    shot = _make_shot(approved_still=True)
    f1_with_soft = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        path="v.mp4",
        qc=aggregate(
            [
                CheckResult(
                    name="vision_spec",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.45,
                    present_in_frame1=True,
                    metrics={
                        "vision_spec": 0.45,
                        "frame1_defect": 1.0,
                        "beats_missed": 0.0,
                        "beats_reversed": 0.0,
                        "beats_soft_failed": 1.0,
                    },
                )
            ],
            weights,
            pass_score=0.70,
        ),
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, f1_with_soft) is True

    # 4. Vision QC benchmark hard gate passes soft-only beats and fails hard beats.
    gate = evaluate_hard_gate(
        [
            QCItemVerdict(
                item_id="p:s1:a1",
                project="p",
                shot_id="s1",
                still_path="s1.png",
                ground_truth_good=True,
                vision_spec=0.85,
                vision_artifacts=0.90,
                vision_character=0.90,
                direction_beats=[
                    DirectionBeatCheck(
                        aspect="gaze_or_pose",
                        requested="slight off-camera glance",
                        observed="looked straight ahead",
                        status="missed",
                        severity="soft",
                    )
                ],
                beats_soft_failed=1,
            ),
            QCItemVerdict(
                item_id="p:s2:a1",
                project="p",
                shot_id="s2",
                still_path="s2.png",
                ground_truth_good=False,
                vision_spec=0.85,
                vision_artifacts=0.90,
                vision_character=0.90,
                direction_beats=[
                    DirectionBeatCheck(
                        aspect="prop_or_framing",
                        requested="lantern held in frame",
                        observed="lantern missing",
                        status="missed",
                        severity="hard",
                    )
                ],
                beats_missed=1,
            ),
        ],
        spec_min=0.70,
        artifacts_min=0.70,
        character_min=0.65,
    )
    assert gate.tp == 1 and gate.tn == 1 and gate.fp == 0 and gate.fn == 0

    # 5. Calibration ignores all new beat telemetry metrics.
    for key in (
        "beats_hard_failed",
        "beats_soft_missed",
        "beats_soft_reversed",
        "beats_soft_failed",
        "beats_waived_frame1",
    ):
        assert key in calibrate._IGNORED_METRICS


# ---------------------------------------------------------------------------
# 3. Frame-1 baseline inheritance for gaze_or_pose on video clips
# ---------------------------------------------------------------------------


def test_frame1_gaze_or_pose_inheritance_prompts_and_specification() -> None:
    """Video prompts and approved-Frame-1 spec instruct frames 2 -> N delta for gaze_or_pose."""
    rubric = " ".join(_DIRECTION_BEATS_RUBRIC.lower().split())
    scope = " ".join(_VIDEO_SCOPE_NOTE.lower().split())
    observer = " ".join(_VIDEO_OBSERVER_NOTE.lower().split())
    assert "approved frame 1" in rubric and "present_in_frame1" in rubric
    assert "'severity'" in rubric and "'hard'" in rubric and "'soft'" in rubric
    assert "static baseline gaze/facing/posture" in scope
    assert "direction_beats.gaze_or_pose" in scope
    assert "baseline starting eyeline, head/body facing, and resting posture" in observer

    manifest = _make_manifest()
    approved_shot = _make_shot(approved_still=True, continuity=ContinuityMode.CUT)
    spec_video = VisionJudge.specification(approved_shot, manifest, kind=AssetKind.VIDEO)
    assert "Gaze & posture (frames 2 -> N delta only):" in spec_video
    assert "direction_beats.gaze_or_pose" in spec_video

    # Not emitted on stills or CONTINUE shots (no reviewer-approved starting frame baseline).
    spec_still = VisionJudge.specification(approved_shot, manifest, kind=AssetKind.STILL)
    assert "Gaze & posture (frames 2 -> N delta only):" not in spec_still
    cont_shot = _make_shot(approved_still=True, continuity=ContinuityMode.CONTINUE)
    spec_cont = VisionJudge.specification(cont_shot, manifest, kind=AssetKind.VIDEO)
    assert "Gaze & posture (frames 2 -> N delta only):" not in spec_cont


def test_frame1_gaze_or_pose_inheritance_waives_inherited_beats_but_fails_new_reversals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composed VideoQC.evaluate waives Frame-1-inherited gaze/pose beats on approved stills,
    but still hard-fails new frames 2 -> N hard contradictions and still/unapproved violations.
    """
    manifest = _make_manifest(style="Documentary concert film")
    approved_shot = _make_shot(approved_still=True)
    unapproved_shot = _make_shot(approved_still=False)
    cfg = ProjectConfig()
    dummy_frame = np.zeros((32, 32, 3), dtype=np.uint8)

    def _run_video_qc(shot: Shot, verdict: VisionVerdict):
        judge = VisionJudge(_StubVisionLLM(verdict))  # type: ignore[arg-type]
        vqc = VideoQC(cfg.qc, cfg.video, None, None, judge)
        local_checks = [
            CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="duration", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="temporal", status=CheckStatus.PASSED, hard=False, score=0.95),
            CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.90),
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
        return vqc.evaluate(tmp_path / "clip.mp4", shot, manifest, tmp_path / "s.wav", None)

    # 1. Static Frame-1 gaze_or_pose (present_in_frame1=True, even severity='hard') is waived.
    f1_beat_verdict = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.93,
        character_match=0.92,
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="arms relaxed at sides, direct eye contact",
                observed="arms already folded and eyes angled off-axis in Frame 1",
                status="reversed",
                severity="hard",
                present_in_frame1=True,
            )
        ],
    )
    rep_waived = _run_video_qc(approved_shot, f1_beat_verdict)
    assert rep_waived.passed is True
    spec_waived = next(c for c in rep_waived.checks if c.name == "vision_spec")
    assert spec_waived.score == pytest.approx(0.88)
    assert spec_waived.metrics.get("beats_waived_frame1") == 1.0

    # 2. Legacy/stub frame1_defect=True (no temporal defect tags) also waives gaze_or_pose.
    legacy_f1_verdict = VisionVerdict(
        spec_match=0.86,
        artifact_free=0.92,
        character_match=0.91,
        frame1_defect=True,
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="angled screen-right",
                observed="facing camera since frame 1",
                status="reversed",
                severity="hard",
            )
        ],
    )
    rep_legacy_f1 = _run_video_qc(approved_shot, legacy_f1_verdict)
    assert rep_legacy_f1.passed is True
    spec_legacy = next(c for c in rep_legacy_f1.checks if c.name == "vision_spec")
    assert spec_legacy.metrics.get("beats_waived_frame1") == 1.0

    # 3. Negative boundary: unapproved still does NOT waive present_in_frame1.
    rep_unapproved = _run_video_qc(unapproved_shot, f1_beat_verdict)
    assert rep_unapproved.passed is False

    # 4. Negative boundary: still QC never waives present_in_frame1.
    still_score, _, still_metrics = evaluate_direction_beats(
        f1_beat_verdict, kind=AssetKind.STILL, spec_hard_min=0.70, approved_frame1=True
    )
    assert still_score < 0.70
    assert still_metrics["beats_hard_failed"] == 1.0

    # 5. Negative boundary: NEW frames 2 -> N hard gaze_or_pose reversal STILL hard-fails.
    new_reversal = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.92,
        character_match=0.91,
        frame1_defect=False,
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="hold frontal camera contact",
                observed="turns 180 degrees away from camera in frames 3 -> 5",
                status="reversed",
                severity="hard",
                present_in_frame1=False,
            )
        ],
    )
    rep_new = _run_video_qc(approved_shot, new_reversal)
    assert rep_new.passed is False

    # 6. Negative boundary: frame1_defect=True WITH temporal or unrelated defect tag does NOT
    #    waive a hard gaze_or_pose reversal when present_in_frame1 is False.
    for tag in (DefectTag.DURATION_MOTION, DefectTag.TEXT_ARTIFACT):
        mixed_tag = VisionVerdict(
            spec_match=0.88,
            artifact_free=0.92,
            character_match=0.91,
            frame1_defect=True,
            defect_tags=[tag],
            direction_beats=[
                DirectionBeatCheck(
                    aspect="gaze_or_pose",
                    requested="hold frontal framing",
                    observed="whips head 180 degrees backward mid-clip",
                    status="reversed",
                    severity="hard",
                    present_in_frame1=False,
                )
            ],
        )
        rep_mixed = _run_video_qc(approved_shot, mixed_tag)
        assert rep_mixed.passed is False, tag


# ---------------------------------------------------------------------------
# 4. Planner prompt hygiene (BIBLE_SYSTEM & SHOTS_SYSTEM)
# ---------------------------------------------------------------------------


def test_planner_prompts_normalize_negative_director_guidance_without_word_bloat() -> None:
    bible_norm = " ".join(prompts.BIBLE_SYSTEM.lower().split())
    shots_norm = " ".join(prompts.SHOTS_SYSTEM.lower().split())
    assert len(prompts.BIBLE_SYSTEM.split()) < 600
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert "director guidance" in bible_norm and "positive visual staging" in bible_norm
    assert "director guidance" in shots_norm and "positive visual direction" in shots_norm
    assert "negative micro-bans" in shots_norm


def test_frame1_waiver_does_not_drop_passing_matched_or_partial_beats() -> None:
    """Only failing (missed/reversed) Frame-1 beats are waived; passing beats stay checked."""
    verdict = VisionVerdict(
        spec_match=0.90,
        artifact_free=0.94,
        character_match=0.92,
        frame1_defect=True,
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="steady frontal eyeline",
                observed="maintained frontal eyeline",
                status="matched",
                severity="soft",
            ),
            DirectionBeatCheck(
                aspect="mouth_state",
                requested="mouth closed",
                observed="mouth stayed closed from Frame 1",
                status="partial",
                severity="hard",
                present_in_frame1=True,
            ),
        ],
    )
    score, _, metrics = evaluate_direction_beats(
        verdict, kind=AssetKind.VIDEO, spec_hard_min=0.70, approved_frame1=True
    )
    assert score == pytest.approx(0.90)
    assert metrics["beats_checked"] == 2.0
    assert "beats_waived_frame1" not in metrics
    assert metrics["beats_hard_failed"] == 0.0
    assert metrics["beats_soft_failed"] == 0.0


def test_soft_beat_detail_scoped_to_vision_spec_and_failing_score_never_lifted(
    tmp_path: Path,
) -> None:
    """Soft beat summaries stay on vision_spec (never leaking onto clean artifact/character checks),
    and an already-failing spec_match (< spec_hard_min) is never lifted to passing by soft beats.
    """
    png = _dummy_png(tmp_path)
    manifest = _make_manifest()
    shot = _make_shot(approved_still=True)
    soft_beat = DirectionBeatCheck(
        aspect="gaze_or_pose",
        requested="steady lens eyeline",
        observed="brief glance downward",
        status="missed",
        severity="soft",
    )
    passing_verdict = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.82,
        character_match=0.82,
        issues=[],
        direction_beats=[soft_beat],
    )
    checks = vision_checks(
        VisionJudge(_StubVisionLLM(passing_verdict)),  # type: ignore[arg-type]
        [png, png],
        shot,
        manifest,
        AssetKind.VIDEO,
        hard_min=0.70,
        character_hard_min=0.65,
        spec_hard_min=0.70,
        supports_camera_motion=False,
    )
    by_name = {c.name: c for c in checks}
    assert by_name["vision_spec"].status is CheckStatus.PASSED
    assert "gaze_or_pose missed (soft)" in by_name["vision_spec"].detail
    assert by_name["vision_artifacts"].detail == ""
    assert by_name["vision_character"].detail == ""

    already_failing = VisionVerdict(
        spec_match=0.60,
        artifact_free=0.90,
        character_match=0.90,
        direction_beats=[soft_beat],
    )
    eff_score, _, _ = evaluate_direction_beats(
        already_failing, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert eff_score == pytest.approx(0.57)
    assert eff_score < 0.70


def test_shots_system_keeps_framing_and_camera_guidance_after_compaction() -> None:
    """Compacting SHOTS_SYSTEM for the new rule must not drop unrelated shot-writer guidance."""
    from mvdirector.planning import prompts

    text = " ".join(prompts.SHOTS_SYSTEM.split())
    assert "rule-of-thirds blocking on wide performance shots" in text
    assert '"locked-off camera"' in text
    assert "prefer close_up/medium_close/medium and ONE instant beat" in text
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
