# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Salvage-by-grade: accept grade-only Vision QC misses and color-match them at assembly."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector.assemble import (
    ClipPlan,
    assemble,
    grade_match_references,
    intercut_plans,
    plan_clips,
)
from mvdirector.config import ProjectConfig, QCConfig, VideoConfig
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
    ContinuityMode,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from mvdirector.qc.common import report_salvaged_by_grade, vision_checks
from mvdirector.qc.video import VideoQC, _maybe_salvage_grade_only_video_spec
from mvdirector.qc.vision import (
    _BLIND_AUDITOR_SYSTEM,
    _GRADE_ONLY_NOTE,
    _SYSTEM,
    VisionJudge,
    VisionVerdict,
)
from tests.conftest import needs_ffmpeg


class FakeLLM:
    def __init__(self, verdict: VisionVerdict):
        self.verdict = verdict

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        return self.verdict


def _shot(sid: str = "s001", setting: str = "Kitchen", **extra: Any) -> Shot:
    return Shot(
        id=sid,
        index=0,
        start=0.0,
        end=2.0,
        type=ShotType.BROLL,
        framing=Framing.WIDE,
        setting=setting,
        audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=2.5, head_handle=0.0),
        num_frames=48,
        **extra,
    )


@pytest.fixture
def png(tmp_path: Path, sample_png: bytes) -> Path:
    path = tmp_path / "frame.png"
    path.write_bytes(sample_png)
    return path


def _run(verdict: VisionVerdict, png: Path, kind: AssetKind, *, salvage: bool = True):
    manifest = Manifest(title="t", duration=2.0, fps=24, character=Character(appearance="x"))
    results = vision_checks(
        VisionJudge(FakeLLM(verdict)),
        [png],
        _shot(),
        manifest,
        kind,
        0.3,
        0.4,
        spec_hard_min=0.5,
        salvage_by_grade=salvage,
    )
    if salvage and kind is AssetKind.VIDEO:
        # What VideoQC.evaluate does once every check is known.
        _maybe_salvage_grade_only_video_spec(
            results, max_margin=0.2, weights=QCConfig().weights, pass_score=0.0
        )
    return {c.name: c for c in results}


def _grade_only(**kw: Any) -> VisionVerdict:
    base: dict[str, Any] = {
        "spec_match": 0.3,
        "artifact_free": 0.9,
        "character_match": None,
        "issues": ["night interior far too bright"],
        "fix": "darker",
        "grade_only_mismatch": True,
    }
    base.update(kw)
    return VisionVerdict(**base)


def test_verdict_coerces_grade_only_flag() -> None:
    assert VisionVerdict(
        spec_match=1, artifact_free=1, grade_only_mismatch="yes"
    ).grade_only_mismatch
    assert not VisionVerdict(
        spec_match=1, artifact_free=1, grade_only_mismatch=3
    ).grade_only_mismatch
    assert not VisionVerdict(spec_match=1, artifact_free=1).grade_only_mismatch


def test_prompts_explain_grade_only_mismatch_for_video_only() -> None:
    assert "'grade_only_mismatch'" in _GRADE_ONLY_NOTE
    # Injected per call, and only for video (like the frame-1 note): no tokens spent on stills.
    assert "{grade_note}" in _SYSTEM and "{grade_note}" in _BLIND_AUDITOR_SYSTEM
    assert "'grade_only_mismatch'" not in _SYSTEM


def test_grade_only_video_spec_failure_is_salvaged(png: Path) -> None:
    checks = _run(_grade_only(), png, AssetKind.VIDEO)
    spec = checks["vision_spec"]
    assert spec.status is CheckStatus.PASSED
    assert spec.score == pytest.approx(0.3)  # the raw score stays honest
    assert spec.metrics["salvage_by_grade"] == 1.0
    assert spec.detail.startswith("salvaged by grade:")
    salvage = checks["salvage_by_grade"]
    assert salvage.status is CheckStatus.PASSED and salvage.weight == 0.0 and not salvage.hard
    report = QCReport(passed=True, score=1.0, checks=list(checks.values()))
    assert report_salvaged_by_grade(report)


def test_far_below_the_spec_bar_is_never_salvaged(png: Path) -> None:
    # spec 0.1 vs a 0.5 bar: a mislabeled flag must not pass a take that misses the brief.
    checks = _run(_grade_only(spec_match=0.1), png, AssetKind.VIDEO)
    assert checks["vision_spec"].status is CheckStatus.FAILED
    assert "salvage_by_grade" not in checks


def test_stills_are_not_salvaged(png: Path) -> None:
    checks = _run(_grade_only(), png, AssetKind.STILL)
    assert checks["vision_spec"].status is CheckStatus.FAILED
    assert "salvage_by_grade" not in checks


def test_artifact_failure_blocks_salvage(png: Path) -> None:
    checks = _run(_grade_only(artifact_free=0.1), png, AssetKind.VIDEO)
    assert checks["vision_spec"].status is CheckStatus.FAILED
    assert "salvage_by_grade" not in checks


def test_flag_off_or_config_off_keeps_failure(png: Path) -> None:
    checks = _run(_grade_only(grade_only_mismatch=False), png, AssetKind.VIDEO)
    assert checks["vision_spec"].status is CheckStatus.FAILED
    checks = _run(_grade_only(), png, AssetKind.VIDEO, salvage=False)
    assert checks["vision_spec"].status is CheckStatus.FAILED
    assert QCConfig().salvage_by_grade is True


def _spec_check(score: float, bar: float, **metrics: float) -> CheckResult:
    return CheckResult(
        name="vision_spec",
        status=CheckStatus.FAILED,
        hard=True,
        score=score,
        detail="too bright",
        metrics={"vision_spec": score, "grade_only_mismatch": 1.0, "spec_min": bar, **metrics},
    )


def _salvage(checks: list[CheckResult], pass_score: float = 0.0) -> bool:
    _maybe_salvage_grade_only_video_spec(
        checks, max_margin=0.2, weights=QCConfig().weights, pass_score=pass_score
    )
    return any(c.name == "salvage_by_grade" for c in checks)


def test_missed_or_reversed_direction_beats_are_never_salvaged() -> None:
    for key in ("beats_missed", "beats_reversed", "frame1_defect", "structural_defect"):
        assert not _salvage([_spec_check(0.6, 0.7, **{key: 1.0})]), key
    assert _salvage([_spec_check(0.6, 0.7)])


def test_any_other_failed_check_blocks_salvage() -> None:
    lipsync = CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.2)
    drift = CheckResult(name="color_exposure_drift", status=CheckStatus.FAILED, score=0.1)
    assert not _salvage([_spec_check(0.6, 0.7), lipsync])
    assert not _salvage([_spec_check(0.6, 0.7), drift])
    advisory = CheckResult(name="sf_flow", status=CheckStatus.FAILED, weight=0.0, score=0.1)
    assert _salvage([_spec_check(0.6, 0.7), advisory])


def test_salvage_margin_scales_with_the_bar() -> None:
    assert not _salvage([_spec_check(0.25, 0.5)])  # half the bar
    assert not _salvage([_spec_check(0.45, 0.7)])  # beyond the 0.20 margin
    assert _salvage([_spec_check(0.52, 0.7)])


def test_salvage_needs_the_take_to_clear_the_pass_score() -> None:
    assert not _salvage([_spec_check(0.6, 0.7)], pass_score=0.99)


def test_reference_prefers_the_nearest_clean_clip() -> None:
    manifest = Manifest(
        title="t",
        duration=10.0,
        fps=24,
        shots=[_shot(f"s{i:03d}", "Kitchen") for i in range(1, 7)],
    )
    plans = [_plan("s001"), *[_plan(f"s{i:03d}", live=True) for i in range(2, 5)]]
    plans += [_plan("s005", grade=True), _plan("s006")]
    assert grade_match_references(plans, manifest) == {4: 5}


def _plan(sid: str, *, grade: bool = False, video: bool = True, live: bool = False) -> ClipPlan:
    return ClipPlan(sid, 24, Path(f"{sid}.mp4"), video, 0.0, grade_match=grade, is_live_action=live)


def test_reference_is_nearest_earlier_same_setting_clean_clip() -> None:
    manifest = Manifest(
        title="t",
        duration=10.0,
        fps=24,
        shots=[
            _shot("s001", "Kitchen"),
            _shot("s002", "Garden"),
            _shot("s003", "Kitchen"),
            _shot("s004", "Kitchen"),
            _shot("s005", "Garden"),
            _shot("s006", "Roof"),
        ],
    )
    plans = [
        _plan("s001"),
        _plan("s002", grade=True),
        _plan("s003", live=True),
        _plan("s004", grade=True),
        _plan("s005"),
        _plan("s006", grade=True),
    ]
    refs = grade_match_references(plans, manifest)
    assert refs == {1: 4, 3: 0}


def test_plan_clips_marks_salvaged_takes(tmp_path: Path) -> None:
    clip = tmp_path / "clips" / "a.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    report = QCReport(
        passed=True,
        score=0.9,
        checks=[CheckResult(name="salvage_by_grade", status=CheckStatus.PASSED, weight=0.0)],
    )
    shot = _shot(
        video=AssetState(
            status=AssetStatus.PASSED,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path="clips/a.mp4",
                    qc=report,
                )
            ],
            selected_attempt=1,
        )
    )
    project = Project(root=tmp_path, config=ProjectConfig(title="t"))
    manifest = Manifest(title="t", duration=2.0, fps=24, shots=[shot])
    [plan] = plan_clips(project, manifest, force=True)
    assert plan.grade_match


def _make_clip(path: Path, rgb: tuple[int, int, int]) -> None:
    raw = bytes(np.full((48, 64, 64, 3), rgb, dtype=np.uint8))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "64x64",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=raw,
        check=True,
    )


def _luma_at(video: Path, seconds: float, tmp: Path) -> float:
    png = tmp / f"probe_{seconds:.2f}.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{seconds}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(png),
        ],
        check=True,
    )
    with Image.open(png) as img:
        return float(np.asarray(img.convert("L")).mean())


@needs_ffmpeg
@pytest.mark.parametrize("salvaged", [True, False])
def test_assembly_grades_salvaged_clip_to_its_setting(tmp_path: Path, salvaged: bool) -> None:
    (tmp_path / "inputs").mkdir()
    with wave.open(str(tmp_path / "inputs" / "mix.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 24000 * 4)
    (tmp_path / "clips").mkdir()
    _make_clip(tmp_path / "clips" / "ref.mp4", (90, 90, 90))
    _make_clip(tmp_path / "clips" / "hot.mp4", (126, 126, 126))  # +40% brighter
    checks = (
        [CheckResult(name="salvage_by_grade", status=CheckStatus.PASSED, weight=0.0)]
        if salvaged
        else []
    )
    shots = []
    for i, (name, report_checks) in enumerate((("ref", []), ("hot", checks))):
        shots.append(
            Shot(
                id=f"s{i + 1:03d}",
                index=i,
                start=2.0 * i,
                end=2.0 * (i + 1),
                type=ShotType.BROLL,
                setting="Kitchen",
                audio_slice=AudioSlice(
                    path="inputs/mix.wav", start=2.0 * i, end=2.0 * (i + 1), head_handle=0.0
                ),
                num_frames=48,
                video=AssetState(
                    status=AssetStatus.PASSED,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=1,
                            prompt="p",
                            path=f"clips/{name}.mp4",
                            qc=QCReport(passed=True, score=0.9, checks=report_checks),
                        )
                    ],
                    selected_attempt=1,
                ),
            )
        )
    cfg = ProjectConfig(
        title="Grade",
        video=VideoConfig(
            width=64, height=64, fps=24, encoder="libx264", color_drift_correction=False
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    manifest = Manifest(title="Grade", duration=4.0, fps=24, shots=shots)
    out = tmp_path / "out.mp4"
    assemble(project, manifest, out, force=True)
    ref_luma = _luma_at(out, 1.0, tmp_path)
    hot_luma = _luma_at(out, 3.0, tmp_path)
    if salvaged:
        assert abs(hot_luma - ref_luma) / ref_luma <= 0.05, (ref_luma, hot_luma)
    else:
        assert hot_luma > ref_luma * 1.25, (ref_luma, hot_luma)


def test_salvage_respects_configured_weights_and_exact_margin_boundary() -> None:
    # A non-hard plugin check promoted via qc.weights must block salvage.
    plugin = CheckResult(
        name="custom_plugin", status=CheckStatus.FAILED, hard=False, weight=0.0, score=0.1
    )
    checks = [_spec_check(0.6, 0.7), plugin]
    _maybe_salvage_grade_only_video_spec(
        checks, max_margin=0.2, weights={**QCConfig().weights, "custom_plugin": 2.0}, pass_score=0.2
    )
    assert not any(c.name == "salvage_by_grade" for c in checks)

    # A non-hard check explicitly zero-weighted in qc.weights does not block salvage.
    temporal = CheckResult(
        name="temporal", status=CheckStatus.FAILED, hard=False, weight=1.0, score=0.1
    )
    checks_zero = [_spec_check(0.6, 0.7), temporal]
    _maybe_salvage_grade_only_video_spec(
        checks_zero, max_margin=0.2, weights={**QCConfig().weights, "temporal": 0.0}, pass_score=0.5
    )
    assert any(c.name == "salvage_by_grade" for c in checks_zero)

    # Exact boundary bar=0.80, max_margin=0.20, score=0.60 must not fail due to IEEE-754 drift.
    checks_boundary = [_spec_check(0.60, 0.80)]
    _maybe_salvage_grade_only_video_spec(
        checks_boundary, max_margin=0.20, weights=QCConfig().weights, pass_score=0.0
    )
    assert any(c.name == "salvage_by_grade" for c in checks_boundary)

    # Non-finite max_margin must never salvage.
    checks_inf = [_spec_check(0.4, 0.5)]
    _maybe_salvage_grade_only_video_spec(
        checks_inf, max_margin=float("inf"), weights=QCConfig().weights, pass_score=0.0
    )
    assert not any(c.name == "salvage_by_grade" for c in checks_inf)


def test_grade_salvage_max_margin_rejects_bool_and_non_finite() -> None:
    for bad in (False, True, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            QCConfig(grade_salvage_max_margin=bad)  # type: ignore[arg-type]


def test_grade_match_references_never_grades_live_action() -> None:
    manifest = Manifest(
        title="t",
        duration=4.0,
        fps=24,
        shots=[_shot("s001", "Kitchen"), _shot("s002", "Kitchen")],
    )
    plans = [_plan("s001"), _plan("s002", grade=True, live=True)]
    assert grade_match_references(plans, manifest) == {}


def test_intercut_plans_preserves_grade_match_and_keeps_salvaged_out_of_refs() -> None:
    shots = [
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=4.0,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Kitchen",
            intensity=0.9,
            audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=4.0, head_handle=0.0),
            num_frames=96,
        ),
        Shot(
            id="s002",
            index=1,
            start=4.0,
            end=8.0,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Kitchen",
            intensity=0.9,
            audio_slice=AudioSlice(path="inputs/mix.wav", start=4.0, end=8.0, head_handle=0.0),
            num_frames=96,
        ),
    ]
    manifest = Manifest(title="t", duration=8.0, fps=24, shots=shots)
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(16)],
        bars=[0.0, 2.0, 4.0, 6.0],
        bar_intensity=[0.9, 0.9, 0.9, 0.9],
        vocal_windows=[],
    )
    plans = [
        ClipPlan("s001", 96, Path("s001.mp4"), True, 0.0, grade_match=False),
        ClipPlan("s002", 96, Path("s002.mp4"), True, 0.0, grade_match=True),
    ]
    cut = intercut_plans(plans, manifest, analysis, min_intensity=0.7)
    assert len(cut) > 2
    s2_subs = [p for p in cut if p.source_shot_id == "s002"]
    assert s2_subs and all(p.grade_match for p in s2_subs)
    refs = grade_match_references(cut, manifest)
    assert refs
    for src_idx, ref_idx in refs.items():
        assert cut[src_idx].grade_match
        assert not cut[ref_idx].grade_match


def _make_moving_clip(path: Path, rgb: tuple[int, int, int], n_frames: int = 48) -> None:
    frames = []
    for f in range(n_frames):
        arr = np.full((64, 64, 3), rgb, dtype=np.uint8)
        x = (f * 2) % 56
        hi = tuple(min(255, c + 30) for c in rgb)
        arr[20:44, x : x + 8] = hi
        frames.append(arr)
    raw = np.stack(frames, axis=0).tobytes()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "64x64",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=raw,
        check=True,
    )


@needs_ffmpeg
def test_video_qc_evaluate_salvages_before_soft_pass_and_assembles_continue(
    tmp_path: Path,
) -> None:
    (tmp_path / "inputs").mkdir()
    mix = tmp_path / "inputs" / "mix.wav"
    with wave.open(str(mix), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 24000 * 6)
    (tmp_path / "clips").mkdir()
    _make_moving_clip(tmp_path / "clips" / "s1.mp4", (90, 90, 90))
    _make_moving_clip(tmp_path / "clips" / "s2.mp4", (126, 126, 126))
    _make_moving_clip(tmp_path / "clips" / "s3.mp4", (126, 126, 126))

    qc_cfg = QCConfig(pass_score=0.70, salvage_by_grade=True, grade_salvage_max_margin=0.20)
    vid_cfg = VideoConfig(
        width=64, height=64, fps=24, encoder="libx264", color_drift_correction=True
    )
    shots = [
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=2.0,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Kitchen",
            audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=2.0, head_handle=0.0),
            num_frames=48,
        ),
        Shot(
            id="s002",
            index=1,
            start=2.0,
            end=4.0,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Kitchen",
            audio_slice=AudioSlice(path="inputs/mix.wav", start=2.0, end=4.0, head_handle=0.0),
            num_frames=48,
        ),
        Shot(
            id="s003",
            index=2,
            start=4.0,
            end=6.0,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Kitchen",
            continuity=ContinuityMode.CONTINUE,
            audio_slice=AudioSlice(path="inputs/mix.wav", start=4.0, end=6.0, head_handle=0.0),
            num_frames=48,
        ),
    ]
    manifest = Manifest(
        title="E2E", duration=6.0, fps=24, character=Character(appearance="x"), shots=shots
    )
    # 0.67 is inside the marginal soft-pass band [0.65, 0.70): salvage must claim it first.
    salvage_vqc = VideoQC(
        qc_cfg,
        vid_cfg,
        None,
        None,
        VisionJudge(FakeLLM(_grade_only(spec_match=0.67, artifact_free=0.95))),
    )
    clean_vqc = VideoQC(
        qc_cfg,
        vid_cfg,
        None,
        None,
        VisionJudge(FakeLLM(VisionVerdict(spec_match=0.95, artifact_free=0.95))),
    )
    rep1 = clean_vqc.evaluate(tmp_path / "clips" / "s1.mp4", shots[0], manifest, mix, None)
    rep2 = salvage_vqc.evaluate(tmp_path / "clips" / "s2.mp4", shots[1], manifest, mix, None)
    rep3 = salvage_vqc.evaluate(tmp_path / "clips" / "s3.mp4", shots[2], manifest, mix, None)

    assert rep2.passed and report_salvaged_by_grade(rep2)
    spec2 = next(c for c in rep2.checks if c.name == "vision_spec")
    assert spec2.score == pytest.approx(0.67)
    assert "soft_passed_marginal_spec" not in spec2.metrics

    for shot, fname, rep in zip(
        shots, ("clips/s1.mp4", "clips/s2.mp4", "clips/s3.mp4"), (rep1, rep2, rep3)
    ):
        shot.video = AssetState(
            status=AssetStatus.PASSED,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=fname,
                    qc=rep,
                )
            ],
            selected_attempt=1,
        )
    project = Project(root=tmp_path, config=ProjectConfig(title="E2E", video=vid_cfg, qc=qc_cfg))
    out = tmp_path / "out.mp4"
    assemble(project, manifest, out, force=True)
    l1 = _luma_at(out, 1.0, tmp_path)
    l2 = _luma_at(out, 3.0, tmp_path)
    l3 = _luma_at(out, 5.0, tmp_path)
    assert abs(l2 - l1) / l1 <= 0.06, (l1, l2, l3)
    assert abs(l3 - l1) / l1 <= 0.06, (l1, l2, l3)
