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

from mvdirector.assemble import ClipPlan, assemble, grade_match_references, plan_clips
from mvdirector.config import ProjectConfig, QCConfig, VideoConfig
from mvdirector.models import (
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
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from mvdirector.qc.common import report_salvaged_by_grade, vision_checks
from mvdirector.qc.vision import _BLIND_AUDITOR_SYSTEM, _SYSTEM, VisionJudge, VisionVerdict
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


def test_prompts_explain_grade_only_mismatch() -> None:
    assert "'grade_only_mismatch'" in _SYSTEM
    assert "'grade_only_mismatch'" in _BLIND_AUDITOR_SYSTEM


def test_grade_only_video_spec_failure_is_salvaged(png: Path) -> None:
    checks = _run(_grade_only(), png, AssetKind.VIDEO)
    spec = checks["vision_spec"]
    assert spec.status is CheckStatus.PASSED
    assert spec.score == pytest.approx(0.5)
    assert spec.metrics["salvage_by_grade"] == 1.0
    assert spec.detail.startswith("salvaged by grade:")
    salvage = checks["salvage_by_grade"]
    assert salvage.status is CheckStatus.PASSED and salvage.weight == 0.0 and not salvage.hard
    report = QCReport(passed=True, score=1.0, checks=list(checks.values()))
    assert report_salvaged_by_grade(report)


def test_far_below_the_spec_bar_is_never_salvaged(png: Path) -> None:
    # spec 0.1 vs a 0.5 bar: a mislabelled flag must not pass a take that misses the brief.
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
