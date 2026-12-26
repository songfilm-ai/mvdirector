# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for mixed-FPS assembly, post-pass filters, profile telemetry, calibration, and retry."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from mvdirector import api, media
from mvdirector import assemble as assemble_mod
from mvdirector import cli as cli_mod
from mvdirector.calibrate import Label, collect_samples, render_by_profile, suggest_by_profile
from mvdirector.config import ProfileEscalationRule, RetryConfig, ReviewMode
from mvdirector.errors import ConfigError
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    Manifest,
    QCReport,
    RetryStrategy,
    Review,
    ReviewDecision,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from mvdirector.report import (
    ProfileTally,
    attempt_stats,
    summarize,
    summarize_by_profile,
)
from mvdirector.report import (
    render as render_report,
)
from mvdirector.report import (
    render_by_profile as render_report_by_profile,
)
from mvdirector.retry import RetryPolicy, select_escalation_profile


def _make_shot(
    shot_id: str = "s001",
    index: int = 0,
    start: float = 0.0,
    end: float = 3.0,
    **overrides: Any,
) -> Shot:
    payload: dict[str, Any] = {
        "id": shot_id,
        "index": index,
        "start": start,
        "end": end,
        "type": ShotType.PERFORMANCE,
        "audio_slice": AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.25,
        ),
        "num_frames": 73,
    }
    payload.update(overrides)
    return Shot(**payload)


def _make_attempt(
    number: int = 1,
    strategy: RetryStrategy = RetryStrategy.INITIAL,
    *,
    profile_id: str | None = None,
    render_seconds: float | None = None,
    actual_fps: float | None = None,
    checks: list[CheckResult] | None = None,
    passed: bool = True,
    error: str | None = None,
    path: str | None = "assets/videos/s001_a01.mp4",
) -> Attempt:
    return Attempt(
        number=number,
        strategy=strategy,
        seed=100 + number,
        prompt="Singer in cobalt light.",
        path=None if error else path,
        qc=None
        if (error is not None and checks is None)
        else QCReport(passed=passed, score=0.85 if passed else 0.3, checks=checks or []),
        profile_id=profile_id,
        render_seconds=render_seconds,
        actual_fps=actual_fps,
        error=error,
    )


# ------------------------------------------------------------------ mixed-FPS assembly conformance


def test_plan_clips_populates_actual_fps_and_step_down_fps(project: Project) -> None:
    vid_rel = "assets/videos/s001_a01.mp4"
    (project.path("assets/videos")).mkdir(parents=True, exist_ok=True)
    project.path(vid_rel).write_bytes(b"mp4")
    project.config.video.step_down_fps = 12

    s1 = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(actual_fps=30.0, path=vid_rel)],
        ),
    )
    # Guard against corrupt non-positive / non-finite actual_fps bypassed via model_construct.
    bad_attempt = Attempt.model_construct(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        path=vid_rel,
        qc=QCReport(passed=True, score=0.9, checks=[]),
        actual_fps=float("nan"),
        error=None,
    )
    s2 = _make_shot(
        "s002",
        1,
        2.0,
        4.0,
        video=AssetState(status=AssetStatus.PASSED, selected_attempt=1, attempts=[bad_attempt]),
    )
    manifest = Manifest(title="MixedFPS", duration=4.0, fps=24, shots=[s1, s2])

    plans = assemble_mod.plan_clips(project, manifest, force=False)
    assert plans[0].actual_fps == 30.0
    assert plans[0].step_down_fps == 12
    assert plans[1].actual_fps is None
    assert plans[1].step_down_fps == 12


@pytest.mark.parametrize(
    ("source_fps", "probed_fps", "expected_source_fps"),
    [
        (30.0, None, 30.0),
        (16.0, None, 16.0),
        (23.98, None, 24.0),  # within |fps - 24| <= 0.5 container jitter tolerance
        (None, 30.0, 30.0),  # falls back to media.probe when actual_fps is None
        (None, 23.976, 24.0),  # probed jitter stays at timeline fps
        (None, 0.0, 24.0),  # non-positive probe ignored
    ],
)
def test_assemble_conform_chain_uses_mixed_fps_without_i2v_fps(
    project: Project,
    monkeypatch: pytest.MonkeyPatch,
    source_fps: float | None,
    probed_fps: float | None,
    expected_source_fps: float,
) -> None:
    project.config.video.i2v_fps = None
    project.config.video.color_drift_correction = True
    project.config.video.assembly_workers = 1
    project.config.video.duplicate_clip_guard = False  # counts frame extractions
    project.config.review.mode = ReviewMode.STRICT
    (project.path("assets/videos")).mkdir(parents=True, exist_ok=True)
    v1_rel = "assets/videos/s001_a01.mp4"
    v2_rel = "assets/videos/s002_a01.mp4"
    project.path(v1_rel).write_bytes(b"mp4-1")
    project.path(v2_rel).write_bytes(b"mp4-2")

    s1 = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        still=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(path="assets/stills/s001_a01.png")],
        ),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(actual_fps=24.0, path=v1_rel)],
        ),
    )
    s2 = _make_shot(
        "s002",
        1,
        2.0,
        4.0,
        continuity=ContinuityMode.CONTINUE,
        still=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                _make_attempt(strategy=RetryStrategy.HANDOFF, path="assets/stills/s002_a01.png")
            ],
        ),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(actual_fps=source_fps, path=v2_rel)],
        ),
    )
    manifest = Manifest(title="MixedChain", duration=4.0, fps=24, shots=[s1, s2])

    extracted: list[tuple[Path, int]] = []
    monkeypatch.setattr(media, "resolve_video_encoder", lambda _: "libx264")
    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=2.5, width=1280, height=720, fps=probed_fps, has_audio=False
        ),
    )

    def _fake_extract(video: Path, frame_index: int, dst: Path) -> Path:
        extracted.append((video, frame_index))
        Image.new("RGB", (8, 8), color=(120, 120, 120)).save(dst)
        return dst

    monkeypatch.setattr(media, "extract_frame_at_index", _fake_extract)

    commands: list[list[str]] = []

    def _fake_run(cmd: list[str], *, timeout: float | None = None) -> Any:
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"out")
        return None

    monkeypatch.setattr(media, "run", _fake_run)

    out = project.path("output.mp4")
    assemble_mod.assemble(project, manifest, out, force=False)

    expected_idx = assemble_mod.source_frame_index(0.25, False, 0, 24, expected_source_fps)
    curr_calls = [idx for path, idx in extracted if path.name == "s002_a01.mp4"]
    assert curr_calls == [expected_idx]
    assert any("-vf" in cmd and "fps=24" in cmd[cmd.index("-vf") + 1] for cmd in commands)


# ------------------------------------------------------------------ step_down_fps & paper_grain


def test_step_down_fps_clip_command_and_intercut_propagation(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"mp4")
    out = tmp_path / "out.mp4"
    mask = tmp_path / "mask.png"
    mask.write_bytes(b"png")

    plan = assemble_mod.ClipPlan(
        shot_id="s001",
        frames=48,
        source=src,
        is_video=True,
        head_handle=0.0,
        drop_first_frame=True,
        continuity=ContinuityMode.CONTINUE,
        step_down_fps=12,
    )
    cmd = assemble_mod.clip_command(plan, out, 1280, 720, 24)
    vf = cmd[cmd.index("-vf") + 1]
    assert "trim=start_frame=1,setpts=PTS-STARTPTS,fps=12,fps=24,tpad=" in vf

    with pytest.raises(ConfigError, match="step_down_fps"):
        assemble_mod.clip_command(plan, out, 1280, 720, 24, step_down_fps=0)
    with pytest.raises(ConfigError, match="step_down_fps"):
        assemble_mod.clip_command(plan, out, 1280, 720, 24, step_down_fps=True)

    # _intercut_window must propagate actual_fps, step_down_fps, and post_recolor_* fields.
    s1 = _make_shot("s001", 0, 0.0, 2.0, intensity=0.9, num_frames=60)
    s2 = _make_shot("s002", 1, 2.0, 4.0, intensity=0.9, num_frames=60)
    p1 = assemble_mod.ClipPlan(
        "s001",
        48,
        src,
        True,
        0.25,
        tail_handle=0.25,
        actual_fps=16.0,
        step_down_fps=12,
        post_recolor_mask=mask,
        post_recolor_hex="#112233",
    )
    p2 = assemble_mod.ClipPlan(
        "s002",
        48,
        tmp_path / "clip2.mp4",
        True,
        0.25,
        tail_handle=0.25,
        actual_fps=24.0,
        step_down_fps=12,
        post_recolor_mask=mask,
        post_recolor_hex="#445566",
    )
    sub_plans = assemble_mod._intercut_window(
        [(s1, p1), (s2, p2)],
        beats=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        fps=24,
        min_intensity=0.7,
        anticipation_frames=0,
        used_ids={"s001", "s002"},
    )
    assert len(sub_plans) >= 2
    assert sum(p.frames for p in sub_plans) == 96
    for sub in sub_plans:
        assert sub.step_down_fps == 12
        assert sub.post_recolor_mask == mask
        assert sub.post_recolor_hex in {"#112233", "#445566"}
        assert sub.actual_fps in {16.0, 24.0}


def test_paper_grain_filter_and_assemble_post_concat(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert assemble_mod.paper_grain_filter(0.0) is None
    assert assemble_mod.paper_grain_filter(-2.0) is None
    assert assemble_mod.paper_grain_filter(math.nan) is None
    assert assemble_mod.paper_grain_filter(True) is None  # type: ignore[arg-type]
    assert assemble_mod.paper_grain_filter(6.5) == "noise=alls=6.50:allf=t+u"
    assert assemble_mod.paper_grain_filter(99.0) == "noise=alls=25.00:allf=t+u"

    project.config.video.color_drift_correction = False
    project.config.video.paper_grain_strength = 6.0
    project.config.review.mode = ReviewMode.STRICT
    (project.path("assets/videos")).mkdir(parents=True, exist_ok=True)
    v_rel = "assets/videos/s001_a01.mp4"
    project.path(v_rel).write_bytes(b"mp4")
    shot = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        still=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(path="assets/stills/s001_a01.png")],
        ),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(path=v_rel)],
        ),
    )
    manifest = Manifest(title="PaperGrain", duration=2.0, fps=24, shots=[shot])

    monkeypatch.setattr(media, "resolve_video_encoder", lambda _: "libx264")
    commands: list[list[str]] = []

    def _fake_run(cmd: list[str], *, timeout: float | None = None) -> Any:
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"out")
        return None

    monkeypatch.setattr(media, "run", _fake_run)

    assemble_mod.assemble(project, manifest, project.path("out.mp4"), force=False)
    concat_cmds = [c for c in commands if "concat" in c]
    assert len(concat_cmds) == 1
    assert "-vf" in concat_cmds[0]
    assert "noise=alls=6.00:allf=t+u" in concat_cmds[0][concat_cmds[0].index("-vf") + 1]


# ------------------------------------------------------------------ post_recolor_mask & hex


def test_recolor_filter_complex_normalization_and_validation() -> None:
    graph_empty_base = media.recolor_filter_complex(
        " ,  ",
        " , scale=1280:720 , ",
        "#1A2b3C",
        post_filters="  , eq=contrast=1.1 , ",
        opacity=0.5,
    )
    assert graph_empty_base.startswith("[0:v]format=gbrp,split[base][tint_src];")
    assert "color=0x1A2b3C@0.50:t=fill[tinted];" in graph_empty_base
    assert "[1:v]scale=1280:720,format=gray[mask];" in graph_empty_base
    assert graph_empty_base.endswith(f"{media.SDR_BT709_RGB_TO_YUV_FILTER},eq=contrast=1.1[out]")

    graph_with_base = media.recolor_filter_complex("fps=24", "scale=640:360", "#FF00AA")
    assert graph_with_base.startswith("[0:v]fps=24,format=gbrp,split[base][tint_src];")
    assert graph_with_base.endswith("format=yuv420p[out]")

    for bad_hex in ("FF00AA", "#FFF", "#GGGGGG", ""):
        with pytest.raises(ConfigError, match="hex_color"):
            media.recolor_filter_complex("fps=24", "scale=640:360", bad_hex)
    for bad_opacity in (0.0, -0.2, 1.1, math.nan, True):
        with pytest.raises(ConfigError, match="opacity"):
            media.recolor_filter_complex(
                "fps=24",
                "scale=640:360",
                "#112233",
                opacity=bad_opacity,  # type: ignore[arg-type]
            )


def test_plan_clips_and_clip_command_post_recolor_validation_and_argv(
    project: Project, tmp_path: Path
) -> None:
    (project.path("assets/videos")).mkdir(parents=True, exist_ok=True)
    (project.path("assets/masks")).mkdir(parents=True, exist_ok=True)
    v_rel = "assets/videos/s001_a01.mp4"
    m_rel = "assets/masks/coat.png"
    project.path(v_rel).write_bytes(b"mp4")
    project.path(m_rel).write_bytes(b"png")

    def _manifest_for(**shot_overrides: Any) -> Manifest:
        s = _make_shot(
            "s001",
            0,
            0.0,
            2.0,
            video=AssetState(
                status=AssetStatus.PASSED,
                selected_attempt=1,
                attempts=[_make_attempt(path=v_rel)],
            ),
            **shot_overrides,
        )
        return Manifest(title="Recolor", duration=2.0, fps=24, shots=[s])

    # Half-specified recolor config fails with ConfigError.
    with pytest.raises(ConfigError, match="both be set or both be null"):
        assemble_mod.plan_clips(project, _manifest_for(post_recolor_mask=m_rel), force=False)
    with pytest.raises(ConfigError, match="both be set or both be null"):
        assemble_mod.plan_clips(project, _manifest_for(post_recolor_hex="#112233"), force=False)

    # Missing file rejected.
    with pytest.raises(ConfigError, match="not found"):
        assemble_mod.plan_clips(
            project,
            _manifest_for(post_recolor_mask="assets/masks/missing.png", post_recolor_hex="#112233"),
            force=False,
        )

    # Path traversal rejected (if bypassed past Shot validator via model_construct).
    traversal_shot = Shot.model_construct(
        id="s001",
        index=0,
        start=0.0,
        end=2.0,
        type=ShotType.PERFORMANCE,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=2.0, head_handle=0.0
        ),
        num_frames=49,
        post_recolor_mask="../../outside.png",
        post_recolor_hex="#112233",
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[_make_attempt(path=v_rel)],
        ),
    )
    with pytest.raises(ConfigError, match="project folder"):
        assemble_mod.plan_clips(
            project, Manifest(title="T", duration=2.0, fps=24, shots=[traversal_shot]), force=False
        )

    # Valid recolor plan & argv command generation.
    plans = assemble_mod.plan_clips(
        project,
        _manifest_for(post_recolor_mask=m_rel, post_recolor_hex="#AA22CC"),
        force=False,
    )
    assert plans[0].post_recolor_mask == project.path(m_rel)
    assert plans[0].post_recolor_hex == "#AA22CC"

    cmd = assemble_mod.clip_command(plans[0], tmp_path / "out.mp4", 1280, 720, 24)
    assert "-vf" not in cmd
    assert "-filter_complex" in cmd
    assert "-map" in cmd and cmd[cmd.index("-map") + 1] == "[out]"
    assert cmd.count("-protocol_whitelist") == 2
    assert str(project.path(m_rel).resolve()) in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "maskedmerge" in fc and "0xAA22CC@" in fc

    half_plan = assemble_mod.ClipPlan(
        "s001", 48, project.path(v_rel), True, 0.0, post_recolor_hex="#AA22CC"
    )
    with pytest.raises(ConfigError, match="both be set"):
        assemble_mod.clip_command(half_plan, tmp_path / "out.mp4", 1280, 720, 24)


# ------------------------------------------------------------------ report by_profile


def test_report_summarize_and_render_by_profile() -> None:
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        still=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                _make_attempt(
                    1,
                    profile_id="still_edit",
                    render_seconds=4.0,
                    checks=[CheckResult(name="sharpness", status=CheckStatus.PASSED)],
                )
            ],
        ),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=2,
            attempts=[
                # Attempt 1: render_seconds=None, lipsync score=None -> excluded from means.
                _make_attempt(
                    1,
                    profile_id="lipsync_a",
                    render_seconds=None,
                    passed=False,
                    checks=[
                        CheckResult(name="lipsync", status=CheckStatus.SKIPPED, detail="muted")
                    ],
                ),
                # Attempt 2: render_seconds=10.0, lipsync score=0.80.
                _make_attempt(
                    2,
                    strategy=RetryStrategy.NEW_SEED,
                    profile_id="lipsync_a",
                    render_seconds=10.0,
                    passed=True,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.80)],
                ),
                # Attempt 3: legacy attempt (profile_id=None) with error and render_seconds=2.0.
                _make_attempt(
                    3,
                    strategy=RetryStrategy.NEW_SEED,
                    profile_id=None,
                    render_seconds=2.0,
                    error="oom",
                ),
            ],
        ),
    )
    s2 = _make_shot(
        "s002",
        1,
        2.0,
        4.0,
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                _make_attempt(
                    1,
                    profile_id="lipsync_a",
                    render_seconds=6.0,
                    passed=True,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.40)],
                )
            ],
        ),
    )
    manifest = Manifest(title="ReportTest", duration=4.0, fps=24, shots=[s1, s2])
    by_prof = summarize_by_profile(manifest)

    assert set(by_prof) == {"(legacy)", "lipsync_a", "still_edit"}

    legacy = by_prof["(legacy)"]
    assert legacy.kind == "video"
    assert legacy.attempts == 1
    assert legacy.errored_attempts == 1
    assert legacy.mean_render_seconds == pytest.approx(2.0)
    assert legacy.mean_lipsync_score is None

    still_stats = by_prof["still_edit"]
    assert still_stats.kind == "still"
    assert still_stats.selected_count == 1
    assert still_stats.mean_lipsync_score is None

    lipsync_a_stats = by_prof["lipsync_a"]
    assert lipsync_a_stats.kind == "video"
    assert lipsync_a_stats.attempts == 3
    assert lipsync_a_stats.passed_attempts == 2
    assert lipsync_a_stats.selected_count == 2
    # 2 attempts have render_seconds (10.0, 6.0); 1 has None -> mean = 8.0, not 16/3.
    assert lipsync_a_stats.total_render_seconds == pytest.approx(16.0)
    assert lipsync_a_stats.mean_render_seconds == pytest.approx(8.0)
    # 2 lipsync checks have score (0.80, 0.40); 1 has None -> mean = 0.60.
    assert lipsync_a_stats.mean_lipsync_score == pytest.approx(0.60)
    assert lipsync_a_stats.to_dict()["mean_render_seconds"] == pytest.approx(8.0)

    # Markdown cell escaping & report.render integration.
    tricky = {"bad|pid`<x>\nline": ProfileTally(profile_id="bad|pid`<x>\nline", kind="mixed")}
    md = render_report_by_profile(tricky, markdown=True)
    assert "bad\\|pid\\`&lt;x&gt; line" in md

    assert "No profile telemetry recorded." in render_report_by_profile({})

    full_md = render_report(summarize(manifest), markdown=True, by_profile=by_prof)
    assert "## By Profile" in full_md
    assert "`lipsync_a`" in full_md and "`(legacy)`" in full_md


def test_empty_by_profile_still_renders_section_in_report_and_cli(project: Project) -> None:
    empty_manifest = Manifest(title="EmptyReport", duration=0.0, fps=24, shots=[])
    project.save_manifest(empty_manifest)

    plain = render_report(summarize(empty_manifest), markdown=False, by_profile={})
    assert "By Profile" in plain
    assert "No profile telemetry recorded." in plain

    md = render_report(summarize(empty_manifest), markdown=True, by_profile={})
    assert "## By Profile" in md
    assert "No profile telemetry recorded." in md

    res = CliRunner().invoke(cli_mod.app, ["qc-report", "-p", str(project.root), "--by-profile"])
    assert res.exit_code == 0, res.stdout
    assert "By Profile" in res.stdout
    assert "No profile telemetry recorded." in res.stdout


# ------------------------------------------------------------------ calibrate by_profile


def test_calibrate_collect_samples_and_suggest_by_profile() -> None:
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        video=AssetState(
            attempts=[
                _make_attempt(
                    1,
                    profile_id="lipsync_a",
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.PASSED,
                            metrics={"correlation": 0.72},
                        )
                    ],
                ),
                _make_attempt(
                    2,
                    profile_id="lipsync_a",
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.FAILED,
                            metrics={"correlation": 0.18},
                        )
                    ],
                ),
                _make_attempt(
                    3,
                    profile_id="lipsync_b",
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.PASSED,
                            metrics={"correlation": 0.90},
                        )
                    ],
                ),
                _make_attempt(
                    4,
                    profile_id="lipsync_b",
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.FAILED,
                            metrics={"correlation": 0.50},
                        )
                    ],
                ),
                _make_attempt(
                    5,
                    profile_id=None,
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.PASSED,
                            metrics={"correlation": 0.61},
                        )
                    ],
                ),
            ]
        ),
    )
    manifest = Manifest(title="CalibrateTest", duration=2.0, fps=24, shots=[s1])
    labels = [
        Label("s001", AssetKind.VIDEO, 1, True),
        Label("s001", AssetKind.VIDEO, 2, False),
        Label("s001", AssetKind.VIDEO, 3, True),
        Label("s001", AssetKind.VIDEO, 4, False),
        Label("s001", AssetKind.VIDEO, 5, True),
    ]

    all_samples = collect_samples(manifest, labels)
    assert len(all_samples["correlation"]) == 5
    lipsync_a_samples = collect_samples(manifest, labels, profile_id="lipsync_a")
    assert lipsync_a_samples["correlation"] == [(0.72, True), (0.18, False)]
    legacy_samples = collect_samples(manifest, labels, profile_id="(legacy)")
    assert legacy_samples["correlation"] == [(0.61, True)]

    by_prof = suggest_by_profile(manifest, labels)
    assert set(by_prof) == {"(legacy)", "lipsync_b", "lipsync_a"}
    assert by_prof["lipsync_a"][0].threshold == pytest.approx(0.45)
    assert by_prof["lipsync_b"][0].threshold == pytest.approx(0.70)
    assert by_prof["(legacy)"] == []

    rendered = render_by_profile(by_prof, len(labels))
    assert "Profile: lipsync_a" in rendered
    assert "Profile: lipsync_b" in rendered
    assert "No metric had both good and bad examples for this profile." in rendered


# ------------------------------------------------------------------ retry escalation


def test_select_escalation_profile_and_retry_policy_prepare() -> None:
    rules = [
        ProfileEscalationRule(
            from_profile="lipsync_a",
            on_failed_checks=["lipsync"],
            to_profiles=["lipsync_b", "lipsync_c"],
            min_failures=2,
        ),
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["vision_character"],
            to_profiles=["lipsync_c"],
            min_failures=1,
        ),
    ]

    # Only 1 failure so far -> min_failures=2 not reached.
    state = AssetState(
        attempts=[
            _make_attempt(
                1,
                profile_id="lipsync_a",
                passed=False,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED)],
            )
        ]
    )
    assert (
        select_escalation_profile(
            state, rules, "lipsync_a", ["lipsync_a", "lipsync_b", "lipsync_c"]
        )
        is None
    )

    # Add an errored attempt (must NOT count toward min_failures), still only 1 QC failure.
    state.attempts.append(_make_attempt(2, profile_id="lipsync_a", error="timeout"))
    assert (
        select_escalation_profile(
            state, rules, "lipsync_a", ["lipsync_a", "lipsync_b", "lipsync_c"]
        )
        is None
    )

    # Second QC failure -> min_failures=2 reached; policy blocks lipsync_b so lipsync_c is chosen.
    state.attempts.append(
        _make_attempt(
            3,
            profile_id="lipsync_a",
            passed=False,
            checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED)],
        )
    )
    picked = select_escalation_profile(
        state,
        rules,
        "lipsync_a",
        ["lipsync_a", "lipsync_b", "lipsync_c"],
        policy_allows=lambda pid: pid != "lipsync_b",
        capability_check=lambda pid: pid == "lipsync_c",
    )
    assert picked == "lipsync_c"

    # Once lipsync_c has been visited without error, it is skipped.
    state.attempts.append(
        _make_attempt(
            4,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            profile_id="lipsync_c",
            passed=False,
            checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED)],
        )
    )
    assert (
        select_escalation_profile(
            state,
            rules,
            "lipsync_c",
            ["lipsync_a", "lipsync_b", "lipsync_c"],
            policy_allows=lambda pid: pid != "lipsync_b",
        )
        is None
    )

    # RetryPolicy.prepare with available_escalation returns ESCALATE_PROFILE, unless director_note
    # or pending_strategy takes precedence.
    policy = RetryPolicy(RetryConfig(), project_seed=7, llm=None)
    shot = _make_shot("s001", 0, 0.0, 2.0, video=state.model_copy(deep=True))
    plan_esc = policy.prepare(shot, AssetKind.VIDEO, available_escalation="lipsync_c")
    assert plan_esc.strategy is RetryStrategy.ESCALATE_PROFILE
    assert plan_esc.target_profile_id == "lipsync_c"

    shot.video.director_note = "Keep mouth clearly lit."
    plan_note = policy.prepare(shot, AssetKind.VIDEO, available_escalation="lipsync_c")
    assert plan_note.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan_note.target_profile_id is None

    shot.video.pending_strategy = RetryStrategy.ESCALATE_PROFILE
    plan_pending = policy.prepare(shot, AssetKind.VIDEO, available_escalation="lipsync_b")
    assert plan_pending.strategy is RetryStrategy.ESCALATE_PROFILE
    assert plan_pending.target_profile_id == "lipsync_b"


# ------------------------------------------------------------------ CLI & API --by-profile


def test_api_and_cli_qc_report_by_profile_and_json(project: Project) -> None:
    runner = CliRunner()

    # 1. Legacy-only attempts: --json omits "by_profile" unless --by-profile is passed.
    legacy_shot = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                _make_attempt(
                    1,
                    profile_id=None,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.75)],
                )
            ],
        ),
    )
    legacy_manifest = Manifest(title="LegacyCLI", duration=2.0, fps=24, shots=[legacy_shot])
    project.save_manifest(legacy_manifest)

    res_legacy_json = runner.invoke(cli_mod.app, ["qc-report", "-p", str(project.root), "--json"])
    assert res_legacy_json.exit_code == 0, res_legacy_json.stdout
    legacy_payload = json.loads(res_legacy_json.stdout)
    assert set(legacy_payload) == {"summary", "attempt_stats"}
    assert legacy_payload["summary"] == summarize(legacy_manifest).to_dict()
    assert legacy_payload["attempt_stats"] == attempt_stats(legacy_manifest).to_dict()

    res_legacy_forced = runner.invoke(
        cli_mod.app, ["qc-report", "-p", str(project.root), "--json", "--by-profile"]
    )
    assert res_legacy_forced.exit_code == 0, res_legacy_forced.stdout
    forced_payload = json.loads(res_legacy_forced.stdout)
    assert set(forced_payload) == {"summary", "attempt_stats", "by_profile"}
    assert "(legacy)" in forced_payload["by_profile"]
    assert forced_payload["summary"] == legacy_payload["summary"]
    assert forced_payload["attempt_stats"] == legacy_payload["attempt_stats"]

    # 2. Non-legacy profile_id attempts: --json includes "by_profile" automatically without
    # mutating "summary" or "attempt_stats", and text/--by-profile renders the table.
    profile_shot = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                _make_attempt(
                    1,
                    profile_id="lipsync_a",
                    render_seconds=9.5,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.82)],
                )
            ],
        ),
    )
    profile_manifest = Manifest(title="ProfileCLI", duration=2.0, fps=24, shots=[profile_shot])
    project.save_manifest(profile_manifest)

    assert "By Profile" not in api.qc_report(project.root, by_profile=False)
    api_text = api.qc_report(project.root, by_profile=True)
    assert "By Profile" in api_text and "lipsync_a" in api_text

    res_cli_text = runner.invoke(
        cli_mod.app, ["qc-report", "-p", str(project.root), "--by-profile"]
    )
    assert res_cli_text.exit_code == 0, res_cli_text.stdout
    assert "By Profile" in res_cli_text.stdout and "lipsync_a" in res_cli_text.stdout

    res_prof_json = runner.invoke(cli_mod.app, ["qc-report", "-p", str(project.root), "--json"])
    assert res_prof_json.exit_code == 0, res_prof_json.stdout
    prof_payload = json.loads(res_prof_json.stdout)
    assert set(prof_payload) == {"summary", "attempt_stats", "by_profile"}
    assert prof_payload["summary"] == summarize(profile_manifest).to_dict()
    assert prof_payload["attempt_stats"] == attempt_stats(profile_manifest).to_dict()
    assert prof_payload["by_profile"]["lipsync_a"]["mean_render_seconds"] == pytest.approx(9.5)


def test_api_and_cli_calibrate_by_profile(project: Project) -> None:
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        2.0,
        review=Review(decision=ReviewDecision.APPROVED),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                _make_attempt(
                    1,
                    profile_id="lipsync_a",
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.PASSED,
                            metrics={"correlation": 0.80},
                        )
                    ],
                )
            ],
        ),
    )
    s2 = _make_shot(
        "s002",
        1,
        2.0,
        4.0,
        review=Review(decision=ReviewDecision.REJECTED),
        video=AssetState(
            status=AssetStatus.EXHAUSTED,
            selected_attempt=1,
            attempts=[
                _make_attempt(
                    1,
                    profile_id="lipsync_a",
                    passed=False,
                    checks=[
                        CheckResult(
                            name="lipsync",
                            status=CheckStatus.FAILED,
                            metrics={"correlation": 0.20},
                        )
                    ],
                )
            ],
        ),
    )
    project.save_manifest(Manifest(title="CalibrateCLI", duration=4.0, fps=24, shots=[s1, s2]))

    api_out = api.calibrate(project.root, by_profile=True)
    assert "Thresholds suggested by profile" in api_out
    assert "Profile: lipsync_a" in api_out
    assert ">=0.5000" in api_out

    res_cli = CliRunner().invoke(
        cli_mod.app, ["calibrate", "-p", str(project.root), "--by-profile"]
    )
    assert res_cli.exit_code == 0, res_cli.stdout
    assert "Thresholds suggested by profile" in res_cli.stdout
    assert "Profile: lipsync_a" in res_cli.stdout
    assert ">=0.5000" in res_cli.stdout
