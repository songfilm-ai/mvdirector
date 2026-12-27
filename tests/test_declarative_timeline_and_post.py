# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for declarative timeline.json export and mvd post hook stage (PR #272)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from mvdirector import api
from mvdirector import assemble as assemble_mod
from mvdirector.cli import app as cli_app
from mvdirector.config import ProjectConfig, ReviewMode
from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import (
    Analysis,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    Review,
    ReviewDecision,
    Shot,
    ShotType,
)
from mvdirector.plugins import POST_ASSEMBLE_GROUP
from mvdirector.post import PostAssembleContext, run_post_assemble_hooks
from mvdirector.project import Project
from mvdirector.timeline import (
    TIMELINE_SCHEMA_VERSION,
    Timeline,
    TimelineAudioTrack,
    TimelineClip,
    TimelineOverlay,
    build_timeline,
    timeline_sidecar_path,
    write_timeline,
)


def _make_project(
    tmp_path: Path,
    *,
    num_shots: int = 3,
    video_overrides: dict[str, Any] | None = None,
    tempo_bpm: float = 120.0,
    coverage_group: str | None = None,
    approved: bool = True,
) -> tuple[Project, Manifest, Analysis]:
    root = tmp_path / "proj"
    (root / "inputs").mkdir(parents=True)
    (root / "assets" / "videos").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (root / "inputs" / "mix.wav").write_bytes(b"RIFF" + b"\x00" * 64)

    cfg = ProjectConfig(title="Neon Horizon")
    cfg.inputs.mix = "inputs/mix.wav"
    if video_overrides:
        for k, v in video_overrides.items():
            setattr(cfg.video, k, v)
    (root / "project.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    shots: list[Shot] = []
    for idx in range(num_shots):
        sid = f"s{idx + 1:03d}"
        vid_rel = f"assets/videos/{sid}_v1.mp4"
        (root / vid_rel).write_bytes(b"FAKE_MP4_" + sid.encode("utf-8"))
        shot = Shot(
            id=sid,
            index=idx,
            start=idx * 2.0,
            end=(idx + 1) * 2.0,
            audio_slice=AudioSlice(
                path=f"assets/audio/{sid}.wav",
                start=idx * 2.0,
                end=(idx + 1) * 2.0,
                head_handle=0.0,
            ),
            num_frames=49,
            type=ShotType.PERFORMANCE if idx % 2 == 0 else ShotType.BROLL,
            framing=Framing.MEDIUM if idx % 2 == 0 else Framing.WIDE,
            section="Chorus",
            setting="rooftop",
            intensity=0.85,
            coverage_group=coverage_group,
            review=Review(decision=ReviewDecision.APPROVED if approved else None),
            video=AssetState(
                status=AssetStatus.PASSED if approved else AssetStatus.PENDING,
                selected_attempt=1 if approved else None,
                reviewer_approved=approved,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=100 + idx,
                        prompt="test",
                        path=vid_rel,
                        qc=QCReport(passed=approved, score=0.9 if approved else 0.3),
                    )
                ],
            ),
        )
        shots.append(shot)

    manifest = Manifest(
        title="Neon Horizon",
        fps=24,
        duration=num_shots * 2.0,
        shots=shots,
    )
    analysis = Analysis(
        duration=num_shots * 2.0,
        tempo_bpm=tempo_bpm,
        beats=[0.5 * i for i in range(num_shots * 4)],
        bars=[2.0 * i for i in range(num_shots)],
        bar_intensity=[0.85 for _ in range(num_shots)],
        vocal_windows=[],
    )
    project = Project.open(root)
    project.save_manifest(manifest)
    project.save_analysis(analysis)
    return project, manifest, analysis


# ---------------------------------------------------------------------------
# 1. C1: Path confinement (rejects project_root itself, directories, escapes)
# ---------------------------------------------------------------------------


def test_c1_write_timeline_and_post_hooks_reject_project_root_and_directories(
    tmp_path: Path,
) -> None:
    project, manifest, analysis = _make_project(tmp_path)
    tl = build_timeline(project, manifest, analysis)

    # write_timeline must reject project_root and directories without touching parent dir
    before_parent = set(tmp_path.iterdir())
    with pytest.raises(ConfigError, match="inside project root"):
        write_timeline(tl, project.root, project_root=project.root)
    assert set(tmp_path.iterdir()) == before_parent

    with pytest.raises(ConfigError, match="directory"):
        write_timeline(tl, project.output_dir, project_root=project.root)

    with pytest.raises(ConfigError, match="inside project root"):
        write_timeline(tl, tmp_path / "escape.timeline.json", project_root=project.root)

    tl_path = write_timeline(
        tl, project.output_dir / "cut.timeline.json", project_root=project.root
    )
    in_vid = project.output_dir / "cut.mp4"
    in_vid.write_bytes(b"ORIG_VIDEO")

    def _noop_hook(ctx: PostAssembleContext) -> Path | None:
        shutil.copy2(ctx.input_video, ctx.output_video)
        return None

    # Passing project_root as output_video with 2 hooks must never write dotfiles to tmp_path!
    with pytest.raises(ConfigError, match="inside project root"):
        run_post_assemble_hooks(
            project_root=project.root,
            timeline=tl,
            timeline_path=tl_path,
            input_video=in_vid,
            output_video=project.root,
            manifest=manifest,
            hooks=[("h1", _noop_hook), ("h2", _noop_hook)],
        )
    assert set(tmp_path.iterdir()) == before_parent

    # Existing directory as output_video must fail cleanly even with 0 hooks
    with pytest.raises(ConfigError, match="directory"):
        run_post_assemble_hooks(
            project_root=project.root,
            timeline=tl,
            timeline_path=tl_path,
            input_video=in_vid,
            output_video=project.output_dir,
            manifest=manifest,
        )


# ---------------------------------------------------------------------------
# 2. H1: In-place input == output safety, atomic promotion, zero orphan temp files
# ---------------------------------------------------------------------------


def test_h1_inplace_post_hooks_preserve_source_on_failure_and_promote_atomically(
    tmp_path: Path,
) -> None:
    project, manifest, analysis = _make_project(tmp_path)
    tl = build_timeline(project, manifest, analysis)
    tl_path = write_timeline(
        tl, project.output_dir / "song.timeline.json", project_root=project.root
    )
    video = project.output_dir / "song.mp4"
    video.write_bytes(b"ORIGINAL_CUT")

    def _append_tag(tag: bytes):
        def _hook(ctx: PostAssembleContext) -> Path | None:
            # Must NEVER receive input_video == output_video even for in-place calls!
            assert ctx.input_video != ctx.output_video
            ctx.output_video.write_bytes(ctx.input_video.read_bytes() + tag)
            return None

        return _hook

    def _failing_hook(ctx: PostAssembleContext) -> Path | None:
        ctx.output_video.write_bytes(b"PARTIAL_CORRUPT")
        raise MVDError("boom mid-chain")

    # Mid-chain failure must preserve original video and clean up all temp staging files
    with pytest.raises(MVDError, match="boom mid-chain"):
        run_post_assemble_hooks(
            project_root=project.root,
            timeline=tl,
            timeline_path=tl_path,
            input_video=video,
            output_video=video,
            manifest=manifest,
            hooks=[("step1", _append_tag(b"+S1")), ("step2", _failing_hook)],
        )
    assert video.read_bytes() == b"ORIGINAL_CUT"
    assert [p.name for p in project.output_dir.iterdir() if p.name.startswith(".")] == []

    # Full 2-hook in-place run succeeds atomically and leaves zero staging dotfiles
    res = run_post_assemble_hooks(
        project_root=project.root,
        timeline=tl,
        timeline_path=tl_path,
        input_video=video,
        output_video=video,
        manifest=manifest,
        hooks=[("step1", _append_tag(b"+S1")), ("step2", _append_tag(b"+S2"))],
    )
    assert res.hooks_run == ["step1", "step2"]
    assert video.read_bytes() == b"ORIGINAL_CUT+S1+S2"
    assert [p.name for p in project.output_dir.iterdir() if p.name.startswith(".")] == []


# ---------------------------------------------------------------------------
# 3. H2 & H3: Exact assemble parity (coverage_group, mix tail, review_mode, tempo=0)
# ---------------------------------------------------------------------------


def test_h2_h3_timeline_matches_assemble_plan_and_handles_zero_tempo_and_unsafe_inputs(
    tmp_path: Path,
) -> None:
    project, manifest, _ = _make_project(
        tmp_path,
        num_shots=2,
        video_overrides={"assembly_intercut": False, "fps_rational": "24000/1001"},
        tempo_bpm=0.0,  # ambient/unmetered analysis must NOT crash TimelineAudioTrack!
        coverage_group="cg_chorus",
    )
    analysis = project.load_analysis()
    resolved = assemble_mod.resolve_assembly_plan(project, manifest, analysis=analysis)
    tl = build_timeline(project, manifest, analysis)

    assert tl.schema_version == TIMELINE_SCHEMA_VERSION
    assert tl.fps_rational == "24000/1001"
    assert tl.audio.tempo_bpm is None
    assert tl.total_frames == sum(p.frames for p in resolved.plans)
    assert len(tl.clips) == len(resolved.plans)
    assert tl.audio.mix_path == "inputs/mix.wav"

    # Reject unsafe/absolute inputs.mix leaking host paths into timeline.json
    project.config.inputs.mix = "/etc/passwd"
    with pytest.raises(ConfigError, match="relative to the project folder|inside project root"):
        build_timeline(project, manifest, analysis)


def test_h2_export_timeline_honors_review_mode_and_mix_tail_extension(tmp_path: Path) -> None:
    project, manifest, _ = _make_project(tmp_path, num_shots=2)
    # Unreviewed opening shot: flagged for human review under LIGHT, cleared by refresh_reviews
    # under STRICT (mirrors mvd assemble --review-mode strict).
    manifest.shots[1].review.decision = None
    manifest.shots[1].review.required = True
    manifest.shots[1].video.reviewer_approved = False
    project.save_manifest(manifest)

    with pytest.raises(assemble_mod.NotReadyError):
        api.export_timeline(project.root, review_mode=ReviewMode.LIGHT)

    # Mock mix probe returning 4.10s (100ms past 4.0s planned grid -> +3 tail frames @ 24fps)
    class _FakeMixInfo:
        duration = 4.10

    with patch.object(assemble_mod.media, "probe", return_value=_FakeMixInfo()):
        out_path = api.export_timeline(project.root, review_mode=ReviewMode.STRICT)

    loaded = Timeline.model_validate_json(out_path.read_text(encoding="utf-8"))
    # 96 planned frames + 3 mix tail frames = 99
    assert loaded.total_frames == 99
    assert loaded.clips[-1].frames == 51


# ---------------------------------------------------------------------------
# 4. H4 & M2: Class-based hooks, fail-fast validation, relative returns, deep-copy options
# ---------------------------------------------------------------------------


def test_h4_m2_class_hooks_fail_fast_relative_paths_and_isolated_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest, analysis = _make_project(tmp_path)
    tl = build_timeline(project, manifest, analysis)
    tl_path = write_timeline(
        tl, project.output_dir / "cut.timeline.json", project_root=project.root
    )
    in_vid = project.output_dir / "cut.mp4"
    in_vid.write_bytes(b"V0")
    out_vid = project.output_dir / "cut_post.mp4"

    side_effects: list[str] = []

    def _side_effect_hook(ctx: PostAssembleContext) -> Path | None:
        side_effects.append("ran")
        shutil.copy2(ctx.input_video, ctx.output_video)
        return None

    # Invalid hook at index 1 must fail fast BEFORE index 0 runs any side effect!
    with pytest.raises(ConfigError, match="must implement"):
        run_post_assemble_hooks(
            project_root=project.root,
            timeline=tl,
            timeline_path=tl_path,
            input_video=in_vid,
            output_video=out_vid,
            manifest=manifest,
            hooks=[("good", _side_effect_hook), ("bad", 12345)],  # type: ignore[list-item]
        )
    assert side_effects == []

    # Duplicate hook names must raise ConfigError (consistent with PluginsConfig)
    with pytest.raises(ConfigError, match="Duplicate"):
        run_post_assemble_hooks(
            project_root=project.root,
            timeline=tl,
            timeline_path=tl_path,
            input_video=in_vid,
            output_video=out_vid,
            manifest=manifest,
            hooks=[("dup", _side_effect_hook), ("dup", _side_effect_hook)],
        )

    # Class-based hook returning a project-relative Path works even when CWD != project_root,
    # and mutating ctx.options inside hook 1 cannot leak into hook 2!
    seen_nested: list[Any] = []

    class _ClassHook:
        def run(self, ctx: PostAssembleContext) -> Path:
            seen_nested.append(ctx.options["nested"]["k"])
            ctx.options["nested"]["k"] = "MUTATED"  # type: ignore[index]
            rel_art = Path("output/class_artifact.mp4")
            (ctx.project_root / rel_art).write_bytes(ctx.input_video.read_bytes() + b"+CLS")
            return rel_art

    def _second_hook(ctx: PostAssembleContext) -> Path | None:
        seen_nested.append(ctx.options["nested"]["k"])
        ctx.output_video.write_bytes(ctx.input_video.read_bytes() + b"+FN")
        return None

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert os.getcwd() != str(project.root)

    res = run_post_assemble_hooks(
        project_root=project.root,
        timeline=tl,
        timeline_path=tl_path,
        input_video=in_vid,
        output_video=out_vid,
        manifest=manifest,
        hooks=[("cls_hook", _ClassHook), ("fn_hook", _second_hook)],  # type: ignore[list-item]
        options={"nested": {"k": "ORIGINAL"}},
    )
    assert res.hooks_run == ["cls_hook", "fn_hook"]
    assert res.artifacts == ["output/class_artifact.mp4"]
    assert out_vid.read_bytes() == b"V0+CLS+FN"
    assert seen_nested == ["ORIGINAL", "ORIGINAL"]


# ---------------------------------------------------------------------------
# 5. H6 & M1: api.post_assemble sidecar preservation, bad --timeline CLI handling, schema guards
# ---------------------------------------------------------------------------


def test_h6_post_assemble_preserves_existing_sidecar_and_handles_bad_timeline_in_cli(
    tmp_path: Path,
) -> None:
    project, manifest, analysis = _make_project(tmp_path)
    in_vid = project.output_dir / "Neon_Horizon.mp4"
    sidecar = timeline_sidecar_path(in_vid)

    # Missing input_video must NOT create an orphan timeline sidecar
    with pytest.raises(MVDError, match="not found"):
        api.post_assemble(project.root)
    assert not sidecar.exists()

    # Create assembled video + custom-edited sidecar with a title overlay
    in_vid.write_bytes(b"ASSEMBLED_MP4")
    tl = build_timeline(project, manifest, analysis)
    tl.overlays.append(
        TimelineOverlay(id="intro_title", kind="title", start=0.0, end=2.0, text="Hi")
    )
    write_timeline(tl, sidecar, project_root=project.root)

    observed_overlays: list[str] = []

    def _inspect_hook(ctx: PostAssembleContext) -> Path | None:
        observed_overlays.extend(ov.id for ov in ctx.timeline.overlays)
        shutil.copy2(ctx.input_video, ctx.output_video)
        return None

    # Without rebuild_timeline=True, existing sidecar (with custom overlay) is preserved!
    api.post_assemble(project.root, hook_callables=[("inspect", _inspect_hook)])
    assert observed_overlays == ["intro_title"]

    # Bad JSON / missing --timeline in CLI exits cleanly with ConfigError (not raw traceback)
    bad_tl = project.output_dir / "broken.timeline.json"
    bad_tl.write_text("{not valid json", encoding="utf-8")
    runner = CliRunner()
    res_bad = runner.invoke(
        cli_app, ["post", "--project", str(project.root), "--timeline", str(bad_tl)]
    )
    assert res_bad.exit_code != 0
    assert "Invalid timeline JSON" in res_bad.output

    res_missing = runner.invoke(
        cli_app,
        [
            "post",
            "--project",
            str(project.root),
            "--timeline",
            str(project.output_dir / "nope.json"),
        ],
    )
    assert res_missing.exit_code != 0
    assert "not found" in res_missing.output


def test_m1_timeline_schema_validators_reject_malformed_intervals_paths_ids_and_fps() -> None:
    with pytest.raises(ValidationError):
        TimelineClip(shot_id="s001", index=0, start=4.0, end=2.0, frames=48)
    with pytest.raises(ValidationError):
        TimelineClip(shot_id="s001", index=0, start=0.0, end=2.0, frames=48, source_path="../a.mp4")
    with pytest.raises(ValidationError):
        TimelineClip(
            shot_id="s001", index=0, start=0.0, end=2.0, frames=48, source_shot_id="../bad"
        )
    with pytest.raises(ValidationError):
        TimelineOverlay(id="ov1", kind="title", start=3.0, end=1.0)
    with pytest.raises(ValidationError):
        TimelineOverlay(id="ov1", kind="title", start=0.0, end=1.0, shot_id="bad/id")
    with pytest.raises(ValidationError):
        TimelineAudioTrack(mix_path="/abs/mix.wav")
    with pytest.raises(ValidationError):
        TimelineAudioTrack(mix_path="inputs/mix.wav", beats=[True])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        TimelineAudioTrack(mix_path="inputs/mix.wav", bars=[-1.0])
    with pytest.raises(ValidationError):
        Timeline(
            title="X",
            width=1280,
            height=720,
            fps=24,
            fps_rational="0/0",
            duration=2.0,
            total_frames=48,
            audio=TimelineAudioTrack(mix_path="inputs/mix.wav"),
        )


def test_stress_50_shot_timeline_and_5_hook_chain(tmp_path: Path) -> None:
    project, manifest, analysis = _make_project(tmp_path, num_shots=50)
    tl = build_timeline(project, manifest, analysis)
    assert len(tl.clips) == 50
    assert tl.total_frames == 50 * 48
    tl_path = write_timeline(
        tl, project.output_dir / "stress.timeline.json", project_root=project.root
    )
    loaded = Timeline.model_validate_json(tl_path.read_text(encoding="utf-8"))
    assert len(loaded.clips) == 50

    in_vid = project.output_dir / "stress.mp4"
    in_vid.write_bytes(b"BASE")
    out_vid = project.output_dir / "stress_post.mp4"

    hooks = []
    for idx in range(5):
        tag = f"+H{idx}".encode()

        def _make(t: bytes):
            def _fn(ctx: PostAssembleContext) -> Path | None:
                ctx.output_video.write_bytes(ctx.input_video.read_bytes() + t)
                return None

            return _fn

        hooks.append((f"hook_{idx}", _make(tag)))

    res = run_post_assemble_hooks(
        project_root=project.root,
        timeline=loaded,
        timeline_path=tl_path,
        input_video=in_vid,
        output_video=out_vid,
        manifest=manifest,
        hooks=hooks,
    )
    assert res.hooks_run == [f"hook_{i}" for i in range(5)]
    assert out_vid.read_bytes() == b"BASE+H0+H1+H2+H3+H4"
    assert [p.name for p in project.output_dir.iterdir() if p.name.startswith(".")] == []
    assert POST_ASSEMBLE_GROUP == "mvdirector.post_assemble"


def test_post_assemble_rebuilds_sidecar_bound_to_a_different_render(tmp_path: Path) -> None:
    # Review fix: a sidecar written for an earlier render must not drive hooks for a re-assembled
    # video; unbound sidecars (hand-edited exports) are still preserved.
    import os

    from mvdirector.timeline import video_fingerprint

    project, manifest, analysis = _make_project(tmp_path)
    in_vid = project.output_dir / "Neon_Horizon.mp4"
    sidecar = timeline_sidecar_path(in_vid)
    in_vid.write_bytes(b"FIRST_RENDER")
    stale = build_timeline(project, manifest, analysis)
    stale.overlays.append(
        TimelineOverlay(id="old_edit", kind="title", start=0.0, end=1.0, text="old")
    )
    stale = stale.model_copy(update={"source_video": video_fingerprint(in_vid)})
    write_timeline(stale, sidecar, project_root=project.root)

    seen: list[list[str]] = []

    def _hook(ctx: PostAssembleContext) -> Path | None:
        seen.append([ov.id for ov in ctx.timeline.overlays])
        shutil.copy2(ctx.input_video, ctx.output_video)
        return None

    # Same render: the bound sidecar is reused as-is.
    api.post_assemble(project.root, hook_callables=[("h", _hook)])
    assert seen[-1] == ["old_edit"]

    # Re-assembled (different size and mtime): the stale sidecar is rebuilt and re-bound.
    in_vid.write_bytes(b"SECOND_RENDER_IS_LONGER")
    st = in_vid.stat()
    os.utime(in_vid, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    api.post_assemble(project.root, hook_callables=[("h", _hook)])
    assert "old_edit" not in seen[-1]
    rebuilt = Timeline.model_validate_json(sidecar.read_text(encoding="utf-8"))
    assert rebuilt.source_video == video_fingerprint(in_vid)
