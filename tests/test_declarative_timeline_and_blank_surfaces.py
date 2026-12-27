# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for declarative timeline.json, PostAssembleHook, composited surfaces, and QC profiles."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mvdirector import api
from mvdirector.cli import app
from mvdirector.config import (
    CONFIG_FILENAME,
    QC_PROFILE_PRESETS,
    PluginsConfig,
    ProjectConfig,
    VideoConfig,
    load_config,
    resolve_qc_profile_preset,
)
from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    RetryStrategy,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.planning.renderer import render_motion_prompt, render_still_prompt
from mvdirector.planning.resolver import resolve_shot_intent
from mvdirector.post import PostAssembleContext, run_post_assemble_hooks
from mvdirector.project import Project
from mvdirector.qc.vision import _build_shot_dynamic_spec, mirror_reflection_expectation
from mvdirector.timeline import (
    TIMELINE_SCHEMA_VERSION,
    Timeline,
    build_timeline,
    write_timeline,
)


def _make_shot(
    sid: str,
    idx: int,
    start: float,
    end: float,
    *,
    setting: str = "Studio",
    composited_surface: str | None = None,
    mirror_staging: bool = False,
    video_rel: str | None = None,
) -> Shot:
    attempts = (
        [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=idx + 1,
                prompt="clip",
                path=video_rel,
            )
        ]
        if video_rel
        else []
    )
    return Shot(
        id=sid,
        index=idx,
        start=start,
        end=end,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        section="Verse 1",
        setting=setting,
        still_prompt="Performer stands before a wall-mounted monitor in the studio.",
        motion_prompt="Performer turns slowly toward the screen.",
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            face_visibility=FaceVisibilityMode.THREE_QUARTER,
            mirror_staging=mirror_staging,
            still_scene="Performer stands before the glass.",
            motion_action="Performer raises one hand steadily.",
        ),
        composited_surface=composited_surface,  # type: ignore[arg-type]
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{sid}.wav", start=start, end=end, head_handle=0.0
        ),
        video=AssetState(
            status=AssetStatus.PASSED if video_rel else AssetStatus.PENDING,
            selected_attempt=1 if video_rel else None,
            attempts_allowed=2,
            attempts=attempts,
        ),
        num_frames=max(1, round((end - start) * 24)),
    )


# ---------------------------------------------------------------------------
# 1. Blank composited_surface prompt rendering & Vision QC rubric integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface", ["screen", "mirror", "sign"])
def test_composited_surface_emits_blank_surface_directives_and_qc_rubric(surface: str) -> None:
    manifest = Manifest(
        title="SurfaceTest",
        duration=6.0,
        fps=24,
        character=Character(name="Lead", appearance="dark jacket"),
        visual_bible=VisualBible(style="35mm live action"),
        shots=[],
    )
    shot = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        composited_surface=surface,
        mirror_staging=(surface == "mirror"),
    )
    resolved = resolve_shot_intent(manifest, shot)
    assert resolved.composited_surface == surface

    still_p = render_still_prompt(resolved)
    motion_p = render_motion_prompt(resolved)
    assert "blank" in still_p.lower()
    assert "blank" in motion_p.lower()

    # When composited_surface == "mirror", conflicting mirror reflection staging is suppressed
    if surface == "mirror":
        assert resolved.mirror_reflection_view == ""
        assert mirror_reflection_expectation(shot, FaceVisibilityMode.THREE_QUARTER) == ""
        assert "no baked reflection" in still_p.lower()

    spec_txt = _build_shot_dynamic_spec(shot, manifest, kind=AssetKind.STILL)
    assert f"Reserved blank {surface} surface" in spec_txt
    assert "Do NOT penalize" in spec_txt


def test_composited_surface_rejects_invalid_surface_literals() -> None:
    with pytest.raises(ValidationError):
        _make_shot("s001", 0, 0.0, 3.0, composited_surface="ceiling")


# ---------------------------------------------------------------------------
# 2. Declarative Timeline schema, rational timing, overlays, and security
# ---------------------------------------------------------------------------


def test_build_and_write_declarative_timeline_with_surfaces_and_rational_fps(
    tmp_path: Path,
) -> None:
    for i in range(3):
        clip = tmp_path / f"assets/videos/s{i + 1:03d}.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"fake_mp4")

    cfg = ProjectConfig(
        title="TimelineDemo",
        video=VideoConfig(
            width=1280,
            height=720,
            fps=24,
            fps_rational="24000/1001",
            color_grade="neutral_film",
            film_grain=2.5,
            emit_timeline=True,
        ),
    )
    proj = Project(root=tmp_path, config=cfg)
    manifest = Manifest(
        title="TimelineDemo",
        duration=9.0,
        fps=24,
        fps_rational="24000/1001",
        shots=[
            _make_shot("s001", 0, 0.0, 3.0, video_rel="assets/videos/s001.mp4"),
            _make_shot(
                "s002",
                1,
                3.0,
                6.0,
                composited_surface="screen",
                video_rel="assets/videos/s002.mp4",
            ),
            _make_shot(
                "s003",
                2,
                6.0,
                9.0,
                composited_surface="mirror",
                video_rel="assets/videos/s003.mp4",
            ),
        ],
    )
    analysis = Analysis(
        duration=9.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(19)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0],
        bar_intensity=[0.5] * 5,
        vocal_windows=[],
    )
    proj.save_manifest(manifest)
    proj.save_analysis(analysis)

    tl_path = api.export_timeline(proj)
    assert tl_path.is_file()
    loaded = Timeline.model_validate_json(tl_path.read_text(encoding="utf-8"))
    assert loaded.schema_version == TIMELINE_SCHEMA_VERSION
    assert loaded.fps_rational == "24000/1001"
    assert loaded.width == 1280 and loaded.height == 720
    assert loaded.look.color_grade == "neutral_film"
    assert loaded.look.film_grain == 2.5
    assert loaded.audio.tempo_bpm == pytest.approx(120.0)
    assert len(loaded.clips) == 3
    assert loaded.total_frames == sum(c.frames for c in loaded.clips)
    # All source paths are strictly project-relative POSIX strings (never host absolute paths)
    for clip_entry in loaded.clips:
        assert clip_entry.source_path is not None
        assert not Path(clip_entry.source_path).is_absolute()
    # Reserved composited surfaces automatically materialize as timeline overlays
    assert [(o.shot_id, o.surface) for o in loaded.overlays] == [
        ("s002", "screen"),
        ("s003", "mirror"),
    ]

    # Security: path traversal outside project_root rejected
    with pytest.raises(ConfigError, match="must stay inside project root"):
        write_timeline(loaded, tmp_path.parent / "escaped_timeline.json", project_root=tmp_path)

    # Rejects unsupported schema_version and boolean numbers
    raw = json.loads(tl_path.read_text(encoding="utf-8"))
    raw["schema_version"] = 99
    with pytest.raises(ValidationError):
        Timeline.model_validate(raw)
    raw["schema_version"] = 1
    raw["fps"] = True
    with pytest.raises(ValidationError):
        Timeline.model_validate(raw)


# ---------------------------------------------------------------------------
# 3. Engine-agnostic PostAssembleHook chain, confinement, and CLI
# ---------------------------------------------------------------------------


def test_post_assemble_hook_chain_passthrough_and_confinement(tmp_path: Path) -> None:
    clip = tmp_path / "assets/videos/s001.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"clip")
    in_vid = tmp_path / "output" / "PostDemo.mp4"
    in_vid.parent.mkdir(parents=True, exist_ok=True)
    in_vid.write_bytes(b"base_video")

    proj = Project(root=tmp_path, config=ProjectConfig(title="PostDemo"))
    manifest = Manifest(
        title="PostDemo",
        duration=3.0,
        fps=24,
        shots=[_make_shot("s001", 0, 0.0, 3.0, video_rel="assets/videos/s001.mp4")],
    )
    proj.save_manifest(manifest)

    # Passthrough when no hooks are configured
    res_pass = api.post_assemble(proj)
    assert res_pass.hooks_run == []
    assert (tmp_path / res_pass.output_video).read_bytes() == b"base_video"
    assert (tmp_path / res_pass.timeline_path).is_file()

    # Chained class-based + callable hooks run in order and receive timeline + options
    seen_opts: list[dict[str, object]] = []

    class _OverlayHook:
        def run(self, ctx: PostAssembleContext) -> Path | None:
            seen_opts.append(dict(ctx.options))
            assert len(ctx.timeline.clips) == 1
            ctx.output_video.write_bytes(ctx.input_video.read_bytes() + b"+overlay")
            return ctx.output_video

    def _grain_hook(ctx: PostAssembleContext) -> Path | None:
        ctx.output_video.write_bytes(ctx.input_video.read_bytes() + b"+grain")
        return None  # returning None uses ctx.output_video

    res_chain = api.post_assemble(
        proj,
        hook_callables=[("overlay_fx", _OverlayHook()), ("grain_pass", _grain_hook)],
        options={"preset": "warm"},
    )
    assert res_chain.hooks_run == ["overlay_fx", "grain_pass"]
    assert (tmp_path / res_chain.output_video).read_bytes() == b"base_video+overlay+grain"
    assert seen_opts == [{"preset": "warm"}]

    # Security: hook returning a path outside project_root is rejected
    outside = tmp_path.parent / "escaped_post.mp4"
    outside.write_bytes(b"bad")

    def _malicious_hook(_ctx: PostAssembleContext) -> Path:
        return outside

    with pytest.raises(ConfigError, match="must stay inside project root"):
        api.post_assemble(proj, hook_callables=[("evil_hook", _malicious_hook)])

    # Security: PluginsConfig rejects module-path strings in plugins.post_assemble
    with pytest.raises(ValidationError):
        PluginsConfig(post_assemble=["os.system"])
    with pytest.raises(ValidationError):
        PluginsConfig(post_assemble=["dup_hook", "dup_hook"])

    # Missing input video raises clean MVDError
    tl = build_timeline(proj, manifest)
    tl_file = write_timeline(tl, tmp_path / "output/t.json", project_root=tmp_path)
    with pytest.raises(MVDError, match="input video not found"):
        run_post_assemble_hooks(
            project_root=tmp_path,
            timeline=tl,
            timeline_path=tl_file,
            input_video=tmp_path / "output/missing.mp4",
            output_video=tmp_path / "output/out.mp4",
            manifest=manifest,
        )


# ---------------------------------------------------------------------------
# 4. Model-agnostic QC baseline profiles (`mvd init --qc-profile`) & CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_name", list(QC_PROFILE_PRESETS))
def test_init_project_with_qc_profile_produces_valid_config(
    tmp_path: Path, profile_name: str
) -> None:
    target = tmp_path / f"proj_{profile_name}"
    api.init_project(target, qc_profile=profile_name)
    cfg = load_config(target / CONFIG_FILENAME)
    preset = resolve_qc_profile_preset(profile_name)
    assert cfg.qc.pass_score == pytest.approx(preset["pass_score"])
    assert cfg.qc.image.vision_hard_min == pytest.approx(preset["image"]["vision_hard_min"])
    assert cfg.qc.video.lipsync_min == pytest.approx(preset["video"]["lipsync_min"])


def test_init_project_rejects_unknown_qc_profile_before_creating_files(tmp_path: Path) -> None:
    target = tmp_path / "bad_prof"
    with pytest.raises(ConfigError, match="Unknown QC profile"):
        api.init_project(target, qc_profile="nonexistent_model_x")
    assert not target.exists()


def test_cli_init_timeline_and_post_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    proj_dir = tmp_path / "cli_proj"
    r_init = runner.invoke(app, ["init", str(proj_dir), "--qc-profile", "strict"])
    assert r_init.exit_code == 0, r_init.output
    assert "strict" in r_init.output

    # Stage minimal manifest + clip + assembled video to exercise `mvd timeline` and `mvd post`
    clip = proj_dir / "assets/videos/s001.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"clip")
    proj = Project(root=proj_dir, config=load_config(proj_dir / CONFIG_FILENAME))
    manifest = Manifest(
        title="My Song",
        duration=3.0,
        fps=24,
        shots=[_make_shot("s001", 0, 0.0, 3.0, video_rel="assets/videos/s001.mp4")],
    )
    proj.save_manifest(manifest)

    r_tl = runner.invoke(app, ["timeline", "--project", str(proj_dir)])
    assert r_tl.exit_code == 0, r_tl.output
    tl_file = proj_dir / "output/My_Song.timeline.json"
    assert tl_file.is_file()

    assembled = proj_dir / "output/My_Song.mp4"
    shutil.copy2(clip, assembled)
    r_post = runner.invoke(app, ["post", "--project", str(proj_dir)])
    assert r_post.exit_code == 0, r_post.output
    assert (proj_dir / "output/My_Song_post.mp4").is_file()


def test_qa_stress_large_timeline_export_with_120_shots(tmp_path: Path) -> None:
    """Stress test: 120-shot manifest builds and serializes timeline.json cleanly."""
    shots: list[Shot] = []
    for i in range(120):
        rel = f"assets/videos/s{i + 1:03d}.mp4"
        clip = tmp_path / rel
        clip.parent.mkdir(parents=True, exist_ok=True)
        if i == 0:
            clip.write_bytes(b"x")
        else:
            clip.write_bytes(b"x")
        shots.append(
            _make_shot(
                f"s{i + 1:03d}",
                i,
                float(i * 2),
                float((i + 1) * 2),
                composited_surface="screen" if i % 15 == 0 else None,
                video_rel=rel,
            )
        )
    proj = Project(root=tmp_path, config=ProjectConfig(title="StressTL"))
    manifest = Manifest(title="StressTL", duration=240.0, fps=24, shots=shots)
    tl = build_timeline(proj, manifest)
    assert len(tl.clips) == 120
    assert len(tl.overlays) == 8
    assert tl.total_frames == 120 * 48
    out = write_timeline(tl, tmp_path / "output/stress.timeline.json", project_root=tmp_path)
    assert Timeline.model_validate_json(out.read_text(encoding="utf-8")).total_frames == 5760
