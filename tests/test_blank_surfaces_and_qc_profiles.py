# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for blank composited_surface metadata and pre-calibrated QC baseline profiles."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from mvdirector import api
from mvdirector.cli import app as cli_app
from mvdirector.config import (
    QC_PROFILE_PRESETS,
    ProjectConfig,
    ProjectMode,
    load_config,
    resolve_qc_profile_preset,
)
from mvdirector.errors import ConfigError
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MirrorDefect,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.planning.glitch_guard import lint_shot_glitches
from mvdirector.planning.renderer import (
    composited_surface_clause,
    render_end_frame_prompt,
    render_motion_prompt,
    render_negative_prompt,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import resolve_shot_intent
from mvdirector.qc.common import mirror_check, mirror_physics_failures, trademark_check
from mvdirector.qc.vision import (
    _build_specification,
    composited_surface_rubric,
    mirror_reflection_expectation,
    requested_marks,
)


def _make_shot(
    *,
    composited_surface: str | None = None,
    mirror_staging: bool = False,
    diegetic_text: str | None = None,
    still_scene: str = "Performer standing in front of a dark vintage wall display.",
    rules: list[str] | None = None,
) -> tuple[Shot, Manifest]:
    spec = ShotSpec(
        mirror_staging=mirror_staging,
        still_scene=still_scene,
        motion_action="Performer glances slowly across the glass surface.",
        diegetic_text=diegetic_text,
    )
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        section="Verse 1",
        setting="hallway",
        still_prompt=still_scene,
        motion_prompt="Performer glances slowly across the glass surface.",
        composited_surface=composited_surface,  # type: ignore[arg-type]
        spec=spec,
    )
    bible = VisualBible(rules=rules or [])
    manifest = Manifest(title="Glass Echo", fps=24, duration=3.0, visual_bible=bible, shots=[shot])
    return shot, manifest


# ---------------------------------------------------------------------------
# 1. Blank composited_surface: serialization, prompt rendering, mirror/diegetic precedence, QC
# ---------------------------------------------------------------------------


def test_shot_serialization_omits_null_composited_surface_and_preserves_set_value() -> None:
    plain_shot, _ = _make_shot(composited_surface=None)
    assert "composited_surface" not in plain_shot.model_dump()

    screen_shot, _ = _make_shot(composited_surface="screen")
    dumped = screen_shot.model_dump()
    assert dumped["composited_surface"] == "screen"
    assert Shot.model_validate(dumped).composited_surface == "screen"


@pytest.mark.parametrize("surface", ("screen", "mirror", "sign"))
def test_composited_surface_clause_avoids_meta_prompt_leakage(surface: str) -> None:
    still_c = composited_surface_clause(surface, video=False)  # type: ignore[arg-type]
    video_c = composited_surface_clause(surface, video=True)  # type: ignore[arg-type]
    assert still_c and video_c
    # Purely diegetic visual wording: never leak "for post compositing" to image generators
    assert "post compositing" not in still_c.lower()
    assert "chroma" not in still_c.lower()


def test_blank_mirror_suppresses_mirror_staging_mirror_check_and_glitch_guard() -> None:
    shot, manifest = _make_shot(
        composited_surface="mirror",
        mirror_staging=True,
        still_scene="Performer facing a tall ornate mirror in a dim hallway.",
    )
    resolved = resolve_shot_intent(manifest, shot)
    still_prompt, _ = render_still_prompt_with_report(resolved)
    end_prompt = render_end_frame_prompt(resolved)
    assert "Mirror staging:" not in still_prompt
    assert "neutral dark glass" in still_prompt
    assert "neutral dark glass" in end_prompt

    # Vision rubric suppresses mirror_reflection_expectation and emits temporal video rubric
    assert mirror_reflection_expectation(shot, FaceVisibilityMode.FRONTAL) == ""
    vid_spec = _build_specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "frames 2 -> N" in vid_spec
    assert "Reserved blank mirror surface" in vid_spec
    assert "Mirror & reflection physics audit" not in vid_spec

    # qc/common.py mirror_physics_failures & mirror_check bypass blank mirrors even when hard=True
    defects = [MirrorDefect.MISSING_REFLECTION, MirrorDefect.REFLECTION_MOTION_DECOUPLED]
    assert mirror_physics_failures(shot, defects, AssetKind.STILL) == []
    assert mirror_physics_failures(shot, defects, AssetKind.VIDEO) == []
    assert mirror_check(shot, defects, AssetKind.STILL, hard=True) is None
    assert mirror_check(shot, defects, AssetKind.VIDEO, hard=True) is None

    # glitch_guard does not rewrite out mirror on blank composited mirrors even without staging flag
    shot_no_staging, _ = _make_shot(
        composited_surface="mirror",
        mirror_staging=False,
        still_scene="Performer facing a mirror in a quiet dressing room.",
    )
    findings = lint_shot_glitches(shot_no_staging)
    assert not any(f.rule_id == "mirror_reflection_drift" for f in findings)


def test_blank_screen_and_sign_suppress_diegetic_text_end_to_end_through_qc() -> None:
    for surface in ("screen", "sign"):
        shot, manifest = _make_shot(
            composited_surface=surface,
            diegetic_text="LIVE NOW",
            still_scene=f"Performer standing beside a glowing {surface} on the wall.",
            rules=["No on-screen text or logos"],
        )
        resolved = resolve_shot_intent(manifest, shot)
        assert resolved.diegetic_text is None
        compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
        assert compiled.diegetic_text is None

        still_prompt, _ = render_still_prompt_with_report(resolved)
        motion_prompt = render_motion_prompt(resolved)
        neg_prompt = render_negative_prompt(resolved, extra_terms=["text", "letters"])
        assert "LIVE NOW" not in still_prompt
        assert "LIVE NOW" not in motion_prompt
        assert "text" in neg_prompt.lower()
        assert "blank" in still_prompt.lower()

        # Vision QC strict no-text audit stays ACTIVE and requested_marks/trademark_check
        # must NOT allow hallucinated "LIVE NOW" on the reserved blank surface!
        still_spec = _build_specification(shot, manifest, kind=AssetKind.STILL)
        assert "Requested brands/marks" not in still_spec
        assert "Strict no-text" in still_spec or "no-logo audit" in still_spec
        assert requested_marks(shot, manifest, compiled=compiled) == []
        assert requested_marks(shot, manifest, compiled=None) == []
        tm = trademark_check(["LIVE NOW"], allowed_marks=requested_marks(shot, manifest), hard=True)
        assert tm.status is CheckStatus.FAILED
        assert "frames 2 -> N" in composited_surface_rubric(surface, video=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Starting QC profiles (calibration, isolation, YAML merge, CLI)
# ---------------------------------------------------------------------------


def test_qc_profile_presets_match_defaults_and_monotonic_invariants() -> None:
    defaults = ProjectConfig()
    balanced = resolve_qc_profile_preset("balanced")
    strict = resolve_qc_profile_preset("strict")
    lenient = resolve_qc_profile_preset("lenient")
    stylized = resolve_qc_profile_preset("stylized")

    # Balanced matches ProjectConfig defaults accurately across image & video thresholds
    assert balanced["pass_score"] == defaults.qc.pass_score
    assert balanced["image"]["vision_hard_min"] == defaults.qc.image.vision_hard_min
    assert balanced["image"]["vision_spec_hard_min"] == defaults.qc.image.vision_spec_hard_min
    assert (
        balanced["image"]["vision_identity_hard_min"] == defaults.qc.image.vision_identity_hard_min
    )
    assert balanced["video"]["vision_hard_min"] == defaults.qc.video.vision_hard_min
    assert (
        balanced["video"]["vision_spec_soft_pass_min"]
        == defaults.qc.video.vision_spec_soft_pass_min
    )
    assert balanced["video"]["identity_hard_min"] == defaults.qc.video.identity_hard_min
    assert balanced["video"]["lipsync_min"] == defaults.qc.video.lipsync_min
    assert balanced["video"]["lipsync_severe_hard_min"] == defaults.qc.video.lipsync_severe_hard_min

    # Strict is monotonically stricter than balanced across all image & video bars
    assert strict["pass_score"] > balanced["pass_score"]
    assert strict["video"]["identity_hard_min"] > balanced["video"]["identity_hard_min"]
    assert strict["video"]["lipsync_min"] > balanced["video"]["lipsync_min"]
    assert (
        strict["image"]["vision_identity_hard_min"] > balanced["image"]["vision_identity_hard_min"]
    )

    # Every profile preserves valid secondary-threshold orderings (soft-pass & severe windows)
    for name in QC_PROFILE_PRESETS:
        p = resolve_qc_profile_preset(name)
        v = p["video"]
        assert v["vision_spec_soft_pass_min"] < v["vision_spec_hard_min"], name
        assert defaults.qc.video.lipsync_bad <= v["lipsync_severe_hard_min"] <= v["lipsync_min"], (
            name
        )
        assert p["image"]["vision_identity_hard_min"] <= defaults.qc.image.vision_identity_good, (
            name
        )

    # Stylized relaxes vision_identity_hard_min so it takes effect under default MediaPipe backend
    assert (
        stylized["image"]["vision_identity_hard_min"] < defaults.qc.image.vision_identity_hard_min
    )
    assert (
        stylized["video"]["vision_identity_hard_min"] < defaults.qc.video.vision_identity_hard_min
    )
    assert lenient["video"]["identity_hard_min"] < balanced["video"]["identity_hard_min"]

    with pytest.raises(ConfigError, match="Unknown QC profile"):
        resolve_qc_profile_preset("unknown_profile")


@pytest.mark.parametrize("profile", sorted(QC_PROFILE_PRESETS))
def test_init_project_with_qc_profile_preserves_comments_and_isolates_ambient_env(
    tmp_path: Path, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify pre-validation passes context={"environ": {}} so ambient COMFY_URL is NEVER expanded
    monkeypatch.setenv("COMFY_URL", "http://ambient-leaked.example:9999")
    captured_urls: list[str] = []
    real_validate = ProjectConfig.model_validate

    def _spy_validate(obj, **kwargs):
        cfg = real_validate(obj, **kwargs)
        captured_urls.append(cfg.comfy.base_url)
        return cfg

    proj_dir = tmp_path / f"proj_{profile}"
    with patch.object(ProjectConfig, "model_validate", side_effect=_spy_validate):
        api.init_project(proj_dir, qc_profile=profile)

    assert captured_urls == ["http://127.0.0.1:8188"]

    raw_yaml = (proj_dir / "project.yaml").read_text(encoding="utf-8")
    assert "# optional separate LLM for Vision QC" in raw_yaml
    assert "# mediapipe (Apache-2.0, commercial-safe)" in raw_yaml
    assert "# optional extra QC margin" in raw_yaml

    loaded = load_config(proj_dir / "project.yaml", environ={})
    preset = resolve_qc_profile_preset(profile)
    for k, v in preset.items():
        if isinstance(v, dict):
            sub_cfg = getattr(loaded.qc, k)
            for sk, sv in v.items():
                assert getattr(sub_cfg, sk) == sv, f"{profile}: qc.{k}.{sk}"
        else:
            assert getattr(loaded.qc, k) == v, f"{profile}: qc.{k}"


def test_patch_qc_profile_yaml_merges_existing_subsections_without_duplication_and_mix_mode(
    tmp_path: Path,
) -> None:
    sample = (
        "title: Demo\r\n"
        "qc:\r\n"
        "  pass_score: 0.70  # keep comment\r\n"
        "  image:\r\n"
        "    vision_hard_min: 0.50  # img comment\r\n"
        "  video:\r\n"
        "    lipsync_min: 0.40\r\n"
        "retry:\r\n"
        "  max_attempts: 4\r\n"
    )
    patched = api._patch_qc_profile_yaml(
        sample,
        {"pass_score": 0.76, "image": {"vision_hard_min": 0.65, "identity_hard_min": 0.42}},
    )
    assert patched.count("  image:") == 1
    assert "# keep comment" in patched
    assert "# img comment" in patched
    assert "identity_hard_min: 0.42" in patched

    # Mix mode + qc_profile + existing folder with user file preserved
    mix_dir = tmp_path / "existing_mix"
    (mix_dir / "inputs").mkdir(parents=True)
    (mix_dir / "inputs" / "notes.txt").write_text("user notes", encoding="utf-8")
    api.init_project(mix_dir, mode=ProjectMode.MIX, qc_profile="strict")
    assert (mix_dir / "inputs" / "notes.txt").read_text(encoding="utf-8") == "user notes"
    mix_cfg = load_config(mix_dir / "project.yaml", environ={})
    assert mix_cfg.mode is ProjectMode.MIX
    assert mix_cfg.qc.pass_score == 0.76


def test_init_project_cli_normalizes_profile_echo_and_does_not_create_dir_on_bad_profile(
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    bad_dir = tmp_path / "should_not_exist"
    bad_res = runner.invoke(cli_app, ["init", str(bad_dir), "--qc-profile", "bogus"])
    assert bad_res.exit_code != 0
    assert not bad_dir.exists()

    good_dir = tmp_path / "good_proj"
    good_res = runner.invoke(cli_app, ["init", str(good_dir), "--qc-profile", "  STRICT  "])
    assert good_res.exit_code == 0, good_res.output
    assert "(QC profile: strict)" in good_res.output
    assert "  STRICT  " not in good_res.output


# ---------------------------------------------------------------------------
# 3. Planner composited_surface wiring (SF-68): schema, prompts, coverage, timeline -> post
# ---------------------------------------------------------------------------


def test_planner_prompts_and_shot_creative_schema_expose_composited_surface() -> None:
    from mvdirector.planning import prompts as planning_prompts
    from mvdirector.planning.planner import ShotCreative

    assert "composited_surface" in planning_prompts.SHOTS_SYSTEM
    assert "composited_surface" in planning_prompts.VISUAL_SHOTS_SYSTEM

    schema = ShotCreative.model_json_schema()
    assert "composited_surface" in schema.get("properties", {})

    base = {
        "id": "s001",
        "type": "performance",
        "setting": "studio",
        "still_scene": "Performer standing beside a dark wall display.",
        "motion_action": "Performer shifts stance calmly.",
    }
    assert (
        ShotCreative.model_validate({**base, "composited_surface": "screen"}).composited_surface
        == "screen"
    )
    assert (
        ShotCreative.model_validate({**base, "composited_surface": "  MIRROR "}).composited_surface
        == "mirror"
    )
    assert (
        ShotCreative.model_validate({**base, "composited_surface": "Sign"}).composited_surface
        == "sign"
    )
    for ignored in (None, "", "   ", "none", "null", "billboard", "window", True, 42):
        assert (
            ShotCreative.model_validate({**base, "composited_surface": ignored}).composited_surface
            is None
        )


def test_shot_model_normalizes_and_validates_composited_surface() -> None:
    from pydantic import ValidationError

    shot_norm, _ = _make_shot(composited_surface="  SCREEN  ")
    assert shot_norm.composited_surface == "screen"

    shot_empty, _ = _make_shot(composited_surface="   ")
    assert shot_empty.composited_surface is None

    for bad in ("window", "projector", True, 123):
        with pytest.raises(ValidationError):
            _make_shot(composited_surface=bad)  # type: ignore[arg-type]


def test_apply_creative_propagates_composited_surface_and_resolves_conflicts() -> None:
    from mvdirector.models import SetDesign
    from mvdirector.planning.planner import ShotCreative, _apply_creative

    bible = VisualBible(
        settings=[SetDesign(name="studio", description="minimal dark rehearsal studio")]
    )

    # 1. Blank screen suppresses conflicting diegetic_text right at planning time
    screen_shot, _ = _make_shot(composited_surface=None)
    screen_creative = ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "performance",
            "framing": "medium",
            "setting": "studio",
            "still_scene": "Performer standing beside an unlit studio monitor.",
            "motion_action": "Performer glances across the studio.",
            "composited_surface": "screen",
            "diegetic_text": "ON AIR",
        }
    )
    _apply_creative(screen_shot, screen_creative, bible)
    assert screen_shot.composited_surface == "screen"
    assert screen_shot.spec is not None
    assert screen_shot.spec.diegetic_text is None

    # 2. Blank mirror suppresses conflicting mirror_staging right at planning time
    mirror_shot, _ = _make_shot(composited_surface=None)
    mirror_creative = ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "performance",
            "framing": "medium",
            "setting": "studio",
            "still_scene": "Performer facing a tall blank mirror frame.",
            "motion_action": "Performer raises one hand slowly.",
            "composited_surface": "mirror",
            "mirror_staging": True,
        }
    )
    _apply_creative(mirror_shot, mirror_creative, bible)
    assert mirror_shot.composited_surface == "mirror"
    assert mirror_shot.spec is not None
    assert mirror_shot.spec.mirror_staging is False

    # 3. Ordinary shot keeps diegetic_text and leaves composited_surface unset
    normal_shot, _ = _make_shot(composited_surface=None)
    normal_creative = ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "broll",
            "framing": "wide",
            "setting": "studio",
            "still_scene": "Empty corridor with a painted wooden notice board.",
            "motion_action": "Dust drifts through angled shaft of light.",
            "diegetic_text": "STAGE B",
        }
    )
    normal_shot.type = ShotType.BROLL
    _apply_creative(normal_shot, normal_creative, bible)
    assert normal_shot.composited_surface is None
    assert normal_shot.spec is not None
    assert normal_shot.spec.diegetic_text == "STAGE B"

    # 4. Rule-based fallback clears any stale composited_surface
    fallback_shot, _ = _make_shot(composited_surface="sign")
    _apply_creative(fallback_shot, None, bible)
    assert fallback_shot.composited_surface is None


def test_coverage_keeps_composited_surface_shots_one_to_one() -> None:
    from mvdirector.config import VideoConfig
    from mvdirector.planning.coverage import apply_multi_take_coverage

    shots = [
        Shot(
            id=f"s{i + 1:03d}",
            index=i,
            start=i * 1.0,
            end=(i + 1) * 1.0,
            audio_slice=AudioSlice(
                path=f"assets/audio/s{i + 1:03d}.wav",
                start=i * 1.0,
                end=(i + 1) * 1.0,
                head_handle=0.0,
            ),
            num_frames=25,
            type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            section="Chorus",
            setting="stage",
            intensity=0.9,
            composited_surface="screen" if i == 1 else None,
        )
        for i in range(4)
    ]
    cfg = VideoConfig(multi_take_coverage=True)
    out = apply_multi_take_coverage(shots, cfg, fps_rate=24)
    assert any(
        s.id == "s002" and s.composited_surface == "screen" and not s.coverage_group for s in out
    )


def test_planned_composited_surface_flows_to_timeline_and_post_assemble_hook(
    tmp_path: Path,
) -> None:
    import shutil

    import yaml

    from mvdirector.models import (
        Analysis,
        AssetState,
        AssetStatus,
        Attempt,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        SetDesign,
    )
    from mvdirector.planning.planner import ShotCreative, _apply_creative
    from mvdirector.post import PostAssembleContext
    from mvdirector.project import Project

    root = tmp_path / "proj"
    (root / "inputs").mkdir(parents=True)
    (root / "assets" / "videos").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (root / "inputs" / "mix.wav").write_bytes(b"RIFF" + b"\x00" * 64)
    cfg = ProjectConfig(title="Surface Flow")
    cfg.inputs.mix = "inputs/mix.wav"
    (root / "project.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    bible = VisualBible(settings=[SetDesign(name="lobby", description="minimal stone lobby")])
    shot, _ = _make_shot(composited_surface=None)
    shot.start = 0.0
    shot.end = 2.0
    shot.num_frames = 49
    shot.review = Review(decision=ReviewDecision.APPROVED)
    vid_rel = "assets/videos/s001_v1.mp4"
    (root / vid_rel).write_bytes(b"FAKE_MP4")
    shot.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        reviewer_approved=True,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=7,
                prompt="test",
                path=vid_rel,
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    _apply_creative(
        shot,
        ShotCreative.model_validate(
            {
                "id": "s001",
                "type": "performance",
                "framing": "medium",
                "setting": "lobby",
                "still_scene": "Performer stands beside a blank dark display screen.",
                "motion_action": "Performer looks over one shoulder.",
                "composited_surface": "screen",
            }
        ),
        bible,
    )
    project = Project.open(root)
    project.save_manifest(
        Manifest(title="Surface Flow", fps=24, duration=2.0, visual_bible=bible, shots=[shot])
    )
    project.save_analysis(
        Analysis(
            duration=2.0,
            tempo_bpm=120.0,
            beats=[0.0, 0.5, 1.0, 1.5],
            bars=[0.0],
            bar_intensity=[0.7],
            vocal_windows=[],
        )
    )
    in_vid = root / "output" / "surface_flow.mp4"
    in_vid.write_bytes(b"ASSEMBLED_BYTES")

    seen: list[tuple[str | None, str | None]] = []

    def _capture_hook(ctx: PostAssembleContext) -> Path | None:
        assert ctx.timeline.clips[0].composited_surface == "screen"
        ov = next(o for o in ctx.timeline.overlays if o.kind == "composited_surface")
        seen.append((ov.shot_id, ov.surface))
        shutil.copy2(ctx.input_video, ctx.output_video)
        return None

    res = api.post_assemble(
        root,
        input_video=in_vid,
        output=root / "output" / "surface_flow_post.mp4",
        hooks=[],
        hook_callables=[("capture_surface", _capture_hook)],
    )
    assert res.hooks_run == ["capture_surface"]
    assert seen == [("s001", "screen")]
