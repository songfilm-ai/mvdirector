# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for blank composited_surface metadata and pre-calibrated QC baseline profiles."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mvdirector import api
from mvdirector.cli import app as cli_app
from mvdirector.config import (
    QC_PROFILE_PRESETS,
    ProjectConfig,
    load_config,
    resolve_qc_profile_preset,
)
from mvdirector.errors import ConfigError
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MirrorDefect,
    Shot,
    ShotSpec,
    ShotType,
)
from mvdirector.planning.glitch_guard import lint_shot_glitches
from mvdirector.planning.renderer import (
    composited_surface_clause,
    render_motion_prompt,
    render_negative_prompt,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import resolve_shot_intent
from mvdirector.qc.common import mirror_check, mirror_physics_failures
from mvdirector.qc.vision import (
    _build_specification,
    composited_surface_rubric,
    mirror_reflection_expectation,
)


def _make_shot(
    *,
    composited_surface: str | None = None,
    mirror_staging: bool = False,
    diegetic_text: str | None = None,
    still_scene: str = "Performer standing in front of a dark vintage wall display.",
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
    manifest = Manifest(title="Glass Echo", fps=24, duration=3.0, shots=[shot])
    return shot, manifest


# ---------------------------------------------------------------------------
# 1. Blank composited_surface: prompt wording, mirror suppression, diegetic precedence, QC
# ---------------------------------------------------------------------------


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
    assert "Mirror staging:" not in still_prompt
    assert "neutral dark glass" in still_prompt

    # Vision rubric suppresses mirror_reflection_expectation and emits temporal video rubric
    assert mirror_reflection_expectation(shot, FaceVisibilityMode.FRONTAL) == ""
    vid_spec = _build_specification(shot, manifest, kind=AssetKind.VIDEO)
    assert "frames 2 -> N" in vid_spec
    assert "Reserved blank mirror surface" in vid_spec
    assert "Mirror & reflection physics audit" not in vid_spec

    # H5: qc/common.py mirror_physics_failures & mirror_check must bypass blank mirrors even
    # when mirror_staging=True and hard=True!
    defects = [MirrorDefect.MISSING_REFLECTION, MirrorDefect.REFLECTION_MOTION_DECOUPLED]
    assert mirror_physics_failures(shot, defects, AssetKind.STILL) == []
    assert mirror_physics_failures(shot, defects, AssetKind.VIDEO) == []
    assert mirror_check(shot, defects, AssetKind.STILL, hard=True) is None
    assert mirror_check(shot, defects, AssetKind.VIDEO, hard=True) is None

    # H5: glitch_guard must NOT rewrite out mirror on blank composited mirror shots even when
    # mirror_staging is False!
    shot_no_staging, _ = _make_shot(
        composited_surface="mirror",
        mirror_staging=False,
        still_scene="Performer facing a mirror in a quiet dressing room.",
    )
    findings = lint_shot_glitches(shot_no_staging)
    assert not any(f.rule_id == "mirror_reflection_drift" for f in findings)


def test_blank_screen_and_sign_take_precedence_over_diegetic_text() -> None:
    for surface in ("screen", "sign"):
        shot, manifest = _make_shot(
            composited_surface=surface,
            diegetic_text="LIVE NOW",
            still_scene=f"Performer standing beside a glowing {surface} on the wall.",
        )
        resolved = resolve_shot_intent(manifest, shot)
        still_prompt, _ = render_still_prompt_with_report(resolved)
        motion_prompt = render_motion_prompt(resolved)
        neg_prompt = render_negative_prompt(resolved, extra_terms=["text", "letters"])
        assert "LIVE NOW" not in still_prompt
        assert "LIVE NOW" not in motion_prompt
        assert "text" in neg_prompt.lower()
        assert "blank" in still_prompt.lower()
        assert "frames 2 -> N" in composited_surface_rubric(surface, video=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Pre-calibrated QC baseline profiles (calibration parity, comment preservation, CLI)
# ---------------------------------------------------------------------------


def test_qc_profile_presets_match_defaults_and_monotonic_invariants() -> None:
    defaults = ProjectConfig()
    balanced = resolve_qc_profile_preset("balanced")
    strict = resolve_qc_profile_preset("strict")
    lenient = resolve_qc_profile_preset("lenient")
    stylized = resolve_qc_profile_preset("stylized")

    # Balanced matches ProjectConfig defaults accurately
    assert balanced["pass_score"] == defaults.qc.pass_score
    assert balanced["image"]["vision_hard_min"] == defaults.qc.image.vision_hard_min
    assert balanced["image"]["vision_spec_hard_min"] == defaults.qc.image.vision_spec_hard_min
    assert (
        balanced["image"]["vision_identity_hard_min"] == defaults.qc.image.vision_identity_hard_min
    )
    assert balanced["video"]["vision_hard_min"] == defaults.qc.video.vision_hard_min
    assert balanced["video"]["lipsync_min"] == defaults.qc.video.lipsync_min

    # Strict is monotonically stricter than balanced & >= lipsync_severe_hard_min
    assert strict["pass_score"] > balanced["pass_score"]
    assert strict["video"]["lipsync_min"] > balanced["video"]["lipsync_min"]
    assert strict["video"]["lipsync_min"] >= defaults.qc.video.lipsync_severe_hard_min
    assert (
        strict["image"]["vision_identity_hard_min"] > balanced["image"]["vision_identity_hard_min"]
    )

    # Lenient relaxes uniformly while keeping lipsync_min >= lipsync_bad
    assert lenient["pass_score"] < balanced["pass_score"]
    assert lenient["video"]["lipsync_min"] >= defaults.qc.video.lipsync_bad

    # Stylized relaxes vision_identity_hard_min so it takes effect under default MediaPipe backend
    assert (
        stylized["image"]["vision_identity_hard_min"] < defaults.qc.image.vision_identity_hard_min
    )
    assert (
        stylized["video"]["vision_identity_hard_min"] < defaults.qc.video.vision_identity_hard_min
    )

    # Unknown profile raises ConfigError
    with pytest.raises(ConfigError, match="Unknown QC profile"):
        resolve_qc_profile_preset("unknown_profile")


@pytest.mark.parametrize("profile", sorted(QC_PROFILE_PRESETS))
def test_init_project_with_qc_profile_preserves_comments_and_loads_cleanly(
    tmp_path: Path, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even if an unrelated ambient env var is weird, init_project must validate cleanly
    monkeypatch.setenv("COMFY_URL", "not-a-valid-url-if-expanded")
    proj_dir = tmp_path / f"proj_{profile}"
    api.init_project(proj_dir, qc_profile=profile)

    raw_yaml = (proj_dir / "project.yaml").read_text(encoding="utf-8")
    # Starter inline comments and commented provider blocks must be preserved intact!
    assert "# optional separate LLM for Vision QC" in raw_yaml
    assert "# mediapipe (Apache-2.0, commercial-safe)" in raw_yaml
    assert "# optional extra QC margin" in raw_yaml

    loaded = load_config(proj_dir / "project.yaml", environ={})
    preset = resolve_qc_profile_preset(profile)
    assert loaded.qc.pass_score == preset["pass_score"]
    assert loaded.qc.image.vision_hard_min == preset["image"]["vision_hard_min"]
    assert loaded.qc.video.lipsync_min == preset["video"]["lipsync_min"]
    assert loaded.qc.image.vision_identity_hard_min == preset["image"]["vision_identity_hard_min"]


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
