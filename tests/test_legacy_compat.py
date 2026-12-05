# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pins the deprecated 1.x compatibility shims in ``mvdirector.compat.legacy`` to 1.2 behavior.

These are the only tests that name model families. Delete this file together with the compat
module and the legacy templates in mvdirector 2.0.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mvdirector.comfy.profiles import PromptDialectSpec, TemporalSpec
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.compat import legacy
from mvdirector.config import ComfyConfig, ProjectConfig, load_config
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.setup import SetupOptions, apply_setup_config, resolve_video_preset

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "src" / "mvdirector" / "templates"

LTX_STILL = "Single-paragraph present-tense live-action frame with natural optical depth."
H3_MOTION = "Single continuous camera trajectory with grounded physical motion."


@pytest.fixture(autouse=True)
def _reset_warned() -> None:
    legacy._warned.clear()


def _manifest_and_shot() -> tuple[Manifest, Shot]:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Mara in a neon alley",
        motion_prompt="slow push-in",
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=73,
    )
    manifest = Manifest(
        title="Compat",
        duration=3.0,
        fps=24,
        character=Character(name="Mara", appearance="Dark curls."),
        visual_bible=VisualBible(style="cinematic", palette="neon", lighting="rim"),
        shots=[shot],
    )
    return manifest, shot


# ------------------------------------------------------------------------------ prompt_profile


def test_prompt_profile_config_translates_to_identical_cue_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="mvdirector.compat.legacy"):
        cfg = ComfyConfig.model_validate({"prompt_profile": "ltx"})
    assert (cfg.still_prompt_cue, cfg.motion_prompt_cue) == legacy.LEGACY_PROMPT_CUES["ltx"]
    assert "Deprecated" in caplog.text and "prompt_profile" in caplog.text
    assert cfg.prompt_profile == "ltx"  # deprecated read-only view

    manifest, shot = _manifest_and_shot()
    still = prompts.compose_still_prompt(manifest, shot, prompt_cue=cfg.still_prompt_cue)
    assert still.endswith(LTX_STILL)
    # The deprecated composer keyword still works and matches the cue path exactly.
    assert prompts.compose_still_prompt(manifest, shot, prompt_profile="ltx") == still
    motion = prompts.compose_motion_prompt(manifest, shot, prompt_profile="h3")
    assert motion.endswith(H3_MOTION)


def test_explicit_cues_win_over_legacy_prompt_profile() -> None:
    cfg = ComfyConfig.model_validate({"prompt_profile": "ltx", "still_prompt_cue": "Mine."})
    assert cfg.still_prompt_cue == "Mine."
    assert cfg.motion_prompt_cue == legacy.LEGACY_PROMPT_CUES["ltx"][1]
    dialect = PromptDialectSpec.model_validate({"prompt_profile": "seedance"})
    assert (dialect.still_cue, dialect.motion_cue) == legacy.LEGACY_PROMPT_CUES["seedance"]
    assert dialect.prompt_profile == "seedance"
    with pytest.raises(ValueError):
        ComfyConfig.model_validate({"prompt_profile": "unknown"})


def test_prompt_profile_type_alias_still_importable() -> None:
    from mvdirector.config import PromptProfile as ConfigPromptProfile
    from mvdirector.models import PromptProfile as ModelsPromptProfile

    assert ConfigPromptProfile is ModelsPromptProfile is legacy.PromptProfile


# --------------------------------------------------------------------------- quantizer aliases


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("wan_4n_plus_1", "4n+1"), ("ltx_8n_plus_1", "8n+1"), ("minimax_17k_plus_5", "17k+5")],
)
def test_quantizer_aliases_still_normalize(alias: str, canonical: str) -> None:
    assert TemporalSpec(quantizer=alias).quantizer == canonical  # type: ignore[arg-type]


# --------------------------------------------------------------- capability hints from names


def _tpl(name: str, workflow: str, inputs: dict[str, list[Binding]], profile=None):
    return WorkflowTemplate(
        name,
        WorkflowBindings(
            workflow=workflow,
            inputs=inputs,
            output=OutputSpec(node="1", extensions=[".mp4"]),
            profile=profile,
        ),
        graph={},
    )


def test_workflow_name_hints_reproduce_1_2_inference_and_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    b = [Binding(node="1", field="f")]
    with caplog.at_level(logging.WARNING, logger="mvdirector.compat.legacy"):
        i2v = _tpl(
            "hero_video", "ltx2_i2v.api.json", {"image": b, "num_frames": b}
        ).effective_profile()
        lip = _tpl("lipsync", "ltx_audio.api.json", {"image": b, "audio": b}).effective_profile()
        duet = _tpl(
            "lipsync_duet",
            "infinitetalk_duet.api.json",
            {"image": b, "audio": b, "audio_2": b, "mask_1": b, "mask_2": b},
        ).effective_profile()
    assert i2v.resolution.size_multiple == 64 and i2v.capabilities.supports_nag is True
    assert lip.resolution.size_multiple == 64 and lip.capabilities.supports_nag is False
    assert duet.capabilities.requires_latent_size is True
    assert caplog.text.count("inferred from its file name") == 3


def test_explicit_profile_metadata_silences_name_hints(caplog: pytest.LogCaptureFixture) -> None:
    raw = (TEMPLATES / "workflows" / "ltx_lipsync.bindings.json").read_text(encoding="utf-8")
    bindings = WorkflowBindings.model_validate_json(raw)
    with caplog.at_level(logging.WARNING, logger="mvdirector.compat.legacy"):
        meta = WorkflowTemplate("ltx_lipsync", bindings, graph={}).effective_profile()
    assert meta.resolution.size_multiple == 64
    assert meta.capabilities is not None and meta.capabilities.supports_nag is False
    assert "inferred from its file name" not in caplog.text


# ------------------------------------------------------------------------------ setup presets


def test_legacy_ltx_preset_reproduces_1_2_settings(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "project.yaml").write_text(
        (TEMPLATES / "project.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    apply_setup_config(proj, SetupOptions(video_preset="ltx"))
    cfg = load_config(proj / "project.yaml")
    assert (cfg.video.frame_multiple, cfg.video.frame_offset, cfg.video.size_multiple) == (8, 1, 64)
    assert cfg.video.max_clip_seconds == 8.0
    assert cfg.planning.lipsync_widest_framing is Framing.CLOSE_UP
    assert (cfg.comfy.still_prompt_cue, cfg.comfy.motion_prompt_cue) == legacy.LEGACY_PROMPT_CUES[
        "ltx"
    ]


@pytest.mark.parametrize(
    ("key", "grid"),
    [("wan", (4, 1, 64, 8.0)), ("wan-i2v", (4, 1, 1, 5.0))],
)
def test_legacy_wan_presets_resolve(key: str, grid: tuple[int, int, int, float]) -> None:
    preset = resolve_video_preset(key)
    assert preset is not None and preset.deprecated
    assert (
        preset.frame_multiple,
        preset.frame_offset,
        preset.size_multiple,
        preset.max_clip_seconds,
    ) == grid


def test_new_project_default_preset_and_workflows_match_1_2() -> None:
    from mvdirector.setup import DEFAULT_NEW_PROJECT_VIDEO_PRESET

    assert DEFAULT_NEW_PROJECT_VIDEO_PRESET == "ltx"
    assert ProjectConfig().comfy.workflows == legacy.LEGACY_DEFAULT_WORKFLOWS


# --------------------------------------------------------------------------- legacy templates


@pytest.mark.parametrize("filename", sorted(legacy.LEGACY_TEMPLATE_FILES))
def test_legacy_templates_ship_and_load_with_translated_dialects(filename: str) -> None:
    path = TEMPLATES / "workflows" / filename
    assert path.is_file()
    bindings = WorkflowBindings.model_validate_json(path.read_text(encoding="utf-8"))
    meta = WorkflowTemplate(
        filename.removesuffix(".bindings.json"), bindings, graph={}
    ).effective_profile()
    assert meta.capabilities is not None
