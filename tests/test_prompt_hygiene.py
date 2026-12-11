# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for M1/M2 prompt hygiene, chirality, continuity, clean-slate retries, and setup presets."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector.config import (
    ComfyConfig,
    ProjectConfig,
    ReferenceConfig,
    SkinFixConfig,
    UpscaleConfig,
    VideoConfig,
    load_config,
)
from mvdirector.errors import ConfigError
from mvdirector.generation import reference
from mvdirector.models import (
    AssetKind,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts
from mvdirector.retry import RetryPolicy
from mvdirector.setup import VIDEO_PRESETS, SetupOptions, apply_setup_config


def _make_shot(
    shot_id: str = "s001",
    index: int = 0,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    setting: str = "Alley",
    still_prompt: str = "Medium close-up of Mara leaning into the doorway.",
    motion_prompt: str = "Mara shifts weight onto her back heel as camera pushes in slowly.",
    camera_angle: str = "",
    camera_side: str = "",
    allow_cuts: bool = False,
    lock_mouth: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=index * 3.0,
        end=(index + 1) * 3.0,
        num_frames=73,
        type=shot_type,
        framing=framing,
        setting=setting,
        wardrobe="coat" if shot_type.shows_singer else None,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        camera_angle=camera_angle,
        camera_side=camera_side,  # type: ignore[arg-type]
        allow_cuts=allow_cuts,
        lock_mouth=lock_mouth,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=index * 3.0,
            end=(index + 1) * 3.0,
            head_handle=0.0,
        ),
    )


def _make_manifest(
    *,
    style: str = "35mm live-action film photography, natural tungsten light",
    invariants: str = "",
    learned_rules: list[str] | None = None,
    palette_hex: list[str] | None = None,
    camera_bans: list[str] | None = None,
    lighting_bans: list[str] | None = None,
    shots: list[Shot] | None = None,
    characters: dict[str, Character] | None = None,
) -> Manifest:
    shot_list = shots or [_make_shot()]
    base_char = Character(
        name="Mara",
        appearance="Woman in her late twenties with dark cropped hair and matte skin.",
        invariants=invariants,
        wardrobe=[WardrobeState(id="coat", description="Charcoal wool coat over dark knit top.")],
    )
    return Manifest(
        title="Test",
        duration=12.0,
        fps=24,
        character=base_char,
        characters=characters or {},
        visual_bible=VisualBible(
            style=style,
            palette="slate blue, warm amber",
            lighting="soft practical streetlight",
            settings=[SetDesign(name="Alley", description="Wet brick alleyway with sodium lamps.")],
            learned_rules=learned_rules or [],
            palette_hex=palette_hex or [],
            camera_bans=camera_bans or [],
            lighting_bans=lighting_bans or [],
        ),
        shots=shot_list,
    )


# --------------------------------------------------------------------------- config & models


def test_config_defaults_and_validators() -> None:
    cfg = ProjectConfig()
    assert cfg.comfy.still_prompt_cue is None and cfg.comfy.motion_prompt_cue is None
    assert cfg.qc.skip_vision_on_hard_fail is True
    assert cfg.reference.layout == "row"
    assert cfg.reference.background == "white"  # backwards-compatible default
    assert cfg.reference.reuse_base_turnaround_for_states is False
    assert cfg.video.letterbox_aspect == "none"
    assert cfg.video.continue_context_seconds == 0.0
    assert isinstance(cfg.skin_fix, SkinFixConfig)
    assert cfg.skin_fix.enabled is False
    assert isinstance(cfg.upscale, UpscaleConfig)
    assert cfg.upscale.max_chunk_seconds is None

    assert ReferenceConfig(background="grey").background == "grey"
    assert ReferenceConfig(layout="headless_3panel").size() == (1536, 1024)
    assert ComfyConfig(still_prompt_cue="  Crisp detail.  ").still_prompt_cue == "Crisp detail."
    assert ComfyConfig(motion_prompt_cue="   ").motion_prompt_cue is None
    # Unknown prompt_profile values are still rejected.
    with pytest.raises(ValidationError):
        ComfyConfig.model_validate({"prompt_profile": "custom_family"})
    vid_cfg = VideoConfig(letterbox_aspect="2.39:1", continue_context_seconds=2.5)
    assert vid_cfg.letterbox_aspect == "2.39:1"
    assert vid_cfg.continue_context_seconds == 2.5
    assert UpscaleConfig(max_chunk_seconds=6.0).max_chunk_seconds == 6.0

    with pytest.raises(ValidationError):
        ComfyConfig(unknown_field="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        VideoConfig(continue_context_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        UpscaleConfig(max_chunk_seconds=1.0)
    with pytest.raises(ValidationError):
        UpscaleConfig(max_chunk_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SkinFixConfig(strength_by_framing={"invalid_framing": 0.5})
    with pytest.raises(ValidationError):
        SkinFixConfig(strength_by_framing={"close_up": 1.5})


def test_model_validators_palette_hex_rules_and_paths() -> None:
    bible = VisualBible(
        palette_hex=["#1a2B3c", "#1A2b3C", "#FF8800"],
        learned_rules=["  keep camera steady\n\t ", "keep camera steady"],
        camera_bans=["whip pan\x00"],
        lighting_bans=["neon magenta wash"],
    )
    assert bible.palette_hex == ["#1a2B3c", "#FF8800"]
    assert bible.learned_rules == ["keep camera steady"]
    assert bible.camera_bans == ["whip pan"]
    assert bible.lighting_bans == ["neon magenta wash"]

    for bad_hex in ("#FFF", "112233", "#GGGGGG", "#11223344", "#112233\n"):
        with pytest.raises(ValidationError):
            VisualBible(palette_hex=[bad_hex])

    # Safe relative paths allowed; traversal & absolute paths rejected
    shot = _make_shot()
    shot_ok = shot.model_copy(update={"driving_video": "inputs/driving/walk.mp4"})
    assert shot_ok.driving_video == "inputs/driving/walk.mp4"
    plate_ok = SetDesign(name="Studio", spot_path="assets/plates/studio_spot.png")
    assert plate_ok.spot_path == "assets/plates/studio_spot.png"

    for bad_path in ("../escape.mp4", "/etc/passwd", "a/../../b.mp4", "bad\x00path.mp4"):
        with pytest.raises(ValidationError):
            Shot.model_validate({**shot.model_dump(), "driving_video": bad_path})
        with pytest.raises(ValidationError):
            SetDesign(name="Studio", spot_path=bad_path)

    with pytest.raises(ValidationError):
        Shot.model_validate({**shot.model_dump(), "motion_speed": True})


# --------------------------------------------------------------------------- prompt hygiene


def test_plastic_skin_sanitization_respects_style_and_preserves_lighting_words() -> None:
    assert prompts.is_realistic_style("") is True
    assert prompts.is_realistic_style("35mm live-action film") is True
    assert prompts.is_realistic_style("cel-shaded anime") is False
    assert prompts.is_realistic_style("stylized 3D render") is False
    assert prompts.is_realistic_style("cyberpunk neon synthwave") is False

    text = (
        "Close-up of Mara with glass-skin, dewy complexion, cheekbone highlighter, "
        "and flawless airbrushed finish under warm rooftop glow and shimmering puddles."
    )
    realistic_out = prompts.sanitize_plastic_skin_words(text, style="35mm live-action film")
    assert "glass-skin" not in realistic_out.lower()
    assert "dewy" not in realistic_out.lower()
    assert "highlighter" not in realistic_out.lower()
    assert "airbrushed" not in realistic_out.lower()
    assert "flawless" not in realistic_out.lower()
    assert "matte" in realistic_out.lower()
    # Non-skin environmental light words remain untouched
    assert "warm rooftop glow" in realistic_out
    assert "shimmering puddles" in realistic_out

    # Non-realistic styles are never mangled
    anime_out = prompts.sanitize_plastic_skin_words(text, style="2D anime illustration")
    assert anime_out == text


@pytest.mark.parametrize(
    "style",
    [
        "1990s plastic dollhouse pop, bright primary colors",
        "plastic-doll aesthetic with pastel sets",
        "porcelain-doll look under studio ring light",
        "vinyl-toy world with saturated color blocking",
        "fashion-doll pop fantasy",
        "mannequin pop fantasy",
        "hyper-glossy eurodance visual",
        "camp-pop visual fantasy",
    ],
)
def test_intentional_plastic_doll_and_gloss_styles_bypass_skin_scrubber(style: str) -> None:
    assert prompts.is_realistic_style(style) is False
    raw = (
        "Close-up portrait with smooth plastic skin, porcelain complexion, glossy finish, "
        "and bright cheekbone highlighter."
    )
    assert prompts.sanitize_plastic_skin_words(raw, style=style) == raw


@pytest.mark.parametrize(
    "style",
    [
        "35mm live-action cinema with plastic chairs in a diner",
        "gritty 16mm documentary with vinyl records on a wooden shelf",
        "naturalistic drama with a porcelain teacup on an oak table",
        "35mm editorial street fashion look in natural daylight",
        "raw indie cinema with vintage fashion style",
    ],
)
def test_realistic_styles_with_everyday_props_still_scrub_plastic_skin(style: str) -> None:
    assert prompts.is_realistic_style(style) is True
    raw = "Close-up with plastic skin and glass-skin sheen."
    cleaned = prompts.sanitize_plastic_skin_words(raw, style=style)
    assert "plastic skin" not in cleaned.lower()
    assert "glass-skin" not in cleaned.lower()


def test_bible_system_exempts_intentional_gloss_and_plastic_doll_aesthetics() -> None:
    bible_norm = " ".join(prompts.BIBLE_SYSTEM.split()).lower()
    assert "unless the style brief intentionally requests a glossy, plastic-doll" in bible_norm


def test_non_realistic_style_regex_resists_redos_on_pathological_input() -> None:
    import time

    pathological = ("plastic-" * 50 + "vinyl " * 50 + "fashion-" * 50 + "x" * 100 + " ") * 40
    assert len(pathological) > 20_000
    t0 = time.perf_counter()
    assert prompts.is_realistic_style(pathological) is True
    assert time.perf_counter() - t0 < 0.25


def test_strip_camera_brand_jargon_removes_hardware_names_cleanly() -> None:
    raw = (
        "Close-up portrait shot on ARRI Alexa Mini LF with Cooke Anamorphic lenses, "
        "lit by Aputure 600d and Profoto B10 strobes, captured with a RED V-Raptor XL "
        "and Sony Venice 2, Panavision C-Series, Zeiss Supreme Primes, shallow depth of field."
    )
    cleaned = prompts.strip_camera_brand_jargon(raw)
    for forbidden in (
        "ARRI",
        "Alexa",
        "Cooke",
        "Aputure",
        "Profoto",
        "V-Raptor",
        "Sony Venice",
        "Panavision",
        "Zeiss",
    ):
        assert forbidden.lower() not in cleaned.lower()
    assert "shallow depth of field." in cleaned
    assert "with." not in cleaned
    assert ", ," not in cleaned


def test_compose_prompts_inject_rules_and_bans_never_palette_hex_and_apply_hygiene() -> None:
    shot = _make_shot(
        still_prompt=(
            "Medium close-up shot on ARRI Alexa Mini LF with glass-skin finish in the wet alley."
        ),
        motion_prompt="Shot on Sony Venice 2, Mara tilts her chin toward warm sodium light.",
    )
    manifest = _make_manifest(
        learned_rules=["Keep hands relaxed near coat lapels"],
        palette_hex=["#1A2B3C", "#FFAA00"],
        camera_bans=["whip pan", "360 orbit"],
        lighting_bans=["magenta club strobe"],
        shots=[shot],
    )
    still = prompts.compose_still_prompt(manifest, shot)
    motion = prompts.compose_motion_prompt(manifest, shot)

    for composed in (still, motion):
        assert "Keep hands relaxed near coat lapels" in composed
        assert "whip pan" in composed
        assert "magenta club strobe" in composed
        assert "#1A2B3C" not in composed
        assert "#FFAA00" not in composed
        assert "ARRI" not in composed
        assert "Sony Venice" not in composed
    assert "glass-skin" not in still.lower()
    assert "matte natural skin" in still.lower()


def test_chirality_aware_pinned_motion_clauses() -> None:
    asym_shot = _make_shot(framing=Framing.MEDIUM_CLOSE)
    asym_manifest = _make_manifest(
        invariants="scar above left eyebrow, silver hoop earrings",
        shots=[asym_shot],
    )
    asym_motion = prompts.compose_motion_prompt(asym_manifest, asym_shot)
    assert "Always: scar above left eyebrow, silver hoop earrings." in asym_motion
    assert "Preserve exact left/right placement: scar above left eyebrow." in asym_motion
    assert (
        "Preserve exact left/right placement: scar above left eyebrow, silver hoop"
        not in asym_motion
    )

    sym_shot = _make_shot(framing=Framing.MEDIUM_CLOSE)
    sym_manifest = _make_manifest(invariants="silver hoop earrings", shots=[sym_shot])
    sym_motion = prompts.compose_motion_prompt(sym_manifest, sym_shot)
    assert "Always: silver hoop earrings." in sym_motion
    assert "Preserve exact left/right placement:" not in sym_motion


def test_montage_synopsis_header_lock_mouth_and_prompt_cues() -> None:
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        allow_cuts=True,
        lock_mouth=True,
        motion_prompt="0-1.5s: Low angle turn. 1.5-3.0s: Overhead pullback.",
    )
    manifest = _make_manifest(shots=[shot])
    montage_motion = prompts.compose_motion_prompt(manifest, shot)
    expected_prefix = "Synopsis: multi-angle montage sequence in Alley featuring Mara;"
    assert montage_motion.startswith(expected_prefix)
    assert "Keep the subject's mouth relaxed and closed throughout." in montage_motion

    grid_motion = prompts.draft_grid_motion_prompt(manifest, [shot], total_duration=3.0)
    assert grid_motion.startswith(expected_prefix)
    assert "[Shot 1] At 00:00.000" in grid_motion

    # Prompt cues: no cue is a clean no-op; a configured cue is appended once.
    still_plain = prompts.compose_still_prompt(manifest, shot)
    still_cued = prompts.compose_still_prompt(
        manifest, shot, prompt_cue="Natural optical depth throughout."
    )
    motion_cued = prompts.compose_motion_prompt(
        manifest, shot, prompt_cue="Single continuous camera trajectory."
    )
    assert still_cued != still_plain
    assert still_cued.endswith("Natural optical depth throughout.")
    assert still_cued.count("Natural optical depth throughout.") == 1
    assert motion_cued.endswith("Single continuous camera trajectory.")

    # LIPSYNC shots do NOT get lock_mouth override
    lipsync_shot = _make_shot(shot_type=ShotType.LIPSYNC, lock_mouth=True)
    lipsync_manifest = _make_manifest(shots=[lipsync_shot])
    lipsync_motion = prompts.compose_motion_prompt(lipsync_manifest, lipsync_shot)
    assert "Keep the subject's mouth relaxed and closed" not in lipsync_motion


def test_gray_18_percent_background_and_headless_3panel_layout() -> None:
    manifest = _make_manifest()
    white_sheet = prompts.sheet_prompt(manifest, "row")
    gray_sheet = prompts.sheet_prompt(manifest, "headless_3panel", background="grey")
    assert "Pure white seamless studio background" in white_sheet
    assert "18% mid-gray" in gray_sheet
    assert "neck down" in gray_sheet.lower()
    assert "No face appears in any panel." in gray_sheet

    seed_3p = prompts.seed_sheet_prompt(manifest, "headless_3panel", background="grey")
    assert "3-panel" in seed_3p
    assert "18% mid-gray" in seed_3p

    ref_vid = prompts.reference_video_prompt(manifest, layout="headless_3panel", background="grey")
    assert "18% mid-gray" in ref_vid
    assert "three neck-down full-body panels" in ref_vid

    # split_sheet crops headless_3panel into ('front', 'side', 'back')
    img = Image.new("RGB", (1536, 1024), (128, 128, 128))
    panels = reference.split_sheet(img, "headless_3panel", 0.01)
    assert tuple(panels.keys()) == ("front", "side", "back")
    for panel in panels.values():
        assert panel.width > 480 and panel.height > 980
    with pytest.raises(ConfigError, match="Expected 3 panel names"):
        reference.split_sheet(img, "headless_3panel", 0.01, panel_names=("a", "b", "c", "d"))


def test_system_prompts_document_m1_m2_craft_rules() -> None:
    bible_norm = " ".join(prompts.BIBLE_SYSTEM.split()).lower()
    shots_norm = " ".join(prompts.SHOTS_SYSTEM.split()).lower()
    plate_norm = " ".join(prompts.PLATE_CAMERA_LIMITATIONS.split()).lower()
    clean_slate_norm = " ".join(prompts.REWRITE_CLEAN_SLATE_SYSTEM.split()).lower()

    assert "matte natural skin" in bible_norm
    assert "arri" in bible_norm and "optical behavior" in bible_norm
    assert "frozen mid-air rain or snow streaks" in bible_norm

    assert "30-degree" in shots_norm
    assert "matte natural skin" in shots_norm
    assert "frozen mid-air rain" in shots_norm
    assert "top-loaded single-fact-per-slot" in shots_norm
    assert "frame 1 already in-motion" in shots_norm
    assert "concrete physical micro-actions" in shots_norm
    assert "double quotes" in shots_norm

    assert "frozen mid-air rain or snow streaks" in plate_norm
    assert "clean slate" in clean_slate_norm and "affirmative" in clean_slate_norm


# --------------------------------------------------------------------------- planner & retry


def test_check_consecutive_camera_repetition_flags_30_degree_violations() -> None:
    s1 = _make_shot(
        "s001", 0, framing=Framing.CLOSE_UP, camera_angle="eye-level", camera_side="center"
    )
    s2 = _make_shot(
        "s002", 1, framing=Framing.MEDIUM_CLOSE, camera_angle="eye-level", camera_side="center"
    )
    s3 = _make_shot(
        "s003", 2, framing=Framing.MEDIUM, camera_angle="low three-quarter", camera_side="left"
    )
    s4 = _make_shot(
        "s004", 3, framing=Framing.CLOSE_UP, camera_angle="high oblique", camera_side="right"
    )

    warnings = planner.check_consecutive_camera_repetition([s1, s2, s3, s4])
    assert len(warnings) == 1
    assert "s001 -> s002" in warnings[0] and "30°" in warnings[0]
    assert planner.check_consecutive_camera_repetition([s1, s3, s4]) == []

    # Same setting + same framing with empty angle descriptors also flagged
    u1 = _make_shot("s010", 0, framing=Framing.CLOSE_UP)
    u2 = _make_shot("s011", 1, framing=Framing.CLOSE_UP)
    untagged = planner.check_consecutive_camera_repetition([u1, u2])
    assert len(untagged) == 1 and "repeat framing=close_up" in untagged[0]


def test_planner_batch_context_includes_continuity_camera_motion_and_bans() -> None:
    captured: list[str] = []

    class _CapturingLLM:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system
            captured.append(content[0]["text"])
            return schema(
                shots=[
                    {
                        "id": "s002",
                        "type": "performance",
                        "framing": "medium",
                        "setting": "Alley",
                        "still_prompt": "Medium shot of Mara walking left.",
                        "motion_prompt": "Mara turns toward the doorway.",
                        "camera_angle": "low three-quarter",
                        "camera_side": "left",
                    }
                ]
            )

    prev_shot = _make_shot(
        "s001",
        0,
        camera_angle="eye-level",
        camera_side="center",
        motion_prompt="Slow steady push-in as Mara exhales in cold alley air.",
    )
    next_shot = _make_shot("s002", 1, shot_type=ShotType.PERFORMANCE)
    manifest = _make_manifest(
        learned_rules=["Keep lens clear of foreground railings"],
        camera_bans=["whip pan"],
        lighting_bans=["purple neon cast"],
        shots=[prev_shot, next_shot],
    )
    out = planner._ask_for_batch(
        manifest,
        [next_shot],
        offset=1,
        current_wardrobe="coat",
        cast_wardrobes=None,
        llm=_CapturingLLM(),  # type: ignore[arg-type]
    )
    assert out["s002"].camera_angle == "low three-quarter"
    assert out["s002"].camera_side == "left"
    prompt_text = captured[0]
    assert "LEARNED PRODUCTION RULES:" in prompt_text
    assert "BANNED CAMERA CHOICES" in prompt_text and "whip pan" in prompt_text
    assert "BANNED LIGHTING CHOICES" in prompt_text and "purple neon cast" in prompt_text
    assert "camera_angle='eye-level'" in prompt_text
    assert "camera_side=center" in prompt_text
    assert "motion='Slow steady push-in as Mara exhales in cold alley air.'" in prompt_text


def test_retry_clean_slate_on_second_rewrite_and_non_llm_dedup() -> None:
    calls: list[tuple[str, str]] = []

    class _RecordingLLM:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            calls.append((system, content[0]["text"]))
            return schema(prompt="Affirmative rewritten shot prompt.")

    cfg = ProjectConfig()
    cfg.retry.strategies = [RetryStrategy.REWRITE_PROMPT, RetryStrategy.REWRITE_PROMPT]
    policy = RetryPolicy(cfg.retry, cfg.seed, llm=_RecordingLLM())  # type: ignore[arg-type]
    shot = _make_shot(still_prompt="Original base still prompt.")

    def _fail_attempt(number: int, strategy: RetryStrategy, hint: str) -> Attempt:
        return Attempt(
            number=number,
            strategy=strategy,
            seed=number,
            prompt="p",
            path=f"a{number}.png",
            qc=QCReport(
                passed=False,
                score=0.2,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        detail="framing mismatch",
                        fix_hint=hint,
                    )
                ],
            ),
        )

    # First rewrite: uses REWRITE_SYSTEM and current override/base
    shot.still.attempts.append(_fail_attempt(1, RetryStrategy.INITIAL, "Hold eye-level framing."))
    shot.still.prompt_override = "Patched v1 prompt."
    plan1 = policy.prepare(shot, AssetKind.STILL, can_repair=False)
    assert plan1.strategy is RetryStrategy.REWRITE_PROMPT
    assert calls[0][0] == prompts.REWRITE_SYSTEM
    assert "CURRENT PROMPT:\nPatched v1 prompt." in calls[0][1]

    # Second rewrite (prior_rewrites >= 1): resets to original base with REWRITE_CLEAN_SLATE_SYSTEM
    shot.still.attempts.append(
        _fail_attempt(2, RetryStrategy.REWRITE_PROMPT, "Keep shoulders open.")
    )
    shot.still.prompt_override = "Patched v1 with stacked no-hands no-blur."
    plan2 = policy.prepare(shot, AssetKind.STILL, can_repair=False)
    assert plan2.strategy is RetryStrategy.REWRITE_PROMPT
    assert calls[1][0] == prompts.REWRITE_CLEAN_SLATE_SYSTEM
    assert "ORIGINAL PROMPT:\nOriginal base still prompt." in calls[1][1]
    assert "Patched v1 with stacked" not in calls[1][1]

    # Non-LLM fallback resets to base on retry 2+ and deduplicates case-insensitively
    no_llm_policy = RetryPolicy(cfg.retry, cfg.seed, llm=None)
    shot2 = _make_shot(motion_prompt="Slow steady push-in.")
    shot2.video.attempts.append(
        _fail_attempt(1, RetryStrategy.REWRITE_PROMPT, "Keep face frontal.")
    )
    shot2.video.prompt_override = "Slow steady push-in. Old stacked hint."
    shot2.video.director_note = "keep face frontal"
    no_llm_policy.prepare(shot2, AssetKind.VIDEO)
    assert shot2.video.prompt_override == "Slow steady push-in. keep face frontal"
    assert "Old stacked hint." not in shot2.video.prompt_override


# --------------------------------------------------------------------------- setup & template


def test_grid_preset_and_project_yaml_template_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.delenv("MVD_LLM_URL", raising=False)
    template_res = resources.files("mvdirector") / "templates" / "project.yaml"
    template_text = template_res.read_text(encoding="utf-8")
    assert "prompt_profile: generic" in template_text
    assert "lipsync_widest_framing: medium_close" in template_text
    assert "background: white" in template_text
    assert "18% mid-gray" in template_text

    # Grid presets only set the frame/size grid and clip length.
    assert set(VIDEO_PRESETS) == {"8n+1", "4n+1", "exact", "custom"}

    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    yaml_path = proj_dir / "project.yaml"
    yaml_path.write_text(template_text, encoding="utf-8")
    apply_setup_config(proj_dir, SetupOptions(video_preset="8n+1"))
    loaded = load_config(yaml_path)
    assert (loaded.video.frame_multiple, loaded.video.frame_offset) == (8, 1)
    assert loaded.video.size_multiple == 64
    assert loaded.comfy.still_prompt_cue is None
    assert loaded.planning.lipsync_widest_framing is Framing.MEDIUM_CLOSE
    assert loaded.reference.background == "white"


def test_planning_config_learned_rules_merge_into_prompts_and_planner() -> None:
    from mvdirector.config import PlanningConfig

    cfg = ProjectConfig()
    assert cfg.planning.learned_rules == []

    planning_cfg = PlanningConfig(
        learned_rules=[
            "  Keep hands\tsteady\n ",
            "keep hands steady",
            "Avoid red lens flares",
            "   ",
        ]
    )
    assert planning_cfg.learned_rules == ["Keep hands steady", "Avoid red lens flares"]

    with pytest.raises(ValidationError):
        PlanningConfig(learned_rules="not a list")  # type: ignore[arg-type]

    shot = _make_shot()
    manifest = _make_manifest(
        learned_rules=["Keep hands steady", "Hold warm tungsten balance"],
        shots=[shot],
    )
    original_bible_rules = list(manifest.visual_bible.learned_rules)

    merged = prompts.merged_learned_rules(
        manifest,
        ["hold warm tungsten balance", "  Keep collar\x07closed  ", "Avoid red lens flares"],
    )
    assert merged == [
        "Keep hands steady",
        "Hold warm tungsten balance",
        "Keep collar closed",
        "Avoid red lens flares",
    ]
    assert manifest.visual_bible.learned_rules == original_bible_rules

    still = prompts.compose_still_prompt(
        manifest, shot, extra_learned_rules=planning_cfg.learned_rules
    )
    motion = prompts.compose_motion_prompt(
        manifest, shot, extra_learned_rules=planning_cfg.learned_rules
    )
    grid_motion = prompts.draft_grid_motion_prompt(
        manifest, [shot], 3.0, extra_learned_rules=planning_cfg.learned_rules
    )
    for text in (still, motion, grid_motion):
        assert "Hold warm tungsten balance" in text
        assert "Avoid red lens flares" in text
        assert text.lower().count("keep hands steady") == 1
    assert manifest.visual_bible.learned_rules == original_bible_rules

    # Planner _ask_for_batch merges extra_learned_rules without mutating visual_bible.learned_rules.
    captured_prompts: list[str] = []

    class _RecordingLLM:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system
            captured_prompts.append(
                "\n".join(b["text"] for b in content if b.get("type") == "text")
            )
            return schema(shots=[])

    planner._ask_for_batch(
        manifest,
        [shot],
        0,
        "coat",
        None,
        _RecordingLLM(),  # type: ignore[arg-type]
        extra_learned_rules=planning_cfg.learned_rules,
    )
    assert len(captured_prompts) == 1
    assert "LEARNED PRODUCTION RULES:" in captured_prompts[0]
    assert "- Hold warm tungsten balance" in captured_prompts[0]
    assert "- Avoid red lens flares" in captured_prompts[0]
    assert captured_prompts[0].lower().count("keep hands steady") == 1
    assert manifest.visual_bible.learned_rules == original_bible_rules


def test_sanitize_plastic_skin_strips_negated_clauses_without_inverting() -> None:
    text = (
        "Dry matte skin with visible pores: no airbrushing, no dewy or glass-skin sheen, "
        "no highlighter. Warm amber lamp glow on cheek."
    )
    out = prompts.sanitize_plastic_skin_words(text, style="35mm live-action film")
    assert "no matte" not in out.lower()
    assert "highlighter" not in out.lower()
    assert "glass-skin" not in out.lower()
    assert "lamp glow" in out.lower()
    assert ".." not in out


def test_unicode_bidi_cf_and_cc_sanitization_and_palette_hex_none() -> None:
    from mvdirector.models import sanitize_prompt_text
    from mvdirector.review.policy import sanitize_learned_rule

    dirty = "Keep\u200b \u202ehands\u202c steady\ufeff\x07\n\x85now\u2066!"
    assert sanitize_prompt_text(dirty) == "Keep hands steady now!"
    assert sanitize_learned_rule(dirty) == "Keep hands steady now!"
    assert sanitize_learned_rule("\u200b\u202e\u200f \n\t") is None

    bible = VisualBible.model_validate(
        {
            "palette_hex": None,
            "learned_rules": None,
            "camera_bans": None,
            "lighting_bans": None,
        }
    )
    assert bible.palette_hex == []
    assert bible.learned_rules == []


def test_inject_multicut_timestamps_strictly_monotonic_on_short_durations() -> None:
    import re

    subs = ["Wide establishing shot.", "Close on hands.", "Insert on eyes.", "Cut back wide."]
    for beats in (None, [0.05, 0.14, 0.19]):
        out = prompts.inject_multicut_timestamps(subs, shot_duration=0.2, beat_offsets=beats)
        stamps = [float(s) for s in re.findall(r"At 00:(\d+\.\d+)", out)]
        assert len(stamps) == 4
        assert stamps[0] == 0.0
        assert all(a < b for a, b in zip(stamps, stamps[1:])), f"Non-monotonic: {stamps}"


def test_headless_3panel_direct_seed_and_profile_side_panel_resolution(
    project, analysis, tmp_path: Path, sample_png: bytes
) -> None:
    from mvdirector import api
    from mvdirector.comfy.client import ComfyClient
    from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
    from mvdirector.planning.planner import build_manifest
    from tests.conftest import FakeComfy, offline_gates

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.characters = {
        "lead": Character(name="Lead", appearance="Dark coat."),
        "co": Character(name="Co", appearance="Red scarf."),
    }
    manifest.character = manifest.characters["lead"]
    project.save_manifest(manifest)

    photos: list[Path] = []
    for idx in range(3):
        p = tmp_path / f"p_{idx}.png"
        Image.new("RGB", (120, 240), (40 + idx * 60, 100, 160)).save(p)
        photos.append(p)

    # Default angles for headless_3panel -> ("front", "side", "back"), (3, 1) sheet at (1536, 1024).
    res_lead = api.seed_reference_from_photos(
        project.root, photos, character="lead", mode="direct", layout="headless_3panel"
    )
    assert res_lead.layout == "headless_3panel"
    assert set(res_lead.panels) == {"front", "side", "back"}
    assert res_lead.sheet is not None and res_lead.sheet.is_file()
    with Image.open(res_lead.sheet) as sheet_img:
        assert sheet_img.size == ReferenceConfig(layout="headless_3panel").size()

    # Explicit "side" angle is accepted by normalize_seed_angles.
    res_co = api.seed_reference_from_photos(
        project.root,
        photos,
        angles=["front", "side", "back"],
        character="co",
        mode="direct",
        layout="headless_3panel",
    )
    assert set(res_co.panels) == {"front", "side", "back"}

    # Profile shot resolves base_side.png for BOTH primary and secondary cast.
    reloaded = project.load_manifest()
    shot = reloaded.shots[0]
    shot.type = ShotType.PERFORMANCE
    shot.characters = ["lead", "co"]
    shot.camera_angle = "side profile"
    shot.still_prompt = "Side profile two-shot walking down the hall."

    from mvdirector.comfy.workflow import Binding

    templates = load_templates(project, ["still", "t2i", "lipsync", "i2v"])
    still_tpl = templates["still"]
    # Give reference_image_2 a distinct target node so _has_distinct_ref_target accepts it.
    still_tpl.bindings.inputs["reference_image_2"] = [Binding(node="99", field="image")]

    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        reloaded,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        offline_gates(project.config),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(5),
    )
    refs = runner._collect_reference_paths(
        shot, still_tpl, plate=None, require_primary_reference=True
    )
    by_param = {param: path for param, _role, path in refs}
    assert by_param["reference_image"] == res_lead.panels["side"]
    assert by_param["reference_image_2"] == res_co.panels["side"]


@pytest.mark.parametrize(
    "text",
    [
        (
            "High oblique wide architectural view of a marble courtyard, "
            "solitary tiny figure centered."
        ),
        "Elevated wide-angle architectural shot of a desert canyon at dusk.",
        "Sweeping panoramic view across an empty neon train station platform.",
        "Extreme long shot of a lone drummer on a windswept pier.",
        "Low-angle wide shot of a glass atrium under storm clouds.",
    ],
)
def test_wide_framing_prompt_matches_oblique_and_panoramic_cues(text: str) -> None:
    assert prompts.is_wide_framing_prompt(text)
    assert prompts.is_explicit_wide_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "Wide-eyed close-up of the vocalist staring into the camera.",
        "Wide smile as the pianist plays a jazz chord, tight portrait.",
        "Close-up of the guitarist standing before a wide arched doorway.",
        "Medium shot across a wide wooden stage under warm tungsten lights.",
        "Wide-angle 24mm lens, medium shot of the drummer behind the kit.",
    ],
)
def test_wide_framing_prompt_rejects_non_wide_primary_specs(text: str) -> None:
    assert not prompts.is_wide_framing_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "High oblique wide view of a grand stone plaza, one solitary tiny full-body figure.",
        (
            "Wide shot of an empty lecture hall, distant seated student resting "
            "at a far back-row desk."
        ),
        "Wide architectural shot of a cathedral, lone singer small in the far background.",
        "Extreme wide shot of a rocky ridge, the musician dwarfed by the towering cliffs.",
        "Wide shot with an empty foreground and a distant kneeling figure near the horizon.",
    ],
)
def test_distant_subject_prompt_matches_distant_and_small_figures(text: str) -> None:
    assert prompts.is_distant_subject_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "Wide shot of the vocalist standing in the near foreground, distant city lights behind.",
        "Wide shot of the vocalist playing guitar in the foreground, tiny distant figure behind.",
        "Wide shot of the band performing in the foreground, tiny sparks in the far distance.",
        "Wide shot of the guitarist center stage, distant mountain peaks under dusk clouds.",
        "Close-up of the singer framed in the foreground, blurred figures in the background.",
    ],
)
def test_distant_subject_prompt_rejects_foreground_subjects_and_scenery(text: str) -> None:
    assert not prompts.is_distant_subject_prompt(text)


def test_compose_still_and_planner_reconcile_oblique_wide_prompts() -> None:
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "High oblique wide architectural view of a limestone hall, "
            "one solitary tiny full-body figure standing at the center."
        ),
    )
    manifest = _make_manifest(shots=[shot])
    composed = prompts.compose_still_prompt(manifest, shot)
    assert prompts.CLOSE_UP_SIZE_ANCHOR not in composed
    assert "tight head-and-shoulders close-up" not in composed
    assert "True wide environmental framing" in composed
    assert "(tight close-up; soft-focus background only)" not in composed

    creative = planner.ShotCreative(
        id=shot.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting=shot.setting,
        still_prompt=shot.still_prompt,
        motion_prompt="Slow crane drift overhead.",
    )
    planner._apply_creative(shot, creative, manifest.visual_bible, lipsync_widest=Framing.MEDIUM)
    assert shot.framing is Framing.WIDE


@pytest.mark.parametrize(
    "performer_rule",
    [
        "Support expressive hip-hop delivery with natural rhythmic upper-body posture",
        "Preserve clear full-body rhythm and synchronized group formations on dance breaks",
        "Keep the lead performer visually legible in the foreground",
        "Keep the singer's mouth clearly visible and match lip-sync movement cleanly",
        "Keep the energized crowd behind the DJ booth with synchronized dancing",
        "Frame the ballad vocalist with expressive facial emotion and relaxed posture",
        "Keep the drummer and guitarist balanced in performance framing",
    ],
)
def test_broll_filters_performer_learned_rules_while_keeping_scene_rules(
    performer_rule: str,
) -> None:
    scene_rule = "Hold warm tungsten balance and subtle 35mm film grain"
    broll = _make_shot(
        shot_id="s001",
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_prompt="Wide shot of an empty subway platform with puddles reflecting neon light.",
        motion_prompt="Slow glide down the empty subway platform.",
    )
    perf = _make_shot(
        shot_id="s002",
        index=1,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Medium shot of the performer under tungsten stage lights.",
        motion_prompt="Performer sways gently with the beat.",
    )
    manifest = _make_manifest(
        learned_rules=[performer_rule, scene_rule],
        shots=[broll, perf],
    )

    broll_still = prompts.compose_still_prompt(manifest, broll)
    broll_motion = prompts.compose_motion_prompt(manifest, broll)
    broll_montage = prompts.draft_grid_motion_prompt(manifest, [broll], 3.0)
    for text in (broll_still, broll_motion, broll_montage):
        assert performer_rule not in text
        assert scene_rule in text

    perf_still = prompts.compose_still_prompt(manifest, perf)
    perf_motion = prompts.compose_motion_prompt(manifest, perf)
    mixed_montage = prompts.draft_grid_motion_prompt(manifest, [broll, perf], 6.0)
    for text in (perf_still, perf_motion, mixed_montage):
        assert performer_rule in text
        assert scene_rule in text


@pytest.mark.parametrize(
    ("framing", "still_prompt", "motion_prompt", "expected_label"),
    [
        (
            Framing.MEDIUM_CLOSE,
            "Empty wet street under amber streetlights.",
            "High-level wide view drifting down the empty wet street, rain falling.",
            "wide",
        ),
        (
            Framing.MEDIUM_CLOSE,
            "High-level wide view down an empty rain-slicked avenue.",
            "Rain streaks across the asphalt while puddles shimmer.",
            "wide",
        ),
        (
            Framing.MEDIUM_CLOSE,
            "Wide shot of an auditorium, distant seated figure at a far back-row desk.",
            "Subtle ambient camera drift across the quiet room.",
            "wide",
        ),
        (
            Framing.CLOSE_UP,
            "Wide shot of an empty workshop.",
            "Slow push-in to a tight close-up on a brass clockwork gear.",
            "close-up",
        ),
        (
            Framing.CLOSE_UP,
            "Wide smile as the pianist plays a jazz chord, tight portrait.",
            "Camera holds steady as fingers move across the keys.",
            "close-up",
        ),
        (
            Framing.CLOSE_UP,
            "Close-up of the guitarist watching a tiny distant figure on the ridge.",
            "Slow breath and subtle gaze shift.",
            "close-up",
        ),
    ],
)
def test_compose_motion_prompt_reconciles_wide_and_preserves_tight_closeups(
    framing: Framing,
    still_prompt: str,
    motion_prompt: str,
    expected_label: str,
) -> None:
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=framing,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )
    manifest = _make_manifest(shots=[shot])
    composed = prompts.compose_motion_prompt(manifest, shot)
    assert f"Maintain {expected_label} framing throughout." in composed


def test_wardrobe_literalization_guard_strips_bedding_furniture_and_staging() -> None:
    # 1. Bible planning prompt explicitly forbids furniture/bedding/staging in wardrobe[].
    assert "wearable garments, headwear, footwear" in prompts.BIBLE_SYSTEM
    assert "NEVER include beds" in prompts.BIBLE_SYSTEM

    # 2. Bedding, furniture, and lying/sitting staging clauses are stripped cleanly.
    raw = (
        "Oversized flannel shirt, wool socks, lying in bed under heavy patchwork quilts beside a "
        "wooden nightstand."
    )
    cleaned = prompts.sanitize_wardrobe_description(raw)
    assert "Oversized flannel shirt" in cleaned
    assert "wool socks" in cleaned
    assert "patchwork quilts" not in cleaned.casefold()
    assert "nightstand" not in cleaned.casefold()
    assert "lying in bed" not in cleaned.casefold()

    wrapped = "Charcoal turtleneck and tailored trousers, wrapped in a heavy blanket on a sofa."
    cleaned_wrapped = prompts.sanitize_wardrobe_description(wrapped)
    assert "Charcoal turtleneck" in cleaned_wrapped
    assert "tailored trousers" in cleaned_wrapped
    assert "blanket" not in cleaned_wrapped.casefold()
    assert "sofa" not in cleaned_wrapped.casefold()

    # 3. Genuine wearable quilted garments must NOT be mangled!
    wearable = "Olive quilted vest over a cream knit sweater, denim jeans, and suede boots."
    assert prompts.sanitize_wardrobe_description(wearable) == wearable

    # 4. Planner _write_bible & turnaround state sheet prompt enforce sanitized wardrobe.
    class _StubBibleLLM:
        def complete_json(self, *, system: str, content: Any, schema: type[Any]) -> Any:
            del system, content
            return schema.model_validate(
                {
                    "characters": [
                        {
                            "id": "lead",
                            "name": "The Vocalist",
                            "role": "singer",
                            "appearance": "Woman in her late 20s with wavy auburn hair.",
                            "wardrobe": [
                                {
                                    "id": "sleep",
                                    "description": (
                                        "Cotton pajamas under a down duvet on an iron bedframe."
                                    ),
                                }
                            ],
                        }
                    ],
                    "style": "35mm film",
                    "palette": "Warm amber",
                    "lighting": "Soft tungsten",
                    "negative_prompt": "blurry, watermark",
                    "settings": [{"name": "Bedroom", "sections": ["verse"], "description": "Room"}],
                }
            )

    bible_manifest = _make_manifest()
    planner._write_bible(bible_manifest, "verse 1", "indie folk", _StubBibleLLM())  # type: ignore[arg-type]
    char = bible_manifest.character
    assert len(char.wardrobe) == 1
    assert "Cotton pajamas" in char.wardrobe[0].description
    assert "duvet" not in char.wardrobe[0].description.casefold()
    assert "bedframe" not in char.wardrobe[0].description.casefold()

    sheet_prompt = prompts.state_sheet_prompt(bible_manifest, "sleep", "row")
    assert "Cotton pajamas" in sheet_prompt
    assert "duvet" not in sheet_prompt.casefold()


def test_sanitize_wardrobe_description_hygiene_and_non_regression() -> None:
    import time

    # Strips NUL/control/bidi format chars and furniture clauses without harming wearables.
    dirty = (
        "Charcoal coat\x00\u202e, tucked under a heavy patchwork quilt in an unmade bed, wool scarf"
    )
    cleaned = prompts.sanitize_wardrobe_description(dirty)
    assert "\x00" not in cleaned and "\u202e" not in cleaned
    assert "Charcoal coat" in cleaned and "wool scarf" in cleaned
    assert "quilt" not in cleaned.casefold() and "bed" not in cleaned.casefold()

    # Negative boundary: legitimate clothing words containing similar stems are preserved intact.
    assert prompts.sanitize_wardrobe_description("quilted jacket") == "quilted jacket"
    assert prompts.sanitize_wardrobe_description("slip-on boots") == "slip-on boots"
    assert (
        prompts.sanitize_wardrobe_description("silk blouse layered under a wool trench coat")
        == "silk blouse layered under a wool trench coat"
    )

    # Adversarial large input runs in linear time (no ReDoS).
    t0 = time.perf_counter()
    huge = "wearing " + ("heavy patchwork wool cotton silk " * 500) + ", sitting on a wooden bench"
    prompts.sanitize_wardrobe_description(huge)
    assert time.perf_counter() - t0 < 0.25

    # _format_character_sheet does not produce double periods when appearance ends with '.'.
    m = _make_manifest()
    sheet_text = prompts.sheet_prompt(m, "row")
    assert ".." not in sheet_text


def test_check_axis_continuity_flags_180_degree_multi_character_flips_only() -> None:
    def _cast_shot(
        shot_id: str,
        index: int,
        *,
        framing: Framing,
        setting: str,
        camera_side: str,
        camera_angle: str = "eye-level three-quarter",
        characters: list[str] | None = None,
    ) -> Shot:
        shot = _make_shot(
            shot_id,
            index,
            framing=framing,
            setting=setting,
            camera_angle=camera_angle,
            camera_side=camera_side,
        )
        if characters is not None:
            shot.characters = list(characters)
        return shot

    # Same setting + shared interacting pair + direct left <-> right flip -> flagged
    s1 = _cast_shot(
        "s001",
        0,
        framing=Framing.MEDIUM,
        setting="Diner Booth",
        camera_angle="eye-level three-quarter",
        camera_side="left",
        characters=["lead", "partner"],
    )
    s2 = _cast_shot(
        "s002",
        1,
        framing=Framing.MEDIUM_CLOSE,
        setting="Diner Booth",
        camera_angle="over-shoulder",
        camera_side="right",
        characters=["lead", "partner"],
    )
    warnings = planner.check_axis_continuity([s1, s2])
    assert len(warnings) == 1
    assert "s001 -> s002" in warnings[0] and "180-degree" in warnings[0]

    # Bridging through 'center' or a 'wide' establishing shot avoids breaking the 180-degree line
    s_center = _cast_shot(
        "s001b",
        1,
        framing=Framing.MEDIUM,
        setting="Diner Booth",
        camera_angle="front neutral",
        camera_side="center",
        characters=["lead", "partner"],
    )
    assert planner.check_axis_continuity([s1, s_center, s2]) == []

    s_wide = _cast_shot(
        "s002w",
        1,
        framing=Framing.WIDE,
        setting="Diner Booth",
        camera_angle="high establishing",
        camera_side="right",
        characters=["lead", "partner"],
    )
    assert planner.check_axis_continuity([s1, s_wide]) == []

    # Negative boundaries: different settings, solo performer, or disjoint reverse-shot singles
    s_other_set = _cast_shot(
        "s003",
        1,
        framing=Framing.MEDIUM_CLOSE,
        setting="Rooftop",
        camera_side="right",
        characters=["lead", "partner"],
    )
    assert planner.check_axis_continuity([s1, s_other_set]) == []

    solo_l = _cast_shot("s004", 0, framing=Framing.CLOSE_UP, setting="Stage", camera_side="left")
    solo_r = _cast_shot(
        "s005", 1, framing=Framing.MEDIUM_CLOSE, setting="Stage", camera_side="right"
    )
    assert planner.check_axis_continuity([solo_l, solo_r]) == []

    ots_a = _cast_shot(
        "s006",
        0,
        framing=Framing.MEDIUM_CLOSE,
        setting="Hallway",
        camera_side="left",
        characters=["lead"],
    )
    ots_b = _cast_shot(
        "s007",
        1,
        framing=Framing.MEDIUM_CLOSE,
        setting="Hallway",
        camera_side="right",
        characters=["partner"],
    )
    assert planner.check_axis_continuity([ots_a, ots_b]) == []


def test_format_lyrics_for_motion_prompt_adds_breath_pauses_cleanly() -> None:
    assert prompts.format_lyrics_for_motion_prompt("Hold the line") == "Hold the line"
    assert (
        prompts.format_lyrics_for_motion_prompt("Hold the line / Let the rhythm breathe")
        == "Hold the line ... Let the rhythm breathe"
    )
    assert (
        prompts.format_lyrics_for_motion_prompt("First line\nSecond line\r\n\nThird line")
        == "First line ... Second line ... Third line"
    )
    # Preserves inline slashes (no spaces) and avoids duplicate ellipses
    assert (
        prompts.format_lyrics_for_motion_prompt("Open 24/7 / rock/pop all night")
        == "Open 24/7 ... rock/pop all night"
    )
    assert prompts.format_lyrics_for_motion_prompt("Wait...\nDon't go") == "Wait... Don't go"
    assert prompts.format_lyrics_for_motion_prompt("  \n /  ") == ""

    # End-to-end compose_motion_prompt with motion_include_lyrics=True on realistic style
    m = _make_manifest()
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        setting="Alley",
        wardrobe="coat",
        lyrics="Running through the rain / Calling out your name",
        still_prompt="Medium shot on wet street.",
        motion_prompt="Performer leans forward on the downbeat.",
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=4.0, head_handle=0.0
        ),
    )
    motion = prompts.compose_motion_prompt(
        m, shot, video_config=VideoConfig(motion_include_lyrics=True)
    )
    assert 'The song lyrics are: "Running through the rain ... Calling out your name".' in motion
    assert "breath pauses between phrases" in motion

    # Accidental double periods are still collapsed while deliberate ellipses survive sanitization
    assert (
        prompts.sanitize_plastic_skin_words("Dry skin.. Wait ... breathe.", style="35mm cinema")
        == "Dry skin. Wait ... breathe."
    )


def test_director_prompts_include_180_degree_continuity_and_physical_business() -> None:
    shot_sys = " ".join(prompts.SHOTS_SYSTEM.split()).casefold()
    assert "180-degree" in shot_sys
    assert "physical business" in shot_sys
    assert "below the chin" in shot_sys

    rewrite_sys = " ".join(prompts.REWRITE_SYSTEM.split()).casefold()
    assert "physical business" in rewrite_sys

    # Short or tight close-up lipsync shots do not append the sustained upper-body tail
    m = _make_manifest()
    short_lip = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=2.0,
        num_frames=49,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        setting="Alley",
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=2.0, head_handle=0.0),
    )
    cu_lip = Shot(
        id="s002",
        index=1,
        start=2.0,
        end=6.0,
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        setting="Alley",
        audio_slice=AudioSlice(path="b.wav", start=2.0, end=6.0, head_handle=0.0),
    )
    assert "below the chin" not in prompts._vocal_performance_cue(m, short_lip)
    assert "below the chin" not in prompts._vocal_performance_cue(m, cu_lip)
