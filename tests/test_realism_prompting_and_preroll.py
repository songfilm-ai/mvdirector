# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and regression tests for empirically validated realism prompting and I2V pre-roll."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.assemble import clip_timing
from mvdirector.comfy.profiles import TemporalSpec
from mvdirector.config import QCConfig, VideoConfig
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    Attempt,
    AudioSlice,
    Character,
    ContinuityMode,
    Framing,
    Manifest,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.qc.video import VideoQC


def _sample_manifest(
    *,
    characters: dict[str, Character] | None = None,
    rules: list[str] | None = None,
    learned_rules: list[str] | None = None,
    camera_bans: list[str] | None = None,
    style: str = "35mm live-action film",
) -> Manifest:
    chars = characters or {
        "lead": Character(
            name="Maren",
            appearance="Woman in her late 20s with short wavy dark hair.",
            wardrobe=[WardrobeState(id="w1", description="Charcoal canvas utility jacket")],
        ),
        "co": Character(
            name="Darius",
            appearance="Man in his early 30s with a trimmed beard.",
            wardrobe=[WardrobeState(id="w1", description="Dark wool overcoat")],
        ),
        "band3": Character(
            name="Tessa",
            appearance="Woman with curly auburn hair.",
            wardrobe=[WardrobeState(id="w1", description="Olive denim jacket")],
        ),
    }
    return Manifest(
        title="Test Track",
        duration=20.0,
        fps=24,
        visual_bible=VisualBible(
            style=style,
            settings=[SetDesign(name="Timber Hall", description="Dim wooden hall.")],
            rules=rules or [],
            learned_rules=learned_rules or [],
            camera_bans=camera_bans or [],
        ),
        characters=chars,
        shots=[],
    )


def _sample_shot(
    *,
    index: int = 0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    start: float = 0.0,
    end: float = 4.0,
    head_handle: float = 0.0,
    tail_handle: float = 0.25,
    motion_prompt: str = "Slow push-in as the performer shifts weight.",
    character: str | None = "lead",
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    continuity: ContinuityMode = ContinuityMode.CUT,
    allow_cuts: bool = False,
) -> Shot:
    slice_start = max(0.0, start - head_handle)
    slice_end = end + tail_handle
    return Shot(
        id=f"s{index + 1:03d}",
        index=index,
        start=start,
        end=end,
        num_frames=97,
        type=shot_type,
        framing=Framing.MEDIUM,
        character=character,
        characters=characters or [],
        singers=singers or [],
        continuity=continuity,
        allow_cuts=allow_cuts,
        still_prompt="Medium shot in the hall.",
        motion_prompt=motion_prompt,
        audio_slice=AudioSlice(
            path=f"audio/s{index + 1:03d}.wav",
            start=slice_start,
            end=slice_end,
            head_handle=round(start - slice_start, 3),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Literal Freeze-Word Scrubbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "She stands frozen in place staring forward while camera pushes in.",
        "He sits completely motionless at the desk without moving a muscle.",
        "The dancer stays rigid and goes limp on the beat.",
        "Body locked motionless while dusk light shifts across the room.",
        "Performer remains utterly immobile under the spotlight.",
        "Standing frozen in place at the edge of the pier.",
        "Sitting completely motionless on the wooden bench.",
    ],
)
def test_scrub_freeze_words_replaces_mannequin_triggers(raw: str) -> None:
    cleaned = prompts.scrub_freeze_words(raw)
    low = cleaned.lower()
    assert "frozen in place" not in low
    assert "completely motionless" not in low
    assert "without moving a muscle" not in low
    assert "goes limp" not in low
    assert "locked motionless" not in low
    assert "utterly immobile" not in low
    assert "breathing" in low


@pytest.mark.parametrize(
    "safe_text",
    [
        "Slow dolly across a frozen lake under winter mist.",
        "Frost creeps across the frozen window glass as warm lantern light flickers.",
        "Static camera holds steady while she walks past the doorway.",
        "Locked camera frames the rain falling onto completely frozen ground.",
        "Ripples expand across the still water at twilight.",
    ],
)
def test_scrub_freeze_words_preserves_weather_and_camera_phrases(safe_text: str) -> None:
    assert prompts.scrub_freeze_words(safe_text) == safe_text


def test_compose_motion_prompt_scrubs_freeze_words() -> None:
    manifest = _sample_manifest()
    shot = _sample_shot(
        motion_prompt=(
            "The performer stands frozen in place without moving a muscle as neon light drifts."
        )
    )
    out = prompts.compose_motion_prompt(manifest, shot)
    assert "frozen in place" not in out.lower()
    assert "without moving a muscle" not in out.lower()
    assert "breathing" in out.lower()


# ---------------------------------------------------------------------------
# 2. Active Silent Listener Reactions
# ---------------------------------------------------------------------------


def test_compose_motion_prompt_active_silent_listener_singular_and_plural() -> None:
    manifest = _sample_manifest()

    duet_shot = _sample_shot(
        shot_type=ShotType.LIPSYNC,
        character="lead",
        characters=["lead", "co"],
        singers=["lead"],
    )
    out_single = prompts.compose_motion_prompt(manifest, duet_shot)
    assert "Darius keeps mouth gently closed (not singing) and reacts" in out_single
    assert "natural silent presence" in out_single

    trio_shot = _sample_shot(
        shot_type=ShotType.LIPSYNC,
        character="lead",
        characters=["lead", "co", "band3"],
        singers=["lead"],
    )
    out_plural = prompts.compose_motion_prompt(manifest, trio_shot)
    assert "Darius and Tessa keep mouths gently closed (not singing) and react" in out_plural

    both_sing = _sample_shot(
        shot_type=ShotType.LIPSYNC,
        character="lead",
        characters=["lead", "co"],
        singers=["lead", "co"],
    )
    out_duet = prompts.compose_motion_prompt(manifest, both_sing)
    assert "Both Maren and Darius sing together" in out_duet
    assert "not singing" not in out_duet


# ---------------------------------------------------------------------------
# 3. Planner Action Budgeting & World-Rule Guidance
# ---------------------------------------------------------------------------


def test_planner_prompts_include_action_budgeting_and_world_rules_guidance() -> None:
    assert "Real-time action" in prompts.SHOTS_SYSTEM
    assert "1 clear beat per 2 seconds" in prompts.SHOTS_SYSTEM
    assert "active silent physical reactions" in prompts.SHOTS_SYSTEM
    assert "literal freeze" in prompts.SHOTS_SYSTEM.lower()
    assert "non-standard physical scale or world physics" in prompts.BIBLE_SYSTEM
    assert "non-standard scale or world physics" in prompts.VISUAL_BIBLE_SYSTEM


# ---------------------------------------------------------------------------
# 4. Viewer-Side Asymmetric Character Sheet Mapping
# ---------------------------------------------------------------------------


def test_rewrite_sheet_asymmetry_for_viewer_columns_pure_viewer_coordinates() -> None:
    desc = (
        "Woman in her late 20s with wavy hair. "
        "Diagonal scar across her left cheek. "
        "Bright crimson fingerless glove on her right hand."
    )
    out = prompts.rewrite_sheet_asymmetry_for_viewer(desc, "columns")
    assert "Strict viewer-side asymmetry:" in out
    # Cheek scar (anatomical left) -> frontal VIEWER'S RIGHT, profile facing VIEWER'S LEFT
    assert "left-top frontal headshot place it on VIEWER'S RIGHT" in out
    assert "left-bottom profile headshot turn head toward VIEWER'S LEFT" in out
    # Glove (anatomical right) -> front VIEWER'S LEFT, back SWAP to VIEWER'S RIGHT
    assert "center full-body front column place it on VIEWER'S LEFT" in out
    assert "right full-body back column SWAP it to VIEWER'S RIGHT" in out
    # Conflicting anatomical side words must be removed from rewritten description
    assert "her left cheek" not in out.lower()
    assert "her right hand" not in out.lower()


def test_rewrite_sheet_asymmetry_for_viewer_headless_and_grid_layouts() -> None:
    desc = "Short scar over his right brow. Mustard yellow patch on his left shoulder."
    headless = prompts.rewrite_sheet_asymmetry_for_viewer(desc, "headless_3panel")
    assert "left front column place it on VIEWER'S RIGHT" in headless
    assert "right back column SWAP it to VIEWER'S LEFT" in headless
    assert "headshot" not in headless.lower()

    grid = prompts.rewrite_sheet_asymmetry_for_viewer(desc, "grid")
    assert "frontal and face close-up panels place it on VIEWER'S LEFT" in grid
    assert "frontal panels place it on VIEWER'S RIGHT" in grid
    assert "any back panel SWAP it to VIEWER'S LEFT" in grid


@pytest.mark.parametrize(
    "unchanged_desc",
    [
        "Man in a charcoal suit with short dark hair and brown boots.",
        "Leather cuffs on both left and right wrists, silver rings on both hands.",
        "Scar already specified on viewer's right cheek.",
        "Standing camera-left in a denim jacket.",
    ],
)
def test_rewrite_sheet_asymmetry_for_viewer_leaves_symmetric_and_viewer_text_alone(
    unchanged_desc: str,
) -> None:
    assert prompts.rewrite_sheet_asymmetry_for_viewer(unchanged_desc, "columns") == unchanged_desc


def test_sheet_prompt_and_state_sheet_prompt_apply_viewer_side_mapping() -> None:
    char = Character(
        name="Sora",
        appearance="Woman with silver ear cuff on her right ear.",
        wardrobe=[
            WardrobeState(
                id="stage",
                description="Black denim jacket with gold patch on her left shoulder.",
            )
        ],
    )
    manifest = _sample_manifest(characters={"lead": char})
    base_sheet = prompts.sheet_prompt(manifest, "columns", state_id="stage", character_id="lead")
    assert "Strict viewer-side asymmetry:" in base_sheet
    assert "VIEWER'S LEFT" in base_sheet
    assert "SWAP it to VIEWER'S LEFT" in base_sheet

    state_sheet = prompts.state_sheet_prompt(manifest, "stage", "columns", character_id="lead")
    assert "Strict viewer-side asymmetry:" in state_sheet
    assert "center full-body front column place it on VIEWER'S RIGHT" in state_sheet


# ---------------------------------------------------------------------------
# 5. World / Scale Rule Repetition & Prompt-Budget Protection
# ---------------------------------------------------------------------------


def test_world_physics_rules_injected_and_protected_through_budget_trimming() -> None:
    manifest = _sample_manifest(
        rules=[
            "Hold wide establishing frames in verses.",
            "Never show miniature plastic toys.",
            "All characters are miniature 3 cm tall humans living on giant mossy oak leaves.",
        ],
        learned_rules=["Keep shutter motion crisp."],
        camera_bans=["whip pan"],
    )
    shot = _sample_shot(motion_prompt="Takes two careful steps along the giant leaf vein.")
    motion = prompts.compose_motion_prompt(manifest, shot)
    assert "World rule: All characters are miniature 3 cm tall humans" in motion
    assert "Hold wide establishing frames" not in motion
    assert "Never show miniature plastic toys" not in motion

    still = prompts.compose_still_prompt(manifest, shot)
    assert "World rule: All characters are miniature 3 cm tall humans" in still

    # Even when budget trimming drops long middle prose and trailing clauses push World rule
    # outside the last 2 sentences, fit_prompt_budget preserves it.
    long_prompt = (
        "Opening shot description with crisp framing. "
        + ("Filler detail sentence explaining background props and atmospheric haze. " * 6)
        + "World rule: True zero gravity throughout with floating droplets. "
        + "Style: 35mm film. Production notes: Keep focus sharp. Avoid camera choices: whip pan."
    )
    trimmed = prompts.fit_prompt_budget(long_prompt, 320, keep_tail=2)
    assert len(trimmed) <= 320
    assert "World rule: True zero gravity throughout with floating droplets." in trimmed


# ---------------------------------------------------------------------------
# 6. Optional Leading I2V Pre-Roll Trim (Config, Models, Runner, QC, Assemble)
# ---------------------------------------------------------------------------


def test_i2v_preroll_config_and_attempt_validation() -> None:
    cfg = VideoConfig(i2v_preroll_seconds=1.0)
    assert cfg.i2v_preroll_seconds == 1.0
    assert VideoConfig().i2v_preroll_seconds == 0.0

    for bad in (-0.1, 2.5, float("nan"), True, False):
        with pytest.raises(ValidationError):
            VideoConfig(i2v_preroll_seconds=bad)  # type: ignore[arg-type]

    att = Attempt(
        number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p", preroll_seconds=0.75
    )
    assert att.preroll_seconds == 0.75
    for bad in (-0.1, 2.5, float("inf"), True):
        with pytest.raises(ValidationError):
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                preroll_seconds=bad,  # type: ignore[arg-type]
            )


def test_effective_i2v_preroll_gating_and_profile_clamping() -> None:
    video_cfg = VideoConfig(i2v_preroll_seconds=1.0)
    still_init = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="s")
    still_handoff = Attempt(number=1, strategy=RetryStrategy.HANDOFF, seed=1, prompt="s")

    perf_shot = _sample_shot(index=1, shot_type=ShotType.PERFORMANCE, start=4.0, end=8.0)
    assert (
        ShotRunner._effective_i2v_preroll(
            perf_shot,
            still=still_init,
            video=video_cfg,
            effective_requires_audio=False,
            driving_video=None,
            context_source=None,
            clip_duration=4.5,
            active_profile=None,
        )
        == 1.0
    )

    # Lip-sync, audio-conditioned, handoff, allow_cuts, driving_video, and context_source -> 0.0
    lip_shot = _sample_shot(index=1, shot_type=ShotType.LIPSYNC, start=4.0, end=8.0)
    assert (
        ShotRunner._effective_i2v_preroll(
            lip_shot,
            still=still_init,
            video=video_cfg,
            effective_requires_audio=True,
            driving_video=None,
            context_source=None,
            clip_duration=4.5,
            active_profile=None,
        )
        == 0.0
    )
    handoff_shot = _sample_shot(
        index=1, shot_type=ShotType.PERFORMANCE, continuity=ContinuityMode.CONTINUE
    )
    assert (
        ShotRunner._effective_i2v_preroll(
            handoff_shot,
            still=still_handoff,
            video=video_cfg,
            effective_requires_audio=False,
            driving_video=None,
            context_source=None,
            clip_duration=4.5,
            active_profile=None,
        )
        == 0.0
    )
    montage_shot = _sample_shot(index=1, shot_type=ShotType.BROLL, allow_cuts=True)
    assert (
        ShotRunner._effective_i2v_preroll(
            montage_shot,
            still=still_init,
            video=video_cfg,
            effective_requires_audio=False,
            driving_video=None,
            context_source=None,
            clip_duration=4.5,
            active_profile=None,
        )
        == 0.0
    )
    assert (
        ShotRunner._effective_i2v_preroll(
            perf_shot,
            still=still_init,
            video=video_cfg,
            effective_requires_audio=False,
            driving_video=Path("drive.mp4"),
            context_source=None,
            clip_duration=4.5,
            active_profile=None,
        )
        == 0.0
    )

    # Clamps cleanly to profile max_duration_sec headroom
    profile = SimpleNamespace(temporal=TemporalSpec(max_duration_sec=5.0))
    clamped = ShotRunner._effective_i2v_preroll(
        perf_shot,
        still=still_init,
        video=video_cfg,
        effective_requires_audio=False,
        driving_video=None,
        context_source=None,
        clip_duration=4.6,
        active_profile=profile,  # type: ignore[arg-type]
    )
    assert clamped == pytest.approx(0.4, abs=1e-4)


def test_clip_timing_applies_preroll_and_protects_lipsync_and_handoff() -> None:
    still = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="s")
    vid = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="v",
        preroll_seconds=1.0,
        optimal_in_offset=-0.25,
    )
    # Shot 0 (head_handle=0.0): negative optimal_in_offset clamped to 0.0, in_point=1.0
    shot0 = _sample_shot(index=0, shot_type=ShotType.BROLL, start=0.0, end=4.0, head_handle=0.0)
    t0 = clip_timing(shot0, vid, still, sync_delay_compensation=True)
    assert t0.in_point == pytest.approx(1.0)
    assert t0.sync_delay == pytest.approx(0.0)

    # Mid-song shot (head_handle=0.25): delay clamped to [-0.25, 0.25], never backs into preroll
    shot1 = _sample_shot(index=1, shot_type=ShotType.BROLL, start=4.0, end=8.0, head_handle=0.25)
    t1 = clip_timing(shot1, vid, still, sync_delay_compensation=True)
    assert t1.sync_delay == pytest.approx(-0.25)
    assert t1.in_point == pytest.approx(1.0)  # 0.25 + 1.0 - 0.25

    # Lip-sync shot ignores preroll_seconds
    lip = _sample_shot(index=1, shot_type=ShotType.LIPSYNC, start=4.0, end=8.0, head_handle=0.25)
    tlip = clip_timing(lip, vid, still, sync_delay_compensation=True)
    assert tlip.in_point == pytest.approx(0.25)

    # Handoff shot ignores preroll_seconds
    handoff_still = Attempt(number=1, strategy=RetryStrategy.HANDOFF, seed=1, prompt="s")
    cont = _sample_shot(
        index=1,
        shot_type=ShotType.PERFORMANCE,
        start=4.0,
        end=8.0,
        head_handle=0.0,
        continuity=ContinuityMode.CONTINUE,
    )
    tcont = clip_timing(cont, vid, handoff_still, sync_delay_compensation=True)
    assert tcont.in_point == pytest.approx(0.0)
    assert tcont.drop_first_frame is True


def test_video_qc_requires_and_skips_preroll_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    vqc = VideoQC(QCConfig(), VideoConfig(fps=24), None, None, None)
    shot = _sample_shot(
        index=0, shot_type=ShotType.BROLL, start=0.0, end=4.0, head_handle=0.0, character=None
    )
    manifest = _sample_manifest()

    # Short clip (4.0s) must FAIL duration check when preroll_seconds=1.0 (needs 5.0s)
    short_info = SimpleNamespace(width=1280, height=720, duration=4.0, fps=24.0)
    checks_short = vqc._technical_checks(short_info, shot, preroll_seconds=1.0)  # type: ignore[arg-type]
    dur_check = next(c for c in checks_short if c.name == "duration")
    assert dur_check.status.value == "failed"

    # Full 5.0s clip whose first 1.0s (24 frames) is completely frozen, followed by 4.0s of motion:
    # dropping the 1.0s pre-roll lets temporal checks grade ONLY the active 4.0s clip.
    full_info = SimpleNamespace(width=1280, height=720, duration=5.0, fps=24.0)
    rng = np.random.default_rng(42)
    frozen_frame = np.full((72, 128, 3), 120, dtype=np.uint8)
    moving_frames = [
        np.clip(
            frozen_frame.astype(np.int16)
            + np.roll(np.arange(128, dtype=np.int16), i * 3)[None, :, None] % 40
            + rng.integers(-3, 4, size=(72, 128, 3)),
            0,
            255,
        ).astype(np.uint8)
        for i in range(96)
    ]
    all_frames = [frozen_frame.copy() for _ in range(24)] + moving_frames

    monkeypatch.setattr("mvdirector.qc.video.media.probe", lambda _p: full_info)
    monkeypatch.setattr("mvdirector.qc.video.media.extract_frames", lambda _p, _w: list(all_frames))

    seen_frame_counts: list[int] = []
    orig_temporal = vqc._temporal_checks

    def _spy_temporal(frames: list[np.ndarray], *, allow_cuts: bool = False):
        seen_frame_counts.append(len(frames))
        return orig_temporal(frames, allow_cuts=allow_cuts)

    monkeypatch.setattr(vqc, "_temporal_checks", _spy_temporal)
    report = vqc.evaluate(
        Path("clip.mp4"),
        shot,
        manifest,
        Path("audio.wav"),
        None,
        preroll_seconds=1.0,
    )
    assert report.passed
    assert seen_frame_counts == [96]


def test_rewrite_sheet_asymmetry_for_viewer_handles_adjectives_and_dedups_always() -> None:
    desc = (
        "Man with a prosthetic left arm and a scar on his left cheek. "
        "Always: scar on his left cheek."
    )
    out = prompts.rewrite_sheet_asymmetry_for_viewer(desc, "columns")
    assert "a prosthetic arm" in out
    assert "a prosthetic one arm" not in out
    assert "Always: scar on one cheek:" not in out
    # Cheek scar rule emitted once (deduplicated across appearance + Always:)
    assert out.count("left-top frontal headshot place it on VIEWER'S RIGHT") == 1
    assert "center full-body front column place it on VIEWER'S RIGHT" in out


def test_rewrite_sheet_asymmetry_for_viewer_handles_comma_separated_traits() -> None:
    desc = "Diagonal scar on her left cheek, crimson glove on her right hand."
    out = prompts.rewrite_sheet_asymmetry_for_viewer(desc, "columns")
    assert "left-top frontal headshot place it on VIEWER'S RIGHT" in out
    assert "center full-body front column place it on VIEWER'S LEFT" in out
    assert "right full-body back column SWAP it to VIEWER'S RIGHT" in out
    assert "her left cheek" not in out.lower()
    assert "her right hand" not in out.lower()


def test_mix_assemble_chapter_sources_includes_preroll_seconds(tmp_path: Path) -> None:
    from mvdirector import mix_assemble
    from mvdirector.models import AssetState, AssetStatus, MixChapter

    clip_file = tmp_path / "video" / "s001.mp4"
    clip_file.parent.mkdir(parents=True, exist_ok=True)
    clip_file.write_bytes(b"fake-mp4")
    shot = _sample_shot(index=0, shot_type=ShotType.BROLL, start=4.0, end=8.0, head_handle=0.25)
    shot.video = AssetState(
        status=AssetStatus.PASSED,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="video/s001.mp4",
                preroll_seconds=1.0,
            )
        ],
        selected_attempt=1,
    )
    chapter = MixChapter(
        id="ch01",
        index=0,
        title="Track 1",
        start=0.0,
        end=60.0,
        bpm=120.0,
        shot_ids=[shot.id],
    )
    from mvdirector.config import ProjectConfig

    manifest = _sample_manifest()
    manifest.shots = [shot]
    fake_project = SimpleNamespace(
        path=lambda rel: tmp_path / rel,
        config=ProjectConfig(),
    )
    sources = mix_assemble._resolve_chapter_sources(
        fake_project,  # type: ignore[arg-type]
        manifest,
        chapter,
        draft=False,
    )
    assert len(sources) == 1
    assert sources[0].head_handle == pytest.approx(1.25)


def test_effective_video_grid_accounts_for_extra_seconds() -> None:
    video_cfg = VideoConfig(fps=24, frame_multiple=8, frame_offset=1)
    shot = _sample_shot(index=0, shot_type=ShotType.BROLL, start=0.0, end=4.0, tail_handle=0.0)
    fps_base, frames_base = ShotRunner._effective_video_grid(shot, video_cfg)
    fps_pre, frames_pre = ShotRunner._effective_video_grid(shot, video_cfg, extra_seconds=1.0)
    assert fps_base == 24 and frames_base == 97
    assert fps_pre == 24 and frames_pre == 121
