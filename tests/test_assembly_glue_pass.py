# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and real-FFmpeg end-to-end tests for the PR 1 assembly glue pass."""

from __future__ import annotations

import json
import math
import subprocess
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import media
from mvdirector.assemble import (
    ClipPlan,
    _compute_xfade_overlaps,
    assemble,
    clip_command,
    halation_filter,
    plan_clips,
    plan_upscale_windows,
    resolve_section_transition,
    same_set_color_references,
    static_micro_push_filter,
)
from mvdirector.config import ProjectConfig, VideoConfig
from mvdirector.models import (
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CameraMove,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    Framing,
    Manifest,
    QCReport,
    RetryOverride,
    RetryStrategy,
    Shot,
    ShotSpec,
    ShotType,
)
from mvdirector.planning.scored_cutter import auto_transition_seconds
from mvdirector.project import Project
from tests.conftest import needs_ffmpeg


def _write_silent_wav(path: Path, duration: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration * sample_rate)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)


def _make_solid_mp4(
    path: Path,
    rgb: tuple[int, int, int],
    *,
    width: int = 64,
    height: int = 64,
    frames: int = 36,
    fps_expr: str = "24",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hex_color = f"0x{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={hex_color}:s={width}x{height}:r={fps_expr}",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            str(path),
        ],
        check=True,
    )


def _make_box_mp4(
    path: Path,
    *,
    width: int = 160,
    height: int = 90,
    box_w: int = 40,
    box_h: int = 40,
    frames: int = 36,
    fps_expr: str = "24",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bx = (width - box_w) // 2
    by = (height - box_h) // 2
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r={fps_expr}",
            "-vf",
            f"drawbox=x={bx}:y={by}:w={box_w}:h={box_h}:color=white:t=fill,format=yuv420p",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            str(path),
        ],
        check=True,
    )


def _extract_frame_rgb(video: Path, frame_idx: int, tmp_path: Path, tag: str) -> np.ndarray:
    png = tmp_path / f"{tag}_{frame_idx:04d}.png"
    media.extract_frame_at_index(video, frame_idx, png)
    with Image.open(png) as img:
        return np.asarray(img.convert("RGB"))


def _frame_count(video: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(video),
        ],
        text=True,
    ).strip()
    return int(out)


def _make_shot(
    sid: str,
    index: int,
    start: float,
    end: float,
    *,
    setting: str = "Studio Hall",
    section: str | None = "Verse 1",
    intensity: float = 0.5,
    video_path: str | None = None,
    tail_handle: float = 0.0,
    continuity: ContinuityMode = ContinuityMode.CUT,
    transition_in: Any = None,
    camera_move: CameraMove | None = None,
    retry_camera_move: CameraMove | None = None,
    shot_type: ShotType = ShotType.PERFORMANCE,
    motion_prompt: str = "",
    previz_video: str | None = None,
    end_frame_path: str | None = None,
    grade_salvaged: bool = False,
) -> Shot:
    qc_checks: list[CheckResult] = []
    if grade_salvaged:
        qc_checks.append(
            CheckResult(
                name="salvage_by_grade",
                status=CheckStatus.PASSED,
                hard=False,
                weight=0.0,
                score=0.5,
            )
        )
    attempts = (
        [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path=video_path,
                qc=QCReport(passed=True, score=0.9, checks=qc_checks),
            )
        ]
        if video_path
        else []
    )
    return Shot(
        id=sid,
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=Framing.MEDIUM,
        setting=setting,
        section=section,
        intensity=intensity,
        motion_prompt=motion_prompt,
        continuity=continuity,
        transition_in=transition_in,
        previz_video=previz_video,
        end_frame_path=end_frame_path,
        spec=ShotSpec(camera_move=camera_move) if camera_move is not None else None,
        audio_slice=AudioSlice(
            path="inputs/mix.wav",
            start=start,
            end=end + tail_handle,
            head_handle=0.0,
        ),
        num_frames=max(1, round((end - start) * 24)),
        video=AssetState(
            status=AssetStatus.PASSED if video_path else AssetStatus.PENDING,
            attempts=attempts,
            selected_attempt=1 if video_path else None,
            retry_override=(
                RetryOverride(camera_move=retry_camera_move)
                if retry_camera_move is not None
                else None
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Config, model, and transition-timing validation
# ---------------------------------------------------------------------------


def test_video_config_glue_fields_defaults_and_bounds() -> None:
    cfg = VideoConfig()
    assert cfg.same_set_color_match is False
    assert cfg.halation_strength == 0.0
    assert cfg.static_micro_push == 0.0
    assert cfg.section_transition == "none"

    valid = VideoConfig(
        same_set_color_match=True,
        halation_strength=0.45,
        static_micro_push=0.05,
        transition="dip_black",
        section_transition="auto",
    )
    assert valid.transition == "dip_black"
    assert valid.section_transition == "auto"
    assert VideoConfig(transition="whip_right").transition == "whip_right"

    for bad_hal in (True, False, -0.1, 1.1, math.nan, math.inf):
        with pytest.raises(ValidationError):
            VideoConfig(halation_strength=bad_hal)  # type: ignore[arg-type]

    for bad_push in (True, False, -0.01, 0.15, math.nan, math.inf):
        with pytest.raises(ValidationError):
            VideoConfig(static_micro_push=bad_push)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        VideoConfig(section_transition="star_wipe")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        VideoConfig(transition="star_wipe")  # type: ignore[arg-type]


def test_shot_transition_in_accepts_dip_black_and_whip_right() -> None:
    s1 = _make_shot("s001", 0, 0.0, 2.0, transition_in="dip_black")
    s2 = _make_shot("s002", 1, 2.0, 4.0, transition_in="whip_right")
    assert s1.transition_in == "dip_black"
    assert s2.transition_in == "whip_right"


def test_auto_transition_seconds_for_dip_black_and_whip_right() -> None:
    cfg = VideoConfig()
    dip_120 = auto_transition_seconds(cfg, transition="dip_black", tempo_bpm=120.0)
    whip_120 = auto_transition_seconds(cfg, transition="whip_right", tempo_bpm=120.0)
    whip_l_120 = auto_transition_seconds(cfg, transition="whip", tempo_bpm=120.0)
    assert dip_120 == pytest.approx(0.375)
    assert whip_120 == whip_l_120 == pytest.approx(0.225)
    # Slow ballad clamps safely within [0.25, 0.80]
    assert auto_transition_seconds(cfg, transition="dip_black", tempo_bpm=45.0) == 0.80
    # Explicit transition_seconds overrides tempo scaling
    cfg_explicit = VideoConfig(transition_seconds=0.5)
    assert auto_transition_seconds(cfg_explicit, transition="dip_black", tempo_bpm=120.0) == 0.5


# ---------------------------------------------------------------------------
# 2. Pure filter builders and ClipPlan static-camera rules
# ---------------------------------------------------------------------------


def test_halation_filter_bounds_and_resolution_scaling() -> None:
    for disabled in (0.0, -0.5, math.nan, math.inf, False, True):
        assert halation_filter(disabled) is None  # type: ignore[arg-type]

    vf_720 = halation_filter(0.5, width=1280, height=720)
    vf_64 = halation_filter(0.5, width=64, height=64)
    assert vf_720 is not None and vf_64 is not None
    assert "format=gbrp" in vf_720
    assert "blend=all_mode=screen:all_opacity=0.275" in vf_720
    assert media.SDR_BT709_RGB_TO_YUV_FILTER in vf_720
    assert "gblur=sigma=10.80" in vf_720
    assert "gblur=sigma=1.50" in vf_64
    # Clamps strength > 1.0 safely to 1.0 -> opacity 0.550
    vf_max = halation_filter(5.0, width=1280, height=720)
    assert vf_max is not None and "all_opacity=0.550" in vf_max


def test_static_micro_push_filter_bounds_and_clip_command_guards(tmp_path: Path) -> None:
    for disabled in (0.0, -0.02, math.nan, math.inf, False, True):
        assert (
            static_micro_push_filter(
                disabled,  # type: ignore[arg-type]
                frames=48,
                width=1280,
                height=720,
                fps_expr="24",
            )
            is None
        )
    # Short clips (<12 frames) skip push
    assert static_micro_push_filter(0.05, frames=11, width=1280, height=720, fps_expr="24") is None
    vf = static_micro_push_filter(0.05, frames=48, width=1280, height=720, fps_expr="24000/1001")
    assert vf is not None
    assert "1+0.0500*0.5*(1-cos(PI*min(on/47,1)))" in vf
    assert "s=1280x720:fps=24000/1001" in vf

    src = tmp_path / "clip.mp4"
    mask = tmp_path / "mask.png"
    src.write_bytes(b"0")
    mask.write_bytes(b"0")
    out = tmp_path / "out.mp4"

    # Eligible static video gets zoompan
    cmd_ok = clip_command(
        ClipPlan("s001", 48, src, True, 0.0, static_camera=True),
        out,
        320,
        180,
        24,
        static_micro_push=0.05,
    )
    assert "zoompan=z='1+0.0500" in cmd_ok[cmd_ok.index("-vf") + 1]

    # Non-static, CONTINUE, live-action, and post_recolor_mask clips skip micro-push
    for plan in (
        ClipPlan("s002", 48, src, True, 0.0, static_camera=False),
        ClipPlan(
            "s003", 48, src, True, 0.0, static_camera=True, continuity=ContinuityMode.CONTINUE
        ),
        ClipPlan("s004", 48, src, True, 0.0, static_camera=True, is_live_action=True),
        ClipPlan(
            "s005",
            48,
            src,
            True,
            0.0,
            static_camera=True,
            post_recolor_mask=mask,
            post_recolor_hex="#ff0000",
        ),
    ):
        cmd = clip_command(plan, out, 320, 180, 24, static_micro_push=0.05)
        joined = " ".join(cmd)
        assert "zoompan=" not in joined, plan.shot_id


def test_plan_clips_static_camera_respects_continue_handoff_and_overrides(tmp_path: Path) -> None:
    clip_a = tmp_path / "clips" / "a.mp4"
    clip_a.parent.mkdir(parents=True, exist_ok=True)
    clip_a.write_bytes(b"0")
    shots = [
        # Shot 0 is static, BUT shot 1 is CONTINUE -> shot 0 must NOT zoom its handoff frame!
        _make_shot("s001", 0, 0.0, 2.0, video_path="clips/a.mp4", camera_move=CameraMove.STATIC),
        _make_shot(
            "s002",
            1,
            2.0,
            4.0,
            video_path="clips/a.mp4",
            camera_move=CameraMove.STATIC,
            continuity=ContinuityMode.CONTINUE,
        ),
        # Shot 2 is standalone static -> eligible
        _make_shot("s003", 2, 4.0, 6.0, video_path="clips/a.mp4", camera_move=CameraMove.STATIC),
        # Shot 3 had spec=PAN_LEFT but retry_override=STATIC -> eligible
        _make_shot(
            "s004",
            3,
            6.0,
            8.0,
            video_path="clips/a.mp4",
            camera_move=CameraMove.PAN_LEFT,
            retry_camera_move=CameraMove.STATIC,
        ),
        # Shot 4 has previz_video -> excluded
        _make_shot(
            "s005",
            4,
            8.0,
            10.0,
            video_path="clips/a.mp4",
            camera_move=CameraMove.STATIC,
            previz_video="assets/previz/s005.mp4",
        ),
        # Shot 5 legacy v1 lip-sync with no spec and no camera move text -> eligible
        _make_shot(
            "s006",
            5,
            10.0,
            12.0,
            video_path="clips/a.mp4",
            shot_type=ShotType.LIPSYNC,
            motion_prompt="Performer sings directly to camera with subtle breathing.",
        ),
    ]
    manifest = Manifest(title="Static", duration=12.0, fps=24, shots=shots)
    project = Project(root=tmp_path, config=ProjectConfig(title="Static"))
    plans = plan_clips(project, manifest, force=True)
    assert [p.static_camera for p in plans] == [False, False, True, True, False, True]


# ---------------------------------------------------------------------------
# 3. Same-set color anchor selection unit tests
# ---------------------------------------------------------------------------


def test_same_set_color_references_picks_median_anchor_and_guards_precedence(
    tmp_path: Path,
) -> None:
    src = tmp_path / "x.mp4"
    src.write_bytes(b"0")
    shots = [
        _make_shot("s001", 0, 0.0, 2.0, setting="Hall", video_path="x.mp4"),
        _make_shot("s002", 1, 2.0, 4.0, setting="Hall", video_path="x.mp4"),
        _make_shot("s003", 2, 4.0, 6.0, setting="Hall", video_path="x.mp4"),
        _make_shot("s004", 3, 6.0, 8.0, setting="Hall", video_path="x.mp4", grade_salvaged=True),
        _make_shot("s005", 4, 8.0, 10.0, setting="Alley", video_path="x.mp4"),
        _make_shot("s006", 5, 10.0, 12.0, setting="Alley", video_path="x.mp4"),
        _make_shot("s007", 6, 12.0, 14.0, setting="SoloRoom", video_path="x.mp4"),
    ]
    manifest = Manifest(title="Sets", duration=14.0, fps=24, shots=shots)
    plans = [
        ClipPlan("s001", 48, src, True, 0.0),  # Hall dark (60)
        ClipPlan("s002", 48, src, True, 0.0),  # Hall bright (200)
        ClipPlan("s003", 48, src, True, 0.0),  # Hall median (120) -> anchor
        ClipPlan("s004", 48, src, True, 0.0, grade_match=True),  # excluded (handled by grade_match)
        ClipPlan("s005", 48, src, True, 0.0),  # Alley first (160) -> 2-clip anchor
        ClipPlan("s006", 48, src, True, 0.0),  # Alley second (90) -> matches s005
        ClipPlan("s007", 48, src, True, 0.0),  # SoloRoom single clip -> skipped
        # Extra intercut sub-clip of s001 should NOT skew Hall median away from s003
        ClipPlan("s001_ic01", 24, src, True, 0.0, source_shot_id="s001"),
        # Intercut sub-clip of anchor s003 must NOT match itself
        ClipPlan("s003_ic01", 24, src, True, 0.0, source_shot_id="s003"),
    ]
    samples = {
        "s001": [np.full((16, 16, 3), 60, dtype=np.uint8)],
        "s002": [np.full((16, 16, 3), 200, dtype=np.uint8)],
        "s003": [np.full((16, 16, 3), 120, dtype=np.uint8)],
        "s004": [np.full((16, 16, 3), 40, dtype=np.uint8)],
        "s005": [np.full((16, 16, 3), 160, dtype=np.uint8)],
        "s006": [np.full((16, 16, 3), 90, dtype=np.uint8)],
        "s007": [np.full((16, 16, 3), 100, dtype=np.uint8)],
    }
    refs = same_set_color_references(plans, manifest, samples)
    assert refs == {
        0: 2,  # s001 -> s003 (median)
        1: 2,  # s002 -> s003 (median)
        5: 4,  # s006 -> s005 (earliest in 2-clip set)
        7: 2,  # s001_ic01 -> s003
    }
    assert 2 not in refs and 8 not in refs  # anchor & anchor sub-clip never self-match
    assert 3 not in refs  # grade_match excluded
    assert 6 not in refs  # single-clip setting skipped


# ---------------------------------------------------------------------------
# 4. Section-boundary transition resolution & upscale window alignment
# ---------------------------------------------------------------------------


def test_resolve_section_transition_modes_and_guards(tmp_path: Path) -> None:
    src = tmp_path / "x.mp4"
    src.write_bytes(b"0")
    v1_a = ClipPlan("s001", 48, src, True, 0.0, section="Verse 1", intensity=0.4)
    v1_b = ClipPlan("s002", 48, src, True, 0.0, section="Verse 1", intensity=0.45)
    chorus = ClipPlan(
        "s003", 48, src, True, 0.0, section="Chorus", intensity=0.85, transition_in="cut"
    )
    outro = ClipPlan("s004", 48, src, True, 0.0, section="Outro", intensity=0.25)

    # Disabled -> always None
    assert resolve_section_transition(v1_b, chorus, VideoConfig(section_transition="none")) is None
    # Same section -> None even when enabled
    assert (
        resolve_section_transition(v1_a, v1_b, VideoConfig(section_transition="dip_black")) is None
    )
    # Explicit section_transition overrides transition_in="cut" on section boundaries
    assert (
        resolve_section_transition(v1_b, chorus, VideoConfig(section_transition="dip_black"))
        == "dip_black"
    )
    # Auto mode adapts by section type & genre
    auto_cfg = VideoConfig(section_transition="auto")
    assert resolve_section_transition(v1_b, chorus, auto_cfg, assembly_genre="pop") == "flash"
    assert resolve_section_transition(v1_b, chorus, auto_cfg, assembly_genre="hiphop") == "whip"
    assert resolve_section_transition(v1_b, chorus, auto_cfg, assembly_genre="ballad") == "blend"
    assert resolve_section_transition(chorus, outro, auto_cfg, assembly_genre="pop") == "dip_black"

    # Guards: CONTINUE, prev.has_end_frame, and explicit non-cut transition_in all win
    chorus_cont = ClipPlan(
        "s003", 48, src, True, 0.0, section="Chorus", continuity=ContinuityMode.CONTINUE
    )
    assert resolve_section_transition(v1_b, chorus_cont, auto_cfg, assembly_genre="pop") is None
    v1_flf = ClipPlan("s002", 48, src, True, 0.0, section="Verse 1", has_end_frame=True)
    assert resolve_section_transition(v1_flf, chorus, auto_cfg, assembly_genre="pop") is None
    chorus_explicit = ClipPlan(
        "s003", 48, src, True, 0.0, section="Chorus", transition_in="whip_right"
    )
    assert resolve_section_transition(v1_b, chorus_explicit, auto_cfg, assembly_genre="pop") is None


def test_xfade_overlaps_and_upscale_windows_stay_aligned_with_section_transition(
    tmp_path: Path,
) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"0")
    cfg = VideoConfig(section_transition="dip_black", transition_seconds=0.25, fps=24)
    plans = [
        ClipPlan("s001", 48, src, True, 0.0, tail_handle=0.5, section="Verse 1"),
        ClipPlan("s002", 48, src, True, 0.0, tail_handle=0.5, section="Verse 1"),
        ClipPlan("s003", 48, src, True, 0.0, tail_handle=0.5, section="Chorus"),
    ]
    overlaps = _compute_xfade_overlaps(
        plans, cfg, Fraction(24, 1), assembly_tempo=120.0, assembly_genre="pop"
    )
    # Intra-section cut stays hard (0, None); section boundary gets 6-frame fadeblack overlap.
    assert overlaps[0] == (0, None)
    assert overlaps[1] == (6, "fadeblack")
    assert overlaps[2] == (0, None)

    # plan_upscale_windows must include the 6-frame dip_black tail overlap on s002
    shots = [
        _make_shot("s001", 0, 0.0, 2.0, section="Verse 1", video_path="clip.mp4", tail_handle=0.5),
        _make_shot("s002", 1, 2.0, 4.0, section="Verse 1", video_path="clip.mp4", tail_handle=0.5),
        _make_shot("s003", 2, 4.0, 6.0, section="Chorus", video_path="clip.mp4", tail_handle=0.5),
    ]
    manifest = Manifest(title="Up", duration=6.0, fps=24, shots=shots)
    project = Project(root=tmp_path, config=ProjectConfig(title="Up", video=cfg))
    infos = {
        s.id: media.MediaInfo(duration=3.0, width=64, height=64, fps=24.0, has_audio=False)
        for s in shots
    }
    windows = plan_upscale_windows(project, manifest, infos, force=True, margin_frames=0)
    assert windows["s001"] is not None and windows["s002"] is not None
    assert windows["s001"].frames == 48
    assert windows["s002"].frames == 54  # 48 played + 6 fadeblack overlap


# ---------------------------------------------------------------------------
# 5. Real-FFmpeg end-to-end assembly tests
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_e2e_same_set_color_match_normalizes_setting_and_converges_salvaged(
    tmp_path: Path,
) -> None:
    _write_silent_wav(tmp_path / "inputs" / "mix.wav", duration=8.0)
    # 3 clean clips in "Gallery" (median=125, dark=85, bright=165) + 1 salvaged (160) adjacent to
    # the bright clip (165) + 1 separate set ("Rooftop", 185).
    _make_solid_mp4(tmp_path / "clips" / "s1.mp4", (125, 125, 125), frames=36)  # median anchor
    _make_solid_mp4(tmp_path / "clips" / "s2.mp4", (85, 85, 85), frames=36)
    _make_solid_mp4(tmp_path / "clips" / "s3.mp4", (165, 165, 165), frames=36)
    _make_solid_mp4(tmp_path / "clips" / "s4.mp4", (160, 160, 160), frames=36)  # salvaged
    _make_solid_mp4(tmp_path / "clips" / "s5.mp4", (185, 185, 185), frames=36)  # other set

    shots = [
        _make_shot("s001", 0, 0.0, 1.5, setting="Gallery", video_path="clips/s1.mp4"),
        _make_shot("s002", 1, 1.5, 3.0, setting="Gallery", video_path="clips/s2.mp4"),
        _make_shot("s003", 2, 3.0, 4.5, setting="Gallery", video_path="clips/s3.mp4"),
        _make_shot(
            "s004", 3, 4.5, 6.0, setting="Gallery", video_path="clips/s4.mp4", grade_salvaged=True
        ),
        _make_shot("s005", 4, 6.0, 7.5, setting="Rooftop", video_path="clips/s5.mp4"),
    ]
    manifest = Manifest(title="SetMatch", duration=7.5, fps=24, shots=shots)
    cfg = ProjectConfig(
        title="SetMatch",
        video=VideoConfig(
            width=64,
            height=64,
            fps=24,
            encoder="libx264",
            same_set_color_match=True,
            duplicate_clip_guard=False,
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    out = tmp_path / "output" / "out.mp4"
    assemble(project, manifest, out, force=True)

    # Sample mid-clip frame of each 36-frame shot: 18, 54, 90, 126, 162
    lumas = [
        float(np.mean(_extract_frame_rgb(out, f, tmp_path, "sm"))) for f in (18, 54, 90, 126, 162)
    ]
    anchor_luma = lumas[0]
    assert abs(anchor_luma - 125.0) <= 6.0
    # Dark s2 (85) pulled upward and bright s3 (165) pulled downward toward median anchor (125)
    assert lumas[1] > 100.0, lumas
    assert lumas[2] < 150.0, lumas
    # Salvaged s4 (160) sat right next to bright s3 (165) but converged downward to median anchor
    # s1 (125) instead of matching un-normalized s3 (165).
    assert abs(lumas[3] - anchor_luma) <= 10.0, lumas
    # Separate setting s5 (185) remained untouched
    assert abs(lumas[4] - 185.0) <= 8.0, lumas


@needs_ffmpeg
def test_e2e_post_concat_halation_grain_and_deferred_letterbox_bt709(tmp_path: Path) -> None:
    _write_silent_wav(tmp_path / "inputs" / "mix.wav", duration=2.0)
    _make_box_mp4(
        tmp_path / "clips" / "s1.mp4", width=160, height=90, box_w=40, box_h=30, frames=24
    )
    _make_box_mp4(
        tmp_path / "clips" / "s2.mp4", width=160, height=90, box_w=40, box_h=30, frames=24
    )

    shots = [
        _make_shot("s001", 0, 0.0, 1.0, video_path="clips/s1.mp4"),
        _make_shot("s002", 1, 1.0, 2.0, video_path="clips/s2.mp4"),
    ]
    manifest = Manifest(title="Halation", duration=2.0, fps=24, shots=shots)
    cfg = ProjectConfig(
        title="Halation",
        video=VideoConfig(
            width=160,
            height=90,
            fps=24,
            encoder="libx264",
            color_grade="warm_35mm",
            halation_strength=0.9,
            film_grain=2.5,
            letterbox_aspect="2.39:1",
            duplicate_clip_guard=False,
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    out = tmp_path / "output" / "out.mp4"
    assemble(project, manifest, out, force=True)

    assert _frame_count(out) == 48
    frame = _extract_frame_rgb(out, 12, tmp_path, "hal")
    # Just outside the bright white box (x=57, y=45) must show warm red-weighted halation glow
    glow_patch = frame[42:48, 55:59].mean(axis=(0, 1))
    assert glow_patch[0] > 6.0 and glow_patch[0] > glow_patch[2], glow_patch.tolist()
    # Top letterbox matte bar (row 0..4) must stay pure black (deferred after halation & grain)
    assert float(frame[:4, :, :].max()) <= 3.0

    # Verify explicit BT.709 color tags
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_space,color_primaries,color_transfer,color_range",
                "-of",
                "json",
                str(out),
            ],
            text=True,
        )
    )["streams"][0]
    assert probe["color_space"] == "bt709"
    assert probe["color_primaries"] == "bt709"
    assert probe["color_transfer"] == "bt709"
    assert probe["color_range"] == "tv"


@needs_ffmpeg
def test_e2e_static_micro_push_zooms_only_static_clips_on_rational_fps(tmp_path: Path) -> None:
    _write_silent_wav(tmp_path / "inputs" / "mix.wav", duration=2.5)
    _make_box_mp4(
        tmp_path / "clips" / "s1.mp4",
        width=160,
        height=90,
        box_w=40,
        box_h=40,
        frames=30,
        fps_expr="24000/1001",
    )
    _make_box_mp4(
        tmp_path / "clips" / "s2.mp4",
        width=160,
        height=90,
        box_w=40,
        box_h=40,
        frames=30,
        fps_expr="24000/1001",
    )

    shots = [
        _make_shot("s001", 0, 0.0, 1.0, video_path="clips/s1.mp4", camera_move=CameraMove.STATIC),
        _make_shot("s002", 1, 1.0, 2.0, video_path="clips/s2.mp4", camera_move=CameraMove.PAN_LEFT),
    ]
    manifest = Manifest(
        title="Push",
        duration=2.0,
        fps=24,
        fps_rational="24000/1001",
        shots=shots,
    )
    cfg = ProjectConfig(
        title="Push",
        video=VideoConfig(
            width=160,
            height=90,
            fps=24,
            fps_rational="24000/1001",
            encoder="libx264",
            static_micro_push=0.08,
            duplicate_clip_guard=False,
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    out = tmp_path / "output" / "out.mp4"
    assemble(project, manifest, out, force=True)

    total = _frame_count(out)
    assert total == 48
    # Shot 1 (frames 0..23): centered white box widens smoothly from 40px -> ~43px
    s1_start = _extract_frame_rgb(out, 0, tmp_path, "push")
    s1_end = _extract_frame_rgb(out, 23, tmp_path, "push")
    w1_start = int((s1_start[45, :, 0] > 128).sum())
    w1_end = int((s1_end[45, :, 0] > 128).sum())
    assert w1_end >= w1_start + 2, (w1_start, w1_end)

    # Shot 2 (frames 24..47, PAN_LEFT): box stays unzoomed across the shot
    s2_start = _extract_frame_rgb(out, 24, tmp_path, "push")
    s2_end = _extract_frame_rgb(out, 47, tmp_path, "push")
    w2_start = int((s2_start[45, :, 0] > 128).sum())
    w2_end = int((s2_end[45, :, 0] > 128).sum())
    assert w2_end == w2_start, (w2_start, w2_end)


@needs_ffmpeg
def test_e2e_section_transition_dip_black_applies_only_on_section_boundary(
    tmp_path: Path,
) -> None:
    _write_silent_wav(tmp_path / "inputs" / "mix.wav", duration=4.5)
    # Give every clip generous tail handle frames (60 frames for 1.5s=36 played + 24 tail)
    for name in ("s1", "s2", "s3"):
        _make_solid_mp4(tmp_path / "clips" / f"{name}.mp4", (230, 230, 230), frames=60)

    shots = [
        _make_shot(
            "s001", 0, 0.0, 1.5, section="Verse 1", video_path="clips/s1.mp4", tail_handle=0.5
        ),
        _make_shot(
            "s002", 1, 1.5, 3.0, section="Verse 1", video_path="clips/s2.mp4", tail_handle=0.5
        ),
        _make_shot(
            "s003", 2, 3.0, 4.5, section="Chorus", video_path="clips/s3.mp4", tail_handle=0.5
        ),
    ]
    manifest = Manifest(title="Dip", duration=4.5, fps=24, shots=shots)
    cfg = ProjectConfig(
        title="Dip",
        video=VideoConfig(
            width=64,
            height=64,
            fps=24,
            encoder="libx264",
            section_transition="dip_black",
            transition_seconds=0.35,
            duplicate_clip_guard=False,
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    out = tmp_path / "output" / "out.mp4"
    assemble(project, manifest, out, force=True)

    assert _frame_count(out) == 108  # exact 4.5s * 24fps conserved
    # Intra-section cut around frame 36 (Verse 1 -> Verse 1) stays bright white (hard cut)
    intra_min = min(
        float(np.mean(_extract_frame_rgb(out, f, tmp_path, "dip"))) for f in range(33, 40)
    )
    assert intra_min > 200.0, intra_min
    # Section boundary around frame 72 (Verse 1 -> Chorus) visibly dips to black (< 40 luma)
    boundary_min = min(
        float(np.mean(_extract_frame_rgb(out, f, tmp_path, "dip"))) for f in range(70, 82)
    )
    assert boundary_min < 40.0, boundary_min
