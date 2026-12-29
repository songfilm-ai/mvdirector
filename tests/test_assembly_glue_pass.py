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
    _supersampled_zoompan_filter,
    assemble,
    clip_command,
    halation_filter,
    plan_clips,
    plan_upscale_windows,
    resolve_section_transition,
    same_set_color_references,
    static_micro_push_filter,
    still_ken_burns_filter,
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


# ---------------------------------------------------------------------------
# 6. Blind peer review & QA audit regression tests
# ---------------------------------------------------------------------------


def test_section_transition_strips_duet_singer_qualifiers_and_handles_pre_chorus_and_dance_pop(
    tmp_path: Path,
) -> None:
    src = tmp_path / "x.mp4"
    src.write_bytes(b"0")
    duet_a = ClipPlan("s001", 48, src, True, 0.0, section="Chorus: Singer A", intensity=0.8)
    duet_b = ClipPlan("s002", 48, src, True, 0.0, section="Chorus: Singer B", intensity=0.8)
    assert (
        resolve_section_transition(duet_a, duet_b, VideoConfig(section_transition="dip_black"))
        is None
    )
    assert (
        resolve_section_transition(
            duet_a, duet_b, VideoConfig(section_transition="auto"), assembly_genre="pop"
        )
        is None
    )

    verse = ClipPlan("s003", 48, src, True, 0.0, section="Verse 1", intensity=0.45)
    pre_chorus = ClipPlan("s004", 48, src, True, 0.0, section="Pre-Chorus", intensity=0.55)
    chorus = ClipPlan("s005", 48, src, True, 0.0, section="Chorus", intensity=0.90)
    auto_cfg = VideoConfig(section_transition="auto")
    # Pre-Chorus must NOT trigger a premature chorus flash
    assert resolve_section_transition(verse, pre_chorus, auto_cfg, assembly_genre="pop") != "flash"
    # Canonical dance_pop genre triggers flash on Chorus
    assert (
        resolve_section_transition(pre_chorus, chorus, auto_cfg, assembly_genre="dance_pop")
        == "flash"
    )


def test_static_micro_push_rejects_hostile_fps_and_excludes_driving_override_and_flf2v(
    tmp_path: Path,
) -> None:
    assert (
        static_micro_push_filter(0.04, frames=48, width=160, height=90, fps_expr="24,drawtext=x=1")
        is None
    )
    clip = tmp_path / "clips" / "a.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"0")
    s_driving = _make_shot(
        "s001", 0, 0.0, 2.0, video_path="clips/a.mp4", camera_move=CameraMove.STATIC
    )
    s_driving.driving_video = "inputs/drive.mp4"
    s_override = _make_shot(
        "s002", 1, 2.0, 4.0, video_path="clips/a.mp4", camera_move=CameraMove.STATIC
    )
    s_override.video.prompt_override = "Fast handheld tracking pan across the stage."
    s_flf = _make_shot(
        "s003",
        2,
        4.0,
        6.0,
        video_path="clips/a.mp4",
        camera_move=CameraMove.STATIC,
        end_frame_path="assets/stills/s003_end.png",
    )
    manifest = Manifest(title="Guards", duration=6.0, fps=24, shots=[s_driving, s_override, s_flf])
    plans = plan_clips(Project(root=tmp_path, config=ProjectConfig(title="Guards")), manifest, True)
    assert [p.static_camera for p in plans] == [False, False, False]


def test_same_set_color_references_never_selects_or_independently_shifts_continue_clip(
    tmp_path: Path,
) -> None:
    src = tmp_path / "x.mp4"
    src.write_bytes(b"0")
    shots = [
        _make_shot("s001", 0, 0.0, 2.0, setting="Hall", video_path="x.mp4"),
        _make_shot("s002", 1, 2.0, 4.0, setting="Hall", video_path="x.mp4"),
        _make_shot(
            "s003",
            2,
            4.0,
            6.0,
            setting="Hall",
            video_path="x.mp4",
            continuity=ContinuityMode.CONTINUE,
        ),
    ]
    manifest = Manifest(title="Cont", duration=6.0, fps=24, shots=shots)
    plans = [
        ClipPlan("s001", 48, src, True, 0.0),
        ClipPlan("s002", 48, src, True, 0.0),
        ClipPlan("s003", 48, src, True, 0.0, continuity=ContinuityMode.CONTINUE),
    ]
    samples = {
        "s001": [np.full((16, 16, 3), 60, dtype=np.uint8)],
        "s002": [np.full((16, 16, 3), 180, dtype=np.uint8)],
        "s003": [np.full((16, 16, 3), 120, dtype=np.uint8)],
    }
    refs = same_set_color_references(plans, manifest, samples)
    # s003 (CONTINUE) must neither be picked as anchor nor receive an independent match entry
    assert refs == {1: 0}
    assert 2 not in refs


def test_short_section_ending_shot_retains_tail_handle_when_section_transition_enabled() -> None:
    from mvdirector.planning.planner import _is_section_boundary_for_handles, _shot_handles

    assert _is_section_boundary_for_handles("Verse 1", "Chorus") is True
    assert _is_section_boundary_for_handles("Chorus: Singer A", "Chorus: Singer B") is False
    _, tail_off = _shot_handles(1.2, 0.5, transition_in="cut", transition_out="cut")
    _, tail_on = _shot_handles(
        1.2, 0.5, transition_in="cut", transition_out="cut", keep_tail_handle=True
    )
    assert tail_off == 0.0
    assert tail_on == 0.5


@needs_ffmpeg
@pytest.mark.parametrize("drift_corr", [False, True])
def test_e2e_same_set_color_match_preserves_continue_seam_without_pop(
    tmp_path: Path, drift_corr: bool
) -> None:
    _write_silent_wav(tmp_path / "inputs" / "mix.wav", duration=4.5)
    _make_solid_mp4(tmp_path / "clips" / "s1.mp4", (125, 125, 125), frames=36)
    _make_solid_mp4(tmp_path / "clips" / "s2.mp4", (85, 85, 85), frames=36)
    _make_solid_mp4(tmp_path / "clips" / "s3.mp4", (85, 85, 85), frames=36)

    s3 = _make_shot(
        "s003",
        2,
        3.0,
        4.5,
        setting="Hall",
        video_path="clips/s3.mp4",
        continuity=ContinuityMode.CONTINUE,
    )
    # Real CONTINUE handoff shots carry a HANDOFF still so clip_timing preserves CONTINUE.
    s3.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.HANDOFF,
                seed=1,
                prompt="handoff",
                path="clips/s3_handoff.png",
            )
        ],
    )
    shots = [
        _make_shot("s001", 0, 0.0, 1.5, setting="Hall", video_path="clips/s1.mp4"),
        _make_shot("s002", 1, 1.5, 3.0, setting="Hall", video_path="clips/s2.mp4"),
        s3,
    ]
    manifest = Manifest(title="ContE2E", duration=4.5, fps=24, shots=shots)
    cfg = ProjectConfig(
        title="ContE2E",
        video=VideoConfig(
            width=64,
            height=64,
            fps=24,
            encoder="libx264",
            same_set_color_match=True,
            color_drift_correction=drift_corr,
            duplicate_clip_guard=False,
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    out = tmp_path / "output" / "out.mp4"
    assemble(project, manifest, out, force=True)

    # Last frame of s002 (frame 71) and first frame of CONTINUE s003 (frame 72) must match tightly
    end_s2 = float(np.mean(_extract_frame_rgb(out, 71, tmp_path, f"c_{drift_corr}")))
    start_s3 = float(np.mean(_extract_frame_rgb(out, 72, tmp_path, f"c_{drift_corr}")))
    assert end_s2 > 98.0  # s002 shifted up toward s001 anchor (125)
    assert abs(start_s3 - end_s2) <= 3.0, (end_s2, start_s3)


@needs_ffmpeg
def test_qa_stress_parallel_assembly_glue_all_features_enabled(tmp_path: Path) -> None:
    """Stress test: 16 shots across 3 sets, CONTINUE chains, 4 workers, all glue passes active."""
    n_shots = 16
    shot_dur = 1.25  # 30 frames @ 24fps
    total_dur = n_shots * shot_dur
    _write_silent_wav(tmp_path / "inputs" / "mix.wav", duration=total_dur)

    sets = ["Studio A", "Hall B", "Rooftop C"]
    sections = ["Verse 1", "Verse 1", "Chorus", "Chorus"]
    shots: list[Shot] = []
    for i in range(n_shots):
        sid = f"s{i + 1:03d}"
        luma = 90 + ((i * 23) % 85)
        clip_rel = f"clips/{sid}.mp4"
        _make_solid_mp4(tmp_path / clip_rel, (luma, luma, luma), frames=45)
        is_cont = i in (3, 7)
        s = _make_shot(
            sid,
            i,
            round(i * shot_dur, 3),
            round((i + 1) * shot_dur, 3),
            setting=sets[i % len(sets)],
            section=sections[(i // 4) % len(sections)],
            intensity=0.85 if "Chorus" in sections[(i // 4) % len(sections)] else 0.4,
            video_path=clip_rel,
            tail_handle=0.5,
            continuity=ContinuityMode.CONTINUE if is_cont else ContinuityMode.CUT,
            camera_move=CameraMove.STATIC if i % 2 == 0 else CameraMove.PAN_LEFT,
        )
        if is_cont:
            s.still = AssetState(
                status=AssetStatus.PASSED,
                selected_attempt=1,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.HANDOFF,
                        seed=1,
                        prompt="handoff",
                        path=f"clips/{sid}_handoff.png",
                    )
                ],
            )
        shots.append(s)

    manifest = Manifest(title="StressGlue", duration=total_dur, fps=24, shots=shots)
    cfg = ProjectConfig(
        title="StressGlue",
        video=VideoConfig(
            width=64,
            height=64,
            fps=24,
            encoder="libx264",
            same_set_color_match=True,
            halation_strength=0.20,
            film_grain=3.0,
            static_micro_push=0.04,
            section_transition="auto",
            transition_seconds=0.25,
            color_grade="neutral_film",
            assembly_workers=4,
            duplicate_clip_guard=False,
        ),
    )
    project = Project(root=tmp_path, config=cfg)
    out = tmp_path / "output" / "stress.mp4"
    assemble(project, manifest, out, force=True)

    assert out.exists() and out.stat().st_size > 0
    assert _frame_count(out) == n_shots * 30


def test_qa_adversarial_filter_inputs_rejected_cleanly() -> None:
    """Adversarial / malformed values for glue filters never emit unsafe filtergraph tokens."""
    for bad_fps in (
        "24;system(id)",
        "24,scale=1:1",
        "24\nformat=gray",
        "24\n",
        "2\u0664",
        "24/1\u0660",
        "0",
        "-24",
        "24/0",
        "",
    ):
        assert (
            static_micro_push_filter(0.05, frames=60, width=640, height=360, fps_expr=bad_fps)
            is None
        )
        assert still_ken_burns_filter(frames=60, width=640, height=360, fps_expr=bad_fps) is None
    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.5, True, False):
        assert halation_filter(bad_val, width=640, height=360) is None  # type: ignore[arg-type]
        assert (
            static_micro_push_filter(bad_val, frames=60, width=640, height=360, fps_expr="24")
            is None
        )  # type: ignore[arg-type]
    assert static_micro_push_filter("0.05", frames=60, width=640, height=360, fps_expr="24") is None  # type: ignore[arg-type]
    for bad_dim in (0, 1, -640, 16385, True, False, 640.5, "640;id"):
        assert (
            static_micro_push_filter(0.05, frames=60, width=bad_dim, height=360, fps_expr="24")  # type: ignore[arg-type]
            is None
        )
        assert (
            still_ken_burns_filter(frames=60, width=bad_dim, height=360, fps_expr="24")  # type: ignore[arg-type]
            is None
        )
        assert (
            still_ken_burns_filter(frames=60, width=640, height=bad_dim, fps_expr="24")  # type: ignore[arg-type]
            is None
        )
    for bad_frames in (-1, 0, 1, True, False, 48.5, "48"):
        assert (
            still_ken_burns_filter(frames=bad_frames, width=640, height=360, fps_expr="24") is None
        )  # type: ignore[arg-type]
    for bad_zoom_expr in (
        "",
        "1+0.06'evil",
        "1+0.06;scale=1:1",
        "1+0.06:d=99",
        "1+0.06[out]",
        "1+0.06\\n",
        "1+0.06\n",
        "1+0.06\nscale=1:1",
        "1\x00",
    ):
        assert (
            _supersampled_zoompan_filter(bad_zoom_expr, width=640, height=360, fps_expr="24")
            is None
        )
    assert halation_filter(0.2, width=True, height=360) is None  # type: ignore[arg-type]
    assert static_micro_push_filter(0.05, frames=True, width=640, height=360, fps_expr="24") is None  # type: ignore[arg-type]
    assert static_micro_push_filter(1e-6, frames=60, width=640, height=360, fps_expr="24") is None


def test_still_ken_burns_filter_supersampling_bounds_and_clip_command_guards(
    tmp_path: Path,
) -> None:
    """Shared bounded supersampling (4x <= 2048, 2x <= 8192, 1x <= 16384) applies cleanly."""
    cases = [
        (640, 360, 4),
        (1280, 720, 4),
        (1920, 1080, 4),
        (1080, 1920, 4),
        (2048, 1152, 4),
        (1152, 2048, 4),
        (2049, 1080, 2),
        (1080, 2049, 2),
        (3840, 2160, 2),
        (2160, 3840, 2),
        (7680, 4320, 2),
        (8192, 4320, 2),
        (8193, 4320, 1),
        (16384, 4320, 1),
    ]
    for width, height, factor in cases:
        kb = still_ken_burns_filter(frames=48, width=width, height=height, fps_expr="24")
        push = static_micro_push_filter(0.04, frames=48, width=width, height=height, fps_expr="24")
        assert kb is not None and push is not None
        if factor > 1:
            assert width * factor <= 16384 and height * factor <= 16384
            assert kb.startswith(
                f"scale={width * factor}:{height * factor}:"
                f"flags=bicubic:{media.SDR_BT709_SCALE_OPTS},format=yuv444p,zoompan="
            )
            assert push.startswith(
                f"scale={width * factor}:{height * factor}:flags=bicubic,format=yuv444p,zoompan="
            )
        else:
            assert kb.startswith(
                f"scale=flags=accurate_rnd:{media.SDR_BT709_SCALE_OPTS},format=yuv444p,zoompan="
            )
            assert push.startswith("format=yuv444p,zoompan=")
        assert f"s={width}x{height}:fps=24,setsar=1" in kb
        assert f"s={width}x{height}:fps=24,setsar=1" in push

    still = tmp_path / "still.png"
    mask = tmp_path / "mask.png"
    still.write_bytes(b"0")
    mask.write_bytes(b"0")
    out = tmp_path / "out.mp4"

    # Standard still clip gets supersampled Ken Burns with extra_frames folded into denom.
    cmd = clip_command(
        ClipPlan("s001", 48, still, False, 0.0),
        out,
        640,
        360,
        Fraction(24000, 1001),
        extra_frames=12,
    )
    vf = cmd[cmd.index("-vf") + 1]
    assert f"scale=2560:1440:flags=bicubic:{media.SDR_BT709_SCALE_OPTS},format=yuv444p," in vf
    assert "zoompan=z='1+0.06*min(on/59,1)':d=1:" in vf
    assert "s=640x360:fps=24000/1001,setsar=1" in vf

    # 2-frame still applies Ken Burns with denom=1.
    cmd_2f = clip_command(ClipPlan("s002", 2, still, False, 0.0), out, 320, 180, 24)
    vf_2f = cmd_2f[cmd_2f.index("-vf") + 1]
    assert "scale=1280:720:flags=bicubic:" in vf_2f
    assert "zoompan=z='1+0.06*min(on/1,1)'" in vf_2f

    # 4K still caps pre-scale at 2x (7680x4320 <= 16384 px).
    cmd_4k = clip_command(ClipPlan("s003", 24, still, False, 0.0), out, 3840, 2160, 24)
    assert "scale=7680:4320:flags=bicubic:" in cmd_4k[cmd_4k.index("-vf") + 1]

    # 1-frame still and post-recolor masked still skip zoompan.
    cmd_1f = clip_command(ClipPlan("s004", 1, still, False, 0.0), out, 320, 180, 24)
    assert "zoompan=" not in cmd_1f[cmd_1f.index("-vf") + 1]
    cmd_mask = clip_command(
        ClipPlan(
            "s005",
            24,
            still,
            False,
            0.0,
            post_recolor_mask=mask,
            post_recolor_hex="#ff0000",
        ),
        out,
        320,
        180,
        24,
    )
    assert "zoompan=" not in " ".join(cmd_mask)


def _blob_track_from_video(video: Path, *, width: int, height: int) -> np.ndarray:
    """Decode ``video`` raw luma plane and return per-frame (x, y) centroid of the bright blob."""
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            "extractplanes=y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width).astype(np.float64)
    bg = float(np.median(frames[:, -16:, -16:]))
    # Threshold above background so 1-LSB encoder/dither noise across hundreds of thousands of
    # black pixels cannot bias the global centroid across FFmpeg / libswscale versions.
    fg = np.where(frames > bg + 4.0, frames - bg, 0.0)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    weights = fg.sum(axis=(1, 2))
    return np.stack(
        [(fg * xx).sum(axis=(1, 2)) / weights, (fg * yy).sum(axis=(1, 2)) / weights],
        axis=1,
    )


def _write_offcenter_blob_png(
    path: Path, *, width: int = 640, height: int = 360, sigma: float | None = None
) -> Path:
    """Write a static off-center Gaussian blob PNG for sub-pixel motion tracking."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    cx0, cy0 = width * 0.2, height * 0.25
    rad = sigma if sigma is not None else max(4.0, min(width, height) * (6.0 / 360.0))
    blob = np.exp(-(((xx - cx0) ** 2) + ((yy - cy0) ** 2)) / (2.0 * rad**2))
    img = np.clip(blob * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([img] * 3, axis=-1)).save(path)
    return path


def _push_blob_track(tmp_path: Path, vf: str, *, width: int = 640, height: int = 360) -> np.ndarray:
    """Render a static off-center Gaussian blob through ``vf``; return its per-frame centroid."""
    still = _write_offcenter_blob_png(tmp_path / "blob.png", width=width, height=height)
    out = tmp_path / "push.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            str(still),
            "-frames:v",
            "48",
            "-vf",
            f"{vf},extractplanes=y",
            "-c:v",
            "ffv1",
            str(out),
        ],
        check=True,
    )
    return _blob_track_from_video(out, width=width, height=height)


@needs_ffmpeg
def test_static_micro_push_moves_smoothly_without_integer_crop_jitter(tmp_path: Path) -> None:
    # Review fix: zoompan crops at whole pixels, so an unsupersampled slow push steps back and
    # forth. The supersampled filter must move an off-center point outward monotonically.
    vf = static_micro_push_filter(0.04, frames=48, width=640, height=360, fps_expr="24")
    assert vf is not None and vf.startswith("scale=2560:1440:flags=bicubic,format=yuv444p,zoompan=")
    track = _push_blob_track(tmp_path, vf)
    steps = np.diff(track, axis=0)
    # The blob sits up-left of center, so a push-in moves it further up-left every frame.
    # (Measured: supersampled max backward step ~0.07 px, step-to-step change ~0.28 px.)
    assert np.all(steps[:, 0] <= 0.1) and np.all(steps[:, 1] <= 0.1)
    assert float(np.abs(np.diff(steps, axis=0)).max()) < 0.4

    naive = "format=yuv444p,zoompan=" + vf.split("zoompan=", 1)[1]
    naive_steps = np.diff(_push_blob_track(tmp_path, naive), axis=0)
    # The un-supersampled crop jitters (~1.0 px step-to-step change on the same input).
    assert float(np.abs(np.diff(naive_steps, axis=0)).max()) > 0.6


@needs_ffmpeg
def test_still_ken_burns_clip_command_moves_smoothly_without_integer_crop_jitter(
    tmp_path: Path,
) -> None:
    """Composed still-image ``clip_command`` Ken Burns moves smoothly without crop jitter."""
    width, height, frames = 640, 360, 48
    still = _write_offcenter_blob_png(tmp_path / "still_blob.png", width=width, height=height)
    out = tmp_path / "still_kb.mp4"
    plan = ClipPlan("s001", frames, still, False, 0.0)
    cmd = clip_command(plan, out, width, height, 24)
    media.run(cmd)

    info = media.probe(out)
    assert info.width == width and info.height == height
    assert _frame_count(out) == frames

    track = _blob_track_from_video(out, width=width, height=height)
    assert len(track) == frames
    steps = np.diff(track, axis=0)
    # Up-left blob moves steadily outward in both axes with sub-pixel step-to-step stability.
    assert float(track[-1, 0] - track[0, 0]) < -9.0
    assert float(track[-1, 1] - track[0, 1]) < -4.0
    assert np.all(steps[:, 0] <= 0.1) and np.all(steps[:, 1] <= 0.1)
    assert float(np.abs(np.diff(steps, axis=0)).max()) < 0.45

    # Compare against the unsupersampled zoompan filter in the exact same clip_command pipeline.
    naive_out = tmp_path / "still_kb_naive.mp4"
    naive_cmd = list(cmd)
    vf_idx = naive_cmd.index("-vf") + 1
    kb_vf = still_ken_burns_filter(frames=frames, width=width, height=height, fps_expr="24")
    assert kb_vf is not None
    naive_zp = "zoompan=" + kb_vf.split("zoompan=", 1)[1]
    naive_cmd[vf_idx] = naive_cmd[vf_idx].replace(kb_vf, naive_zp)
    naive_cmd[-1] = str(naive_out.resolve())
    media.run(naive_cmd)

    naive_steps = np.diff(_blob_track_from_video(naive_out, width=width, height=height), axis=0)
    # Native-resolution yuv420p zoompan jumps by ~2 px every crop step on the exact same clip.
    assert float(np.abs(np.diff(naive_steps, axis=0)).max()) > 1.5


@needs_ffmpeg
def test_still_ken_burns_boundary_geometries_portrait_odd_source_rational_and_2x(
    tmp_path: Path,
) -> None:
    """Real FFmpeg boundary tests: portrait, odd source, 2-frame, rational fps, and >2048px 2x."""
    # 1. Portrait output (360x640, 4x supersample) on rational 24000/1001 fps with smooth motion.
    portrait_still = _write_offcenter_blob_png(tmp_path / "portrait.png", width=360, height=640)
    portrait_out = tmp_path / "portrait.mp4"
    media.run(
        clip_command(
            ClipPlan("p001", 24, portrait_still, False, 0.0),
            portrait_out,
            360,
            640,
            Fraction(24000, 1001),
        )
    )
    p_info = media.probe(portrait_out)
    assert p_info.width == 360 and p_info.height == 640
    assert _frame_count(portrait_out) == 24
    p_steps = np.diff(_blob_track_from_video(portrait_out, width=360, height=640), axis=0)
    assert np.all(p_steps[:, 0] <= 0.1) and np.all(p_steps[:, 1] <= 0.1)
    assert float(np.abs(np.diff(p_steps, axis=0)).max()) < 0.45

    # 2. Odd-sized RGBA source still padded into even output, plus 1-frame and 2-frame durations.
    odd_still = tmp_path / "odd_rgba.png"
    Image.new("RGBA", (333, 217), (190, 110, 70, 255)).save(odd_still)
    for n_frames in (1, 2):
        out = tmp_path / f"odd_{n_frames}f.mp4"
        media.run(
            clip_command(
                ClipPlan(f"o{n_frames}", n_frames, odd_still, False, 0.0), out, 320, 180, 24
            )
        )
        assert _frame_count(out) == n_frames
        o_info = media.probe(out)
        assert o_info.width == 320 and o_info.height == 180

    # 3. >2048 px width triggers 2x supersample (4100x2308) and stays sub-pixel smooth.
    hi_w, hi_h, hi_frames = 2050, 1154, 16
    hi_still = _write_offcenter_blob_png(tmp_path / "hi.png", width=hi_w, height=hi_h, sigma=12.0)
    hi_out = tmp_path / "hi.mp4"
    hi_cmd = clip_command(
        ClipPlan("h001", hi_frames, hi_still, False, 0.0),
        hi_out,
        hi_w,
        hi_h,
        24,
        encode_args=media.encode_args_for("libx264", draft=True),
    )
    assert "scale=4100:2308:flags=bicubic:" in hi_cmd[hi_cmd.index("-vf") + 1]
    media.run(hi_cmd)
    assert _frame_count(hi_out) == hi_frames
    hi_steps = np.diff(_blob_track_from_video(hi_out, width=hi_w, height=hi_h), axis=0)
    assert np.all(hi_steps[:, 0] <= 0.1) and np.all(hi_steps[:, 1] <= 0.1)
    # At 2x supersampling, whole-canvas-pixel crop quantization is 0.5 px (vs ~2.0 px unsupersampled
    # yuv420p), so step-to-step acceleration stays strictly sub-pixel (< 1.0 px even at draft CRF).
    assert float(np.abs(np.diff(hi_steps, axis=0)).max()) < 1.0


@needs_ffmpeg
def test_still_ken_burns_preserves_bt709_tags_and_rgb_fidelity(tmp_path: Path) -> None:
    """Supersampled still Ken Burns preserves BT.709 color tags and RGB fidelity on RGB/RGBA."""
    w, h = 320, 180
    bars = np.zeros((h, w, 3), dtype=np.uint8)
    expected_bars = [
        (40, (235, 16, 16)),
        (120, (16, 235, 16)),
        (200, (16, 16, 235)),
        (280, (235, 235, 16)),
    ]
    bars[:, :80] = expected_bars[0][1]
    bars[:, 80:160] = expected_bars[1][1]
    bars[:, 160:240] = expected_bars[2][1]
    bars[:, 240:] = expected_bars[3][1]
    rgb_still = tmp_path / "bars_rgb.png"
    Image.fromarray(bars).save(rgb_still)

    rgba_color = (210, 110, 45)
    rgba_still = tmp_path / "swatch_rgba.png"
    Image.new("RGBA", (w, h), (*rgba_color, 255)).save(rgba_still)

    for stem, still, samples in (
        ("rgb", rgb_still, expected_bars),
        ("rgba", rgba_still, [(160, rgba_color)]),
    ):
        out = tmp_path / f"kb_{stem}.mp4"
        media.run(clip_command(ClipPlan(f"c_{stem}", 12, still, False, 0.0), out, w, h, 24))
        probe = json.loads(
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=color_range,color_space,color_primaries,color_transfer",
                    "-of",
                    "json",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )["streams"][0]
        assert probe["color_range"] == "tv"
        assert probe["color_space"] == "bt709"
        assert probe["color_primaries"] == "bt709"
        assert probe["color_transfer"] == "bt709"

        raw_rgb = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(out),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            check=True,
            capture_output=True,
        ).stdout
        frame0 = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(h, w, 3)
        for sample_x, expected_rgb in samples:
            got = tuple(int(v) for v in frame0[h // 2, sample_x])
            delta = max(abs(a - b) for a, b in zip(got, expected_rgb, strict=True))
            assert delta <= 4, f"{stem} x={sample_x}: got={got} expected={expected_rgb}"
