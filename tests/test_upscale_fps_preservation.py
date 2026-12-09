# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for preserving source clip FPS across spatial upscaling and avoiding tail freezes."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from unittest.mock import patch

from mvdirector import media
from mvdirector.assemble import assemble
from mvdirector.comfy.client import ComfyClient
from mvdirector.generation import upscale
from mvdirector.generation.runner import load_templates
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    QCReport,
    RetryStrategy,
    ReviewDecision,
)
from mvdirector.planning.planner import build_manifest
from tests.conftest import FakeComfy, needs_ffmpeg, write_upscale_workflow


def _make_clip(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 16,
    frames: int = 48,
    with_audio: bool = False,
) -> Path:
    """Create a moving test pattern clip with exact ``frames`` at ``fps``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = frames / fps
    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s={width}x{height}:r={fps}:d={duration:.6f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=f=440:r=44100:d={duration:.6f}"])
    cmd.extend(
        [
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def _make_misstamped_upscale(
    src: Path, dst: Path, *, stamped_fps: int = 24, width: int = 640, height: int = 360
) -> Path:
    """Simulate a spatial upscaler that keeps the exact input frame count but stamps wrong FPS."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vf",
            f"scale={width}:{height}:flags=lanczos,setpts=N/({stamped_fps}*TB)",
            "-r",
            str(stamped_fps),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ],
        check=True,
    )
    return dst


def test_effective_upscale_fps_handles_integer_fractional_and_invalid_values() -> None:
    def _info(fps: float | None) -> media.MediaInfo:
        return media.MediaInfo(
            duration=3.0, width=960, height=544, fps=fps, nb_frames=48, has_audio=False
        )

    assert upscale._effective_upscale_fps(_info(16.0), 24) == 16
    assert type(upscale._effective_upscale_fps(_info(16.0001), 24)) is int
    assert upscale._effective_upscale_fps(_info(24000 / 1001), 24) == round(24000 / 1001, 6)
    assert upscale._effective_upscale_fps(_info(None), 24) == 24
    assert upscale._effective_upscale_fps(_info(0.0), 24) == 24
    assert upscale._effective_upscale_fps(_info(-16.0), 24) == 24
    assert upscale._effective_upscale_fps(_info(math.nan), 24) == 24
    assert upscale._effective_upscale_fps(_info(math.inf), 24) == 24
    assert upscale._effective_upscale_fps(_info(0.001), 24) == 24
    assert upscale._effective_upscale_fps(_info(90000.0), 24) == 24
    assert upscale._effective_upscale_fps(None, 24) == 24


@needs_ffmpeg
def test_preserve_source_fps_repairs_misstamped_spatial_upscale_and_keeps_audio(
    tmp_path: Path,
) -> None:
    raw = _make_clip(tmp_path / "raw_16fps.mp4", fps=16, frames=48, with_audio=True)
    buggy = _make_misstamped_upscale(raw, tmp_path / "buggy_24fps.mp4", stamped_fps=24)

    buggy_info = media.probe(buggy)
    assert buggy_info.fps is not None and abs(buggy_info.fps - 24.0) < 0.05
    assert abs(buggy_info.duration - 2.0) < 0.1

    changed = upscale.preserve_source_fps(raw, buggy, expected_fps=16.0)
    assert changed is True

    fixed_info = media.probe(buggy)
    assert fixed_info.fps is not None and abs(fixed_info.fps - 16.0) < 0.05
    assert fixed_info.nb_frames == 48
    assert abs(fixed_info.duration - 3.0) < 0.1
    assert fixed_info.has_audio is True

    # Second call is a zero-cost no-op (only ffprobe runs, never ffmpeg re-encode).
    with patch.object(media, "run", wraps=media.run) as run_spy:
        assert upscale.preserve_source_fps(raw, buggy, expected_fps=16.0) is False
        assert not any(call.args[0][0] == "ffmpeg" for call in run_spy.call_args_list)


@needs_ffmpeg
def test_preserve_source_fps_leaves_genuine_temporal_interpolation_untouched(
    tmp_path: Path,
) -> None:
    raw = _make_clip(tmp_path / "raw_16fps.mp4", fps=16, frames=32)
    # True 2x temporal interpolation: 32 frames @ 16fps (2.0s) -> 64 frames @ 32fps (2.0s).
    vfi = _make_clip(tmp_path / "vfi_32fps.mp4", width=640, height=360, fps=32, frames=64)

    with patch.object(media, "run", wraps=media.run) as run_spy:
        assert upscale.preserve_source_fps(raw, vfi, expected_fps=16.0) is False
        assert not any(call.args[0][0] == "ffmpeg" for call in run_spy.call_args_list)

    info = media.probe(vfi)
    assert info.fps is not None and abs(info.fps - 32.0) < 0.05
    assert info.nb_frames == 64


def test_preserve_source_fps_handles_missing_or_corrupt_files_without_leaking_temps(
    tmp_path: Path,
) -> None:
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real mp4")
    missing = tmp_path / "missing.mp4"
    assert upscale.preserve_source_fps(missing, corrupt, expected_fps=16.0) is False
    assert list(tmp_path.glob(".*_fps.*.mp4")) == []


@needs_ffmpeg
def test_upscale_videos_passes_source_fps_and_prevents_tail_freeze_in_assembly(
    project, analysis, tmp_path, sample_png
) -> None:
    project.config.video.fps = 24
    project.config.video.width = 640
    project.config.video.height = 360
    project.config.video.max_clip_seconds = 3.0
    project.config.review.mode = "strict"

    upscale_inputs = {
        "width": [{"node": "2", "field": "width"}],
        "height": [{"node": "2", "field": "height"}],
        "fps": [{"node": "2", "field": "fps"}],
        "seed": [{"node": "2", "field": "seed"}],
        "positive_prompt": [{"node": "1", "field": "text"}],
    }
    write_upscale_workflow(project, extra_inputs=upscale_inputs, length=25)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    # Use the first two shots: s001 at 16fps, s002 at 24fps (mixed-FPS project).
    manifest.shots = manifest.shots[:2]
    s1, s2 = manifest.shots
    s1.start, s1.end = 0.0, 3.0
    s2.start, s2.end = 3.0, 6.0
    s1.audio_slice.head_handle = 0.0
    s2.audio_slice.head_handle = 0.0

    raw_16 = _make_clip(tmp_path / "src16.mp4", width=320, height=180, fps=16, frames=48)
    raw_24 = _make_clip(tmp_path / "src24.mp4", width=320, height=180, fps=24, frames=72)
    # Simulate a buggy ComfyUI workflow that ignores params["fps"] and stamps 24fps on 48 frames.
    buggy_up_16 = _make_misstamped_upscale(
        raw_16, tmp_path / "buggy_up16.mp4", stamped_fps=24, width=640, height=360
    )
    ok_up_24 = _make_clip(tmp_path / "ok_up24.mp4", width=640, height=360, fps=24, frames=72)

    for idx, (shot, raw_clip) in enumerate([(s1, raw_16), (s2, raw_24)], start=1):
        still_p = project.asset_path(shot, AssetKind.STILL, 1)
        still_p.parent.mkdir(parents=True, exist_ok=True)
        still_p.write_bytes(sample_png)
        vid_p = project.asset_path(shot, AssetKind.VIDEO, 1)
        vid_p.parent.mkdir(parents=True, exist_ok=True)
        vid_p.write_bytes(raw_clip.read_bytes())
        shot.still = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts_allowed=4,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=idx,
                    prompt="still",
                    path=project.rel(still_p),
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
        )
        shot.video = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts_allowed=4,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=idx,
                    prompt="motion",
                    path=project.rel(vid_p),
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
        )
        shot.review.decision = ReviewDecision.APPROVED
    project.save_manifest(manifest)

    # First upscale s001 (16fps) with buggy 24fps-stamped output, then s002 (24fps).
    fake1 = FakeComfy(mp4=buggy_up_16.read_bytes())
    comfy1 = ComfyClient(project.config.comfy, transport=fake1.transport(), sleep=lambda _: None)
    tpl = load_templates(project, ["upscale"])["upscale"]
    upscale.upscale_videos(project, manifest, comfy1, tpl, shot_ids=[s1.id])

    assert fake1.queued[0]["2"]["inputs"]["fps"] == 16
    up1_path = project.path(s1.video.upscaled_path or "")
    up1_info = media.probe(up1_path)
    assert up1_info.fps is not None and abs(up1_info.fps - 16.0) < 0.05
    assert abs(up1_info.duration - 3.0) < 0.1

    # Re-running upscale on s001 is idempotent (cache key matches source_fps=16).
    assert upscale.upscale_videos(project, manifest, comfy1, tpl, shot_ids=[s1.id]) == []
    assert len(fake1.queued) == 1

    fake2 = FakeComfy(mp4=ok_up_24.read_bytes())
    comfy2 = ComfyClient(project.config.comfy, transport=fake2.transport(), sleep=lambda _: None)
    upscale.upscale_videos(project, manifest, comfy2, tpl, shot_ids=[s2.id])
    assert fake2.queued[0]["2"]["inputs"]["fps"] == 24

    # Assemble the upscaled clips and verify zero tail-freeze segments in the final 24fps master.
    out_mp4 = tmp_path / "master.mp4"
    assemble(project, manifest, out_mp4)
    freeze_proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(out_mp4),
            "-vf",
            "freezedetect=n=0.001:d=0.25",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    freeze_lines = [line for line in freeze_proc.stderr.splitlines() if "freezedetect" in line]
    assert freeze_lines == [], f"Unexpected freeze segments in assembled video: {freeze_lines}"


@needs_ffmpeg
def test_chunked_upscale_preserves_source_fps_even_when_chunk_is_misstamped(
    project, analysis, tmp_path, sample_png
) -> None:
    project.config.video.fps = 24
    project.config.video.width = 640
    project.config.video.height = 360
    project.config.upscale.max_chunk_seconds = 1.6
    project.config.review.mode = "strict"

    upscale_inputs = {
        "width": [{"node": "2", "field": "width"}],
        "height": [{"node": "2", "field": "height"}],
        "fps": [{"node": "2", "field": "fps"}],
        "seed": [{"node": "2", "field": "seed"}],
        "positive_prompt": [{"node": "1", "field": "text"}],
    }
    write_upscale_workflow(project, extra_inputs=upscale_inputs, length=25)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    s1 = manifest.shots[0]
    s1.start, s1.end = 0.0, 3.0

    # 3.0s clip at 16fps split into two 1.5s chunks (24 frames each).
    raw_16 = _make_clip(tmp_path / "src16_long.mp4", width=320, height=180, fps=16, frames=48)
    chunk_src = _make_clip(tmp_path / "chunk_16.mp4", width=320, height=180, fps=16, frames=24)
    buggy_chunk = _make_misstamped_upscale(
        chunk_src, tmp_path / "buggy_chunk_24.mp4", stamped_fps=24, width=640, height=360
    )

    still_p = project.asset_path(s1, AssetKind.STILL, 1)
    still_p.parent.mkdir(parents=True, exist_ok=True)
    still_p.write_bytes(sample_png)
    vid_p = project.asset_path(s1, AssetKind.VIDEO, 1)
    vid_p.parent.mkdir(parents=True, exist_ok=True)
    vid_p.write_bytes(raw_16.read_bytes())
    s1.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="still",
                path=project.rel(still_p),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    s1.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="motion",
                path=project.rel(vid_p),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    s1.review.decision = ReviewDecision.APPROVED
    project.save_manifest(manifest)

    fake = FakeComfy(mp4=buggy_chunk.read_bytes())
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    tpl = load_templates(project, ["upscale"])["upscale"]
    upscale.upscale_videos(project, manifest, comfy, tpl, shot_ids=[s1.id])

    assert len(fake.queued) == 2
    assert all(q["2"]["inputs"]["fps"] == 16 for q in fake.queued)
    up_info = media.probe(project.path(s1.video.upscaled_path or ""))
    assert up_info.fps is not None and abs(up_info.fps - 16.0) < 0.1
    assert abs(up_info.duration - 3.0) < 0.2
