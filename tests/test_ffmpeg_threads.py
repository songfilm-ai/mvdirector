# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for configurable FFmpeg thread caps in VideoConfig and assembly."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import api, media
from mvdirector.assemble import (
    ClipPlan,
    _encode_aac_from_source,
    _measure_true_peak_dbtp,
    _transition_pieces_with_frames,
    clip_command,
)
from mvdirector.config import VideoConfig, load_config
from mvdirector.errors import ConfigError
from mvdirector.models import (
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Manifest,
    RetryStrategy,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from tests.conftest import needs_ffmpeg


def _write_tone_wav(path: Path, *, duration_sec: float = 2.0, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr
    samples = (0.3 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _write_solid_png(path: Path, color: tuple[int, int, int] = (40, 120, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 96), color).save(path)
    return path


def _flag_values(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == flag]


def test_video_config_ffmpeg_threads_validation() -> None:
    assert VideoConfig().ffmpeg_threads is None
    assert VideoConfig(ffmpeg_threads=1).ffmpeg_threads == 1
    assert VideoConfig(ffmpeg_threads=2).ffmpeg_threads == 2
    assert VideoConfig(ffmpeg_threads=64).ffmpeg_threads == 64

    for bad in (0, -1, -8, 65, True, False, "invalid"):
        with pytest.raises(ValidationError):
            VideoConfig(ffmpeg_threads=bad)  # type: ignore[arg-type]


def test_load_config_reads_video_ffmpeg_threads_yaml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "project.yaml"
    cfg_path.write_text("video:\n  ffmpeg_threads: 3\n", encoding="utf-8")
    loaded = load_config(cfg_path, environ={})
    assert loaded.video.ffmpeg_threads == 3

    cfg_path.write_text("video:\n  ffmpeg_threads: null\n", encoding="utf-8")
    assert load_config(cfg_path, environ={}).video.ffmpeg_threads is None

    cfg_path.write_text("video:\n  ffmpeg_threads: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(cfg_path, environ={})


def test_clip_command_threads_flag_and_backward_compat(tmp_path: Path) -> None:
    src_video = tmp_path / "shot.mp4"
    src_still = _write_solid_png(tmp_path / "still.png")
    mask_png = _write_solid_png(tmp_path / "mask.png", (255, 255, 255))
    out_mp4 = tmp_path / "out.mp4"

    video_plan = ClipPlan(
        shot_id="s001", source=src_video, is_video=True, frames=24, head_handle=0.0
    )
    still_plan = ClipPlan(
        shot_id="s002", source=src_still, is_video=False, frames=24, head_handle=0.0
    )
    recolor_plan = ClipPlan(
        shot_id="s003",
        source=src_video,
        is_video=True,
        frames=24,
        head_handle=0.0,
        post_recolor_mask=mask_png,
        post_recolor_hex="#ff8800",
    )
    blank_plan = ClipPlan(shot_id="s004", source=None, is_video=False, frames=24, head_handle=0.0)

    for plan in (video_plan, still_plan, recolor_plan, blank_plan):
        cmd_none = clip_command(plan, out_mp4, 128, 96, 24, ffmpeg_threads=None)
        assert "-threads" not in cmd_none
        assert "-filter_threads" not in cmd_none
        assert "-filter_complex_threads" not in cmd_none

        cmd_capped = clip_command(plan, out_mp4, 128, 96, 24, ffmpeg_threads=2)
        assert _flag_values(cmd_capped, "-filter_threads") == ["2"]
        assert _flag_values(cmd_capped, "-filter_complex_threads") == ["2"]
        thread_vals = _flag_values(cmd_capped, "-threads")
        assert thread_vals and all(val == "2" for val in thread_vals)
        # Output encoder thread cap is placed after -i.
        last_i = max(i for i, tok in enumerate(cmd_capped) if tok == "-i")
        assert "-threads" in cmd_capped[last_i:]
        # File-backed inputs (video, still, and recolor mask) also cap decoder threads before -i.
        if plan.source is not None:
            expected_inputs = 2 if plan.post_recolor_mask is not None else 1
            assert len(_flag_values(cmd_capped[:last_i], "-threads")) == expected_inputs

    for bad in (0, -1, 65, True):
        with pytest.raises(ConfigError, match="video.ffmpeg_threads"):
            clip_command(video_plan, out_mp4, 128, 96, 24, ffmpeg_threads=bad)  # type: ignore[arg-type]


def test_transition_and_audio_helpers_respect_ffmpeg_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[list[str]] = []

    def _fake_run(cmd: list[str], *, timeout: float | None = None) -> Any:
        del timeout
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="True peak:\n  Peak: -2.0 dBFS"
        )

    monkeypatch.setattr(media, "run", _fake_run)

    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    audio = tmp_path / "mix.wav"
    m4a = tmp_path / "mix.m4a"
    clips = [
        (
            ClipPlan(shot_id="s001", source=clip_a, is_video=True, frames=24, head_handle=0.0),
            clip_a,
            6,
        ),
        (
            ClipPlan(shot_id="s002", source=clip_b, is_video=True, frames=24, head_handle=0.0),
            clip_b,
            0,
        ),
    ]

    _transition_pieces_with_frames(clips, tmp_path, 24, "fade", ffmpeg_threads=None)
    _encode_aac_from_source(audio, m4a, gain_db=-1.0, ffmpeg_threads=None)
    assert _measure_true_peak_dbtp(m4a, ffmpeg_threads=None) == pytest.approx(-2.0)
    assert recorded
    assert all("-threads" not in cmd for cmd in recorded)
    assert all("-filter_threads" not in cmd for cmd in recorded)

    recorded.clear()
    _transition_pieces_with_frames(clips, tmp_path, 24, "fade", ffmpeg_threads=3)
    _encode_aac_from_source(audio, m4a, gain_db=-1.0, ffmpeg_threads=3)
    assert _measure_true_peak_dbtp(m4a, ffmpeg_threads=3) == pytest.approx(-2.0)
    assert len(recorded) == 5
    for cmd in recorded:
        vals = _flag_values(cmd, "-threads")
        assert vals and all(val == "3" for val in vals), cmd
        assert _flag_values(cmd, "-filter_threads") == ["3"], cmd


def _build_two_shot_project(tmp_path: Path, *, ffmpeg_threads: int | None = None) -> Project:
    root = tmp_path / "proj"
    api.init_project(root)
    project = Project.open(root)
    project.config.video.width = 128
    project.config.video.height = 96
    project.config.video.fps = 12
    project.config.video.transition = "blend"
    project.config.video.transition_seconds = 0.25
    project.config.video.duplicate_clip_guard = False
    project.config.video.ffmpeg_threads = ffmpeg_threads

    _write_tone_wav(root / project.config.inputs.mix, duration_sec=2.0)
    s1_still = _write_solid_png(root / "assets" / "stills" / "s001.png", (40, 100, 180))
    s2_still = _write_solid_png(root / "assets" / "stills" / "s002.png", (180, 90, 40))

    att1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="shot 1",
        path=project.rel(s1_still),
    )
    att2 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=2,
        prompt="shot 2",
        path=project.rel(s2_still),
    )
    manifest = Manifest(
        title="Thread Cap Test",
        duration=2.0,
        fps=12,
        shots=[
            Shot(
                id="s001",
                index=0,
                start=0.0,
                end=1.0,
                type=ShotType.BROLL,
                num_frames=12,
                audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=1.0, head_handle=0.0),
                still=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts=[att1],
                ),
            ),
            Shot(
                id="s002",
                index=1,
                start=1.0,
                end=2.0,
                type=ShotType.BROLL,
                num_frames=12,
                audio_slice=AudioSlice(path="inputs/mix.wav", start=1.0, end=2.0, head_handle=0.0),
                still=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts=[att2],
                ),
            ),
        ],
    )
    project.save_manifest(manifest)
    return project


def test_assemble_wires_ffmpeg_threads_from_config_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MVD_FFMPEG_THREADS", raising=False)
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], *, timeout: float | None = None) -> Any:
        del timeout
        captured.append(list(cmd))
        out_path = Path(cmd[-1])
        if str(out_path) != str(Path("/dev/null")) and out_path.parent.is_dir():
            out_path.write_bytes(b"fake-media")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="True peak:\n  Peak: -2.0 dBFS"
        )

    monkeypatch.setattr(media, "run", _fake_run)
    monkeypatch.setattr(media, "require_tool", lambda name: name)
    monkeypatch.setattr(media, "resolve_video_encoder", lambda _enc: "libx264")
    monkeypatch.setattr(media, "probe", lambda _p: media.MediaInfo(2.0, 128, 96, 12.0, True, 24))

    # 1. None leaves every FFmpeg command untouched (no -threads flag).
    proj_none = _build_two_shot_project(tmp_path / "none", ffmpeg_threads=None)
    api.assemble(proj_none, force=True)
    assert captured
    assert all("-threads" not in cmd for cmd in captured)

    # 2. Explicit video.ffmpeg_threads=2 passes -threads 2 to every FFmpeg command.
    captured.clear()
    proj_cfg = _build_two_shot_project(tmp_path / "cfg", ffmpeg_threads=2)
    api.assemble(proj_cfg, force=True)
    assert len(captured) >= 6
    for cmd in captured:
        vals = _flag_values(cmd, "-threads")
        assert vals and all(v == "2" for v in vals), cmd

    # 3. MVD_FFMPEG_THREADS env fallback applies when video.ffmpeg_threads is None.
    captured.clear()
    monkeypatch.setenv("MVD_FFMPEG_THREADS", "4")
    proj_env = _build_two_shot_project(tmp_path / "env", ffmpeg_threads=None)
    api.assemble(proj_env, force=True)
    assert captured
    for cmd in captured:
        vals = _flag_values(cmd, "-threads")
        assert vals and all(v == "4" for v in vals), cmd

    # 4. Explicit video.ffmpeg_threads takes precedence over MVD_FFMPEG_THREADS.
    captured.clear()
    proj_precedence = _build_two_shot_project(tmp_path / "prec", ffmpeg_threads=1)
    api.assemble(proj_precedence, force=True)
    assert captured
    for cmd in captured:
        vals = _flag_values(cmd, "-threads")
        assert vals and all(v == "1" for v in vals), cmd

    # 5. Invalid MVD_FFMPEG_THREADS raises ConfigError cleanly.
    proj_bad_env = _build_two_shot_project(tmp_path / "bad_env", ffmpeg_threads=None)
    for bad_env in ("0", "-1", "abc", "9999", "1_0"):
        monkeypatch.setenv("MVD_FFMPEG_THREADS", bad_env)
        with pytest.raises(ConfigError, match="MVD_FFMPEG_THREADS"):
            api.assemble(proj_bad_env, force=True)

    # 6. Post-pass concat re-encode passes decoder -threads before -f concat -i.
    captured.clear()
    monkeypatch.delenv("MVD_FFMPEG_THREADS", raising=False)
    proj_grade = _build_two_shot_project(tmp_path / "grade", ffmpeg_threads=2)
    proj_grade.config.video.film_grain = 0.2
    api.assemble(proj_grade, force=True)
    concat_cmds = [cmd for cmd in captured if "-f" in cmd and "concat" in cmd]
    assert len(concat_cmds) == 1
    c_cmd = concat_cmds[0]
    i_idx = c_cmd.index("-i")
    assert _flag_values(c_cmd[:i_idx], "-threads") == ["2"], c_cmd
    assert _flag_values(c_cmd[i_idx:], "-threads") == ["2"], c_cmd
    assert _flag_values(c_cmd[:i_idx], "-filter_threads") == ["2"], c_cmd


@needs_ffmpeg
def test_assemble_real_ffmpeg_with_ffmpeg_threads_cap(tmp_path: Path) -> None:
    proj = _build_two_shot_project(tmp_path / "real", ffmpeg_threads=2)
    proj.config.video.film_grain = 0.2
    out = api.assemble(proj, force=True)
    assert out.is_file()
    info = media.probe(out)
    assert info.width == 128
    assert info.height == 96
    assert info.has_audio is True
    assert info.duration >= 1.5
