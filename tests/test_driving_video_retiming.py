# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and FFmpeg integration tests for driving-video tempo estimation and retiming."""

from __future__ import annotations

import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from mvdirector import media
from mvdirector.api import init_project
from mvdirector.errors import ConfigError, MediaToolError
from mvdirector.generation.driving_retiming import (
    DrivingTempoEstimate,
    estimate_driving_video_tempo,
    plan_driving_video_retime,
    resolve_shot_target_tempo,
    retime_driving_video,
    retime_driving_video_for_shot,
)
from mvdirector.models import Analysis, AnalyzedChapter, AudioSlice, Shot, ShotType
from mvdirector.project import Project
from mvdirector.qc.continuity import measure_beat_motion_sync


def _make_click_wav(
    path: Path,
    *,
    bpm: float,
    duration_sec: float,
    offset_sec: float = 0.0,
    sr: int = 22050,
) -> None:
    n_samples = int(round(duration_sec * sr))
    samples = np.zeros(n_samples, dtype=np.float32)
    period = 60.0 / bpm
    click_len = int(0.03 * sr)
    t_click = np.arange(click_len, dtype=np.float64) / sr
    # Sharp percussive burst with harmonic overtones so librosa onset detector locks cleanly.
    burst = (
        np.exp(-t_click / 0.008)
        * (
            0.6 * np.sin(2.0 * math.pi * 220.0 * t_click)
            + 0.4 * np.sin(2.0 * math.pi * 880.0 * t_click)
        )
    ).astype(np.float32)
    beat_t = offset_sec
    while beat_t < duration_sec - 0.01:
        idx = int(round(beat_t * sr))
        end_idx = min(n_samples, idx + click_len)
        if idx >= 0 and end_idx > idx:
            samples[idx:end_idx] += burst[: end_idx - idx]
        beat_t += period
    sf.write(str(path), samples, sr, subtype="PCM_16")


def _make_pulse_video(
    path: Path,
    *,
    fps: int = 24,
    duration_sec: float = 4.0,
    pulse_bpm: float | None = None,
    pulse_offset_sec: float = 0.0,
    audio_wav: Path | None = None,
    silent_audio: bool = False,
    width: int = 64,
    height: int = 64,
    ramp_frames: bool = False,
) -> None:
    """Create a synthetic MP4 with optional visual motion pulses or luma ramp."""
    n_frames = max(1, int(round(duration_sec * fps)))
    frame_dir = path.parent / f"_frames_{path.stem}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    period = (60.0 / pulse_bpm) if (pulse_bpm is not None and pulse_bpm > 0) else None
    for idx in range(n_frames):
        t = idx / float(fps)
        if ramp_frames:
            val = int(min(250, 10 + idx * 4))
            arr = np.full((height, width, 3), val, dtype=np.uint8)
        elif period is not None:
            # Periodic visual motion pulse: sharp flash/jump right on beat timestamps.
            phase = ((t - pulse_offset_sec + 0.5 * period) % period) - 0.5 * period
            pulse = math.exp(-0.5 * (phase / 0.04) ** 2)
            base = 30
            box_val = int(min(255, base + 210 * pulse))
            arr = np.full((height, width, 3), base, dtype=np.uint8)
            shift = int(round(12 * pulse))
            y0, y1 = 12, min(height - 4, 44)
            x0, x1 = 12 + shift, min(width - 4, 44 + shift)
            arr[y0:y1, x0:x1, :] = box_val
        else:
            arr = np.full((height, width, 3), 80, dtype=np.uint8)
        Image.fromarray(arr).save(frame_dir / f"f_{idx:05d}.png")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "f_%05d.png"),
    ]
    if audio_wav is not None:
        cmd.extend(
            ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"]
        )
    elif silent_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-shortest",
            ]
        )
    else:
        cmd.append("-an")
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    subprocess.run(cmd, check=True)


def _count_frames(path: Path) -> int:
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
            str(path),
        ],
        text=True,
    )
    return int(out.strip())


def _make_shot(
    *,
    shot_id: str = "s001",
    start: float = 0.0,
    end: float = 3.0,
    head_handle: float = 0.25,
    chapter_id: str | None = None,
    driving_video: str = "inputs/driving_videos/s001.mp4",
    driving_video_bpm: float | None = None,
    driving_video_beat_offset: float | None = None,
) -> Shot:
    clip_start = max(0.0, start - head_handle)
    actual_head = start - clip_start
    shot = Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        type=ShotType.PERFORMANCE,
        chapter_id=chapter_id,
        audio_slice=AudioSlice(
            path="slice.wav",
            start=clip_start,
            end=end + 0.25,
            head_handle=actual_head,
        ),
        num_frames=73,
        driving_video=driving_video,
    )
    if driving_video_bpm is not None:
        object.__setattr__(shot, "driving_video_bpm", driving_video_bpm)
    if driving_video_beat_offset is not None:
        object.__setattr__(shot, "driving_video_beat_offset", driving_video_beat_offset)
    return shot


def test_audio_bearing_driving_clip_retimes_to_song_bpm(tmp_path: Path) -> None:
    wav = tmp_path / "click_90.wav"
    src = tmp_path / "drive_90.mp4"
    dst = tmp_path / "retimed.mp4"
    _make_click_wav(wav, bpm=90.0, duration_sec=6.0, offset_sec=0.1)
    _make_pulse_video(src, fps=24, duration_sec=6.0, pulse_bpm=90.0, audio_wav=wav)

    est = estimate_driving_video_tempo(src)
    assert est.source == "audio"
    assert est.bpm is not None
    assert est.bpm == pytest.approx(90.0, abs=3.0)

    song_bpm = 120.0
    song_beats = [0.5 * k for k in range(20)]
    plan = plan_driving_video_retime(
        est,
        song_bpm=song_bpm,
        song_beats=song_beats,
        shot_start=2.0,
        clip_start=1.75,
        gen_fps=24,
        gen_frames=73,
    )
    assert plan.speed_ratio == pytest.approx(120.0 / 90.0, abs=0.06)
    assert plan.strategy == "trim"

    out = retime_driving_video(src, dst, plan)
    assert out == dst
    info = media.probe(dst)
    assert info.has_audio is True
    assert info.fps == pytest.approx(24.0, abs=0.05)
    assert _count_frames(dst) == 73


def test_silent_visual_pulse_clip_aligns_motion_peaks_to_beats(tmp_path: Path) -> None:
    src = tmp_path / "visual_100.mp4"
    dst = tmp_path / "retimed_125.mp4"
    # Silent AAC track must fall through to visual estimation.
    _make_pulse_video(
        src, fps=30, duration_sec=6.0, pulse_bpm=100.0, pulse_offset_sec=0.15, silent_audio=True
    )

    est = estimate_driving_video_tempo(src)
    assert est.source == "visual"
    assert est.bpm is not None
    assert est.bpm == pytest.approx(100.0, abs=4.0)

    # 125 BPM -> beat period 0.48s.
    song_bpm = 125.0
    period = 60.0 / song_bpm
    song_beats = [round(k * period, 6) for k in range(30)]
    shot_start = 4.80  # exact beat 10
    clip_start = 4.55  # head_handle = 0.25s

    plan = plan_driving_video_retime(
        est,
        song_bpm=song_bpm,
        song_beats=song_beats,
        shot_start=shot_start,
        clip_start=clip_start,
        gen_fps=24,
        gen_frames=73,
    )
    assert plan.speed_ratio == pytest.approx(1.25, abs=0.06)
    retime_driving_video(src, dst, plan)

    info = media.probe(dst)
    assert info.has_audio is True
    assert _count_frames(dst) == 73

    frames = media.extract_frames(dst, 64, fps=24.0)
    beat_rel = [
        round(b - clip_start, 4) for b in song_beats if clip_start <= b <= clip_start + 3.05
    ]
    sync = measure_beat_motion_sync(
        frames, 24.0, beat_rel, max_lag_seconds=0.5 * period, permutations=30, seed=1
    )
    assert sync.correlation > 0.35
    assert abs(sync.best_lag_seconds) <= 0.09


def test_octave_folding_on_64_bpm_pulse_against_128_bpm_song(tmp_path: Path) -> None:
    src = tmp_path / "visual_64.mp4"
    _make_pulse_video(src, fps=24, duration_sec=7.0, pulse_bpm=64.0, pulse_offset_sec=0.0)

    est = estimate_driving_video_tempo(src)
    assert est.source == "visual"
    assert est.bpm is not None

    plan = plan_driving_video_retime(
        est,
        song_bpm=128.0,
        song_beats=[k * (60.0 / 128.0) for k in range(20)],
        shot_start=2.0,
        clip_start=1.75,
        gen_fps=24,
        gen_frames=73,
    )
    # 64 BPM folds by 2x to ~128 BPM so speed_ratio stays near 1.0 instead of 2.0x.
    assert plan.effective_source_bpm is not None
    assert plan.effective_source_bpm == pytest.approx(128.0, abs=6.0)
    assert plan.speed_ratio == pytest.approx(1.0, abs=0.05)


def test_short_clip_multiloop_beat_lock_and_pingpong_invariants(tmp_path: Path) -> None:
    # 1.2s clip at 120 BPM looped to 77 frames (~3.21s at 24 fps).
    src = tmp_path / "short_120.mp4"
    _make_pulse_video(src, fps=24, duration_sec=1.2, pulse_bpm=120.0, pulse_offset_sec=0.0)

    est = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=1.2,
        fps=24.0,
    )
    song_beats = [0.5 * k for k in range(30)]
    plan_fwd = plan_driving_video_retime(
        est,
        song_bpm=120.0,
        song_beats=song_beats,
        shot_start=2.0,
        clip_start=1.75,
        gen_fps=24,
        gen_frames=77,
        loop_mode="forward",
    )
    assert plan_fwd.strategy == "loop_forward"
    assert plan_fwd.loop_duration_sec == pytest.approx(1.0, abs=1e-6)
    dst_fwd = tmp_path / "loop_fwd.mp4"
    retime_driving_video(src, dst_fwd, plan_fwd)
    assert _count_frames(dst_fwd) == 77
    assert media.probe(dst_fwd).has_audio is True

    frames_fwd = media.extract_frames(dst_fwd, 64, fps=24.0)
    beat_rel = [round(b - 1.75, 4) for b in song_beats if 1.75 <= b <= 1.75 + 77 / 24.0]
    sync = measure_beat_motion_sync(
        frames_fwd, 24.0, beat_rel, max_lag_seconds=0.20, permutations=30, seed=2
    )
    assert sync.correlation > 0.35
    assert abs(sync.best_lag_seconds) <= 0.09
    lumas_fwd = [float(f.mean()) for f in frames_fwd]
    peaks_fwd = [
        i
        for i in range(1, len(lumas_fwd) - 1)
        if lumas_fwd[i] > lumas_fwd[i - 1]
        and lumas_fwd[i] >= lumas_fwd[i + 1]
        and lumas_fwd[i] > 50
    ]
    assert peaks_fwd == [6, 18, 30, 42, 54, 66]

    # Ping-pong turnaround invariant: off-beat loop_start forces forward even if pingpong requested.
    est_offbeat = DrivingTempoEstimate(
        bpm=120.0,
        # retimed=1.2s -> 1.2 - 0.35 = 0.85 >= 0.5 -> loop_start=0.35 (on-beat).
        beat_offset_sec=0.35,
        confidence=1.0,
        source="explicit",
        duration_sec=1.2,
        fps=24.0,
    )
    plan_onbeat_pp = plan_driving_video_retime(
        est_offbeat,
        song_bpm=120.0,
        song_beats=song_beats,
        shot_start=2.0,
        clip_start=1.75,
        gen_fps=24,
        gen_frames=77,
        loop_mode="pingpong",
    )
    assert plan_onbeat_pp.strategy == "loop_pingpong"

    # Now make clip shorter than phi + T_song so loop_start falls back to 0.0 (off-beat!).
    est_forced_fwd = DrivingTempoEstimate(
        bpm=120.0,
        # 0.70 - 0.40 = 0.30 < 0.5 -> loop_start=0.0 -> rem = 0.40 mod 0.25 = 0.15.
        beat_offset_sec=0.40,
        confidence=1.0,
        source="explicit",
        duration_sec=0.70,
        fps=24.0,
    )
    plan_forced = plan_driving_video_retime(
        est_forced_fwd,
        song_bpm=120.0,
        song_beats=song_beats,
        shot_start=2.0,
        clip_start=1.75,
        gen_fps=24,
        gen_frames=77,
        loop_mode="pingpong",
    )
    assert plan_forced.strategy == "loop_forward"

    # When avail < (loop_frames + 0.5) / gen_fps, pingpong falls back to loop_forward
    # so boundary turnaround frames are never tripled and beat spacing stays uniform.
    exact_end_src = tmp_path / "pulse_exact_end.mp4"
    _make_pulse_video(
        exact_end_src, fps=24, duration_sec=1.25, pulse_bpm=120.0, pulse_offset_sec=0.25
    )
    est_exact_end = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.25,
        confidence=1.0,
        source="explicit",
        duration_sec=1.25,
        fps=24.0,
    )
    plan_exact_end = plan_driving_video_retime(
        est_exact_end,
        song_bpm=120.0,
        song_beats=[k * 0.5 for k in range(20)],
        shot_start=10.12,
        clip_start=9.87,  # head_handle = 0.25 -> target_beat_phase = 0.13
        gen_fps=24,
        gen_frames=85,
        loop_mode="pingpong",
    )
    assert plan_exact_end.strategy == "loop_forward"
    assert plan_exact_end.loop_start_sec == pytest.approx(0.25, abs=1e-6)
    assert plan_exact_end.loop_duration_sec == pytest.approx(1.0, abs=1e-6)
    dst_exact_end = tmp_path / "pulse_exact_end_out.mp4"
    retime_driving_video(exact_end_src, dst_exact_end, plan_exact_end)
    assert _count_frames(dst_exact_end) == 85
    end_frames = media.extract_frames(dst_exact_end, 64, fps=24.0)
    end_lumas = [float(f.mean()) for f in end_frames]
    end_peaks = [
        i
        for i in range(1, len(end_lumas) - 1)
        if end_lumas[i] > end_lumas[i - 1]
        and end_lumas[i] >= end_lumas[i + 1]
        and end_lumas[i] > 50
    ]
    assert len(end_peaks) >= 6
    assert all(b - a == 12 for a, b in zip(end_peaks, end_peaks[1:]))

    # Also verify no tripled turnaround frame on a ramp clip at exact boundary.
    ramp_exact = tmp_path / "ramp_exact_end.mp4"
    _make_pulse_video(ramp_exact, fps=24, duration_sec=1.0, ramp_frames=True)
    est_ramp_exact = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=1.0,
        fps=24.0,
    )
    plan_ramp_exact = plan_driving_video_retime(
        est_ramp_exact,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=48,
        loop_mode="pingpong",
    )
    assert plan_ramp_exact.strategy == "loop_forward"
    dst_ramp_exact = tmp_path / "ramp_exact_out.mp4"
    retime_driving_video(ramp_exact, dst_ramp_exact, plan_ramp_exact)
    assert _count_frames(dst_ramp_exact) == 48

    # When source has >= loop_frames + 1 frames, turnaround frames are never duplicated.
    ramp_src = tmp_path / "ramp_long.mp4"
    _make_pulse_video(ramp_src, fps=24, duration_sec=1.1, ramp_frames=True)
    est_ramp = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=1.1,
        fps=24.0,
    )
    plan_pp = plan_driving_video_retime(
        est_ramp,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=48,
        loop_mode="pingpong",
    )
    assert plan_pp.strategy == "loop_pingpong"
    dst_pp = tmp_path / "ramp_pp.mp4"
    retime_driving_video(ramp_src, dst_pp, plan_pp)
    assert _count_frames(dst_pp) == 48
    pp_frames = media.extract_frames(dst_pp, 64, fps=24.0)
    lumas = [float(f.mean()) for f in pp_frames]
    # Monotonic rise 0..24 then strict fall 25..47 with no duplicated turnaround frame.
    assert lumas[24] > lumas[23]
    assert lumas[24] > lumas[25]
    assert lumas[23] == pytest.approx(lumas[25], abs=3.0)
    assert lumas[1] == pytest.approx(lumas[47], abs=3.0)

    # Near-integer beat count selection: 128 BPM at 24 fps prefers 4 beats (45.0 frames).
    est_128 = DrivingTempoEstimate(
        bpm=128.0,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=2.0,
        fps=24.0,
    )
    plan_128 = plan_driving_video_retime(
        est_128,
        song_bpm=128.0,
        song_beats=[0.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=97,
    )
    assert plan_128.loop_duration_sec == pytest.approx(4.0 * (60.0 / 128.0), abs=1e-6)


def test_long_clip_trim_and_beat_phase_alignment(tmp_path: Path) -> None:
    # 8.0s clip at 120 BPM with speed=1.0 and phase=0.0 MUST trim to gen_frames.
    est_long = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=8.0,
        fps=24.0,
    )
    plan_trim = plan_driving_video_retime(
        est_long,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=73,
    )
    assert plan_trim.strategy == "trim"

    # Passthrough applies ONLY when source_duration matches target_duration within frame_eps.
    est_exact = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=73 / 24.0,
        fps=24.0,
    )
    plan_pt = plan_driving_video_retime(
        est_exact,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=73,
    )
    assert plan_pt.strategy == "passthrough"

    # Beat offset alignment: beat_offset=0.2s aligned to shot.start=10.0, head_handle=0.25s.
    src = tmp_path / "long_offset.mp4"
    _make_pulse_video(src, fps=24, duration_sec=4.5, pulse_bpm=120.0, pulse_offset_sec=0.20)
    est_off = DrivingTempoEstimate(
        bpm=120.0,
        beat_offset_sec=0.20,
        confidence=1.0,
        source="explicit",
        duration_sec=4.5,
        fps=24.0,
    )
    plan_off = plan_driving_video_retime(
        est_off,
        song_bpm=120.0,
        song_beats=[10.0, 10.5, 11.0, 11.5],
        shot_start=10.0,
        clip_start=9.75,
        gen_fps=24,
        gen_frames=73,
    )
    assert plan_off.strategy == "trim"
    assert plan_off.target_beat_phase_sec == pytest.approx(0.25, abs=1e-6)
    # phi_retimed = 0.20, target_beat_phase = 0.25 -> start_offset = (0.20 - 0.25) % 0.5 = 0.45s.
    assert plan_off.start_offset_sec == pytest.approx(0.45, abs=1e-6)

    dst = tmp_path / "aligned_trim.mp4"
    retime_driving_video(src, dst, plan_off)
    assert _count_frames(dst) == 73
    frames = media.extract_frames(dst, 64, fps=24.0)
    lumas = [float(f.mean()) for f in frames]
    # At t_clip = 0.25s (frame index 6), driving beat at 0.45 + 0.25 = 0.70s (= 0.20 + 0.50) peaks!
    peak_near_6 = max(range(4, 9), key=lambda i: lumas[i])
    assert abs(peak_near_6 - 6) <= 1


def test_fallbacks_bounds_chapter_filtering_and_cache_invalidation(tmp_path: Path) -> None:
    # 1. Static solid-color video -> uncertain, speed_ratio=1.0, exact gen_frames with audio.
    static_src = tmp_path / "static.mp4"
    _make_pulse_video(static_src, fps=24, duration_sec=2.0, pulse_bpm=None)
    est_static = estimate_driving_video_tempo(static_src)
    assert est_static.source == "uncertain"
    assert est_static.bpm is None
    plan_static = plan_driving_video_retime(
        est_static,
        song_bpm=120.0,
        song_beats=[0.0, 0.5],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=49,
    )
    assert plan_static.speed_ratio == 1.0
    static_dst = tmp_path / "static_out.mp4"
    retime_driving_video(static_src, static_dst, plan_static)
    assert _count_frames(static_dst) == 49
    assert media.probe(static_dst).has_audio is True

    # 2. Extreme explicit BPM clamped to [0.5, 2.0] and 0.005 deadband snap.
    est_slow = DrivingTempoEstimate(
        bpm=25.0, beat_offset_sec=0.0, confidence=1.0, source="explicit", duration_sec=4.0, fps=24.0
    )
    plan_clamped = plan_driving_video_retime(
        est_slow,
        song_bpm=200.0,
        song_beats=[],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=49,
    )
    assert plan_clamped.speed_ratio == 2.0

    est_deadband = DrivingTempoEstimate(
        bpm=120.4,
        beat_offset_sec=0.0,
        confidence=1.0,
        source="explicit",
        duration_sec=4.0,
        fps=24.0,
    )
    plan_dead = plan_driving_video_retime(
        est_deadband,
        song_bpm=120.0,
        song_beats=[],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=49,
    )
    assert plan_dead.speed_ratio == 1.0

    # 3. Missing/corrupt file raises MediaToolError; bad args raise ConfigError.
    with pytest.raises(MediaToolError):
        estimate_driving_video_tempo(tmp_path / "missing.mp4")
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a real mp4")
    with pytest.raises(MediaToolError):
        estimate_driving_video_tempo(bad_file)
    with pytest.raises(ConfigError):
        estimate_driving_video_tempo(static_src, explicit_bpm=5.0)
    with pytest.raises(ConfigError):
        plan_driving_video_retime(
            est_static,
            song_bpm=120.0,
            song_beats=[],
            shot_start=0.0,
            clip_start=0.0,
            gen_fps=0,
            gen_frames=49,
        )

    # 4. Ultra-short (0.4s) clip loops cleanly to gen_frames.
    ultra_src = tmp_path / "ultra.mp4"
    _make_pulse_video(ultra_src, fps=24, duration_sec=0.4, pulse_bpm=None)
    est_ultra = estimate_driving_video_tempo(ultra_src)
    plan_ultra = plan_driving_video_retime(
        est_ultra,
        song_bpm=120.0,
        song_beats=[0.0, 0.5],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=49,
    )
    assert plan_ultra.strategy in ("loop_forward", "loop_pingpong")
    ultra_dst = tmp_path / "ultra_out.mp4"
    retime_driving_video(ultra_src, ultra_dst, plan_ultra)
    assert _count_frames(ultra_dst) == 49

    # 5. Mix chapter BPM & [chapter.start, chapter.end] filtering + downbeat_offset fallback.
    analysis = Analysis(
        duration=120.0,
        tempo_bpm=95.0,
        beats=[10.0, 29.8, 30.0, 30.468, 50.0],
        bars=[10.0, 30.0],
        bar_intensity=[0.5, 0.7],
        vocal_windows=[],
        chapters=[
            AnalyzedChapter(
                id="ch1", index=0, start=0.0, end=29.5, title="Intro", bpm=95.0, downbeat_offset=0.0
            ),
            AnalyzedChapter(
                id="ch2",
                index=1,
                start=30.0,
                end=60.0,
                title="Main",
                bpm=128.0,
                downbeat_offset=30.125,
            ),
        ],
    )
    ch_shot = _make_shot(shot_id="s_ch2", start=32.0, end=35.0, chapter_id="ch2")
    ch_bpm, ch_beats = resolve_shot_target_tempo(ch_shot, analysis)
    assert ch_bpm == 128.0
    # 29.8 belongs to ch1 and must be excluded; 30.0, 30.468, 50.0 remain.
    assert ch_beats == [30.0, 30.468, 50.0]

    # When chapter has no beats in window, downbeat_offset becomes the fallback beat anchor.
    analysis_no_ch_beats = analysis.model_copy(update={"beats": [10.0, 11.0]})
    proj_root = tmp_path / "proj"
    init_project(proj_root)
    project = Project.open(proj_root)
    drv_in = proj_root / "inputs/driving_videos/s001.mp4"
    drv_in.parent.mkdir(parents=True, exist_ok=True)
    _make_pulse_video(drv_in, fps=24, duration_sec=2.0, pulse_bpm=128.0)
    raw_bytes = drv_in.read_bytes()

    shot_ch_fallback = _make_shot(
        shot_id="s001",
        start=40.0,
        end=43.0,
        head_handle=0.25,
        chapter_id="ch2",
        driving_video_bpm=128.0,
    )
    cached_a, plan_a = retime_driving_video_for_shot(
        project, shot_ch_fallback, drv_in, analysis=analysis_no_ch_beats, gen_fps=24, gen_frames=73
    )
    assert cached_a.is_file()
    assert cached_a.is_relative_to(project.path("assets/cache/driving"))
    assert drv_in.read_bytes() == raw_bytes  # source is never mutated
    expected_phase = (30.125 - 39.75) % (60.0 / 128.0)
    assert plan_a.target_beat_phase_sec == pytest.approx(expected_phase, abs=1e-5)

    # 6. Cache hit + invalidation on song_bpm / gen_frames / driving_video_bpm + parallel safety.
    cached_same, _ = retime_driving_video_for_shot(
        project, shot_ch_fallback, drv_in, analysis=analysis_no_ch_beats, gen_fps=24, gen_frames=73
    )
    assert cached_same == cached_a

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                retime_driving_video_for_shot,
                project,
                shot_ch_fallback,
                drv_in,
                analysis=analysis_no_ch_beats,
                gen_fps=24,
                gen_frames=73,
            )
            for _ in range(4)
        ]
        results = [f.result()[0] for f in futs]
    assert all(p == cached_a for p in results)

    cached_diff_frames, _ = retime_driving_video_for_shot(
        project, shot_ch_fallback, drv_in, analysis=analysis_no_ch_beats, gen_fps=24, gen_frames=49
    )
    assert cached_diff_frames != cached_a

    shot_diff_bpm = _make_shot(
        shot_id="s001",
        start=40.0,
        end=43.0,
        head_handle=0.25,
        chapter_id="ch2",
        driving_video_bpm=110.0,
    )
    cached_diff_bpm, _ = retime_driving_video_for_shot(
        project, shot_diff_bpm, drv_in, analysis=analysis_no_ch_beats, gen_fps=24, gen_frames=73
    )
    assert cached_diff_bpm != cached_a

    # Config override via getattr-compatible namespace invalidates cache key too.
    object.__setattr__(project.config.video, "driving_video_loop_mode", "forward")
    cached_diff_loop, _ = retime_driving_video_for_shot(
        project, shot_ch_fallback, drv_in, analysis=analysis_no_ch_beats, gen_fps=24, gen_frames=73
    )
    assert cached_diff_loop != cached_a

    # Explicit SimpleNamespace video config also works cleanly.
    ns_proj = SimpleNamespace(
        config=SimpleNamespace(
            video=SimpleNamespace(
                driving_video_min_tempo_ratio=0.75,
                driving_video_max_tempo_ratio=1.5,
                driving_video_loop_mode="auto",
            ),
            music=SimpleNamespace(bpm=120.0),
        ),
        path=project.path,
    )
    cached_diff_bounds, _ = retime_driving_video_for_shot(
        ns_proj,  # type: ignore[arg-type]
        shot_ch_fallback,
        drv_in,
        analysis=analysis_no_ch_beats,
        gen_fps=24,
        gen_frames=73,
    )
    assert cached_diff_bounds != cached_a


def test_odd_dimension_driving_video_pads_to_even(tmp_path: Path) -> None:
    odd_src = tmp_path / "odd_65x65.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=65x65:r=24:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv444p",
            "-c:a",
            "aac",
            "-shortest",
            str(odd_src),
        ],
        check=True,
    )

    est = estimate_driving_video_tempo(odd_src, explicit_bpm=120.0)
    # Trim path
    plan_trim = plan_driving_video_retime(
        est,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=25,
    )
    assert plan_trim.strategy == "trim"
    out_trim = tmp_path / "odd_trim.mp4"
    retime_driving_video(odd_src, out_trim, plan_trim)
    info_trim = media.probe(out_trim)
    assert info_trim.width == 66
    assert info_trim.height == 66
    assert info_trim.has_audio is True
    assert _count_frames(out_trim) == 25

    # Pingpong loop path
    plan_pp = plan_driving_video_retime(
        est,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=73,
        loop_mode="pingpong",
    )
    assert plan_pp.strategy == "loop_pingpong"
    out_pp = tmp_path / "odd_pp.mp4"
    retime_driving_video(odd_src, out_pp, plan_pp)
    info_pp = media.probe(out_pp)
    assert info_pp.width == 66
    assert info_pp.height == 66
    assert info_pp.has_audio is True
    assert _count_frames(out_pp) == 73


def test_rational_24000_1001_fps_normalizes_instead_of_passthrough(tmp_path: Path) -> None:
    ntsc_src = tmp_path / "ntsc_23976.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=64x64:r=24000/1001",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-frames:v",
            "53",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(ntsc_src),
        ],
        check=True,
    )

    est = estimate_driving_video_tempo(ntsc_src, explicit_bpm=120.0, explicit_beat_offset=0.0)
    plan = plan_driving_video_retime(
        est,
        song_bpm=120.0,
        song_beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        shot_start=0.0,
        clip_start=0.0,
        gen_fps=24,
        gen_frames=53,
    )
    assert plan.strategy == "trim"

    out_ntsc = tmp_path / "ntsc_norm.mp4"
    retime_driving_video(ntsc_src, out_ntsc, plan)
    assert _count_frames(out_ntsc) == 53
    assert media.probe(out_ntsc).has_audio is True
    avg_fps = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate",
            "-of",
            "csv=p=0",
            str(out_ntsc),
        ],
        text=True,
    ).strip()
    assert avg_fps == "24/1"
