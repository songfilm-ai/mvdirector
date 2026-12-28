# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-79 declarative framing-device overlays and transitions in mvdirector."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from mvdirector import api
from mvdirector.config import ProjectConfig
from mvdirector.errors import ConfigError, MVDError
from mvdirector.framing_post import (
    DIEGETIC_OVERLAY_KINDS,
    DIEGETIC_STYLES,
    PROGRAMMATIC_TRANSITION_KINDS,
    BadgeChrome,
    _overlay_eval,
    apply_timeline_device_transitions,
    apply_timeline_framing_overlays,
    encode_diegetic_badge_mov,
    escape_ffmpeg_drawtext,
    format_countdown_at,
    format_counter_at,
    format_story_clock_at,
    parse_clock_seconds,
    parse_clock_spec,
    parse_countdown_spec,
    parse_counter_spec,
    render_device_transition_frames,
    render_diegetic_badge_rgba,
    resolve_counter_triggers,
    sanitize_overlay_text,
)
from mvdirector.models import (
    Analysis,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    Review,
    ReviewDecision,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from mvdirector.timeline import (
    DEVICE_TRANSITION_KINDS,
    Timeline,
    TimelineAudioTrack,
    TimelineClip,
    TimelineOverlay,
    TimelineTransition,
    build_timeline,
    timeline_sidecar_path,
    write_timeline,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


def _make_solid_mp4(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    segments: list[tuple[int, tuple[int, int, int]]],
    with_audio: bool = True,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [
        np.full((height, width, 3), rgb, dtype=np.uint8)
        for count, rgb in segments
        for _ in range(count)
    ]
    dur = len(frames) / float(fps)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur:.3f}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(path))
    subprocess.run(
        cmd,
        input=b"".join(f.tobytes() for f in frames),
        capture_output=True,
        check=True,
    )
    return path


def _sample_rgb_frame(video_path: Path, t_sec: float, width: int, height: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-ss",
            f"{t_sec:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape((height, width, 3)).copy()


def _make_sample_project(tmp_path: Path) -> tuple[Project, Manifest, Analysis]:
    root = tmp_path / "proj"
    (root / "inputs").mkdir(parents=True)
    (root / "assets" / "videos").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (root / "inputs" / "mix.wav").write_bytes(b"RIFF" + b"\x00" * 64)

    cfg = ProjectConfig(title="Midnight Signal")
    cfg.inputs.mix = "inputs/mix.wav"
    (root / "project.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    shots: list[Shot] = []
    sections = ("Intro", "Verse", "Chorus")
    for idx, sec in enumerate(sections):
        sid = f"s{idx + 1:03d}"
        vid_rel = f"assets/videos/{sid}_v1.mp4"
        (root / vid_rel).write_bytes(b"FAKE_MP4")
        shots.append(
            Shot(
                id=sid,
                index=idx,
                start=idx * 1.0,
                end=(idx + 1) * 1.0,
                audio_slice=AudioSlice(
                    path=f"assets/audio/{sid}.wav",
                    start=idx * 1.0,
                    end=(idx + 1) * 1.0,
                    head_handle=0.0,
                ),
                num_frames=25,
                type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM,
                section=sec,
                setting="studio",
                intensity=0.8,
                review=Review(decision=ReviewDecision.APPROVED),
                video=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    reviewer_approved=True,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=10 + idx,
                            prompt="test",
                            path=vid_rel,
                            qc=QCReport(passed=True, score=0.95),
                        )
                    ],
                ),
            )
        )

    manifest = Manifest(title="Midnight Signal", fps=24, duration=3.0, shots=shots)
    analysis = Analysis(
        duration=3.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        bars=[0.0, 1.0, 2.0],
        bar_intensity=[0.7, 0.8, 0.9],
        vocal_windows=[],
    )
    project = Project.open(root)
    project.save_manifest(manifest)
    project.save_analysis(analysis)
    return project, manifest, analysis


def test_committed_timeline_schema_matches_model() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    committed = json.loads((repo_root / "schemas/timeline.schema.json").read_text(encoding="utf-8"))
    assert committed == Timeline.model_json_schema()
    assert {"clock", "countdown", "counter"} <= DIEGETIC_OVERLAY_KINDS
    assert "grid_tile_flip" in DEVICE_TRANSITION_KINDS
    assert "phone_swipe_up" in DEVICE_TRANSITION_KINDS
    assert "crt_channel_snap" in DEVICE_TRANSITION_KINDS
    assert "strip_scan_reveal" in DEVICE_TRANSITION_KINDS


def test_story_clock_midnight_wraparound_keyframes_and_12h_formats() -> None:
    ov = TimelineOverlay(
        id="night_clock",
        kind="clock",
        start=0.0,
        end=100.0,
        params={
            "start_time": "23:57",
            "end_time": "06:40",
            "wrap_midnight": True,
            "show_seconds": False,
        },
    )
    spec = parse_clock_spec(ov)
    assert format_story_clock_at(0.0, 0.0, 100.0, spec) == "23:57"
    assert format_story_clock_at(100.0, 0.0, 100.0, spec) == "06:40"
    # Halfway between 23:57 and 06:40 (+403 min -> +201.5 min -> 03:18)
    mid = format_story_clock_at(50.0, 0.0, 100.0, spec)
    assert mid == "03:18"

    # Section keyframes across midnight + 12-hour formatting
    tl = Timeline(
        title="Arc",
        width=320,
        height=180,
        fps=24,
        duration=30.0,
        total_frames=720,
        audio=TimelineAudioTrack(mix_path="inputs/mix.wav"),
        clips=[
            TimelineClip(shot_id="s1", index=0, start=0.0, end=10.0, frames=240, section="Intro"),
            TimelineClip(shot_id="s2", index=1, start=10.0, end=20.0, frames=240, section="Chorus"),
            TimelineClip(shot_id="s3", index=2, start=20.0, end=30.0, frames=240, section="Outro"),
        ],
    )
    ov_sec = TimelineOverlay(
        id="sec_clock",
        kind="clock",
        start=0.0,
        end=30.0,
        params={
            "start_time": "23:50:00",
            "end_time": "01:00:00",
            "format_24h": False,
            "section_times": {"Intro": "23:50:00", "Chorus": "00:10:00", "Outro": "01:00:00"},
        },
    )
    spec_sec = parse_clock_spec(ov_sec, tl)
    assert format_story_clock_at(0.0, 0.0, 30.0, spec_sec) == "11:50:00 PM"
    assert format_story_clock_at(10.0, 0.0, 30.0, spec_sec) == "12:10:00 AM"
    assert format_story_clock_at(20.0, 0.0, 30.0, spec_sec) == "01:00:00 AM"

    with pytest.raises(ConfigError):
        parse_clock_seconds("25:99")
    with pytest.raises(ConfigError):
        parse_clock_seconds("not-a-time")


def test_mission_countdown_t_minus_through_zero_to_t_plus() -> None:
    ov = TimelineOverlay(
        id="launch_cd",
        kind="countdown",
        start=0.0,
        end=60.0,
        params={"t_zero_seconds": 30.0},
    )
    spec = parse_countdown_spec(ov)
    assert format_countdown_at(0.0, spec) == "T-00:30"
    assert format_countdown_at(29.2, spec) == "T-00:01"
    assert format_countdown_at(30.0, spec) == "T-00:00"
    assert format_countdown_at(31.0, spec) == "T+00:01"
    assert format_countdown_at(45.0, spec) == "T+00:15"

    ov_tenths = TimelineOverlay(
        id="fine_cd",
        kind="countdown",
        start=0.0,
        end=10.0,
        params={
            "t_zero_seconds": 5.0,
            "show_tenths": True,
            "prefix_minus": "L-",
            "prefix_plus": "L+",
        },
    )
    spec_t = parse_countdown_spec(ov_tenths)
    assert format_countdown_at(4.6, spec_t) == "L-00:00.4"
    assert format_countdown_at(5.0, spec_t) == "L-00:00.0"
    assert format_countdown_at(5.3, spec_t) == "L+00:00.3"


def test_beat_and_section_counter_determinism_and_stress_5000_beats() -> None:
    beats_5000 = [round(i * 0.4, 3) for i in range(5000)]
    tl = Timeline(
        title="Tempo Test",
        width=320,
        height=180,
        fps=24,
        duration=2000.0,
        total_frames=48000,
        audio=TimelineAudioTrack(mix_path="inputs/mix.wav", beats=beats_5000, bars=[0.0, 1.6, 3.2]),
        clips=[
            TimelineClip(shot_id="s1", index=0, start=0.0, end=4.0, frames=96, section="Verse 1"),
            TimelineClip(shot_id="s2", index=1, start=4.0, end=8.0, frames=96, section="Verse 1"),
            TimelineClip(shot_id="s3", index=2, start=8.0, end=12.0, frames=96, section="Chorus"),
        ],
    )
    ov_beats = TimelineOverlay(
        id="attempt_ctr",
        kind="counter",
        start=0.0,
        end=2000.0,
        params={"prefix": "ATTEMPT ", "start_value": 1, "zero_pad": 2, "trigger": "beats"},
    )
    spec_b = parse_counter_spec(ov_beats)
    triggers = resolve_counter_triggers(tl, ov_beats, spec_b)
    assert len(triggers) == 5000
    assert format_counter_at(0.0, 0.0, triggers, spec_b) == "ATTEMPT 01"
    assert format_counter_at(0.4, 0.0, triggers, spec_b) == "ATTEMPT 02"
    assert format_counter_at(4.4, 0.0, triggers, spec_b) == "ATTEMPT 12"

    # Section-triggered counter merges contiguous same-section clips
    ov_sec = TimelineOverlay(
        id="take_ctr",
        kind="counter",
        start=0.0,
        end=12.0,
        params={"prefix": "TAKE ", "start_value": 1, "zero_pad": 2, "trigger": "sections"},
    )
    spec_s = parse_counter_spec(ov_sec)
    sec_triggers = resolve_counter_triggers(tl, ov_sec, spec_s)
    assert sec_triggers == (0.0, 8.0)
    assert format_counter_at(5.0, 0.0, sec_triggers, spec_s) == "TAKE 01"
    assert format_counter_at(8.5, 0.0, sec_triggers, spec_s) == "TAKE 02"


def test_sanitization_and_ffmpeg_drawtext_injection_defense() -> None:
    payload = "TAKE:1' ; [0:v]drawtext=text='pwn'%\n\r\x00\\evil"
    cleaned = sanitize_overlay_text(payload, max_len=64)
    assert "\n" not in cleaned
    assert "\r" not in cleaned
    assert "\x00" not in cleaned

    escaped = escape_ffmpeg_drawtext(payload)
    assert "\n" not in escaped
    assert "\\:" in escaped
    assert "\\'" in escaped
    assert "\\;" in escaped
    assert "\\[" in escaped
    assert "\\]" in escaped
    assert "\\%" in escaped

    # All diegetic badge styles render safely on untrusted text without crashing
    for style in DIEGETIC_STYLES:
        img = render_diegetic_badge_rgba(640, 360, text=payload, label=payload, style=style)
        assert img.mode == "RGBA"
        assert img.width >= 16 and img.height >= 16


@pytest.mark.parametrize("kind", sorted(PROGRAMMATIC_TRANSITION_KINDS))
@pytest.mark.parametrize("dims", [(320, 180), (180, 320), (12, 12)])
def test_programmatic_device_transitions_resolution_and_short_clip_safe(
    kind: str, dims: tuple[int, int]
) -> None:
    w, h = dims
    out_seq = np.full((12, h, w, 3), (20, 40, 210), dtype=np.uint8)
    # Deliberately mismatched incoming shape & shorter frame count!
    inc_seq = np.full((3, max(8, h // 2), max(8, w // 2), 3), (220, 50, 30), dtype=np.uint8)

    rendered = render_device_transition_frames(out_seq, inc_seq, kind=kind, fps=24.0)
    assert rendered.shape == (12, h, w, 3)
    assert rendered.dtype == np.uint8
    # Final frame lands cleanly on incoming clip color (red-dominant)
    assert float(np.mean(rendered[-1, :, :, 0])) > 200.0
    assert float(np.mean(rendered[-1, :, :, 2])) < 50.0
    # Opening frame starts near outgoing clip color (blue-dominant)
    assert float(np.mean(rendered[0, :, :, 2])) > 120.0

    # Single-frame edge case never crashes
    single = render_device_transition_frames(out_seq[:1], inc_seq[:1], kind=kind)
    assert single.shape == (1, h, w, 3)


@needs_ffmpeg
def test_e2e_mvd_post_builtin_framing_overlays_and_device_transitions(tmp_path: Path) -> None:
    project, manifest, analysis = _make_sample_project(tmp_path)
    in_vid = project.output_dir / "Midnight_Signal.mp4"
    _make_solid_mp4(
        in_vid,
        width=320,
        height=180,
        fps=24,
        segments=[(24, (15, 25, 45)), (24, (180, 40, 35)), (24, (25, 160, 70))],
        with_audio=True,
    )

    tl = build_timeline(project, manifest, analysis)
    # Attach declarative clock, countdown, and beat counter overlays + device transitions
    tl.overlays.extend(
        [
            TimelineOverlay(
                id="story_clock",
                kind="clock",
                start=0.0,
                end=3.0,
                params={
                    "start_time": "23:58",
                    "end_time": "00:04",
                    "position": "upper_right",
                    "style": "timecode_hud",
                },
            ),
            TimelineOverlay(
                id="mission_cd",
                kind="countdown",
                start=0.0,
                end=3.0,
                params={
                    "t_zero_seconds": 1.5,
                    "position": "upper_left",
                    "style": "led_display",
                    "label": "SYNC",
                },
            ),
            TimelineOverlay(
                id="beat_take",
                kind="counter",
                start=0.0,
                end=3.0,
                params={
                    "prefix": "TAKE ",
                    "start_value": 1,
                    "trigger": "beats",
                    "position": "lower_left",
                    "style": "archival_stamp",
                },
            ),
        ]
    )
    tl.clips[1].transition_in = TimelineTransition(
        kind="grid_tile_flip", duration_seconds=0.5, overlap_frames=12
    )
    tl.clips[2].transition_in = TimelineTransition(
        kind="phone_swipe_up", duration_seconds=0.5, overlap_frames=12
    )
    sidecar = timeline_sidecar_path(in_vid)
    write_timeline(tl, sidecar, project_root=project.root)

    out_vid = project.output_dir / "Midnight_Signal_post.mp4"
    res = api.post_assemble(
        project.root,
        input_video=in_vid,
        output=out_vid,
        hooks=["device_transitions", "framing_overlays"],
    )
    assert res.hooks_run == ["device_transitions", "framing_overlays"]
    assert out_vid.is_file()

    # Audio stream & geometry preserved across both built-in post hooks
    from mvdirector import media

    probed_out = media.probe(out_vid)
    assert probed_out.has_audio is True
    assert probed_out.width == 320 and probed_out.height == 180

    # Verify overlays visibly painted corners relative to clean input video!
    before_f = _sample_rgb_frame(in_vid, 0.4, 320, 180)
    after_f = _sample_rgb_frame(out_vid, 0.4, 320, 180)
    top_right_diff = float(
        np.mean(np.abs(after_f[:60, 180:].astype(float) - before_f[:60, 180:].astype(float)))
    )
    top_left_diff = float(
        np.mean(np.abs(after_f[:60, :140].astype(float) - before_f[:60, :140].astype(float)))
    )
    assert top_right_diff > 5.0, f"Clock overlay did not render visibly (diff={top_right_diff})"
    assert top_left_diff > 5.0, f"Countdown overlay did not render visibly (diff={top_left_diff})"

    # Verify overlay digits actually change over time between t=0.2s and t=2.2s
    early_corner = _sample_rgb_frame(out_vid, 0.2, 320, 180)[:60, :140]
    late_corner = _sample_rgb_frame(out_vid, 2.2, 320, 180)[:60, :140]
    assert float(np.mean(np.abs(late_corner.astype(float) - early_corner.astype(float)))) > 2.0

    # Verify device transition altered pixels at cut boundary (t=1.0s)
    cut_before = _sample_rgb_frame(in_vid, 0.95, 320, 180)
    cut_after = _sample_rgb_frame(out_vid, 0.95, 320, 180)
    center_diff = float(
        np.mean(
            np.abs(
                cut_after[50:130, 80:240].astype(float) - cut_before[50:130, 80:240].astype(float)
            )
        )
    )
    assert center_diff > 8.0, (
        f"Device transition did not visibly transform cut frame ({center_diff})"
    )

    # Adversarial: symlink inputs rejected directly
    sym_in = project.output_dir / "sym_in.mp4"
    sym_in.symlink_to(in_vid)
    with pytest.raises(MVDError, match="symlink"):
        apply_timeline_framing_overlays(sym_in, project.output_dir / "out2.mp4", tl)
    with pytest.raises(MVDError, match="symlink"):
        apply_timeline_device_transitions(sym_in, project.output_dir / "out3.mp4", tl)


def test_crt_channel_snap_respects_beat_times() -> None:
    out_a = np.full((12, 64, 96, 3), (10, 20, 220), dtype=np.uint8)
    inc_b = np.full((12, 64, 96, 3), (220, 20, 10), dtype=np.uint8)
    early = render_device_transition_frames(
        out_a,
        inc_b,
        kind="crt_channel_snap",
        fps=24.0,
        intensity=0.5,
        params={"beat_times": [0.125], "start_sec": 0.0, "end_sec": 0.5},
    )
    late = render_device_transition_frames(
        out_a,
        inc_b,
        kind="crt_channel_snap",
        fps=24.0,
        intensity=0.5,
        params={"beat_times": [0.375], "start_sec": 0.0, "end_sec": 0.5},
    )
    assert float(np.mean(early[5, :, :, 0])) > float(np.mean(early[5, :, :, 2]))
    assert float(np.mean(late[5, :, :, 2])) > float(np.mean(late[5, :, :, 0]))


def test_section_times_repeated_labels_do_not_spin_or_rewind() -> None:
    tl = Timeline(
        title="Arc",
        width=320,
        height=180,
        fps=24,
        duration=50.0,
        total_frames=1200,
        audio=TimelineAudioTrack(mix_path="inputs/mix.wav"),
        clips=[
            TimelineClip(shot_id="s1", index=0, start=0.0, end=10.0, frames=240, section="Intro"),
            TimelineClip(shot_id="s2", index=1, start=10.0, end=20.0, frames=240, section="Verse"),
            TimelineClip(shot_id="s3", index=2, start=20.0, end=30.0, frames=240, section="Chorus"),
            TimelineClip(shot_id="s4", index=3, start=30.0, end=40.0, frames=240, section="Verse"),
            TimelineClip(shot_id="s5", index=4, start=40.0, end=50.0, frames=240, section="Chorus"),
        ],
    )
    ov = TimelineOverlay(
        id="rep_sec_clock",
        kind="clock",
        start=0.0,
        end=50.0,
        params={
            "start_time": "23:50",
            "end_time": "01:00",
            "section_times": {"Intro": "23:50", "Verse": "00:05", "Chorus": "00:20"},
        },
    )
    spec = parse_clock_spec(ov, tl)
    assert len(spec.keyframes) == 3
    assert format_story_clock_at(0.0, 0.0, 50.0, spec) == "23:50"
    assert format_story_clock_at(10.0, 0.0, 50.0, spec) == "00:05"
    assert format_story_clock_at(25.0, 0.0, 50.0, spec) == "00:20"
    assert format_story_clock_at(35.0, 0.0, 50.0, spec) == "00:20"

    # Explicit section_starts deduplicates repeated keys the same way
    spec_starts = parse_clock_spec(
        ov.params,
        section_starts=[(0.0, "Intro"), (10.0, "Verse"), (20.0, "Chorus"), (30.0, "Verse")],
    )
    assert len(spec_starts.keyframes) == 3


def test_overlay_eval_preserves_declarative_clock_span_and_empty_input_guards(
    tmp_path: Path,
) -> None:
    tl = Timeline(
        title="Preview",
        width=320,
        height=180,
        fps=24,
        duration=100.0,
        total_frames=2400,
        audio=TimelineAudioTrack(mix_path="inputs/mix.wav"),
    )
    ov = TimelineOverlay(
        id="long_clk",
        kind="clock",
        start=0.0,
        end=100.0,
        params={"start_time": "23:57", "end_time": "06:40"},
    )
    _, _, eval_fn = _overlay_eval(ov, tl, 24.0, None)
    # At t=0.5s of a 100s span (e.g. during a shorter preview cut), clock stays near 23:59
    assert eval_fn(0.5) == "23:59"

    with pytest.raises(ConfigError, match="at least one text frame"):
        encode_diegetic_badge_mov(
            tmp_path / "empty.mov",
            width=320,
            height=180,
            ov_fps=4.0,
            texts=[],
            chrome=BadgeChrome(),
        )

    out_a = np.full((4, 32, 32, 3), (10, 20, 200), dtype=np.uint8)
    empty_b = np.empty((0, 32, 32, 3), dtype=np.uint8)
    res = render_device_transition_frames(out_a, empty_b, kind="grid_tile_flip")
    assert res.shape == out_a.shape and np.array_equal(res, out_a)


def test_device_transition_split_follows_real_cut_when_window_is_clamped() -> None:
    from mvdirector.framing_post import _cut_frame_index

    # Unclamped window centred on the cut: split in the middle.
    assert _cut_frame_index(10.0, 9.75, 24.0, 12) == 6
    # Cut at 0.1 s with a 0.5 s transition: window clamped to start at 0.0.
    # The incoming clip begins ~2 frames in, not at frame 6.
    assert _cut_frame_index(0.1, 0.0, 24.0, 12) == 2
    # Window pushed right by a previous transition: the cut is early in the window.
    assert _cut_frame_index(5.0, 4.95, 24.0, 12) == 1
    # Always leaves at least one outgoing and one incoming frame.
    assert _cut_frame_index(9.0, 9.0, 24.0, 12) == 1
    assert _cut_frame_index(20.0, 9.0, 24.0, 12) == 11
