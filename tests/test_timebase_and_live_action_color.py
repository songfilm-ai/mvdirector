# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for rational cinema timebase lock (24000/1001) and live-action color matching."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector import media
from mvdirector.assemble import (
    ClipPlan,
    _nearest_live_action_index,
    assemble,
    clip_command,
    effective_frame_rate,
    frame_counts,
    is_live_action_attempt,
    plan_clips,
)
from mvdirector.config import ProjectConfig, VideoConfig
from mvdirector.models import (
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    ContinuityMode,
    Manifest,
    RetryStrategy,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from mvdirector.qc.color_drift import (
    ColorAffine,
    LiveActionColorMatch,
    estimate_sensor_grain_sigma,
    fit_live_action_color_and_grain_match,
)
from mvdirector.timebase import (
    ffmpeg_fps_expr,
    ffmpeg_timebase_expr,
    is_ntsc_timebase,
    mp4_video_track_timescale,
    normalize_fps_rational,
    resolve_frame_rate,
    seconds_to_frames,
)


class TestRationalTimebase:
    def test_normalize_presets_and_reduction(self) -> None:
        assert normalize_fps_rational(None) is None
        assert normalize_fps_rational("") is None
        assert normalize_fps_rational("integer") is None
        assert normalize_fps_rational("24/1") is None
        assert normalize_fps_rational("23.976") == "24000/1001"
        assert normalize_fps_rational("23.98") == "24000/1001"
        assert normalize_fps_rational("24000/1001") == "24000/1001"
        assert normalize_fps_rational("48000/2002") == "24000/1001"
        assert normalize_fps_rational("29.97") == "30000/1001"
        assert normalize_fps_rational("59.94") == "60000/1001"

    @pytest.mark.parametrize(
        "bad_value",
        [
            "0/1",
            "24/0",
            "-24000/1001",
            "24000/1001;rm -rf /",
            "24000/1001\n",
            "9999/1",
            "1/2",
            "abc",
        ],
    )
    def test_normalize_rejects_malformed_values(self, bad_value: str) -> None:
        with pytest.raises(ValueError):
            normalize_fps_rational(bad_value)

    def test_video_config_and_manifest_validation(self) -> None:
        cfg_cinema = VideoConfig(fps_rational="23.976")
        assert cfg_cinema.fps == 24
        assert cfg_cinema.fps_rational == "24000/1001"

        cfg_ntsc30 = VideoConfig(fps_rational="29.97")
        assert cfg_ntsc30.fps == 30
        assert cfg_ntsc30.fps_rational == "30000/1001"

        with pytest.raises(ValidationError, match="conflicts with video.fps_rational"):
            VideoConfig(fps=30, fps_rational="24000/1001")

        # Integer-valued rational strings must also reconcile or reject conflicts instead of
        # silently normalizing away to None.
        cfg_int_auto = VideoConfig(fps_rational="30/1")
        assert cfg_int_auto.fps == 30
        assert cfg_int_auto.fps_rational is None
        cfg_int_same = VideoConfig(fps=24, fps_rational="24/1")
        assert cfg_int_same.fps == 24
        assert cfg_int_same.fps_rational is None
        with pytest.raises(ValidationError, match="conflicts with video.fps_rational"):
            VideoConfig(fps=24, fps_rational="30/1")

        manifest = Manifest(title="Demo", duration=240.0, fps=24, fps_rational="23.976")
        assert manifest.fps_rational == "24000/1001"
        assert effective_frame_rate(manifest) == Fraction(24000, 1001)

        with pytest.raises(ValidationError, match="conflicts with manifest.fps_rational"):
            Manifest(title="Demo", duration=10.0, fps=30, fps_rational="24000/1001")
        with pytest.raises(ValidationError, match="conflicts with manifest.fps_rational"):
            Manifest(title="Demo", duration=10.0, fps=24, fps_rational="30/1")

    def test_effective_frame_rate_falls_back_to_video_config(self) -> None:
        manifest = Manifest(title="Demo", duration=10.0, fps=24)
        video_cfg = VideoConfig(fps=24, fps_rational="24000/1001")
        assert effective_frame_rate(manifest, video_cfg) == Fraction(24000, 1001)

    def test_four_minute_zero_sync_drift_at_23976(self) -> None:
        rate = resolve_frame_rate(24, "24000/1001")
        assert is_ntsc_timebase(rate)
        assert ffmpeg_fps_expr(rate) == "24000/1001"
        assert ffmpeg_timebase_expr(rate) == "1001/24000"
        assert mp4_video_track_timescale(rate) == 24000

        shots = [
            Shot(
                index=i,
                id=f"shot_{i:02d}",
                type=ShotType.BROLL,
                start=float(i * 4),
                end=float((i + 1) * 4),
                audio_slice=AudioSlice(
                    path="inputs/mix.wav",
                    start=float(i * 4),
                    end=float((i + 1) * 4),
                    head_handle=0.0,
                ),
                num_frames=96,
            )
            for i in range(60)  # 240.0 seconds total
        ]
        counts = frame_counts(shots, rate)
        total_frames = sum(counts)
        assert total_frames == seconds_to_frames(240.0, rate)
        assert total_frames == 5754
        actual_duration_s = float(Fraction(total_frames, 1) / rate)
        assert abs(actual_duration_s - 240.0) < (0.5 / float(rate))

    def test_clip_command_rational_vs_integer(self, tmp_path: Path) -> None:
        src = tmp_path / "shot.mp4"
        src.write_bytes(b"fake")
        out = tmp_path / "out.mp4"
        plan = ClipPlan(shot_id="shot_01", frames=48, source=src, is_video=True, head_handle=0.0)

        cmd_int = clip_command(plan, out, 640, 360, 24)
        assert "-video_track_timescale" not in cmd_int
        assert "fps=24," in cmd_int[cmd_int.index("-vf") + 1]

        cmd_ntsc = clip_command(plan, out, 640, 360, Fraction(24000, 1001))
        vf = cmd_ntsc[cmd_ntsc.index("-vf") + 1]
        assert "fps=24000/1001," in vf
        assert "settb=1001/24000" in vf
        assert "-r" in cmd_ntsc
        assert cmd_ntsc[cmd_ntsc.index("-r") + 1] == "24000/1001"
        assert "-video_track_timescale" in cmd_ntsc
        assert cmd_ntsc[cmd_ntsc.index("-video_track_timescale") + 1] == "24000"


class TestNonDestructiveLiveActionColorMatch:
    def test_estimate_sensor_grain_sigma(self) -> None:
        rng = np.random.default_rng(42)
        clean = np.full((128, 128, 3), 120, dtype=np.uint8)
        assert estimate_sensor_grain_sigma([clean]) < 0.05

        # Sharp step edge without noise should still yield near-zero MAD grain.
        edge = clean.copy()
        edge[:, 64:] = 220
        assert estimate_sensor_grain_sigma([edge]) < 0.05

        # Synthetic Gaussian sensor noise (sigma = 5.0) should recover ~5.0 at both small and
        # 1080p resolutions (center-cropping avoids bilinear low-pass attenuation of fine grain).
        noisy = np.clip(120.0 + rng.normal(0.0, 5.0, size=(256, 256, 3)), 0, 255).astype(np.uint8)
        est = estimate_sensor_grain_sigma([noisy])
        assert 3.5 <= est <= 6.5

        noisy_1080 = np.clip(120.0 + rng.normal(0.0, 5.0, size=(1080, 1920, 3)), 0, 255).astype(
            np.uint8
        )
        est_1080 = estimate_sensor_grain_sigma([noisy_1080])
        assert 3.5 <= est_1080 <= 6.5

        assert estimate_sensor_grain_sigma([np.empty((0, 0, 3), dtype=np.uint8)]) == 0.0
        with pytest.raises(ValueError, match="max_side"):
            estimate_sensor_grain_sigma([clean], max_side=2)

    def test_live_action_color_match_identity_consistency(self) -> None:
        tiny = LiveActionColorMatch(affine=ColorAffine.identity(), grain_strength=0.001)
        assert tiny.is_identity()
        assert tiny.to_ffmpeg_filter() is None

        nan_grain = LiveActionColorMatch(affine=ColorAffine.identity(), grain_strength=float("nan"))
        assert nan_grain.is_identity()
        assert nan_grain.to_ffmpeg_filter() is None

    def test_fit_live_action_match_identity_and_adaptation(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.integers(30, 210, size=(120, 160, 3), dtype=np.uint8)
        same = fit_live_action_color_and_grain_match([base], [base])
        assert same.is_identity()
        assert same.to_ffmpeg_filter() is None

        # AI cutaway: cool tint, crushed blacks (0..180), smooth (no sensor grain).
        grad = np.linspace(0, 180, 160, dtype=np.float64)[None, :, None]
        ai = np.broadcast_to(grad, (120, 160, 3)).copy()
        ai[:, :, 0] *= 0.85  # cooler red
        ai[:, :, 2] = np.clip(ai[:, :, 2] * 1.10, 0, 255)  # stronger blue
        ai_u8 = np.clip(ai, 0, 255).astype(np.uint8)

        # Real camera clip: warm tint, lifted filmic black floor (~22), ISO sensor grain.
        cam = np.broadcast_to(grad, (120, 160, 3)).copy()
        cam[:, :, 0] = np.clip(cam[:, :, 0] * 1.05 + 28.0, 0, 255)
        cam[:, :, 1] = np.clip(cam[:, :, 1] * 1.00 + 22.0, 0, 255)
        cam[:, :, 2] = np.clip(cam[:, :, 2] * 0.90 + 18.0, 0, 255)
        cam += rng.normal(0.0, 4.5, size=cam.shape)
        cam_u8 = np.clip(cam, 0, 255).astype(np.uint8)

        match = fit_live_action_color_and_grain_match([ai_u8], [cam_u8])
        assert not match.is_identity()
        assert match.grain_strength > 1.0
        vf = match.to_ffmpeg_filter()
        assert vf is not None
        assert "noise=alls=" in vf

        matched_ai = match.affine.apply(ai_u8)
        before_mean_err = float(np.abs(ai_u8.mean(axis=(0, 1)) - cam_u8.mean(axis=(0, 1))).mean())
        after_mean_err = float(
            np.abs(matched_ai.mean(axis=(0, 1)) - cam_u8.mean(axis=(0, 1))).mean()
        )
        assert after_mean_err < before_mean_err

        before_black_err = float(
            np.abs(
                np.percentile(ai_u8, 2, axis=(0, 1)) - np.percentile(cam_u8, 2, axis=(0, 1))
            ).mean()
        )
        after_black_err = float(
            np.abs(
                np.percentile(matched_ai, 2, axis=(0, 1)) - np.percentile(cam_u8, 2, axis=(0, 1))
            ).mean()
        )
        assert after_black_err < before_black_err

    def test_is_live_action_attempt_and_nearest_index(self, tmp_path: Path) -> None:
        ai_att = Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="scene",
            path="clips/ai.mp4",
            profile_id="default_i2v",
        )
        la_att_profile = Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="camera",
            path="clips/cam.mp4",
            profile_id="live_action",
        )
        la_att_param = Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="camera",
            path="clips/cam2.mp4",
            params={"live_action": True},
        )
        assert not is_live_action_attempt(ai_att)
        assert not is_live_action_attempt(None)
        assert is_live_action_attempt(la_att_profile)
        assert is_live_action_attempt(la_att_param)

        p = tmp_path / "x.mp4"
        plans = [
            ClipPlan("s0", 24, p, True, 0.0, is_live_action=True),
            ClipPlan("s1", 24, p, True, 0.0, is_live_action=False),
            ClipPlan("s2", 24, p, True, 0.0, is_live_action=True),
        ]
        # Tie between index 0 and index 2 prefers preceding live-action clip (0).
        assert _nearest_live_action_index(plans, 1) == 0
        # When an unsampled live-action clip is closer, available_indices falls back to the nearest
        # sampled live-action clip.
        plans_with_gap = [
            ClipPlan("s0", 24, p, True, 0.0, is_live_action=True),
            ClipPlan("s1", 24, p, True, 0.0, is_live_action=False),
            ClipPlan("s2", 24, p, True, 0.0, is_live_action=True),
            ClipPlan("s3", 24, p, True, 0.0, is_live_action=False),
        ]
        assert _nearest_live_action_index(plans_with_gap, 3, available_indices={0}) == 0


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for real stream verification",
)
class TestAssembleRationalAndLiveActionEndToEnd:
    def _make_test_video(
        self, dst: Path, color: tuple[int, int, int], *, noise: float = 0.0, fps: int = 24
    ) -> None:
        r, g, b = color
        hex_c = f"0x{r:02x}{g:02x}{b:02x}"
        vf = f"noise=alls={noise:.1f}:allf=t+u" if noise > 0 else "null"
        media.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={hex_c}:s=160x90:r={fps}:d=1.5",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(dst),
            ]
        )

    def _make_wav(self, dst: Path, duration: float = 2.0) -> None:
        media.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={duration}",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(dst),
            ]
        )

    def test_assemble_locks_24000_1001_and_preserves_live_action_clip(self, tmp_path: Path) -> None:
        inputs_dir = tmp_path / "inputs"
        clips_dir = tmp_path / "clips"
        inputs_dir.mkdir(parents=True)
        clips_dir.mkdir(parents=True)

        mix_path = inputs_dir / "mix.wav"
        self._make_wav(mix_path, duration=2.0)
        cam_clip = clips_dir / "cam_live.mp4"
        ai_clip = clips_dir / "ai_cutaway.mp4"
        self._make_test_video(cam_clip, (165, 130, 105), noise=6.0, fps=24)
        self._make_test_video(ai_clip, (70, 95, 145), noise=0.0, fps=24)

        cfg = ProjectConfig(
            title="HybridCinema",
            video=VideoConfig(
                width=160,
                height=90,
                fps=24,
                fps_rational="23.976",
                live_action_color_match=True,
            ),
        )
        project = Project(root=tmp_path, config=cfg)

        manifest = Manifest(
            title="HybridCinema",
            duration=2.0,
            fps=24,
            fps_rational="24000/1001",
            shots=[
                Shot(
                    index=0,
                    id="shot_live",
                    type=ShotType.BROLL,
                    start=0.0,
                    end=1.0,
                    audio_slice=AudioSlice(
                        path="inputs/mix.wav", start=0.0, end=1.0, head_handle=0.0
                    ),
                    num_frames=24,
                    video=AssetState(
                        status=AssetStatus.PASSED,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=1,
                                prompt="camera clip",
                                path="clips/cam_live.mp4",
                                profile_id="live_action",
                                params={"source": "live_action", "live_action": True},
                            )
                        ],
                        selected_attempt=1,
                    ),
                ),
                Shot(
                    index=1,
                    id="shot_ai",
                    type=ShotType.BROLL,
                    start=1.0,
                    end=2.0,
                    audio_slice=AudioSlice(
                        path="inputs/mix.wav", start=1.0, end=2.0, head_handle=0.0
                    ),
                    num_frames=24,
                    video=AssetState(
                        status=AssetStatus.PASSED,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=2,
                                prompt="ai cutaway",
                                path="clips/ai_cutaway.mp4",
                                profile_id="default_i2v",
                            )
                        ],
                        selected_attempt=1,
                    ),
                ),
            ],
        )

        plans = plan_clips(project, manifest, force=True)
        assert plans[0].is_live_action is True
        assert plans[1].is_live_action is False

        recorded_extra_vf: dict[str, str | None] = {}
        orig_clip_command = clip_command

        def _spy_clip_command(plan: ClipPlan, *args: object, **kwargs: object) -> list[str]:
            recorded_extra_vf[plan.shot_id] = kwargs.get("extra_vf")  # type: ignore[assignment]
            return orig_clip_command(plan, *args, **kwargs)  # type: ignore[arg-type]

        out_mp4 = tmp_path / "final_23976.mp4"
        with patch("mvdirector.assemble.clip_command", side_effect=_spy_clip_command):
            assemble(project, manifest, out_mp4, force=True)

        # Live-action clip must stay 100% untouched; AI cutaway must receive color/grain match.
        assert recorded_extra_vf["shot_live"] is None
        ai_vf = recorded_extra_vf["shot_ai"]
        assert ai_vf is not None
        assert "colorchannelmixer" in ai_vf or "lutrgb" in ai_vf

        # Verify actual MP4 video stream is locked to exact 24000/1001.
        probe_proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate,avg_frame_rate,time_base",
                "-of",
                "json",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        stream = json.loads(probe_proc.stdout)["streams"][0]
        assert stream["r_frame_rate"] == "24000/1001"
        assert stream["avg_frame_rate"] == "24000/1001"
        assert stream["time_base"] == "1/24000"

    def test_assemble_rational_xfade_post_vf_and_continue_grain_continuity(
        self, tmp_path: Path
    ) -> None:
        inputs_dir = tmp_path / "inputs"
        clips_dir = tmp_path / "clips"
        inputs_dir.mkdir(parents=True)
        clips_dir.mkdir(parents=True)

        mix_path = inputs_dir / "mix.wav"
        self._make_wav(mix_path, duration=4.0)
        cam_clip = clips_dir / "cam_live.mp4"
        ai_clip_1 = clips_dir / "ai_1.mp4"
        ai_clip_2 = clips_dir / "ai_2.mp4"
        self._make_test_video(cam_clip, (165, 130, 105), noise=18.0, fps=24)
        self._make_test_video(ai_clip_1, (70, 95, 145), noise=0.0, fps=24)
        self._make_test_video(ai_clip_2, (70, 95, 145), noise=0.0, fps=24)

        cfg = ProjectConfig(
            title="HybridContinueXfade",
            video=VideoConfig(
                width=160,
                height=90,
                fps=24,
                fps_rational="24000/1001",
                live_action_color_match=True,
                color_drift_correction=True,
                transition="blend",
                transition_seconds=0.25,
                paper_grain_strength=1.5,
            ),
        )
        project = Project(root=tmp_path, config=cfg)

        manifest = Manifest(
            title="HybridContinueXfade",
            duration=3.0,
            fps=24,
            fps_rational="24000/1001",
            shots=[
                Shot(
                    index=0,
                    id="shot_live",
                    type=ShotType.BROLL,
                    start=0.0,
                    end=1.0,
                    audio_slice=AudioSlice(
                        path="inputs/mix.wav", start=0.0, end=1.4, head_handle=0.0
                    ),
                    num_frames=36,
                    video=AssetState(
                        status=AssetStatus.PASSED,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=1,
                                prompt="camera clip",
                                path="clips/cam_live.mp4",
                                profile_id="live_action",
                            )
                        ],
                        selected_attempt=1,
                    ),
                ),
                Shot(
                    index=1,
                    id="shot_ai_1",
                    type=ShotType.BROLL,
                    start=1.0,
                    end=2.0,
                    audio_slice=AudioSlice(
                        path="inputs/mix.wav", start=1.0, end=2.4, head_handle=0.0
                    ),
                    num_frames=36,
                    video=AssetState(
                        status=AssetStatus.PASSED,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=2,
                                prompt="ai cutaway 1",
                                path="clips/ai_1.mp4",
                            )
                        ],
                        selected_attempt=1,
                    ),
                ),
                Shot(
                    index=2,
                    id="shot_ai_2",
                    type=ShotType.BROLL,
                    start=2.0,
                    end=3.0,
                    continuity=ContinuityMode.CONTINUE,
                    audio_slice=AudioSlice(
                        path="inputs/mix.wav", start=2.0, end=3.4, head_handle=0.0
                    ),
                    num_frames=36,
                    still=AssetState(
                        status=AssetStatus.PASSED,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=3,
                                prompt="handoff",
                                path="clips/handoff.png",
                                params={"handoff": True},
                            )
                        ],
                        selected_attempt=1,
                    ),
                    video=AssetState(
                        status=AssetStatus.PASSED,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=3,
                                prompt="ai continue",
                                path="clips/ai_2.mp4",
                            )
                        ],
                        selected_attempt=1,
                    ),
                ),
            ],
        )

        recorded_extra_vf: dict[str, str | None] = {}
        orig_clip_command = clip_command

        def _spy_clip_command(plan: ClipPlan, *args: object, **kwargs: object) -> list[str]:
            recorded_extra_vf[plan.shot_id] = kwargs.get("extra_vf")  # type: ignore[assignment]
            return orig_clip_command(plan, *args, **kwargs)  # type: ignore[arg-type]

        out_mp4 = tmp_path / "final_continue_xfade.mp4"
        with patch("mvdirector.assemble.clip_command", side_effect=_spy_clip_command):
            assemble(project, manifest, out_mp4, force=True)

        assert recorded_extra_vf["shot_live"] is None
        ai_1_vf = recorded_extra_vf["shot_ai_1"]
        assert ai_1_vf is not None
        assert "noise=alls=" in ai_1_vf
        ai_2_vf = recorded_extra_vf["shot_ai_2"]
        assert ai_2_vf is not None
        assert "noise=alls=" in ai_2_vf
        assert "lutrgb=" in ai_2_vf

        probe_proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=r_frame_rate,avg_frame_rate,time_base,nb_read_frames",
                "-of",
                "json",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        stream = json.loads(probe_proc.stdout)["streams"][0]
        assert stream["r_frame_rate"] == "24000/1001"
        assert stream["avg_frame_rate"] == "24000/1001"
        assert stream["time_base"] == "1/24000"
        assert int(stream["nb_read_frames"]) == sum(
            frame_counts(manifest.shots, Fraction(24000, 1001))
        )

    @pytest.mark.parametrize(
        ("fps_rational", "mix_seconds", "expected_rate", "expected_tick"),
        [
            (None, 6.09, "24/1", 512),
            ("24000/1001", 6.10, "24000/1001", 1001),
        ],
    )
    def test_24fps_xfade_concat_uniform_cfr_and_trailing_audio_tail_coverage(
        self,
        tmp_path: Path,
        fps_rational: str | None,
        mix_seconds: float,
        expected_rate: str,
        expected_tick: int,
    ) -> None:
        """24fps & 24000/1001 xfade+concat preserve CFR packets and all padded tail frames."""
        import wave

        from mvdirector.config import VideoConfig

        sr = 24000
        n_samples = int(round(mix_seconds * sr))
        wav_path = tmp_path / "inputs" / "mix.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"\x00\x00" * n_samples)

        clips_dir = tmp_path / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(1, 4):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc2=s=128x128:r={expected_rate}:d=5",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(clips_dir / f"c{idx}.mp4"),
                ],
                check=True,
            )

        cfg = ProjectConfig(
            title="CFRCheck",
            video=VideoConfig(
                width=128,
                height=128,
                fps=24,
                fps_rational=fps_rational,
                encoder="libx264",
                transition="blend",
                transition_seconds=0.33,  # 8 frames at 24fps (previously produced 508/12288)
                color_drift_correction=False,
            ),
        )
        project = Project(root=tmp_path, config=cfg)
        frame_dur = 1001.0 / 24000.0 if fps_rational == "24000/1001" else 1.0 / 24.0
        bounds = [
            (0.0, 47 * frame_dur),
            (47 * frame_dur, 96 * frame_dur),
            (96 * frame_dur, 144 * frame_dur),
        ]
        shots = [
            Shot(
                index=i,
                id=f"s{i + 1:03d}",
                type=ShotType.BROLL,
                start=s0,
                end=s1,
                audio_slice=AudioSlice(
                    path="inputs/mix.wav", start=s0, end=s1 + 0.5, head_handle=0.0
                ),
                num_frames=72,
                video=AssetState(
                    status=AssetStatus.PASSED,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=i + 1,
                            prompt="p",
                            path=f"clips/c{i + 1}.mp4",
                        )
                    ],
                    selected_attempt=1,
                ),
            )
            for i, (s0, s1) in enumerate(bounds)
        ]
        manifest = Manifest(
            title="CFRCheck",
            duration=mix_seconds,
            fps=24,
            fps_rational=fps_rational,
            shots=shots,
        )
        out_mp4 = tmp_path / "cfr_out.mp4"
        assemble(project, manifest, out_mp4, force=True)

        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_streams",
                    "-show_packets",
                    "-select_streams",
                    "v:0",
                    "-of",
                    "json",
                    str(out_mp4),
                ]
            ).decode()
        )
        vs = probe["streams"][0]
        pkt_durs = {pk.get("duration") for pk in probe["packets"]}
        assert vs["r_frame_rate"] == expected_rate
        assert vs["avg_frame_rate"] == expected_rate
        assert pkt_durs == {expected_tick}, f"Non-uniform packet durations: {sorted(pkt_durs)}"
        assert int(vs["nb_read_frames"]) == 147
        assert float(vs["duration"]) >= mix_seconds
