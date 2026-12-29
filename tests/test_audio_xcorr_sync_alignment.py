# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit, composed, boundary, stress, and security tests for audio-to-audio sync alignment."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mvdirector import assemble, calibrate, media
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import ResolvedProfile
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.errors import MediaToolError
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.project import Project
from mvdirector.qc import lipsync
from mvdirector.qc.faces import Face
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.remote import RemoteVideoQCResult
from mvdirector.qc.video import VideoQC
from mvdirector.retry import RetryPolicy
from tests.conftest import _TEST_MEDIA_RUN_TIMEOUT_SECONDS, FakeComfy, needs_ffmpeg

SR = 16000
FPS = 24


def _synthetic_vocal(
    duration: float = 4.0,
    sr: int = SR,
    seed: int = 7,
    *,
    base_f0: float = 185.0,
    onsets: tuple[tuple[float, float, float], ...] | None = None,
) -> np.ndarray:
    """Generate a broadband, syllable-modulated synthetic vocal waveform."""
    rng = np.random.default_rng(seed)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    if onsets is None:
        onsets = (
            (0.30, 0.22, 0.90),
            (0.68, 0.18, 0.75),
            (1.08, 0.32, 1.00),
            (1.62, 0.20, 0.80),
            (2.02, 0.28, 0.95),
            (2.55, 0.24, 0.78),
            (3.05, 0.36, 0.88),
        )
    env = np.zeros(n, dtype=np.float64)
    for center, width, amp in onsets:
        if center < duration:
            env += amp * np.exp(-0.5 * ((t - center) / (width * 0.35)) ** 2)
    f0 = base_f0 + 32.0 * np.sin(2.0 * np.pi * 0.9 * t) + 14.0 * np.sin(2.0 * np.pi * 2.3 * t)
    phase = np.cumsum(2.0 * np.pi * f0 / sr)
    carrier = (
        0.50 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase + 0.4)
        + 0.20 * np.sin(3.0 * phase + 1.1)
        + 0.12 * np.sin(5.0 * phase + 0.7)
        + 0.08 * np.sin(7.0 * phase + 1.9)
        + 0.06 * rng.standard_normal(n)
    )
    return 0.35 * env * carrier


def _shift_waveform(
    samples: np.ndarray, frames: int, *, fps: int = FPS, sr: int = SR
) -> np.ndarray:
    """Shift ``samples`` by ``frames`` (+frames = delayed/late, -frames = early)."""
    shift_n = int(round((frames / float(fps)) * sr))
    if shift_n > 0:
        return np.concatenate([np.zeros(shift_n, dtype=np.float64), samples[:-shift_n]])
    if shift_n < 0:
        return np.concatenate([samples[-shift_n:], np.zeros(-shift_n, dtype=np.float64)])
    return samples.copy()


def _randomize_stft_phase(samples: np.ndarray, *, seed: int = 19) -> np.ndarray:
    """Simulate a phase-incoherent audio vocoder preserving STFT magnitudes only."""
    rng = np.random.default_rng(seed)
    win_len = 512
    hop = 128
    win = np.hanning(win_len)
    n = len(samples)
    out = np.zeros(n + win_len, dtype=np.float64)
    norm = np.zeros(n + win_len, dtype=np.float64)
    padded = np.pad(samples, (0, win_len))
    for start in range(0, n, hop):
        frame = padded[start : start + win_len] * win
        spec = np.fft.rfft(frame)
        rand_phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=spec.shape))
        recon = np.fft.irfft(np.abs(spec) * rand_phase, n=win_len) * win
        out[start : start + win_len] += recon
        norm[start : start + win_len] += win**2
    mask = norm > 1e-8
    out[mask] /= norm[mask]
    return out[:n]


def _mux_video_with_audio(
    dst: Path,
    audio_samples: np.ndarray | None,
    *,
    duration: float = 3.5,
    sr: int = SR,
    fps: int = FPS,
    width: int = 128,
    height: int = 72,
    flash_frame: int | None = None,
    audio_itsoffset: float = 0.0,
) -> Path:
    """Write a synthetic H.264 MP4 with optional embedded AAC audio and optional bright marker."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(round(duration * fps)))
    raw_video = dst.with_name(f".{dst.stem}_raw.rgb")
    buf = bytearray()
    for idx in range(total_frames):
        # Gentle temporal variation so temporal motion QC passes while keeping flash unmistakable.
        base = 24 + (idx % 4) * 6
        val = 245 if (flash_frame is not None and idx == flash_frame) else base
        buf.extend(bytes([val, val, val]) * (width * height))
    raw_video.write_bytes(bytes(buf))
    wav_tmp: Path | None = None
    try:
        cmd: list[str] = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            str(raw_video.resolve()),
        ]
        if audio_samples is not None:
            wav_tmp = dst.with_name(f".{dst.stem}_aud.wav")
            max_audio_samples = max(1, int(round(duration * sr)))
            trimmed_audio = np.asarray(audio_samples, dtype=np.float32)[:max_audio_samples]
            sf.write(wav_tmp, trimmed_audio, sr)
            cmd.extend(["-threads", "1"])
            if audio_itsoffset != 0.0:
                cmd.extend(["-itsoffset", f"{audio_itsoffset:.4f}"])
            cmd.extend(["-i", str(wav_tmp.resolve())])
        cmd.extend(
            [
                "-threads",
                "1",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "10",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if audio_samples is not None:
            # Avoid output `-t` with `-itsoffset` + rawvideo: FFmpeg 9.x's multithreaded
            # scheduler can deadlock on EOF/limit races; both inputs are already bounded.
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.append("-an")
        cmd.append(str(dst.resolve()))
        media.run(cmd, timeout=30.0)
    finally:
        raw_video.unlink(missing_ok=True)
        if wav_tmp is not None:
            wav_tmp.unlink(missing_ok=True)
    return dst


def _lipsync_shot(
    duration: float = 3.0,
    *,
    head_handle: float = 0.25,
    tail_handle: float = 0.25,
    shot_id: str = "s001",
) -> Shot:
    start = head_handle
    end = start + duration
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=0.0,
            end=end + tail_handle,
            head_handle=head_handle,
        ),
        num_frames=int(round((duration + head_handle + tail_handle) * FPS)),
    )


class _BiasedMouthTracker:
    """Simulates raw visual mouth opening with a fixed anticipatory lag relative to vocal RMS."""

    def __init__(self, ref_samples: np.ndarray, sr: int, lag_frames: int) -> None:
        self._ref = ref_samples
        self._sr = sr
        self._lag_frames = lag_frames

    def track(self, frames: list[np.ndarray]) -> np.ndarray:
        env = lipsync.envelope_at_fps(self._ref, self._sr, float(FPS), len(frames))
        if self._lag_frames > 0:
            return np.concatenate([np.zeros(self._lag_frames), env[: -self._lag_frames]])
        if self._lag_frames < 0:
            k = -self._lag_frames
            return np.concatenate([env[k:], np.zeros(k)])
        return env


class _StubNeuralScorer:
    """Stub end-to-end neural sync scorer returning a fixed SyncMeasurement."""

    def __init__(
        self,
        *,
        correlation: float = 0.80,
        lag_frames: int = 3,
        confidence: float | None = 0.40,
        eval_fps: float = 25.0,
        decoy_correlation: float | None = None,
    ) -> None:
        self._corr = correlation
        self._lag = lag_frames
        self._conf = confidence
        self._eval_fps = eval_fps
        self._decoy = decoy_correlation
        self.calls = 0

    def score(
        self,
        frames: list[np.ndarray],
        fps: float,
        samples: np.ndarray,
        sample_rate: int,
        max_lag_seconds: float,
        max_faces: int = 1,
    ) -> lipsync.SyncMeasurement:
        del frames, fps, samples, sample_rate, max_lag_seconds, max_faces
        self.calls += 1
        corr = self._corr if (self.calls == 1 or self._decoy is None) else self._decoy
        return lipsync.SyncMeasurement(
            correlation=corr,
            lag_frames=self._lag,
            face_presence=1.0,
            eval_fps=self._eval_fps,
            confidence=self._conf,
        )


class _StubFaceAnalyzer:
    def faces(self, frame: np.ndarray) -> list[Face]:
        del frame
        return [Face(bbox=(20, 10, 100, 62), height_fraction=0.72)]


# --------------------------------------------------------------------------- DSP unit tests


@pytest.mark.parametrize("shift_frames", [0, 2, -2, 4, -4, 6, -6])
def test_measure_audio_xcorr_recovers_zero_and_signed_frame_shifts(shift_frames: int) -> None:
    ref = _synthetic_vocal(duration=4.0)
    shifted = _shift_waveform(ref, shift_frames)
    expected = shift_frames / float(FPS)

    res = lipsync.measure_audio_xcorr(shifted, ref, SR, max_lag_seconds=0.25)
    assert res.accepted is True
    assert res.method == "gcc_phat"
    assert res.confidence >= 0.85
    assert res.lag_seconds == pytest.approx(expected, abs=0.002)


def test_measure_audio_xcorr_handles_polarity_inversion_noise_music_and_vocoder() -> None:
    rng = np.random.default_rng(101)
    ref = _synthetic_vocal(duration=4.0)
    late = _shift_waveform(ref, 4)
    expected = 4.0 / FPS

    # Polarity-inverted audio still recovers exact lag.
    inv = lipsync.measure_audio_xcorr(-late, ref, SR, max_lag_seconds=0.25)
    assert inv.accepted is True
    assert inv.lag_seconds == pytest.approx(expected, abs=0.002)

    # Heavy additive white noise (-3 dB SNR).
    noise = rng.standard_normal(len(late))
    noise *= (float(np.std(late)) / max(1e-9, float(np.std(noise)))) * (10.0 ** (3.0 / 20.0))
    noisy = lipsync.measure_audio_xcorr(late + noise, ref, SR, max_lag_seconds=0.25)
    assert noisy.accepted is True
    assert noisy.lag_seconds == pytest.approx(expected, abs=0.003)

    # Louder unrelated background instrumental mix (+3.5 dB over vocal).
    t = np.arange(len(late), dtype=np.float64) / SR
    mix = (
        0.5 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.4 * np.sin(2.0 * np.pi * 277.18 * t)
        + 0.4 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.3 * np.sin(2.0 * np.pi * 440.0 * t) * (np.sin(2.0 * np.pi * 2.0 * t) > 0)
    )
    mix *= (float(np.std(late)) / max(1e-9, float(np.std(mix)))) * 1.5
    mixed = lipsync.measure_audio_xcorr(late + mix, ref, SR, max_lag_seconds=0.25)
    assert mixed.accepted is True
    assert mixed.lag_seconds == pytest.approx(expected, abs=0.003)

    # Phase-incoherent vocoder output falls back to envelope correlation cleanly.
    vocoder_late = _randomize_stft_phase(late, seed=31)
    voc_res = lipsync.measure_audio_xcorr(vocoder_late, ref, SR, max_lag_seconds=0.25)
    assert voc_res.accepted is True
    assert voc_res.method == "envelope"
    assert voc_res.lag_seconds == pytest.approx(expected, abs=0.012)

    # Stereo inputs, mismatched tail padding, quiet (-45 dBFS), and extreme float amplitudes.
    stereo_clip = np.column_stack([late, late * 0.8])
    padded_clip = np.concatenate([stereo_clip, np.zeros((SR, 2))])
    stereo_res = lipsync.measure_audio_xcorr(padded_clip, ref, SR, max_lag_seconds=0.25)
    assert stereo_res.accepted is True
    assert stereo_res.lag_seconds == pytest.approx(expected, abs=0.002)

    quiet_res = lipsync.measure_audio_xcorr(late * 0.015, ref * 0.015, SR, max_lag_seconds=0.25)
    assert quiet_res.accepted is True
    assert quiet_res.lag_seconds == pytest.approx(expected, abs=0.002)

    huge_res = lipsync.measure_audio_xcorr(late * 1e180, ref * 1e180, SR, max_lag_seconds=0.25)
    assert huge_res.accepted is True
    assert math.isfinite(huge_res.confidence)
    assert huge_res.lag_seconds == pytest.approx(expected, abs=0.002)


def test_measure_audio_xcorr_rejects_decoys_ambiguous_periodic_and_invalid_inputs() -> None:
    rng = np.random.default_rng(202)
    ref = _synthetic_vocal(duration=4.0)
    t = np.arange(len(ref), dtype=np.float64) / SR

    # 1. Uncorrelated hallucinated noise.
    assert not lipsync.measure_audio_xcorr(
        rng.standard_normal(len(ref)) * 0.25, ref, SR, max_lag_seconds=0.25
    ).accepted

    # 2. Completely different vocal phrase (independent syllables & pitch).
    other_vocal = _synthetic_vocal(
        duration=4.0,
        seed=99,
        base_f0=245.0,
        onsets=((0.15, 0.25, 0.8), (0.90, 0.28, 0.9), (1.50, 0.22, 0.75), (2.40, 0.35, 1.0)),
    )
    assert not lipsync.measure_audio_xcorr(other_vocal, ref, SR, max_lag_seconds=0.25).accepted

    # 3. Real vocal shifted outside the ±0.25s search window (1.2s off -> decoy rejects).
    far_shifted = np.roll(ref, int(1.2 * SR))
    assert not lipsync.measure_audio_xcorr(far_shifted, ref, SR, max_lag_seconds=0.25).accepted

    # 4. Pure stationary tone (ambiguous periodicity).
    tone = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    assert not lipsync.measure_audio_xcorr(tone, tone, SR, max_lag_seconds=0.25).accepted

    # 5. Strictly periodic 120 BPM click track (ambiguous rhythmic periodicity).
    clicks = np.zeros_like(t)
    for beat in np.arange(0.25, 4.0, 0.5):
        idx = int(beat * SR)
        clicks[idx : idx + 80] = (
            0.5 * np.hanning(80) * np.sin(2 * np.pi * 1000 * np.arange(80) / SR)
        )
    assert not lipsync.measure_audio_xcorr(clicks, clicks, SR, max_lag_seconds=0.25).accepted

    # 6. Silent, very short, empty, NaN-poisoned, >2D, and invalid arguments.
    assert not lipsync.measure_audio_xcorr(
        np.zeros_like(ref), ref, SR, max_lag_seconds=0.25
    ).accepted
    assert not lipsync.measure_audio_xcorr(
        ref, np.zeros_like(ref), SR, max_lag_seconds=0.25
    ).accepted
    assert not lipsync.measure_audio_xcorr(
        ref[: int(0.2 * SR)], ref[: int(0.2 * SR)], SR, max_lag_seconds=0.25
    ).accepted
    assert not lipsync.measure_audio_xcorr(np.zeros(0), ref, SR, max_lag_seconds=0.25).accepted
    assert not lipsync.measure_audio_xcorr(
        np.full_like(ref, np.nan), ref, SR, max_lag_seconds=0.25
    ).accepted
    assert not lipsync.measure_audio_xcorr(
        np.zeros((10, 2, 2)), ref, SR, max_lag_seconds=0.25
    ).accepted
    assert not lipsync.measure_audio_xcorr(ref, ref, SR, max_lag_seconds=0.0).accepted
    assert not lipsync.measure_audio_xcorr(ref, ref, SR, max_lag_seconds=float("nan")).accepted
    assert not lipsync.measure_audio_xcorr(ref, ref, True, max_lag_seconds=0.25).accepted  # type: ignore[arg-type]
    assert not lipsync.measure_audio_xcorr(ref, ref, SR, max_lag_seconds=True).accepted  # type: ignore[arg-type]


# ----------------------------------------------------------- Media extraction & security tests


@needs_ffmpeg
def test_extract_audio_mono_preserves_pts_offsets_and_rejects_bad_inputs(tmp_path: Path) -> None:
    ref = _synthetic_vocal(duration=3.0)

    # Container PTS offset (+0.20s and -0.167s) must survive extraction relative to video frame 0.
    for offset in (0.0, 0.20, -0.1667):
        clip = _mux_video_with_audio(
            tmp_path / f"pts_{offset:+.3f}.mp4", ref, duration=3.0, audio_itsoffset=offset
        )
        decoded, decoded_sr = media.extract_audio_mono(clip, sample_rate=SR, max_duration=5.0)
        assert decoded_sr == SR
        res = lipsync.measure_audio_xcorr(decoded, ref, SR, max_lag_seconds=0.25)
        assert res.accepted is True
        assert res.lag_seconds == pytest.approx(offset, abs=0.008)

    # Silent video (no audio stream) and corrupt file raise MediaToolError cleanly.
    no_audio = _mux_video_with_audio(tmp_path / "silent_stream.mp4", None, duration=1.5)
    with pytest.raises(MediaToolError):
        media.extract_audio_mono(no_audio, sample_rate=SR)

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real media file" * 10)
    with pytest.raises(MediaToolError):
        media.extract_audio_mono(corrupt, sample_rate=SR)

    # Adversarial filenames with shell metacharacters and leading hyphen execute safely (no shell).
    marker = tmp_path / "pwned.txt"
    for evil_name in ("-leading_dash.mp4", f"clip; touch {marker.name} $(id).mp4"):
        evil_clip = _mux_video_with_audio(tmp_path / evil_name, ref, duration=1.5)
        samples, decoded_sr = media.extract_audio_mono(evil_clip, sample_rate=SR, max_duration=3.0)
        assert decoded_sr == SR and samples.size > 0
    assert not marker.exists()

    # Adversarial huge container PTS (+3600s) stays bounded in time & memory via max_duration.
    huge_pts = _mux_video_with_audio(
        tmp_path / "huge_pts.mp4", ref[:SR], duration=1.5, audio_itsoffset=3600.0
    )
    assert media.probe(huge_pts).has_audio is True
    t0 = time.perf_counter()
    try:
        huge_samples, huge_sr = media.extract_audio_mono(
            huge_pts, sample_rate=SR, max_duration=3.0, timeout=5.0
        )
    except MediaToolError:
        pass
    else:
        assert huge_sr == SR
        assert huge_samples.size <= int(round(3.1 * SR))
        assert float(np.max(np.abs(huge_samples))) < 1e-4
    assert time.perf_counter() - t0 < 4.0

    # Invalid argument types/ranges fail fast with ValueError.
    valid_clip = tmp_path / "pts_+0.000.mp4"
    for bad_kw in (
        {"sample_rate": True},
        {"sample_rate": 500},
        {"sample_rate": 500000},
        {"max_duration": 0.0},
        {"max_duration": float("nan")},
        {"max_duration": True},
        {"timeout": -1.0},
        {"timeout": float("inf")},
    ):
        with pytest.raises(ValueError):
            media.extract_audio_mono(valid_clip, **bad_kw)  # type: ignore[arg-type]


def test_measure_audio_xcorr_stress_performance_and_stability() -> None:
    """Stress-test long noisy audio and repeated batch invocations for CPU latency & finiteness."""
    rng = np.random.default_rng(77)
    long_ref = _synthetic_vocal(duration=20.0, seed=11)
    long_clip = _shift_waveform(long_ref, 3) + 0.05 * rng.standard_normal(len(long_ref))

    t0 = time.perf_counter()
    long_res = lipsync.measure_audio_xcorr(long_clip, long_ref, SR, max_lag_seconds=0.25)
    elapsed_long = time.perf_counter() - t0
    assert long_res.accepted is True
    assert long_res.lag_seconds == pytest.approx(3.0 / FPS, abs=0.002)
    assert elapsed_long < 2.0

    short_ref = _synthetic_vocal(duration=4.0, seed=13)
    t1 = time.perf_counter()
    for idx in range(12):
        shift = (idx % 7) - 3
        noisy = _shift_waveform(short_ref, shift) + 0.04 * rng.standard_normal(len(short_ref))
        r = lipsync.measure_audio_xcorr(noisy, short_ref, SR, max_lag_seconds=0.25)
        assert r.accepted is True
        assert math.isfinite(r.lag_seconds) and math.isfinite(r.confidence)
        assert r.lag_seconds == pytest.approx(shift / float(FPS), abs=0.003)
    assert time.perf_counter() - t1 < 3.0


# -------------------------------------------------------- VideoQC precedence & guardrail tests


@needs_ffmpeg
def test_video_qc_guardrails_mediapipe_blocked_neural_allowed_and_xcorr_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = _synthetic_vocal(duration=3.5)
    wav = tmp_path / "vocal.wav"
    sf.write(wav, ref.astype(np.float32), SR)

    # Embedded audio shifted EARLY by -2 frames (-0.0833s), while MediaPipe visual tracker has
    # a +4-frame anticipatory bias (+0.167s) and neural scorer reports +3 frames (+0.12s).
    clip_with_audio = _mux_video_with_audio(
        tmp_path / "clip_av.mp4", _shift_waveform(ref, -2), duration=3.5
    )
    clip_no_audio = _mux_video_with_audio(tmp_path / "clip_silent.mp4", None, duration=3.5)

    cfg = ProjectConfig()
    cfg.video.width, cfg.video.height, cfg.video.fps = 128, 72, FPS
    cfg.qc.vision_enabled = False
    shot = _lipsync_shot(duration=3.0)
    manifest = Manifest(title="Sync Precedence", duration=3.5, fps=FPS, shots=[shot])

    # 1. MediaPipe mouth-vs-RMS only (outputs_audio=False): visual lag & desync_risk recorded,
    #    sync_delay_seconds forced to 0.0, audio extraction NEVER invoked.
    extract_calls: list[Path] = []
    real_extract = media.extract_audio_mono

    def _spy_extract(video: Path, *args: Any, **kwargs: Any) -> tuple[np.ndarray, int]:
        extract_calls.append(video)
        return real_extract(video, *args, **kwargs)

    monkeypatch.setattr(media, "extract_audio_mono", _spy_extract)

    mp_qc = VideoQC(
        cfg.qc,
        cfg.video,
        _StubFaceAnalyzer(),  # type: ignore[arg-type]
        _BiasedMouthTracker(ref, SR, lag_frames=4),  # type: ignore[arg-type]
        None,
    )
    rep_mp_silent = mp_qc.evaluate(clip_with_audio, shot, manifest, wav, None, outputs_audio=False)
    sync_mp_silent = next(c for c in rep_mp_silent.checks if c.name == "lipsync")
    assert extract_calls == []
    assert "audio_xcorr_lag_seconds" not in sync_mp_silent.metrics
    assert sync_mp_silent.metrics["lag_seconds"] == pytest.approx(4.0 / FPS, abs=0.01)
    assert sync_mp_silent.metrics["desync_risk"] > 0.1
    assert sync_mp_silent.metrics["sync_delay_seconds"] == 0.0
    assert sync_mp_silent.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NONE

    # 2. outputs_audio=True with MediaPipe visual tracker: audio-to-audio xcorr wins (-0.0833s)
    #    while preserving raw visual lag_seconds diagnostic!
    rep_mp_av = mp_qc.evaluate(clip_with_audio, shot, manifest, wav, None, outputs_audio=True)
    sync_mp_av = next(c for c in rep_mp_av.checks if c.name == "lipsync")
    assert len(extract_calls) == 1
    assert sync_mp_av.metrics["lag_seconds"] == pytest.approx(4.0 / FPS, abs=0.01)
    assert sync_mp_av.metrics["audio_xcorr_lag_seconds"] == pytest.approx(-2.0 / FPS, abs=0.005)
    assert sync_mp_av.metrics["audio_xcorr_confidence"] >= 0.85
    assert sync_mp_av.metrics["sync_delay_seconds"] == pytest.approx(-2.0 / FPS, abs=0.005)
    assert sync_mp_av.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR

    # 3. outputs_audio=True with missing audio stream + MediaPipe: safe fallback to 0.0.
    rep_missing = mp_qc.evaluate(clip_no_audio, shot, manifest, wav, None, outputs_audio=True)
    sync_missing = next(c for c in rep_missing.checks if c.name == "lipsync")
    assert sync_missing.metrics["sync_delay_seconds"] == 0.0
    assert sync_missing.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NONE

    # 4. Neural sync scorer (outputs_audio=False): high-confidence neural scorer IS allowed.
    neural_qc = VideoQC(
        cfg.qc,
        cfg.video,
        None,
        None,
        None,
        lipsync_scorer=_StubNeuralScorer(correlation=0.82, lag_frames=3, confidence=0.40),  # type: ignore[arg-type]
    )
    rep_neural = neural_qc.evaluate(clip_no_audio, shot, manifest, wav, None, outputs_audio=False)
    sync_neural = next(c for c in rep_neural.checks if c.name == "lipsync")
    assert sync_neural.metrics["sync_delay_seconds"] == pytest.approx(0.12, abs=0.005)
    assert sync_neural.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NEURAL

    # 5. outputs_audio=True with neural sync scorer: high-confidence audio xcorr takes precedence!
    rep_both = neural_qc.evaluate(clip_with_audio, shot, manifest, wav, None, outputs_audio=True)
    sync_both = next(c for c in rep_both.checks if c.name == "lipsync")
    assert sync_both.metrics["sync_delay_seconds"] == pytest.approx(-2.0 / FPS, abs=0.005)
    assert sync_both.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR
    assert sync_both.metrics["lag_seconds"] == pytest.approx(0.12, abs=0.005)

    # 6. outputs_audio=True with hallucinated clip audio + neural scorer: xcorr rejects, falls
    #    back cleanly to high-confidence neural scorer.
    rng = np.random.default_rng(55)
    clip_noisy = _mux_video_with_audio(
        tmp_path / "clip_hallucinated.mp4", rng.standard_normal(len(ref)) * 0.2, duration=3.5
    )
    rep_fallback = neural_qc.evaluate(clip_noisy, shot, manifest, wav, None, outputs_audio=True)
    sync_fb = next(c for c in rep_fallback.checks if c.name == "lipsync")
    assert sync_fb.metrics["audio_xcorr_confidence"] < 0.5
    assert sync_fb.metrics["sync_delay_seconds"] == pytest.approx(0.12, abs=0.005)
    assert sync_fb.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NEURAL

    # 7. Neural sync scorer blocked when confidence is zero, None, or below lipsync_min_confidence.
    cfg_strict = cfg.model_copy(deep=True)
    cfg_strict.qc.video.lipsync_min_confidence = 0.25
    for bad_conf in (None, 0.0, 0.15):
        strict_qc = VideoQC(
            cfg_strict.qc,
            cfg_strict.video,
            None,
            None,
            None,
            lipsync_scorer=_StubNeuralScorer(lag_frames=3, confidence=bad_conf),  # type: ignore[arg-type]
        )
        rep_bad = strict_qc.evaluate(clip_no_audio, shot, manifest, wav, None, outputs_audio=False)
        sync_bad = next(c for c in rep_bad.checks if c.name == "lipsync")
        assert sync_bad.metrics["sync_delay_seconds"] == 0.0
        assert sync_bad.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NONE

    # 8. No visual backend + outputs_audio=True still runs audio xcorr and populates sync_delay.
    audio_only_qc = VideoQC(cfg.qc, cfg.video, None, None, None)
    rep_ao = audio_only_qc.evaluate(clip_with_audio, shot, manifest, wav, None, outputs_audio=True)
    sync_ao = next(c for c in rep_ao.checks if c.name == "lipsync")
    assert sync_ao.status is CheckStatus.SKIPPED
    assert sync_ao.metrics["sync_delay_seconds"] == pytest.approx(-2.0 / FPS, abs=0.005)
    assert sync_ao.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR

    # 9. High-sample-rate (96 kHz) vocal slice resamples safely and recovers exact lag.
    ref_96k = _synthetic_vocal(duration=3.5, sr=96000)
    wav_96k = tmp_path / "vocal_96k.wav"
    sf.write(wav_96k, ref_96k.astype(np.float32), 96000)
    clip_96k = _mux_video_with_audio(
        tmp_path / "clip_96k.mp4", _shift_waveform(ref_96k, 2, sr=96000), duration=3.5, sr=96000
    )
    rep_96k = audio_only_qc.evaluate(clip_96k, shot, manifest, wav_96k, None, outputs_audio=True)
    sync_96k = next(c for c in rep_96k.checks if c.name == "lipsync")
    assert sync_96k.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR
    assert sync_96k.metrics["sync_delay_seconds"] == pytest.approx(2.0 / FPS, abs=0.006)

    # 10. Extraction error on an audio-bearing clip degrades safely to 0.0 without crashing QC.
    def _boom_extract(*_a: Any, **_kw: Any) -> tuple[np.ndarray, int]:
        raise MediaToolError("corrupt audio stream")

    monkeypatch.setattr(media, "extract_audio_mono", _boom_extract)
    rep_err = mp_qc.evaluate(clip_with_audio, shot, manifest, wav, None, outputs_audio=True)
    sync_err = next(c for c in rep_err.checks if c.name == "lipsync")
    assert "audio_xcorr_lag_seconds" not in sync_err.metrics
    assert sync_err.metrics["sync_delay_seconds"] == 0.0
    assert sync_err.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NONE


def test_remote_executor_backward_compatibility_and_calibration_telemetry_filter(
    tmp_path: Path,
) -> None:
    cfg = ProjectConfig()
    cfg.qc.vision_enabled = False
    shot = _lipsync_shot(duration=3.0)
    manifest = Manifest(title="Remote Compat", duration=3.5, fps=FPS, shots=[shot])
    fake_mp4 = tmp_path / "s.mp4"
    fake_mp4.write_bytes(b"x")
    fake_wav = tmp_path / "s.wav"
    fake_wav.write_bytes(b"x")
    ok = [CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True)]

    class _LegacyRemoteExecutor:
        def __init__(self) -> None:
            self.called = False

        def evaluate_video_local(
            self,
            *,
            path: Path,
            shot: Shot,
            manifest: Manifest,
            audio_slice: Path,
            reference_image: Path | None,
            reference_images: list[Path],
            expected_size: tuple[int, int] | None,
            prev_tail_frames: list[np.ndarray] | None,
            beat_times: list[float] | None,
            preroll_seconds: float,
            tempo_bpm: float | None,
            genre: str | None,
            margin: float,
            effective_pass: float,
            qc_config: Any,
            video_config: Any,
            qc_check_plugins: Any,
            compiled: Any = None,
        ) -> RemoteVideoQCResult:
            self.called = True
            return RemoteVideoQCResult(checks=ok)

    class _ModernRemoteExecutor:
        def __init__(self) -> None:
            self.outputs_audio_seen: list[bool] = []

        def evaluate_video_local(self, **kwargs: Any) -> RemoteVideoQCResult:
            self.outputs_audio_seen.append(bool(kwargs.get("outputs_audio")))
            return RemoteVideoQCResult(checks=ok)

    legacy = _LegacyRemoteExecutor()
    qc_legacy = VideoQC(cfg.qc, cfg.video, None, None, None, remote_local_qc=legacy)  # type: ignore[arg-type]
    qc_legacy.evaluate(fake_mp4, shot, manifest, fake_wav, None, outputs_audio=True)
    assert legacy.called is True

    modern = _ModernRemoteExecutor()
    qc_modern = VideoQC(cfg.qc, cfg.video, None, None, None, remote_local_qc=modern)  # type: ignore[arg-type]
    qc_modern.evaluate(fake_mp4, shot, manifest, fake_wav, None, outputs_audio=True)
    qc_modern.evaluate(fake_mp4, shot, manifest, fake_wav, None, outputs_audio=False)
    assert modern.outputs_audio_seen == [True, False]

    # Calibrate ignores all new audio-xcorr & source telemetry metrics.
    check = CheckResult(
        name="lipsync",
        status=CheckStatus.PASSED,
        metrics={
            "correlation": 0.78,
            "lag_seconds": 0.08,
            "sync_delay_seconds": -0.0833,
            "sync_delay_source": lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR,
            "audio_xcorr_lag_seconds": -0.0833,
            "audio_xcorr_confidence": 0.96,
        },
    )
    shot.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="sing",
                path="v.mp4",
                qc=QCReport(passed=True, score=0.9, checks=[check]),
            )
        ],
    )
    samples = calibrate.collect_samples(
        manifest, [calibrate.Label(shot.id, AssetKind.VIDEO, None, True)]
    )
    assert samples == {"correlation": [(0.78, True)]}


# ---------------------------------------------- Composed end-to-end sign-convention & runner tests


@needs_ffmpeg
@pytest.mark.parametrize("shift_frames", [4, -4])
def test_composed_sign_convention_compensates_late_and_early_clips_to_zero_lag(
    project: Project, tmp_path: Path, shift_frames: int
) -> None:
    """End-to-end proof: +4f late and -4f early clips are aligned back to exact 0-lag frame."""
    head = 0.25  # 6 frames at 24fps
    tail = 0.25  # 6 frames at 24fps
    shot_dur = 2.0  # 48 frames at 24fps
    slice_dur = head + shot_dur + tail  # 2.5s = 60 frames

    # Reference vocal slice & distinct master mix tone (to prove clip audio stays muted at mux).
    ref_vocal = _synthetic_vocal(duration=slice_dur, sr=SR)
    slice_rel = "assets/audio_slices/s001.wav"
    slice_path = project.path(slice_rel)
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(slice_path, ref_vocal.astype(np.float32), SR)

    master_t = np.arange(int(shot_dur * SR), dtype=np.float64) / SR
    master_tone = (0.35 * np.sin(2.0 * np.pi * 880.0 * master_t)).astype(np.float32)
    mix_path = project.path(project.config.inputs.mix)
    mix_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(mix_path, master_tone, SR)

    # Target visual event belongs at timeline frame 20 of the 48-frame shot -> reference frame
    # `head_frames + 20 = 26` in the unshifted audio slice. When the clip drifts by `shift_frames`,
    # BOTH its embedded audio AND its visual flash occur at `26 + shift_frames`!
    head_frames = int(round(head * FPS))
    target_shot_frame = 20
    shifted_clip_flash = head_frames + target_shot_frame + shift_frames
    shifted_audio = _shift_waveform(ref_vocal, shift_frames)

    clip_rel = f"assets/videos/s001_shift_{shift_frames:+d}.mp4"
    clip_path = _mux_video_with_audio(
        project.path(clip_rel),
        shifted_audio,
        duration=slice_dur,
        sr=SR,
        fps=FPS,
        width=128,
        height=72,
        flash_frame=shifted_clip_flash,
    )

    cfg = project.config.model_copy(deep=True)
    cfg.video.width, cfg.video.height, cfg.video.fps = 128, 72, FPS
    cfg.video.sync_delay_compensation = True
    cfg.video.audio_true_peak_guard = False
    cfg.qc.vision_enabled = False
    proj = Project(project.root, cfg)

    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=shot_dur,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        audio_slice=AudioSlice(path=slice_rel, start=0.0, end=slice_dur, head_handle=head),
        num_frames=int(round(slice_dur * FPS)),
    )
    manifest = Manifest(title="Sign Convention E2E", duration=shot_dur, fps=FPS, shots=[shot])

    # 1. Run VideoQC with outputs_audio=True (and biased MediaPipe tracker to confirm xcorr wins).
    vqc = VideoQC(
        cfg.qc,
        cfg.video,
        None,
        _BiasedMouthTracker(ref_vocal, SR, lag_frames=-shift_frames),  # opposite sign distraction!
        None,
    )
    report = vqc.evaluate(clip_path, shot, manifest, slice_path, None, outputs_audio=True)
    sync_check = next(c for c in report.checks if c.name == "lipsync")
    assert sync_check.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR
    expected_delay = shift_frames / float(FPS)
    assert sync_check.metrics["sync_delay_seconds"] == pytest.approx(expected_delay, abs=0.005)

    # 2. Extract clamped sync_delay via ShotRunner._extract_sync_delay.
    extracted_delay = ShotRunner._extract_sync_delay(shot, report)
    assert extracted_delay == pytest.approx(expected_delay, abs=0.005)

    shot.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="sing",
                path=clip_rel,
                sync_delay_seconds=extracted_delay,
                qc=report,
            )
        ],
    )

    # 3. Assemble final video with sync_delay_compensation=True.
    out_mp4 = tmp_path / f"assembled_{shift_frames:+d}.mp4"
    assemble.assemble(proj, manifest, out_mp4, force=True)

    # 4. Verify the bright marker lands on the EXACT 0-lag target frame in the assembled output!
    out_frames = media.extract_frames(out_mp4, 128)
    luma = [float(np.mean(fr)) for fr in out_frames]
    observed_flash = int(np.argmax(luma))
    assert observed_flash == target_shot_frame, (
        f"shift={shift_frames:+d}f expected flash at frame {target_shot_frame}, "
        f"got {observed_flash} (delay={extracted_delay:+.4f}s)"
    )

    # 5. Verify clip embedded audio stayed muted and final MP4 carries the 880 Hz master mix.
    final_audio, final_sr = media.extract_audio_mono(out_mp4, sample_rate=SR)
    spectrum = np.abs(np.fft.rfft(final_audio))
    freqs = np.fft.rfftfreq(len(final_audio), d=1.0 / final_sr)
    dominant_hz = float(freqs[int(np.argmax(spectrum))])
    assert dominant_hz == pytest.approx(880.0, abs=15.0)


def test_assemble_and_runner_block_untrusted_mediapipe_sync_delay_and_clamp_handles() -> None:
    shot = _lipsync_shot(duration=2.0, head_handle=0.125, tail_handle=0.125)

    # Untrusted legacy MediaPipe check (lag_seconds present, no sync_confidence/audio_xcorr_conf).
    legacy_mp_qc = QCReport(
        passed=True,
        score=0.9,
        checks=[
            CheckResult(
                name="lipsync",
                status=CheckStatus.PASSED,
                metrics={"correlation": 0.72, "lag_seconds": 0.12, "sync_delay_seconds": 0.12},
            )
        ],
    )
    assert ShotRunner._extract_sync_delay(shot, legacy_mp_qc) == 0.0
    legacy_att = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="sing",
        sync_delay_seconds=0.12,
        qc=legacy_mp_qc,
    )
    assert (
        assemble.clip_timing(shot, legacy_att, None, sync_delay_compensation=True).sync_delay == 0.0
    )

    # Explicit SYNC_DELAY_SOURCE_NONE is also blocked in assemble.clip_timing.
    blocked_qc = QCReport(
        passed=True,
        score=0.9,
        checks=[
            CheckResult(
                name="lipsync",
                status=CheckStatus.PASSED,
                metrics={
                    "sync_delay_seconds": 0.10,
                    "sync_delay_source": lipsync.SYNC_DELAY_SOURCE_NONE,
                },
            )
        ],
    )
    blocked_att = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="sing",
        sync_delay_seconds=0.10,
        qc=blocked_qc,
    )
    assert (
        assemble.clip_timing(shot, blocked_att, None, sync_delay_compensation=True).sync_delay
        == 0.0
    )

    # Trusted audio_xcorr delay exceeding handle bounds is safely clamped to [-head, +tail].
    xcorr_qc = QCReport(
        passed=True,
        score=0.9,
        checks=[
            CheckResult(
                name="lipsync",
                status=CheckStatus.PASSED,
                metrics={
                    "sync_delay_seconds": 0.25,
                    "sync_delay_source": lipsync.SYNC_DELAY_SOURCE_AUDIO_XCORR,
                    "audio_xcorr_lag_seconds": 0.25,
                    "audio_xcorr_confidence": 0.96,
                },
            )
        ],
    )
    assert ShotRunner._extract_sync_delay(shot, xcorr_qc) == pytest.approx(0.125)
    clamped_att = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="sing",
        sync_delay_seconds=0.25,
        qc=xcorr_qc,
    )
    timing_pos = assemble.clip_timing(shot, clamped_att, None, sync_delay_compensation=True)
    assert timing_pos.sync_delay == pytest.approx(0.125)
    assert timing_pos.in_point == pytest.approx(0.25)

    neg_att = clamped_att.model_copy(update={"sync_delay_seconds": -0.25})
    timing_neg = assemble.clip_timing(shot, neg_att, None, sync_delay_compensation=True)
    assert timing_neg.sync_delay == pytest.approx(-0.125)
    assert timing_neg.in_point == pytest.approx(0.0)


def _make_av_profile(
    *, outputs_audio: bool, vae_offset_seconds: float | None = None
) -> tuple[WorkflowTemplate, ResolvedProfile]:
    profile_cfg: dict[str, Any] = {
        "capabilities": {
            "modality": "video",
            "inputs": ["single_still", "audio_stem"],
            "outputs_audio": outputs_audio,
        }
    }
    if vae_offset_seconds is not None:
        profile_cfg["temporal"] = {"audio_vae_offset_seconds": vae_offset_seconds}
    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "av_test.json",
            "inputs": {
                "image": [{"node": "1", "field": "image"}],
                "audio": [{"node": "3", "field": "audio"}],
                "prompt": [{"node": "2", "field": "prompt"}],
                "seed": [{"node": "2", "field": "seed"}],
                "length": [{"node": "2", "field": "length"}],
            },
            "output": {"node": "9", "extensions": [".mp4"]},
            "profile": profile_cfg,
        }
    )
    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "2": {"class_type": "Sampler", "inputs": {"prompt": "", "seed": 0, "length": 60}},
        "3": {"class_type": "LoadAudio", "inputs": {"audio": ""}},
        "9": {"class_type": "SaveVideo", "inputs": {}},
    }
    tpl = WorkflowTemplate("av_test", bindings, graph)
    prof = ResolvedProfile(
        profile_id="lipsync", template=tpl, metadata=tpl.effective_profile(profile_id="lipsync")
    )
    return tpl, prof


def _run_lipsync_attempt(
    project: Project,
    sample_png: bytes,
    clip_bytes: bytes,
    shot: Shot,
    *,
    outputs_audio: bool,
    vae_offset_seconds: float | None = None,
) -> tuple[ShotRunner, list[bool], list[Path]]:
    """Run one lip-sync video attempt through ShotRunner and capture QC inputs."""
    tpl, prof = _make_av_profile(outputs_audio=outputs_audio, vae_offset_seconds=vae_offset_seconds)
    still_rel = "assets/stills/s001_a01.png"
    still_path = project.path(still_rel)
    still_path.parent.mkdir(parents=True, exist_ok=True)
    still_path.write_bytes(sample_png)
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=3,
        attempts=[
            Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="s", path=still_rel)
        ],
    )
    shot.video = AssetState(attempts_allowed=3)
    manifest = Manifest(
        title="Runner Sync Test",
        duration=max(shot.audio_slice.end, shot.end),
        fps=FPS,
        visual_bible=VisualBible(style="cinema", palette="warm", lighting="soft"),
        shots=[shot],
    )
    project.config.video.width, project.config.video.height, project.config.video.fps = 128, 72, FPS
    project.config.qc.vision_enabled = False
    project.save_manifest(manifest)

    seen_outputs_audio: list[bool] = []
    seen_qc_slices: list[Path] = []
    delegate = VideoQC(project.config.qc, project.config.video, None, None, None)

    class _SpyVideoQC:
        def evaluate(
            self, path: Path, sh: Shot, mf: Manifest, audio_slice: Path, *a: Any, **kw: Any
        ) -> QCReport:
            seen_outputs_audio.append(bool(kw.get("outputs_audio")))
            seen_qc_slices.append(audio_slice)
            return delegate.evaluate(path, sh, mf, audio_slice, *a, **kw)

    fake = FakeComfy(png=sample_png, mp4=clip_bytes)
    router = ProfileRouter(
        {"lipsync": prof},
        routing=project.config.routing,
        policy=project.config.policy,
        video_config=project.config.video,
        has_explicit_profiles=False,
    )
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=None, video=_SpyVideoQC(), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"lipsync": tpl},
        RunBudget(5),
        router=router,
    )
    runner.run([AssetKind.VIDEO], shot_ids=[shot.id])
    return runner, seen_outputs_audio, seen_qc_slices


@needs_ffmpeg
@pytest.mark.parametrize("outputs_audio", [True, False])
def test_runner_forwards_profile_outputs_audio_to_video_qc(
    project: Project, tmp_path: Path, sample_png: bytes, outputs_audio: bool
) -> None:
    """ShotRunner passes profile.capabilities.outputs_audio through to VideoQC.evaluate."""
    ref = _synthetic_vocal(duration=2.5)
    sf.write(
        project.path(project.config.inputs.vocals or "inputs/vocals.wav"),
        ref.astype(np.float32),
        SR,
    )
    sf.write(project.path(project.config.inputs.mix), ref.astype(np.float32), SR)
    clip_bytes = _mux_video_with_audio(
        tmp_path / f"gen_{outputs_audio}.mp4",
        _shift_waveform(ref, 3) if outputs_audio else None,
        duration=2.5,
    ).read_bytes()
    shot = _lipsync_shot(duration=2.0, head_handle=0.25, tail_handle=0.25)
    runner, seen_outputs_audio, _ = _run_lipsync_attempt(
        project, sample_png, clip_bytes, shot, outputs_audio=outputs_audio
    )
    assert shot.type is ShotType.LIPSYNC
    assert seen_outputs_audio == [outputs_audio]
    assert not project.path("assets/audio_slices/s001.qc.wav").exists()
    attempt = shot.video.attempts[0]
    expected = (3.0 / FPS) if outputs_audio else 0.0
    assert attempt.sync_delay_seconds == pytest.approx(expected, abs=0.005)
    reloaded = Manifest.model_validate(json.loads(runner._manifest.model_dump_json()))
    assert reloaded.shots[0].video.attempts[0].sync_delay_seconds == pytest.approx(
        attempt.sync_delay_seconds
    )


@needs_ffmpeg
@pytest.mark.parametrize(
    ("vae_offset", "shift_frames"),
    [(0.046, 0), (0.046, 4), (-0.05, 0), (-0.05, 4)],
)
def test_runner_qc_audio_slice_ignores_vae_offset_for_zero_and_shifted_clips(
    project: Project, tmp_path: Path, sample_png: bytes, vae_offset: float, shift_frames: int
) -> None:
    """QC scores against an unshifted master slice so audio_vae_offset_seconds never biases lag."""
    master_vocal = _synthetic_vocal(duration=4.0, sr=SR)
    sf.write(
        project.path(project.config.inputs.vocals or "inputs/vocals.wav"),
        master_vocal.astype(np.float32),
        SR,
    )
    sf.write(project.path(project.config.inputs.mix), master_vocal.astype(np.float32), SR)

    slice_start, slice_end = 0.25, 2.75
    s0, s1 = int(round(slice_start * SR)), int(round(slice_end * SR))
    clip_bytes = _mux_video_with_audio(
        tmp_path / f"vae_{vae_offset:+.3f}_s{shift_frames}.mp4",
        _shift_waveform(master_vocal[s0:s1], shift_frames),
        duration=slice_end - slice_start,
    ).read_bytes()
    shot = Shot(
        id="s001",
        index=0,
        start=0.50,
        end=2.50,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=slice_start, end=slice_end, head_handle=0.25
        ),
        num_frames=60,
    )
    runner, _, seen_qc_slices = _run_lipsync_attempt(
        project,
        sample_png,
        clip_bytes,
        shot,
        outputs_audio=True,
        vae_offset_seconds=vae_offset,
    )
    qc_slice = project.path("assets/audio_slices/s001.qc.wav")
    gen_stamp = json.loads(project.path("assets/audio_slices/s001.wav.json").read_text())
    qc_stamp = json.loads(qc_slice.with_name(f"{qc_slice.name}.json").read_text())
    assert seen_qc_slices == [qc_slice]
    assert gen_stamp["vae_offset"] == pytest.approx(vae_offset)
    assert qc_stamp["vae_offset"] == 0.0 and qc_stamp["mirror_pad"] is False
    assert runner._ensure_qc_audio_slice(shot) == qc_slice

    expected_delay = shift_frames / float(FPS)
    attempt = shot.video.attempts[0]
    assert attempt.sync_delay_seconds == pytest.approx(expected_delay, abs=0.005)
    timing = assemble.clip_timing(shot, attempt, None, sync_delay_compensation=True)
    assert timing.sync_delay == pytest.approx(expected_delay, abs=0.005)


@pytest.mark.parametrize("bpm", [120.0, 140.0])
def test_measure_audio_xcorr_rejects_rhythmic_vocoder_without_inflating_confidence(
    bpm: float,
) -> None:
    """Strictly rhythmic phase-incoherent vocoder vocals are rejected with low confidence."""
    beat_s = 60.0 / bpm
    onsets = tuple((round(0.25 + k * beat_s, 4), 0.16, 0.90) for k in range(int(3.6 / beat_s)))
    ref = _synthetic_vocal(duration=4.0, seed=41, onsets=onsets)
    vocoder = _randomize_stft_phase(ref, seed=42)
    res = lipsync.measure_audio_xcorr(vocoder, ref, SR, max_lag_seconds=0.25)
    assert res.accepted is False
    assert res.confidence < lipsync.DEFAULT_AUDIO_XCORR_MIN_CONFIDENCE
    if res.confidence > 0.0:
        assert abs(res.lag_seconds) <= 0.03


def test_envelope_xcorr_rejects_out_of_window_shifts_and_preserves_boundary() -> None:
    """Out-of-window vocoder shifts (+7/+8/-8f) are rejected while exact ±6f boundary passes."""
    ref = _synthetic_vocal(duration=4.0, seed=51)
    for bad_shift in (7, 8, -8):
        voc_bad = _randomize_stft_phase(_shift_waveform(ref, bad_shift), seed=52 + abs(bad_shift))
        res_bad = lipsync.measure_audio_xcorr(voc_bad, ref, SR, max_lag_seconds=0.25)
        assert res_bad.accepted is False, f"out-of-window shift {bad_shift:+d}f must be rejected"
        assert res_bad.confidence < lipsync.DEFAULT_AUDIO_XCORR_MIN_CONFIDENCE

    for edge_shift in (6, -6):
        voc_edge = _randomize_stft_phase(
            _shift_waveform(ref, edge_shift), seed=60 + abs(edge_shift)
        )
        res_edge = lipsync.measure_audio_xcorr(voc_edge, ref, SR, max_lag_seconds=0.25)
        assert res_edge.accepted is True, f"boundary shift {edge_shift:+d}f should be preserved"
        assert res_edge.method == "envelope"
        assert res_edge.lag_seconds == pytest.approx(edge_shift / float(FPS), abs=0.015)


def test_is_trusted_sync_delay_metrics_validates_legacy_confidence_values() -> None:
    """Legacy confidence keys must be positive finite non-bool floats to be trusted."""
    for key in ("sync_confidence", "audio_xcorr_confidence"):
        for bad_val in (0.0, -0.25, float("nan"), float("inf"), True, False):
            assert (
                lipsync.is_trusted_sync_delay_metrics({key: bad_val, "lag_seconds": 0.1}) is False
            )  # type: ignore[dict-item]
        assert lipsync.is_trusted_sync_delay_metrics({key: 0.35, "lag_seconds": 0.1}) is True
    assert (
        lipsync.is_trusted_sync_delay_metrics(
            {"audio_xcorr_confidence": 0.0, "sync_confidence": 0.35}
        )
        is True
    )


def test_conftest_bounds_unbounded_media_run_timeout_and_preserves_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session conftest guard caps timeout=None calls while preserving explicit timeouts."""
    seen_timeouts: list[float | None] = []

    def _fake_subproc(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_subproc)
    media.run([sys.executable, "-c", "pass"])
    media.run([sys.executable, "-c", "pass"], timeout=7.5)
    assert seen_timeouts == [_TEST_MEDIA_RUN_TIMEOUT_SECONDS, 7.5]

    monkeypatch.undo()
    t0 = time.perf_counter()
    with pytest.raises(MediaToolError, match="timed out"):
        media.run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.05)
    assert time.perf_counter() - t0 < 2.0


def test_mux_video_with_audio_caps_ffmpeg_threads_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic mux helper caps decoder/encoder/filter threads and sets a finite timeout."""
    calls: list[tuple[list[str], float | None]] = []

    def _capture_run(
        cmd: list[str], *, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        calls.append((list(cmd), timeout))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media, "run", _capture_run)
    ref = _synthetic_vocal(duration=1.0)
    _mux_video_with_audio(tmp_path / "with_audio.mp4", ref, duration=1.0, audio_itsoffset=0.20)
    _mux_video_with_audio(tmp_path / "silent.mp4", None, duration=1.0)

    assert len(calls) == 2
    for (cmd, timeout), expected_threads in zip(calls, (3, 2)):
        assert timeout == 30.0
        assert "-t" not in cmd
        filter_vals = [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == "-filter_threads"]
        thread_vals = [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == "-threads"]
        assert filter_vals == ["1"]
        assert thread_vals == ["1"] * expected_threads
        last_i = max(i for i, tok in enumerate(cmd) if tok == "-i")
        assert "-threads" in cmd[last_i:]
    assert not list(tmp_path.glob(".*"))
