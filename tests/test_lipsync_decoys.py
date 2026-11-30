# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Decoy lip-sync scoring and the ``mvd bench lipsync`` discrimination benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from mvdirector import media
from mvdirector.bench.lipsync import run_lipsync_benchmark, summarize
from mvdirector.config import ProjectConfig, VideoQCConfig
from mvdirector.errors import ConfigError
from mvdirector.models import (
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
)
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.lipsync import SyncMeasurement
from mvdirector.qc.video import VideoQC
from tests.conftest import needs_ffmpeg

SR = 22050


def _clip(dst: Path, duration: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    media.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
            "-i", f"color=c=red:s=128x72:r=24:d={duration:.3f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(dst.resolve()),
        ]
    )  # fmt: skip
    return dst


def _vocal(dst: Path, duration: float, seed: int = 0) -> np.ndarray:
    """Write a noise vocal and return it as read back (16-bit WAV quantizes and clips it)."""
    rng = np.random.default_rng(seed)
    sf.write(dst, (0.3 * rng.standard_normal(int(duration * SR))).astype(np.float32), SR)
    return np.asarray(sf.read(str(dst))[0], dtype=np.float64)


class _AudioAwareScorer:
    """Scores the real vocal at ``real`` and any other audio (a shifted decoy) at ``decoy``."""

    def __init__(self, reference: np.ndarray, real: float, decoy: float) -> None:
        self.reference, self.real, self.decoy = reference, real, decoy
        self.calls = 0

    def score(self, frames, fps, samples, sample_rate, max_lag_seconds, max_faces=1):
        self.calls += 1
        n = min(len(samples), len(self.reference))
        is_real = np.allclose(samples[:n], self.reference[:n], atol=1e-4)
        return SyncMeasurement(
            correlation=self.real if is_real else self.decoy, lag_frames=0, face_presence=1.0
        )


def _evaluate(tmp_path: Path, *, real: float, decoy: float, shifts: list[float], blocking=True):
    duration = 3.0
    clip = _clip(tmp_path / "sing.mp4", duration)
    wav = tmp_path / "vocal.wav"
    scorer = _AudioAwareScorer(_vocal(wav, duration), real, decoy)
    cfg = ProjectConfig()
    cfg.video.width, cfg.video.height = 128, 72
    cfg.qc.video.lipsync_blocking = blocking
    cfg.qc.video.lipsync_decoy_shifts = shifts
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=duration,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        audio_slice=AudioSlice(path="vocal.wav", start=0.0, end=duration, head_handle=0.0),
        num_frames=72,
    )
    manifest = Manifest(title="Decoys", duration=duration, fps=24)
    qc = VideoQC(cfg.qc, cfg.video, None, None, None, lipsync_scorer=scorer)  # type: ignore[arg-type]
    report = qc.evaluate(clip, shot, manifest, wav, None)
    return next(c for c in report.checks if c.name == "lipsync"), scorer


@needs_ffmpeg
def test_without_decoy_shifts_lipsync_is_unchanged(tmp_path: Path) -> None:
    sync, scorer = _evaluate(tmp_path, real=0.8, decoy=0.9, shifts=[])
    assert sync.status is CheckStatus.PASSED
    assert "decoy_best" not in sync.metrics and scorer.calls == 1


@needs_ffmpeg
def test_real_vocal_beating_every_decoy_passes_and_records_the_margin(tmp_path: Path) -> None:
    sync, scorer = _evaluate(tmp_path, real=0.8, decoy=0.5, shifts=[0.6, 1.2])
    assert sync.status is CheckStatus.PASSED
    assert sync.metrics["decoy_best"] == pytest.approx(0.5)
    assert sync.metrics["decoy_margin"] == pytest.approx(0.3)
    assert scorer.calls == 3  # the real vocal plus two shifted copies


@needs_ffmpeg
def test_a_clip_that_follows_shifted_audio_as_well_fails(tmp_path: Path) -> None:
    sync, _ = _evaluate(tmp_path, real=0.8, decoy=0.85, shifts=[0.6, 1.2])
    assert sync.status is CheckStatus.FAILED and sync.hard
    assert "time-shifted copy" in sync.detail
    assert sync.metrics["decoy_margin"] == pytest.approx(-0.05)


@needs_ffmpeg
def test_a_low_correlation_keeps_its_usual_failure_detail(tmp_path: Path) -> None:
    sync, _ = _evaluate(tmp_path, real=0.2, decoy=0.1, shifts=[0.6])
    assert sync.status is CheckStatus.FAILED
    assert sync.detail.startswith("mouth movement does not follow the vocal")


@needs_ffmpeg
def test_shifts_that_wrap_back_into_the_lag_window_are_skipped(tmp_path: Path) -> None:
    # On a 3 s clip, shifting by 2.8 s lines the audio up 0.2 s early: inside the 0.25 s window.
    sync, scorer = _evaluate(tmp_path, real=0.8, decoy=0.5, shifts=[0.6, 2.8])
    assert scorer.calls == 2 and sync.metrics["decoy_best"] == pytest.approx(0.5)


def test_decoy_shifts_must_clear_the_lag_window() -> None:
    with pytest.raises(ValidationError, match="lipsync_decoy_shifts"):
        VideoQCConfig(lipsync_decoy_shifts=[0.2])
    with pytest.raises(ValidationError, match="not booleans"):
        VideoQCConfig(lipsync_decoy_shifts=[True])
    assert VideoQCConfig(lipsync_decoy_shifts=[0.6, 1.5]).lipsync_decoy_shifts == [0.6, 1.5]


# --------------------------------------------------------------------------- bench lipsync


def _sung(score: float = 0.5) -> QCReport:
    return QCReport(
        passed=False,
        score=score,
        checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.0)],
    )


@needs_ffmpeg
def test_bench_ranks_each_takes_own_vocal_against_the_others(project, analysis) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    vocals: dict[str, np.ndarray] = {}
    for i, shot in enumerate(manifest.shots[:3]):
        shot.type = ShotType.LIPSYNC
        slice_rel = f"assets/audio_slices/{shot.id}.wav"
        (project.root / "assets" / "audio_slices").mkdir(parents=True, exist_ok=True)
        vocals[shot.id] = _vocal(project.path(slice_rel), 2.0, seed=i)
        shot.audio_slice = AudioSlice(path=slice_rel, start=0.0, end=2.0, head_handle=0.0)
        clip_rel = f"assets/videos/{shot.id}_a01.mp4"
        _clip(project.path(clip_rel), 2.0)
        shot.video.attempts = [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="sing",
                path=clip_rel,
                qc=_sung(),
            )
        ]
    project.save_manifest(manifest)
    # Clips are decoded in shot order, one frames list per take, so the n-th distinct frames
    # object belongs to the n-th shot. Each clip "follows" only its own unshifted vocal.
    shot_ids = list(vocals)
    clip_of: dict[int, str] = {}

    def scorer(frames, fps, mono, sr):
        if id(frames) not in clip_of:
            clip_of[id(frames)] = shot_ids[len(clip_of)]
        clip = clip_of[id(frames)]
        for sid, ref in vocals.items():
            if len(mono) == len(ref) and np.allclose(mono, ref, atol=1e-4):
                return 0.9 if sid == clip else 0.2
        return 0.3  # a shifted decoy

    report = run_lipsync_benchmark(
        project.root, "mediapipe", decoy_shifts=[0.6, 1.2], scorer=scorer
    )
    s = report.summary
    assert s.takes == 3 and s.mean_rank_pct == 1.0 and s.top1_rate == 1.0
    assert s.auc == 1.0 and s.own_pass_rate == 1.0 and s.wrong_pass_rate == 0.0
    assert s.decoy_own_pass_rate == 1.0 and s.decoy_wrong_pass_rate == 0.0


def test_summary_reports_chance_for_a_backend_that_ignores_the_audio() -> None:
    from mvdirector.bench.lipsync import LipsyncTakeResult

    takes = [
        LipsyncTakeResult(shot=f"s{i}", attempt=1, own=0.5, others=[0.5, 0.5], rank_pct=0.0)
        for i in range(4)
    ]
    s = summarize(takes, "mediapipe", 0.4, 0.0, [])
    assert s.auc == pytest.approx(0.5) and s.top1_rate == 0.0
    assert s.decoy_own_pass_rate is None


@needs_ffmpeg
def test_bench_drops_silent_slices_so_a_deaf_backend_scores_chance(project, analysis) -> None:
    """A silent slice must not count as a 'wrong vocal' every take beats for free."""
    project.config.video.max_clip_seconds = 4.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) >= 4
    (project.root / "assets" / "audio_slices").mkdir(parents=True, exist_ok=True)
    for i, shot in enumerate(manifest.shots[:4]):
        shot.type = ShotType.LIPSYNC
        slice_rel = f"assets/audio_slices/{shot.id}.wav"
        if i < 3:
            _vocal(project.path(slice_rel), 2.0, seed=i)
        else:  # an instrumental gap: a singing shot whose slice holds no vocal
            sf.write(project.path(slice_rel), np.zeros(int(2.0 * 16000)), 16000)
        shot.audio_slice = AudioSlice(path=slice_rel, start=0.0, end=2.0, head_handle=0.0)
        clip_rel = f"assets/videos/{shot.id}_a01.mp4"
        _clip(project.path(clip_rel), 2.0)
        shot.video.attempts = [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="sing",
                path=clip_rel,
                qc=_sung(),
            )
        ]
    project.save_manifest(manifest)

    def deaf(frames, fps, mono, sr):  # ignores the audio, except that silence scores zero
        return 0.0 if float(np.abs(mono).max(initial=0.0)) < 1e-6 else 0.5

    report = run_lipsync_benchmark(project.root, "mediapipe", scorer=deaf)
    s = report.summary
    assert s.takes == 3, "the silent shot has no vocal to rank against"
    assert s.mean_rank_pct == 0.0 and s.auc == 0.5


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.1])
def test_bench_rejects_non_finite_or_too_short_decoy_shifts(project, analysis, bad) -> None:
    project.save_manifest(build_manifest(project.config, analysis, "lyrics", "style", llm=None))
    with pytest.raises(ConfigError, match=r"decoy shifts must be finite and each exceed"):
        run_lipsync_benchmark(project.root, "mediapipe", decoy_shifts=[bad], scorer=lambda *a: 0.5)


def test_mediapipe_bench_scorer_never_reuses_another_clips_mouth_track(monkeypatch) -> None:
    import mvdirector.qc.faces as faces
    from mvdirector.bench.lipsync import build_scorer

    tracked: list[int] = []

    class Tracker:
        def track(self, frames):
            tracked.append(len(frames))
            return np.full(len(frames), float(len(frames)))

    monkeypatch.setattr(faces, "MediaPipeMouthTracker", Tracker)
    score = build_scorer("mediapipe", 0.2)
    mono = np.zeros(8000)
    # Fresh lists each call, freed right after: their id() can repeat, their tracks must not.
    for n in (10, 12, 14, 16):
        score([np.zeros((2, 2, 3)) for _ in range(n)], 25.0, mono, 8000)
    assert tracked == [10, 12, 14, 16]
    clip = [np.zeros((2, 2, 3))] * 9
    score(clip, 25.0, mono, 8000)
    score(clip, 25.0, mono, 8000)  # the same clip against another vocal reuses its track
    assert tracked == [10, 12, 14, 16, 9]
