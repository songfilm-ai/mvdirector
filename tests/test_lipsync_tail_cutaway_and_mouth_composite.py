# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-75: phoneme anchors, post-vocal tail cutaway, and feathered mouth rescue."""

from __future__ import annotations

import math
import wave
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector import assemble, media
from mvdirector.config import ProjectConfig, VideoConfig
from mvdirector.errors import DependencyMissing, MediaToolError
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    ContinuityMode,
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
from mvdirector.qc.faces import Face, derive_mouth_box_from_face_bbox
from mvdirector.qc.mouth_composite import (
    MediaPipeLowerFaceLandmarker,
    composite_lipsync_rescue_video,
    composite_lower_face_frame,
    composite_lower_face_sequence,
)
from mvdirector.qc.video import VideoQC


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_solid_mp4(
    path: Path,
    *,
    color: str = "0x4080c0",
    width: int = 160,
    height: int = 120,
    fps: int = 24,
    duration: float = 1.0,
    with_audio: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration:.3f}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:.3f}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    else:
        cmd += ["-an"]
    cmd.append(str(path))
    media.run(cmd)
    return path


def _make_shot(
    shot_id: str,
    index: int,
    start: float,
    end: float,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.CLOSE_UP,
    setting: str = "stage",
    continuity: ContinuityMode = ContinuityMode.CUT,
    tail_cutaway_at_seconds: float | None = None,
    tail_cutaway_source_shot_id: str | None = None,
    video_path: str | None = None,
) -> Shot:
    video_state = AssetState()
    if video_path is not None:
        video_state = AssetState(
            status=AssetStatus.PASSED,
            attempts=[
                Attempt(
                    number=1,
                    seed=100 + index,
                    prompt="singer on stage",
                    strategy=RetryStrategy.INITIAL,
                    path=video_path,
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
            selected_attempt=1,
        )
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        setting=setting,
        continuity=continuity,
        tail_cutaway_at_seconds=tail_cutaway_at_seconds,
        tail_cutaway_source_shot_id=tail_cutaway_source_shot_id,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=max(1, round((end - start) * 24)),
        video=video_state,
    )


# --- 1. Phoneme Anchors -------------------------------------------------------


def test_extract_bilabial_phoneme_anchors_handles_diverse_words_and_digraphs() -> None:
    words = [
        {"word": "Moon", "start": 10.0, "end": 10.5},  # M onset
        {"word": "baby", "start": 10.6, "end": 11.2},  # B onset + interior B
        {"word": "pulse", "start": 11.3, "end": 11.7},  # P onset
        {"word": "water", "start": 11.8, "end": 12.3},  # W onset
        {"word": "photo", "start": 12.4, "end": 12.7},  # silent ph -> skip
        {"word": "write", "start": 12.8, "end": 13.1},  # silent wr -> skip
        {"word": "who", "start": 13.2, "end": 13.4},  # silent who -> skip
        {"word": "thumb", "start": 13.5, "end": 13.9},  # M hit, silent final B skipped
        {"word": "mañana", "start": 14.0, "end": 14.5},  # accented Unicode M hit
        {"word": "glow", "start": 14.6, "end": 14.9},  # vocalic ow -> skip W
        {"word": "summer", "start": 15.0, "end": 15.6},  # geminate mm -> single M
        {"word": "beyond", "start": 20.0, "end": 20.4},  # outside shot window
    ]
    anchors = lipsync.extract_bilabial_phoneme_anchors(words, shot_start=10.0, shot_end=16.0)
    summary = [(a.phoneme, a.kind, a.word) for a in anchors]
    assert ("M", "bilabial_closure", "Moon") in summary
    assert ("B", "bilabial_closure", "baby") in summary
    assert ("P", "bilabial_closure", "pulse") in summary
    assert ("W", "lip_rounding", "water") in summary
    assert ("M", "bilabial_closure", "thumb") in summary
    assert ("B", "bilabial_closure", "thumb") not in summary
    assert ("M", "bilabial_closure", "mañana") in summary
    assert sum(1 for a in anchors if a.word == "summer") == 1
    assert all(a.word not in {"photo", "write", "who", "glow", "beyond"} for a in anchors)
    assert all(0.0 <= a.relative_time <= 6.0 for a in anchors)
    assert [a.time for a in anchors] == sorted(a.time for a in anchors)


def test_extract_bilabial_phoneme_anchors_rejects_bad_inputs_and_caps() -> None:
    bad_words = [
        {"word": "boom", "start": True, "end": 1.0},
        {"word": "boom", "start": float("nan"), "end": 1.0},
        {"word": "boom", "start": -1.0, "end": 0.5},
        {"text": "power", "start": 0.2, "end": 0.6},
        {"word": "magic", "start": 0.8, "end": 1.2},
        {"word": "wave", "start": 1.4, "end": 1.8},
    ]
    anchors = lipsync.extract_bilabial_phoneme_anchors(
        bad_words, shot_start=0.0, shot_end=2.0, max_anchors=2
    )
    assert len(anchors) == 2
    assert anchors[0].word == "power"
    assert anchors[0].phoneme == "P"
    assert lipsync.extract_bilabial_phoneme_anchors(bad_words, shot_start=float("nan")) == []
    assert lipsync.extract_bilabial_phoneme_anchors(bad_words, shot_start=2.0, shot_end=1.0) == []


# --- 2. Post-Vocal Tail Quality Scoring & VideoQC Metrics ---------------------


def test_assess_lipsync_tail_quality_flags_post_lyric_drift_only_on_strong_core() -> None:
    fps = 24.0
    n_core = 48  # 2.0s sung phrase
    n_tail = 36  # 1.5s trailing silence
    t = np.linspace(0.0, 2.0, n_core)
    core_env = 0.05 + 0.35 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.5 * t))
    envelope = np.concatenate([core_env, np.full(n_tail, 0.001)])

    # Strong vocal core + clean closed mouth tail -> no cutaway needed.
    clean_mouth = np.concatenate([0.015 + 0.20 * core_env, np.full(n_tail, 0.015)])
    clean_res = lipsync.assess_lipsync_tail_quality(clean_mouth, envelope, fps)
    assert clean_res is not None
    assert clean_res.vocal_core_correlation > 0.85
    assert clean_res.tail_cutaway_recommended_at_seconds is None

    # Strong vocal core + smiling/open-mouth drift in silent tail -> recommend cutaway.
    drifting_tail = np.linspace(0.02, 0.14, n_tail)
    drift_mouth = np.concatenate([0.015 + 0.20 * core_env, drifting_tail])
    drift_res = lipsync.assess_lipsync_tail_quality(drift_mouth, envelope, fps)
    assert drift_res is not None
    assert drift_res.vocal_core_correlation > 0.85
    assert drift_res.tail_cutaway_recommended_at_seconds is not None
    assert 2.0 <= drift_res.tail_cutaway_recommended_at_seconds <= 2.3

    # Weak vocal core + drifting tail -> do NOT salvage via cutaway.
    bad_core_mouth = np.concatenate([np.full(n_core, 0.05), drifting_tail])
    bad_res = lipsync.assess_lipsync_tail_quality(bad_core_mouth, envelope, fps)
    assert bad_res is not None
    assert bad_res.tail_cutaway_recommended_at_seconds is None


def test_video_qc_lipsync_emits_mouth_box_and_tail_cutaway_metrics(tmp_path: Path) -> None:
    fps = 24.0
    sr = 16000
    n_frames = 84  # 3.5s
    n_core = 48
    t_audio = np.linspace(0.0, 2.0, int(2.0 * sr), endpoint=False)
    mod = 0.2 + 0.8 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.5 * t_audio))
    vocal = 0.4 * mod * np.sin(2.0 * math.pi * 220.0 * t_audio)
    silence = np.zeros(int(1.5 * sr), dtype=np.float64)
    wav_path = _write_wav(tmp_path / "slice.wav", np.concatenate([vocal, silence]), sr=sr)

    env = lipsync.envelope_at_fps(np.concatenate([vocal, silence]), sr, fps, n_frames)
    mouth_series = np.concatenate(
        [0.015 + 0.22 * env[:n_core], np.linspace(0.02, 0.13, n_frames - n_core)]
    )

    class FakeMouth:
        last_mouth_box = (0.36, 0.61, 0.24, 0.16)

        def track(self, frames: list[np.ndarray]) -> np.ndarray:
            return mouth_series[: len(frames)]

    class FakeFaces:
        def faces(self, image: np.ndarray) -> list[Face]:
            return [Face(height_fraction=0.45, bbox=(40, 20, 120, 100))]

    frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(n_frames)]
    shot = _make_shot("s001", 0, 0.0, 3.5, shot_type=ShotType.LIPSYNC)
    manifest = Manifest(
        title="Test",
        duration=3.5,
        fps=24,
        visual_bible=VisualBible(),
        shots=[shot],
    )
    cfg = ProjectConfig()
    qc = VideoQC(cfg.qc, cfg.video, FakeFaces(), FakeMouth(), None)
    checks = qc._lipsync_checks(frames, fps, shot, manifest, wav_path)
    sync_chk = next(c for c in checks if c.name == "lipsync")
    assert sync_chk.metrics["mouth_box_x"] == pytest.approx(0.36, abs=1e-4)
    assert sync_chk.metrics["mouth_box_y"] == pytest.approx(0.61, abs=1e-4)
    assert sync_chk.metrics["tail_cutaway_recommended_at_seconds"] >= 2.0

    report = QCReport(passed=True, score=0.9, checks=checks)
    assert lipsync.extract_mouth_box_from_qc(report) == [0.36, 0.61, 0.24, 0.16]
    assert lipsync.extract_mouth_box_from_qc(report.model_dump()) == [0.36, 0.61, 0.24, 0.16]

    # Geometric face-bbox fallback works when MouthTracker has no last_mouth_box.
    fallback_box = derive_mouth_box_from_face_bbox((40, 20, 120, 100), 160, 120)
    assert fallback_box is not None
    assert all(0.0 <= v <= 1.0 for v in fallback_box)


# --- 3. Tail Cutaway Assembly (Including Real FFmpeg End-to-End) --------------


def test_shot_tail_cutaway_validation() -> None:
    with pytest.raises(ValidationError):
        _make_shot("s001", 0, 0.0, 3.0, tail_cutaway_at_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        _make_shot("s001", 0, 0.0, 3.0, tail_cutaway_source_shot_id="../escape")


def test_tail_cutaway_conserves_frames_and_assembles_end_to_end(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    (root / "inputs").mkdir(parents=True)
    _write_wav(root / "inputs" / "mix.wav", np.zeros(16000 * 6, dtype=np.float64), sr=16000)

    v1 = _make_solid_mp4(root / "assets/videos/s001_v1.mp4", color="0xcc3333", duration=3.5)
    v2 = _make_solid_mp4(root / "assets/videos/s002_v1.mp4", color="0x3366cc", duration=3.0)

    s1 = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        shot_type=ShotType.LIPSYNC,
        setting="neon_alley",
        tail_cutaway_at_seconds=2.0,
        video_path="assets/videos/s001_v1.mp4",
    )
    s2 = _make_shot(
        "s002",
        1,
        3.0,
        6.0,
        shot_type=ShotType.BROLL,
        setting="neon_alley",
        video_path="assets/videos/s002_v1.mp4",
    )
    manifest = Manifest(
        title="Cutaway Test",
        duration=6.0,
        fps=24,
        visual_bible=VisualBible(),
        shots=[s1, s2],
    )
    cfg = ProjectConfig(video=VideoConfig(width=160, height=120, fps=24))
    proj = Project(root, cfg)

    resolved = assemble.resolve_assembly_plan(proj, manifest, force=True, draft=True)
    # s001 (72 frames) splits into 48-frame head + 24-frame B-roll tail cover; s002 stays 72 frames.
    assert [p.frames for p in resolved.plans] == [48, 24, 72]
    assert sum(p.frames for p in resolved.plans) == 144
    assert resolved.plans[0].source == v1
    assert resolved.plans[1].source == v2
    assert resolved.plans[1].source_shot_id == "s002"

    # Real FFmpeg end-to-end assembly produces a valid 6.0s video.
    out_mp4 = root / "output" / "final.mp4"
    assemble.assemble(proj, manifest, out_mp4, force=True, draft=True)
    info = media.probe(out_mp4)
    assert info.width == 160 and info.height == 120
    assert abs(info.duration - 6.0) < 0.25


def test_tail_cutaway_skips_continue_seam_and_handles_missing_broll(tmp_path: Path) -> None:
    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    v1.write_bytes(b"fake")
    v2.write_bytes(b"fake")
    s1 = _make_shot("s001", 0, 0.0, 3.0, shot_type=ShotType.LIPSYNC, tail_cutaway_at_seconds=2.0)
    s2 = _make_shot(
        "s002", 1, 3.0, 6.0, shot_type=ShotType.BROLL, continuity=ContinuityMode.CONTINUE
    )
    manifest = Manifest(
        title="Continue Guard",
        duration=6.0,
        fps=24,
        visual_bible=VisualBible(),
        shots=[s1, s2],
    )
    plans = [
        assemble.ClipPlan("s001", 72, v1, True, 0.0),
        assemble.ClipPlan("s002", 72, v2, True, 0.0, continuity=ContinuityMode.CONTINUE),
    ]
    # Next shot is CONTINUE: must preserve s001 intact so the handoff frame is not broken.
    out = assemble.apply_tail_cutaway_plans(plans, manifest)
    assert [p.shot_id for p in out] == ["s001", "s002"]
    assert [p.frames for p in out] == [72, 72]


# --- 4. Feathered Lower-Face Rescue Composite ---------------------------------


def test_composite_lower_face_preserves_upper_face_and_color_matches_lower_face() -> None:
    h, w = 120, 160
    # Base clip: crisp blue upper half (eyes/hair), warm neutral lower half.
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:60, :, :] = (30, 90, 210)
    base[60:, :, :] = (160, 125, 105)

    # Rescue clip: blurry/different upper half, mouth pattern in lower half with color shift.
    rescue = np.zeros((h, w, 3), dtype=np.uint8)
    rescue[:60, :, :] = (240, 20, 20)  # starkly different upper face (must NOT bleed through)
    rescue[60:, :, :] = (180, 145, 125)
    rescue[78:92, 62:98, :] = (70, 30, 35)  # distinct rescued open-mouth pixels

    poly = np.array([[50, 68], [110, 68], [105, 108], [55, 108]], dtype=np.float64)
    out, ok = composite_lower_face_frame(base, rescue, poly, feather_ratio=0.08)
    assert ok is True
    # Upper-face eyes/hair region remains 100% verbatim from base clip!
    assert np.array_equal(out[:45, :, :], base[:45, :, :])
    # Mouth center interior reflects the dark rescued mouth (not uniform base skin).
    assert float(out[84, 80].mean()) < float(base[84, 80].mean()) - 30.0

    # Missing polygon falls back to resized rescue frame cleanly (even with mismatched dims).
    small_rescue = rescue[::2, ::2, :]
    fb, fb_ok = composite_lower_face_frame(base, small_rescue, None)
    assert fb_ok is False
    assert fb.shape == base.shape


def test_composite_sequence_bridges_short_gap_and_handles_mismatched_lengths() -> None:
    base_frames = [np.full((80, 100, 3), (40, 80, 180), dtype=np.uint8) for _ in range(3)]
    rescue_frames = [np.full((60, 80, 3), (200, 120, 60), dtype=np.uint8) for _ in range(5)]
    poly = np.array([[30, 42], [70, 42], [68, 72], [32, 72]], dtype=np.float64)

    class GapLandmarker:
        def detect_polygons(self, frames: Sequence[np.ndarray]) -> list[np.ndarray | None]:
            # Frame 1 is a 1-frame occlusion gap bridged between 0 and 2; frames 3-4 stay occluded.
            return [poly, None, poly, None, None][: len(frames)]

    out, comp_n, fb_n = composite_lower_face_sequence(base_frames, rescue_frames, GapLandmarker())
    assert len(out) == 5
    assert comp_n == 3  # frames 0, bridged 1, and 2
    assert fb_n == 2  # trailing unbridged occluded frames fall back cleanly
    assert all(f.shape == (80, 100, 3) for f in out)


def test_mediapipe_lower_face_polygon_respects_eye_ceiling() -> None:
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
    pts[10] = SimpleNamespace(x=0.5, y=0.15)  # forehead
    pts[152] = SimpleNamespace(x=0.5, y=0.85)  # chin
    for idx in (145, 153, 374, 380):
        pts[idx] = SimpleNamespace(x=0.5, y=0.40)  # eye bottom
    # Put lower-face points below eyes, with one noisy point erroneously above eye line.
    pts[164] = SimpleNamespace(x=0.5, y=0.20)  # noisy upper point -> must be clamped below eye!
    pts[61] = SimpleNamespace(x=0.35, y=0.68)
    pts[291] = SimpleNamespace(x=0.65, y=0.68)
    pts[17] = SimpleNamespace(x=0.5, y=0.75)
    hull = MediaPipeLowerFaceLandmarker._polygon_from_landmarks(pts, 200, 200)
    assert hull is not None
    assert float(np.min(hull[:, 1])) >= (0.40 + 0.035) * 200 - 1e-6


def test_composite_lipsync_rescue_video_end_to_end_and_fallbacks(tmp_path: Path) -> None:
    base_mp4 = _make_solid_mp4(tmp_path / "base.mp4", color="0x2060c0", duration=0.25)
    rescue_mp4 = _make_solid_mp4(
        tmp_path / "rescue.mp4", color="0xc06020", duration=0.25, with_audio=True
    )
    out_mp4 = tmp_path / "out.mp4"
    poly = np.array([[45, 65], [115, 65], [110, 105], [50, 105]], dtype=np.float64)

    class FakeLandmarker:
        def detect_polygons(self, frames: Sequence[np.ndarray]) -> list[np.ndarray | None]:
            return [poly for _ in frames]

    res = composite_lipsync_rescue_video(base_mp4, rescue_mp4, out_mp4, landmarker=FakeLandmarker())
    assert res.used_fallback_only is False
    assert res.frames_composited == res.frames_total > 0
    probed = media.probe(out_mp4)
    assert probed.width == 160 and probed.height == 120
    assert probed.has_audio is True

    # Missing MediaPipe falls back gracefully without crashing.
    fb_mp4 = tmp_path / "fallback.mp4"
    with patch(
        "mvdirector.qc.mouth_composite.MediaPipeLowerFaceLandmarker",
        side_effect=DependencyMissing("no mediapipe"),
    ):
        fb_res = composite_lipsync_rescue_video(base_mp4, rescue_mp4, fb_mp4)
    assert fb_res.used_fallback_only is True
    assert fb_mp4.is_file()

    # Symlink input is rejected cleanly.
    sym = tmp_path / "sym.mp4"
    sym.symlink_to(base_mp4)
    with pytest.raises(MediaToolError):
        composite_lipsync_rescue_video(sym, rescue_mp4, tmp_path / "bad.mp4")

    # Symlink output target is rejected cleanly (never writes through symlinks).
    victim = tmp_path / "victim.mp4"
    victim.write_bytes(b"precious")
    sym_out = tmp_path / "sym_out.mp4"
    sym_out.symlink_to(victim)
    with pytest.raises(MediaToolError):
        composite_lipsync_rescue_video(base_mp4, rescue_mp4, sym_out, landmarker=FakeLandmarker())
    assert victim.read_bytes() == b"precious"

    # Cross-FPS base (16fps) vs rescue (24fps) resamples cleanly without freezing upper face.
    base_16 = _make_solid_mp4(tmp_path / "base16.mp4", color="0x2060c0", fps=16, duration=0.5)
    rescue_24 = _make_solid_mp4(tmp_path / "rescue24.mp4", color="0xc06020", fps=24, duration=0.5)
    cross_out = tmp_path / "cross.mp4"
    cross_res = composite_lipsync_rescue_video(
        base_16, rescue_24, cross_out, landmarker=FakeLandmarker()
    )
    assert cross_res.used_fallback_only is False
    assert cross_res.frames_composited == cross_res.frames_total >= 10


def test_mouth_composite_normalizes_rgba_and_mouth_tracker_box_is_thread_local() -> None:
    import threading

    from mvdirector.qc.faces import MediaPipeMouthTracker

    # RGBA 4-channel frames normalize cleanly without crashing.
    base_rgba = np.full((80, 100, 4), (40, 90, 190, 255), dtype=np.uint8)
    rescue_rgba = np.full((80, 100, 4), (190, 90, 40, 255), dtype=np.uint8)
    poly = np.array([[30, 42], [70, 42], [68, 72], [32, 72]], dtype=np.float64)
    out, ok = composite_lower_face_frame(base_rgba, rescue_rgba, poly)
    assert ok is True and out.shape == (80, 100, 3)

    # Thread-local last_mouth_box prevents cross-shot race conditions across worker threads.
    tracker = MediaPipeMouthTracker.__new__(MediaPipeMouthTracker)
    tracker._local = threading.local()
    seen: dict[str, tuple[float, float, float, float] | None] = {}
    barrier = threading.Barrier(2)

    def _worker(name: str, box: tuple[float, float, float, float]) -> None:
        tracker.last_mouth_box = box
        barrier.wait()
        seen[name] = tracker.last_mouth_box

    t1 = threading.Thread(target=_worker, args=("a", (0.1, 0.2, 0.3, 0.4)))
    t2 = threading.Thread(target=_worker, args=("b", (0.5, 0.6, 0.2, 0.2)))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert seen["a"] == (0.1, 0.2, 0.3, 0.4)
    assert seen["b"] == (0.5, 0.6, 0.2, 0.2)


def test_phoneme_anchors_stress_large_word_list() -> None:
    import time

    words = [
        {"word": "moonbeam" if i % 2 == 0 else "water", "start": i * 0.25, "end": i * 0.25 + 0.2}
        for i in range(10_000)
    ]
    t0 = time.monotonic()
    anchors = lipsync.extract_bilabial_phoneme_anchors(words, shot_start=1200.0, shot_end=1205.0)
    elapsed = time.monotonic() - t0
    assert len(anchors) > 0
    assert elapsed < 0.5


def test_runner_feathered_mouth_composite_respects_opt_in_flag(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    base_mp4 = _make_solid_mp4(root / "assets/videos/s001_v1.mp4", color="0x2060c0", duration=0.2)
    rescue_mp4 = _make_solid_mp4(root / "assets/videos/s001_v2.mp4", color="0xc06020", duration=0.2)

    shot = _make_shot("s001", 0, 0.0, 1.0, video_path="assets/videos/s001_v1.mp4")
    attempt2 = Attempt(
        number=2,
        seed=202,
        prompt="rescue",
        strategy=RetryStrategy.ESCALATE_PROFILE,
        profile_id="lipsync_rescue",
        path="assets/videos/s001_v2.mp4",
    )
    shot.video.attempts.append(attempt2)
    manifest = Manifest(
        title="Runner Opt-In",
        duration=1.0,
        fps=24,
        visual_bible=VisualBible(),
        shots=[shot],
    )

    # Default flag is False -> composite must NOT be called.
    cfg_off = ProjectConfig()
    assert cfg_off.video.lipsync_rescue_feathered_mouth_composite is False
    runner_off = ShotRunner.__new__(ShotRunner)
    runner_off._project = Project(root, cfg_off)
    runner_off._manifest = manifest
    with patch("mvdirector.qc.mouth_composite.composite_lipsync_rescue_video") as mock_comp:
        runner_off._maybe_apply_feathered_mouth_composite(shot, attempt2, rescue_mp4)
        mock_comp.assert_not_called()

    # Enabled flag on lipsync_rescue -> calls composite against best prior clip.
    cfg_on = ProjectConfig(video=VideoConfig(lipsync_rescue_feathered_mouth_composite=True))
    runner_on = ShotRunner.__new__(ShotRunner)
    runner_on._project = Project(root, cfg_on)
    runner_on._manifest = manifest
    fake_result = SimpleNamespace(
        output_path=rescue_mp4,
        frames_total=5,
        frames_composited=5,
        frames_fallback=0,
        used_fallback_only=False,
    )
    with patch(
        "mvdirector.qc.mouth_composite.composite_lipsync_rescue_video", return_value=fake_result
    ) as mock_comp:
        runner_on._maybe_apply_feathered_mouth_composite(shot, attempt2, rescue_mp4)
        mock_comp.assert_called_once_with(
            base_mp4, rescue_mp4, rescue_mp4, preserve_audio_from=rescue_mp4
        )
    assert attempt2.params["feathered_mouth_composite"] is True
    assert attempt2.params["feathered_mouth_composite_frames"] == 5


def test_review_rework_silent_bt_words() -> None:
    words = [
        {"word": "debt", "start": 0.0, "end": 0.4},
        {"word": "doubtful", "start": 0.5, "end": 1.0},
        {"word": "subtle", "start": 1.1, "end": 1.6},
        {"word": "obtain", "start": 1.7, "end": 2.2},
        {"word": "subtract", "start": 2.3, "end": 2.8},
    ]
    anchors = lipsync.extract_bilabial_phoneme_anchors(words, shot_start=0.0, shot_end=3.0)
    assert [(a.phoneme, a.word) for a in anchors] == [("B", "obtain"), ("B", "subtract")]


def test_review_rework_post_blur_eye_ceiling_zeros_alpha() -> None:
    from mvdirector.qc.mouth_composite import _rasterize_feathered_mask

    poly = np.array([[40, 82], [120, 82], [116, 130], [44, 130]], dtype=np.float64)
    raster = _rasterize_feathered_mask(poly, 160, 160, feather=0.25, eye_bottom_px=78)
    assert raster is not None
    alpha, _ = raster
    assert float(alpha[:78, :].max()) == 0.0
    assert float(alpha[90:120, 50:110].max()) > 0.9

    # MediaPipeLowerFaceLandmarker populates thread-local eye ceilings used in sequence compositing.
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
    pts[10], pts[152] = SimpleNamespace(x=0.5, y=0.15), SimpleNamespace(x=0.5, y=0.85)
    for idx in (145, 153, 374, 380):
        pts[idx] = SimpleNamespace(x=0.5, y=0.40)
    assert MediaPipeLowerFaceLandmarker._eye_bottom_px(pts, 200) == 80


def test_review_rework_video_qc_no_cross_shot_box_leak_and_head_handle_window(
    tmp_path: Path,
) -> None:
    from mvdirector.config import QCConfig, VideoQCConfig
    from mvdirector.qc.video import VideoQC

    fps = 24
    # 0.25s head handle (6f) + 3.0s played shot (72f) + 0.25s trailing clip pad (6f) = 84f (3.5s)
    total_f = 84
    sr = 8000
    t_s = np.arange(int(3.5 * sr), dtype=np.float64) / sr
    samples = np.where((t_s >= 0.25) & (t_s <= 2.0), 0.5 * np.sin(2 * np.pi * 220 * t_s), 0.0)
    wav_path = tmp_path / "shot.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes())

    mouth_series = np.zeros(total_f, dtype=np.float64)
    # Strong vocal sync in played core [6..48], then post-vocal drift in played tail [52..78]
    for i in range(6, 48):
        mouth_series[i] = 0.09 if (i % 4 < 2) else 0.02
    mouth_series[52:78] = np.linspace(0.05, 0.14, 26)
    env = np.zeros(total_f, dtype=np.float64)
    for i in range(6, 48):
        env[i] = 0.45 if (i % 4 < 2) else 0.08

    class StubMouth:
        def __init__(self) -> None:
            self.last_mouth_box: tuple[float, float, float, float] | None = (0.1, 0.1, 0.1, 0.1)
            self.calls = 0
            self.fail_next = False

        def track(self, frames: list[np.ndarray]) -> np.ndarray:
            if self.fail_next:
                raise RuntimeError("boom")
            self.calls += 1
            self.last_mouth_box = (
                (0.22, 0.55, 0.20, 0.15) if self.calls == 1 else (0.62, 0.58, 0.18, 0.14)
            )
            return mouth_series[: len(frames)]

    class StubScorer:
        def score(
            self,
            frames: list[np.ndarray],
            fps: float,
            samples: np.ndarray,
            sr: int,
            max_lag: float,
            max_faces: int = 1,
        ) -> lipsync.SyncMeasurement:
            return lipsync.SyncMeasurement(correlation=0.75, lag_frames=0, face_presence=1.0)

    mouth = StubMouth()
    qc = VideoQC(
        QCConfig(video=VideoQCConfig(lipsync_decoy_shifts=[])),
        VideoConfig(),
        face_analyzer=None,
        mouth_tracker=mouth,
        vision=None,
        lipsync_scorer=StubScorer(),
    )
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(total_f)]
    s1 = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        audio_slice=AudioSlice(path=str(wav_path), start=0.0, end=3.0, head_handle=0.25),
        num_frames=72,
    )
    s2 = s1.model_copy(update={"id": "s002", "index": 1})
    manifest = Manifest(
        title="QC Window", duration=6.0, fps=fps, visual_bible=VisualBible(), shots=[s1, s2]
    )
    with patch("mvdirector.qc.lipsync.envelope_at_fps", return_value=env):
        res1 = qc._lipsync_checks(frames, float(fps), s1, manifest, wav_path)
        res2 = qc._lipsync_checks(frames, float(fps), s2, manifest, wav_path)
    m1 = next(c for c in res1 if c.name == "lipsync").metrics
    m2 = next(c for c in res2 if c.name == "lipsync").metrics
    assert (m1["mouth_box_x"], m1["mouth_box_y"]) == (0.22, 0.55)
    assert (m2["mouth_box_x"], m2["mouth_box_y"]) == (0.62, 0.58)
    cut_s = m1.get("tail_cutaway_recommended_at_seconds")
    assert cut_s is not None and 0.9 <= cut_s < s1.duration
    # If mouth tracker throws on next shot, stale last_mouth_box from prior shot must NOT leak!
    mouth.fail_next = True
    with patch("mvdirector.qc.lipsync.envelope_at_fps", return_value=env):
        res3 = qc._lipsync_checks(frames, float(fps), s2, manifest, wav_path)
    m3 = next(c for c in res3 if c.name == "lipsync").metrics
    assert "mouth_box_x" not in m3


def test_review_rework_runner_filters_bad_priors_and_short_base_fallback(tmp_path: Path) -> None:
    from mvdirector.models import CheckResult, CheckStatus, QCReport

    root = tmp_path / "proj"
    v_old = _make_solid_mp4(root / "assets/videos/s001_v1.mp4", duration=0.3)
    v_err = _make_solid_mp4(root / "assets/videos/s001_v2.mp4", duration=0.3)
    v_vis = _make_solid_mp4(root / "assets/videos/s001_v3.mp4", duration=0.3)
    v_good = _make_solid_mp4(root / "assets/videos/s001_v4.mp4", duration=0.3)
    v_rescue = _make_solid_mp4(root / "assets/videos/s001_v5.mp4", duration=0.3)
    shot = _make_shot("s001", 0, 0.0, 1.0)
    shot.video.superseded_through = 1
    shot.video.attempts = [
        Attempt(
            number=1,
            seed=1,
            prompt="old",
            strategy=RetryStrategy.INITIAL,
            path=str(v_old.relative_to(root)),
            qc=QCReport(passed=True, score=0.99, checks=[]),
        ),
        Attempt(
            number=2,
            seed=2,
            prompt="err",
            strategy=RetryStrategy.INITIAL,
            path=str(v_err.relative_to(root)),
            error="timeout",
        ),
        Attempt(
            number=3,
            seed=3,
            prompt="visbad",
            strategy=RetryStrategy.NEW_SEED,
            path=str(v_vis.relative_to(root)),
            qc=QCReport(
                passed=False,
                score=0.95,
                checks=[CheckResult(name="vision_identity", status=CheckStatus.FAILED, score=0.2)],
            ),
        ),
        Attempt(
            number=4,
            seed=4,
            prompt="syncbad",
            strategy=RetryStrategy.NEW_SEED,
            path=str(v_good.relative_to(root)),
            qc=QCReport(
                passed=False,
                score=0.72,
                checks=[
                    CheckResult(name="vision_identity", status=CheckStatus.PASSED, score=0.9),
                    CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.3),
                ],
            ),
        ),
        Attempt(
            number=5,
            seed=5,
            prompt="rescue",
            strategy=RetryStrategy.ESCALATE_PROFILE,
            profile_id="lipsync_rescue",
            path=str(v_rescue.relative_to(root)),
        ),
    ]
    runner = ShotRunner.__new__(ShotRunner)
    runner._project = Project(root, ProjectConfig())
    assert runner._best_prior_video_for_mouth_composite(shot, 5) == v_good

    # Severely shorter base clip (<85% rescue length) falls back cleanly instead of freezing frame.
    short_base = _make_solid_mp4(tmp_path / "short_base.mp4", duration=0.2, fps=24)
    long_rescue = _make_solid_mp4(tmp_path / "long_rescue.mp4", duration=0.6, fps=24)
    out = tmp_path / "short_fb.mp4"
    poly = np.array([[40, 60], [110, 60], [105, 100], [45, 100]], dtype=np.float64)

    class AlwaysPoly:
        def detect_polygons(self, frames: Sequence[np.ndarray]) -> list[np.ndarray | None]:
            return [poly for _ in frames]

    fb = composite_lipsync_rescue_video(short_base, long_rescue, out, landmarker=AlwaysPoly())
    assert fb.used_fallback_only is True and out.is_file()


def test_review_rework_tail_cutaway_handles_truncation_intercut_skip_and_upscale_parity(
    tmp_path: Path,
) -> None:
    root = tmp_path / "proj_up"
    v1 = _make_solid_mp4(root / "assets/videos/s001_v1.mp4", duration=4.5, fps=24)
    v2 = _make_solid_mp4(root / "assets/videos/s002_v1.mp4", duration=4.5, fps=24)
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        4.0,
        shot_type=ShotType.LIPSYNC,
        video_path=str(v1.relative_to(root)),
        tail_cutaway_at_seconds=2.5,
    )
    s2 = _make_shot(
        "s002", 1, 4.0, 8.0, shot_type=ShotType.BROLL, video_path=str(v2.relative_to(root))
    )
    manifest = Manifest(
        title="Parity", duration=8.0, fps=24, visual_bible=VisualBible(), shots=[s1, s2]
    )
    # Already-intercut sub-clips (source_shot_id is not None) must NOT be split again.
    sub_plan = assemble.ClipPlan(
        shot_id="s001_ic1",
        frames=96,
        source=v1,
        is_video=True,
        head_handle=0.0,
        source_shot_id="s001",
    )
    broll_plan = assemble.ClipPlan(
        shot_id="s002", frames=96, source=v2, is_video=True, head_handle=1 / 24, tail_handle=0.3
    )
    kept = assemble.apply_tail_cutaway_plans([sub_plan, broll_plan], manifest)
    assert kept[0].shot_id == "s001_ic1" and kept[0].frames == 96

    # Normal plan sets head tail_handle=0, has_end_frame=False, truncated seek, clamped tail_handle
    norm_plan = assemble.ClipPlan(
        shot_id="s001",
        frames=96,
        source=v1,
        is_video=True,
        head_handle=0.0,
        tail_handle=0.4,
        has_end_frame=True,
    )
    applied = assemble.apply_tail_cutaway_plans([norm_plan, broll_plan], manifest)
    assert len(applied) == 3
    head_p, tail_p = applied[0], applied[1]
    assert head_p.tail_handle == 0.0 and head_p.has_end_frame is False
    expected_off = round((96 - 36) / 24.0, 4)
    assert tail_p.head_handle == assemble._truncate_seek_seconds(1 / 24 + expected_off)
    assert tail_p.tail_handle == pytest.approx(0.3)

    # Short cover (frames <= tail_f) clamps tail_handle to 0.0.
    short_broll = assemble.ClipPlan(
        shot_id="s002", frames=24, source=v2, is_video=True, head_handle=0.0, tail_handle=0.5
    )
    applied_short = assemble.apply_tail_cutaway_plans([norm_plan, short_broll], manifest)
    assert applied_short[1].tail_handle == 0.0

    # plan_upscale_windows matches resolve_assembly_plan with tail cutaway enabled.
    proj = Project(root, ProjectConfig())
    resolved = assemble.resolve_assembly_plan(proj, manifest, force=True, draft=True)
    infos = {"s001": media.probe(v1), "s002": media.probe(v2)}
    windows = assemble.plan_upscale_windows(proj, manifest, infos, force=True)
    assert any(p.shot_id.endswith("_tail_cutaway") for p in resolved.plans)
    assert windows["s001"] is not None
    assert windows["s001"].start_frame + windows["s001"].frames <= 72
    assert windows["s002"] is not None
    assert windows["s002"].start_frame + windows["s002"].frames >= 96
