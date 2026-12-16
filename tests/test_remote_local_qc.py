# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for model-agnostic remote local-QC delegation hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    AudioSlice,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    Shot,
    ShotType,
)
from mvdirector.qc import factory as qc_factory
from mvdirector.qc.faces import Face, IdentityReference
from mvdirector.qc.image import ImageQC
from mvdirector.qc.remote import (
    RemoteImageQCResult,
    RemoteVideoQCResult,
    get_remote_local_qc,
    use_remote_local_qc,
)
from mvdirector.qc.video import VideoQC


def _sample_manifest_and_shot(shot_type: ShotType = ShotType.LIPSYNC) -> tuple[Manifest, Shot]:
    shot = Shot(
        id="s001",
        index=1,
        start=0.0,
        end=3.0,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=73,
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Performer framed in a dimly lit studio",
        motion_prompt="Subtle camera push-in while performer sings",
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
    )
    manifest = Manifest(
        title="Test Song",
        duration=30.0,
        fps=24,
        shots=[shot],
    )
    return manifest, shot


def _write_png(path: Path, size: tuple[int, int] = (128, 72)) -> Path:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


class _RecordingRemoteExecutor:
    def __init__(
        self,
        *,
        image_result: RemoteImageQCResult | None = None,
        video_result: RemoteVideoQCResult | None = None,
    ) -> None:
        self.image_result = image_result
        self.video_result = video_result
        self.image_calls: list[dict[str, Any]] = []
        self.video_calls: list[dict[str, Any]] = []
        self.closed = False

    def evaluate_image_local(self, **kwargs: Any) -> RemoteImageQCResult | None:
        self.image_calls.append(kwargs)
        return self.image_result

    def evaluate_video_local(self, **kwargs: Any) -> RemoteVideoQCResult | None:
        self.video_calls.append(kwargs)
        return self.video_result

    def close(self) -> None:
        self.closed = True


def test_build_quality_gates_skips_local_ml_backends_under_remote_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Local ML/CV backend should not be instantiated when remote QC active")

    monkeypatch.setattr(qc_factory, "MediaPipeFaceAnalyzer", _boom)
    monkeypatch.setattr(qc_factory, "MediaPipeMouthTracker", _boom)
    monkeypatch.setattr(qc_factory, "StableSyncNetScorer", _boom)
    monkeypatch.setattr(qc_factory, "InsightFaceAnalyzer", _boom)

    cfg = ProjectConfig(title="Remote QC Project")
    cfg.qc.lipsync_backend = "stable_syncnet"
    cfg.qc.face_backend = "mediapipe"
    cfg.qc.vision_enabled = False

    executor = _RecordingRemoteExecutor()
    assert get_remote_local_qc() is None
    with use_remote_local_qc(executor):
        assert get_remote_local_qc() is executor
        gates = qc_factory.build_quality_gates(cfg, llm=None)
        assert gates.remote_local_qc_active is True
        assert gates.face_analyzer is None
        assert gates.mouth_tracker is None
        assert gates.lipsync_scorer is None
        active, _skipped = gates.check_summary()
        assert "face_present" in active
        assert "lipsync" in active
        gates.close()
        assert executor.closed is True
    assert get_remote_local_qc() is None


def test_image_qc_delegates_to_remote_executor_and_honors_hard_fail_short_circuit(
    tmp_path: Path,
) -> None:
    cfg = ProjectConfig(title="Image Remote Test")
    manifest, shot = _sample_manifest_and_shot(ShotType.LIPSYNC)
    still = _write_png(tmp_path / "s001.png")
    ref_img = _write_png(tmp_path / "ref.png")
    identity = IdentityReference(None, [ref_img])

    hard_fail = RemoteImageQCResult(
        checks=[
            CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True),
            CheckResult(
                name="face_present", status=CheckStatus.FAILED, hard=True, detail="no face"
            ),
        ],
        deferred_faces=[Face(bbox=(10, 10, 60, 60), height_fraction=0.5)],
    )
    executor = _RecordingRemoteExecutor(image_result=hard_fail)
    qc = ImageQC(cfg.qc, cfg.video, face_analyzer=None, vision=None, remote_local_qc=executor)
    report = qc.evaluate(still, shot, manifest, identity, reference_image=ref_img)

    assert len(executor.image_calls) == 1
    assert executor.image_calls[0]["reference_images"] == [ref_img]
    assert report.passed is False
    names = {c.name: c.status for c in report.checks}
    assert names["face_present"] is CheckStatus.FAILED
    assert names["vision_fast_failed"] is CheckStatus.SKIPPED


def test_image_qc_falls_back_locally_when_remote_executor_returns_none(tmp_path: Path) -> None:
    cfg = ProjectConfig(title="Image Fallback Test")
    cfg.qc.vision_enabled = False
    manifest, shot = _sample_manifest_and_shot(ShotType.BROLL)
    still = _write_png(tmp_path / "broll.png", size=(832, 480))

    executor = _RecordingRemoteExecutor(image_result=None)
    qc = ImageQC(cfg.qc, cfg.video, face_analyzer=None, vision=None, remote_local_qc=executor)
    report = qc.evaluate(still, shot, manifest, None, expected_size=(832, 480))

    assert len(executor.image_calls) == 1
    assert report.passed is True
    assert any(c.name == "sharpness" and c.status is CheckStatus.PASSED for c in report.checks)


def test_video_qc_delegates_to_remote_executor_without_probing_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mvdirector import media

    def _forbid_local_media(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Host must not run local media.probe/extract_frames on remote hit")

    monkeypatch.setattr(media, "probe", _forbid_local_media)
    monkeypatch.setattr(media, "extract_frames", _forbid_local_media)

    cfg = ProjectConfig(title="Video Remote Test")
    manifest, shot = _sample_manifest_and_shot(ShotType.LIPSYNC)
    fake_mp4 = tmp_path / "s001.mp4"
    fake_mp4.write_bytes(b"fake")
    fake_wav = tmp_path / "s001.wav"
    fake_wav.write_bytes(b"fake")
    sample_frame = np.zeros((72, 128, 3), dtype=np.uint8)

    remote_res = RemoteVideoQCResult(
        checks=[
            CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="duration", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="temporal", status=CheckStatus.PASSED, score=0.9),
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.85, hard=True),
        ],
        vision_frames=[sample_frame],
        pending_vlm_samples=None,
        early_technical_fail=False,
    )
    executor = _RecordingRemoteExecutor(video_result=remote_res)
    qc = VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=None,
        remote_local_qc=executor,
    )
    report = qc.evaluate(fake_mp4, shot, manifest, fake_wav, None)

    assert len(executor.video_calls) == 1
    assert report.passed is True
    assert any(c.name == "lipsync" and c.status is CheckStatus.PASSED for c in report.checks)


def test_video_qc_respects_remote_early_technical_fail(tmp_path: Path) -> None:
    cfg = ProjectConfig(title="Video Tech Fail Test")
    manifest, shot = _sample_manifest_and_shot(ShotType.BROLL)
    fake_mp4 = tmp_path / "bad.mp4"
    fake_mp4.write_bytes(b"bad")
    fake_wav = tmp_path / "bad.wav"
    fake_wav.write_bytes(b"bad")

    remote_res = RemoteVideoQCResult(
        checks=[
            CheckResult(name="duration", status=CheckStatus.FAILED, hard=True, detail="too short")
        ],
        early_technical_fail=True,
    )
    executor = _RecordingRemoteExecutor(video_result=remote_res)
    qc = VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=None,
        remote_local_qc=executor,
    )
    report = qc.evaluate(fake_mp4, shot, manifest, fake_wav, None)
    assert report.passed is False
    assert [c.name for c in report.checks] == ["duration"]


def test_identity_reference_without_analyzer_exposes_paths_and_fails_cleanly_on_embedding(
    tmp_path: Path,
) -> None:
    ref = _write_png(tmp_path / "portrait.png")
    ident = IdentityReference(None, [ref])
    assert ident.paths == [ref]
    with pytest.raises(ValueError, match="Face analyzer unavailable"):
        _ = ident.embedding


class _FakeFaceAnalyzer:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    def faces(self, image: np.ndarray) -> list[Face]:
        self.calls += 1
        h, w = image.shape[:2]
        return [Face(bbox=(w // 4, h // 8, 3 * w // 4, 7 * h // 8), height_fraction=0.6)]

    def close(self) -> None:
        self.closed = True


def test_remote_none_fallback_loads_local_backends_instead_of_skipping_face_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declined remote call must still run face checks, not record them as skipped."""
    fake_faces = _FakeFaceAnalyzer()
    builds: list[int] = []

    def _fake_build(_config: Any) -> tuple[Any, Any, Any]:
        builds.append(1)
        return fake_faces, None, None

    monkeypatch.setattr(qc_factory, "_build_local_backends", _fake_build)
    cfg = ProjectConfig(title="Fallback Faces")
    cfg.qc.vision_enabled = False
    manifest, shot = _sample_manifest_and_shot(ShotType.LIPSYNC)
    still = _write_png(tmp_path / "s001.png", size=(832, 480))
    ref_img = _write_png(tmp_path / "ref.png")
    identity = IdentityReference(None, [ref_img])

    executor = _RecordingRemoteExecutor(image_result=None)
    with use_remote_local_qc(executor):
        gates = qc_factory.build_quality_gates(cfg, llm=None)
    assert builds == []  # nothing loaded until a remote call actually declines
    assert gates.face_analyzer is None

    for _ in range(2):
        report = gates.image.evaluate(
            still, shot, manifest, identity, reference_image=ref_img, expected_size=(832, 480)
        )
        statuses = {c.name: c.status for c in report.checks}
        assert statuses["face_present"] is not CheckStatus.SKIPPED
    assert builds == [1]  # built once, reused across evaluations
    assert fake_faces.calls >= 2
    assert len(executor.image_calls) == 2

    gates.close()
    assert fake_faces.closed is True
    assert executor.closed is True


def test_video_qc_remote_none_fallback_binds_local_backends(tmp_path: Path) -> None:
    from mvdirector.qc.remote import LocalQCBackends

    fake_faces = _FakeFaceAnalyzer()
    fake_mouth = object()
    fallback_calls: list[int] = []

    def _fallback() -> LocalQCBackends:
        fallback_calls.append(1)
        return LocalQCBackends(faces=fake_faces, mouth=fake_mouth, scorer=None)  # type: ignore[arg-type]

    cfg = ProjectConfig(title="Video Fallback")
    ref_img = _write_png(tmp_path / "ref.png")
    identity = IdentityReference(None, [ref_img])
    qc = VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=None,
        remote_local_qc=_RecordingRemoteExecutor(video_result=None),
        local_fallback=_fallback,
    )
    bound = qc._ensure_local_backends(identity)
    qc._ensure_local_backends(identity)
    assert fallback_calls == [1]
    assert qc._faces is fake_faces and qc._mouth is fake_mouth
    assert bound is identity
    assert identity._analyzer is fake_faces


def test_identity_reference_bind_analyzer_only_fills_missing() -> None:
    first, second = _FakeFaceAnalyzer(), _FakeFaceAnalyzer()
    ident = IdentityReference(None, [Path("ref.png")])
    assert ident.bind_analyzer(None)._analyzer is None
    assert ident.bind_analyzer(first)._analyzer is first
    assert ident.bind_analyzer(second)._analyzer is first


def test_lazy_local_backends_refuse_use_after_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qc_factory, "_build_local_backends", lambda _c: (None, None, None))
    lazy = qc_factory._LazyLocalBackends(ProjectConfig(title="x"))
    lazy.close()
    with pytest.raises(RuntimeError):
        lazy.get()


def test_remote_executor_receives_live_in_memory_qc_and_video_config(tmp_path: Path) -> None:
    """Runtime overrides that never reach project.yaml must still reach the remote grader."""
    cfg = ProjectConfig(title="Live Config")
    cfg.qc.video.vision_frames = 3
    cfg.qc.video.lipsync_blocking = True
    cfg.video.width, cfg.video.height = 640, 360
    cfg.plugins.qc_checks = []
    manifest, shot = _sample_manifest_and_shot(ShotType.LIPSYNC)
    still = _write_png(tmp_path / "s.png")
    clip = tmp_path / "s.mp4"
    clip.write_bytes(b"x")
    wav = tmp_path / "s.wav"
    wav.write_bytes(b"x")
    ok = [CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True)]
    executor = _RecordingRemoteExecutor(
        image_result=RemoteImageQCResult(checks=ok), video_result=RemoteVideoQCResult(checks=ok)
    )
    with use_remote_local_qc(executor):
        gates = qc_factory.build_quality_gates(cfg, llm=None)
    gates.image.evaluate(still, shot, manifest, None)
    gates.video.evaluate(clip, shot, manifest, wav, None)

    for call in (executor.image_calls[0], executor.video_calls[0]):
        assert call["qc_config"] is cfg.qc
        assert call["video_config"] is cfg.video
        assert call["qc_config"].video.vision_frames == 3
        assert call["video_config"].width == 640
    assert tuple(executor.video_calls[0]["qc_check_plugins"]) == ()
