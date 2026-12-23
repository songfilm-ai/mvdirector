# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for PR-W3.1 (P2): native res telemetry, upscale skip/preserve, and true-peak guard."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from mvdirector import assemble as assemble_mod
from mvdirector import media
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    ResolutionSpec,
    ResolvedProfile,
)
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.generation import upscale as upscale_mod
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    RetryStrategy,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.video import VideoQC
from mvdirector.retry import RetryPolicy


def _write_hot_wav(path: Path, *, duration_s: float = 1.0, amplitude: float = 0.995) -> Path:
    """Create a 48kHz stereo PCM WAV close to 0 dBFS so AAC encoding overshoots -1.0 dBTP."""
    sr = 48000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            # Mix two tones + sharp harmonics so AAC inter-sample true peak exceeds -1.0 dBTP.
            t = i / sr
            val = amplitude * (
                0.7 * math.sin(2.0 * math.pi * 1000.0 * t)
                + 0.3 * math.sin(2.0 * math.pi * 6300.0 * t)
            )
            sample = max(-32767, min(32767, int(round(val * 32767))))
            frames.extend(struct.pack("<hh", sample, sample))
        wf.writeframes(bytes(frames))
    return path


def _make_shot(
    shot_id: str,
    *,
    index: int = 0,
    video_path: str | None = None,
    upscaled_path: str | None = None,
) -> Shot:
    attempts = (
        [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="test",
                path=video_path,
            )
        ]
        if video_path
        else []
    )
    return Shot(
        id=shot_id,
        index=index,
        start=float(index * 2),
        end=float(index * 2 + 2),
        num_frames=48,
        audio_slice=AudioSlice(
            start=float(index * 2),
            end=float(index * 2 + 2),
            head_handle=0.0,
            path=f"assets/audio_slices/{shot_id}.wav",
        ),
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        singers=["lead"],
        still_prompt="Close-up of Lead.",
        motion_prompt="Lead sings.",
        still=AssetState(status=AssetStatus.PASSED, selected_attempt=1),
        video=AssetState(
            status=AssetStatus.PASSED if video_path else AssetStatus.PENDING,
            selected_attempt=1 if video_path else None,
            attempts=attempts,
            upscaled_path=upscaled_path,
            upscaled_from_attempt=1 if upscaled_path else None,
            upscaled_key="stale-key" if upscaled_path else None,
        ),
    )


def test_attempt_resolution_telemetry_and_native_latent_expected_size(project: Any) -> None:
    """Native 832x480 latent profile resolves expected_size=(832, 480) and passes VideoQC."""
    # Attempt strict typing rejects booleans and serializes cleanly when populated/omitted
    a = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=7,
        prompt="p",
        native_width=832,
        native_height=480,
        output_width=960,
        output_height=544,
        is_upscaled=True,
    )
    dumped = a.model_dump()
    assert dumped["native_width"] == 832
    assert dumped["output_width"] == 960
    assert dumped["is_upscaled"] is True
    with pytest.raises(ValueError):
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p", native_width=True)

    # Native-latent lipsync profile inside a 960x544 draft project expects (832, 480)
    tpl = WorkflowTemplate(
        name="native_lipsync",
        graph={"1": {}},
        bindings=WorkflowBindings(
            workflow="native_lipsync.json",
            inputs={
                "latent_width": [Binding(node="1", field="lw")],
                "latent_height": [Binding(node="1", field="lh")],
                "width": [Binding(node="1", field="w")],
                "height": [Binding(node="1", field="h")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
    )
    meta = ProfileMetadata(
        id="native_lipsync",
        capabilities=ProfileCapabilities(
            modality="video",
            inputs={"single_still", "audio_stem"},
            requires_latent_size=True,
        ),
        resolution=ResolutionSpec(size_multiple=16),
        extensions={"emit_native_latent": True},
    )
    profile = ResolvedProfile(profile_id="native_lipsync", template=tpl, metadata=meta)

    shot = _make_shot("s00")
    manifest = Manifest(
        title="P2 Test",
        duration=4.0,
        fps=24,
        character=Character(name="Lead"),
        characters={"lead": Character(name="Lead")},
        visual_bible=VisualBible(style="cinematic"),
        shots=[shot],
    )
    project.config.video.width = 1920
    project.config.video.height = 1080
    project.config.video.draft_width = 960
    project.config.video.draft_height = 544

    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy),
        QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"video": tpl},
        RunBudget(5),
        draft=True,
    )
    exp = runner._video_expected_size(profile)
    assert exp == (832, 480)

    # VideoQC technical check accepts 832x480 when expected_size=(832, 480)
    vqc = VideoQC(project.config.qc, project.config.video, None, None, None)
    info = media.MediaInfo(width=832, height=480, fps=24.0, duration=2.0, has_audio=False)
    checks = vqc._technical_checks(info, shot, expected_size=exp)
    assert all(c.status.value == "passed" for c in checks)

    # Non-emit_native_latent profile still expects draft size while recording native_w/h=832x480
    meta_stretched = ProfileMetadata(
        id="stretched_lipsync",
        capabilities=ProfileCapabilities(
            modality="video",
            inputs={"single_still", "audio_stem"},
            requires_latent_size=True,
        ),
        resolution=ResolutionSpec(size_multiple=16),
    )
    prof_stretched = ResolvedProfile(
        profile_id="stretched_lipsync", template=tpl, metadata=meta_stretched
    )
    assert runner._video_expected_size(prof_stretched) == (960, 544)


def test_upscale_preserves_720p_with_scale_multiplier_and_skips_1080p_and_4k(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path (a): scale_multiplier skips _fit_size for 720p; Path (b): >=1080p skips upscale."""
    s_480 = _make_shot("s00", index=0, video_path="assets/videos/s00_01.mp4")
    s_720 = _make_shot("s01", index=1, video_path="assets/videos/s01_01.mp4")
    s_1080 = _make_shot(
        "s02",
        index=2,
        video_path="assets/videos/s02_01.mp4",
        upscaled_path="assets/upscaled/s02_old.mp4",
    )
    s_4k = _make_shot(
        "s03",
        index=3,
        video_path="assets/videos/s03_01.mp4",
        upscaled_path="assets/upscaled/s03_old.mp4",
    )
    for s in (s_480, s_720, s_1080, s_4k):
        assert s.video.selected is not None and s.video.selected.path is not None
        p = project.path(s.video.selected.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mp4-stub")

    manifest = Manifest(
        title="Upscale Test",
        duration=8.0,
        fps=24,
        character=Character(name="Lead"),
        characters={"lead": Character(name="Lead")},
        visual_bible=VisualBible(style="cinematic"),
        shots=[s_480, s_720, s_1080, s_4k],
    )
    project.save_manifest(manifest)
    project.config.video.width = 1920
    project.config.video.height = 1080

    sizes = {
        "s00_01.mp4": (832, 480),
        "s01_01.mp4": (1280, 720),
        "s02_01.mp4": (1920, 1080),
        "s03_01.mp4": (3840, 2160),
    }

    def _fake_probe(path: Path) -> media.MediaInfo:
        w, h = sizes.get(path.name, (1920, 1080))
        return media.MediaInfo(width=w, height=h, fps=24.0, duration=2.0, has_audio=False)

    monkeypatch.setattr(media, "probe", _fake_probe)
    fit_calls: list[Any] = []
    monkeypatch.setattr(media, "with_size", lambda *a, **k: fit_calls.append(a) or a[0])

    tpl = WorkflowTemplate(
        name="scale_mult_upscale",
        graph={"1": {"inputs": {}}, "2": {"inputs": {}}},
        bindings=WorkflowBindings(
            workflow="scale_mult_upscale.json",
            inputs={
                "video": [Binding(node="1", field="video")],
                "scale_multiplier": [Binding(node="1", field="scale")],
            },
            output=OutputSpec(node="2", extensions=[".mp4"]),
        ),
    )

    recorded_jobs: list[tuple[str, float | None]] = []

    class _FakeComfy:
        def ping(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return path.name

        def run(self, graph: dict[str, Any], _out: Any, dst: Path, **_k: Any) -> Path:
            vname = graph["1"]["inputs"]["video"]
            scale = graph["1"]["inputs"].get("scale")
            recorded_jobs.append((vname, scale))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"upscaled-mp4")
            return dst

    upscale_mod.upscale_videos(
        project,
        manifest,
        _FakeComfy(),  # type: ignore[arg-type]
        tpl,
        force=True,
    )

    # Zero _fit_size downscales for 720p under scale_multiplier!
    assert fit_calls == []
    # Only s00 (480p) and s01 (720p) were upscaled; 1080p and 4K skipped completely!
    assert sorted(name for name, _ in recorded_jobs) == ["s00_01.mp4", "s01_01.mp4"]
    scale_by_name = dict(recorded_jobs)
    assert scale_by_name["s01_01.mp4"] == pytest.approx(1.5, abs=0.05)

    # Stale upscaled_path pointers on 1080p & 4K shots were cleared cleanly on manifest!
    reloaded = project.load_manifest()
    by_id = {s.id: s for s in reloaded.shots}
    assert by_id["s02"].video.upscaled_path is None
    assert by_id["s03"].video.upscaled_path is None


def test_post_aac_true_peak_guard_real_ffmpeg_and_pcm_only_reencode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hot PCM WAV is trimmed from PCM source (zero AAC->AAC) until ebur128 <= -1.0 dBTP."""
    hot_wav = _write_hot_wav(tmp_path / "hot_master.wav", duration_s=1.0, amplitude=0.995)
    work = tmp_path / "work"
    work.mkdir()

    encode_inputs: list[Path] = []
    orig_encode = assemble_mod._encode_aac_from_source

    def _spy_encode(src: Path, dst: Path, *, gain_db: float | None = None) -> Path:
        encode_inputs.append(src)
        return orig_encode(src, dst, gain_db=gain_db)

    monkeypatch.setattr(assemble_mod, "_encode_aac_from_source", _spy_encode)
    out_m4a = assemble_mod._encode_guarded_aac(hot_wav, work)

    assert out_m4a.is_file()
    final_tp = assemble_mod._measure_true_peak_dbtp(out_m4a)
    assert final_tp is not None
    assert final_tp <= -1.0
    # Every single encode read directly from the original PCM WAV — ZERO AAC->AAC transcoding!
    assert len(encode_inputs) >= 2
    assert all(src == hot_wav for src in encode_inputs)

    # Bounded max 2 trims fallback when simulated encoder persistently overshoots
    call_count = {"n": 0}
    monkeypatch.setattr(assemble_mod, "_measure_true_peak_dbtp", lambda _p: 0.3)

    def _count_encode(src: Path, dst: Path, *, gain_db: float | None = None) -> Path:
        call_count["n"] += 1
        dst.write_bytes(b"m4a")
        return dst

    monkeypatch.setattr(assemble_mod, "_encode_aac_from_source", _count_encode)
    fallback_m4a = assemble_mod._encode_guarded_aac(hot_wav, work / "bounded")
    assert fallback_m4a.name == "mix_aac_pass2.m4a"
    assert call_count["n"] == 3  # initial pass0 + pass1 + pass2 (bounded max 2 trims)


def test_assemble_opt_out_true_peak_guard_flag(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """video.audio_true_peak_guard=False disables _encode_guarded_aac and uses direct AAC."""
    s0 = _make_shot("s00", index=0, video_path="assets/videos/s00_01.mp4")
    vid = project.path("assets/videos/s00_01.mp4")
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"mp4")
    manifest = Manifest(
        title="OptOut Test",
        duration=2.0,
        fps=24,
        character=Character(name="Lead"),
        characters={"lead": Character(name="Lead")},
        visual_bible=VisualBible(style="cinematic"),
        shots=[s0],
    )
    project.config.video.audio_true_peak_guard = False
    project.config.video.color_drift_correction = False
    monkeypatch.setattr(media, "resolve_video_encoder", lambda _: "libx264")
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=1280, height=720, fps=24.0, duration=2.0, has_audio=False),
    )

    guarded_calls: list[Path] = []
    monkeypatch.setattr(
        assemble_mod, "_encode_guarded_aac", lambda p, w: guarded_calls.append(p) or p
    )
    commands: list[list[str]] = []

    def _fake_run(cmd: list[str], *, timeout: float | None = None) -> Any:
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"out")
        return None

    monkeypatch.setattr(media, "run", _fake_run)
    out = project.path("out_opt_out.mp4")
    assemble_mod.assemble(project, manifest, out, force=True)
    assert guarded_calls == []
    assert any("-c:a" in cmd and "aac" in cmd for cmd in commands)


def test_api_upscale_hold_lock_merge_on_save_and_mod16_skip(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1/H1/M1: api.upscale(hold_project_lock=True) never deadlocks; mod-16 1080p skips."""
    from mvdirector import api as mvd_api
    from mvdirector.models import UpscaleWindow

    s_mod16 = _make_shot(
        "s00",
        index=0,
        video_path="assets/videos/s00_01.mp4",
        upscaled_path="assets/upscaled/s00_old.mp4",
    )
    s_mod16.video.upscaled_window = UpscaleWindow(start_frame=0, frames=48, source_fps=24.0)
    s_720 = _make_shot("s01", index=1, video_path="assets/videos/s01_01.mp4")
    for s in (s_mod16, s_720):
        assert s.video.selected is not None and s.video.selected.path is not None
        p = project.path(s.video.selected.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mp4-stub")

    manifest = Manifest(
        title="LockSafe Upscale Test",
        duration=4.0,
        fps=24,
        character=Character(name="Lead"),
        characters={"lead": Character(name="Lead")},
        visual_bible=VisualBible(style="cinematic"),
        shots=[s_mod16, s_720],
    )
    project.save_manifest(manifest)
    project.config.video.width = 1920
    project.config.video.height = 1080

    # Write a real scale_multiplier upscale workflow into project/workflows
    wf_dir = project.path("workflows")
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "vsr.api.json").write_text(
        '{"1":{"class_type":"VSR","inputs":{"video":"","scale":1.0}},'
        '"2":{"class_type":"Save","inputs":{}}}',
        encoding="utf-8",
    )
    (wf_dir / "vsr.bindings.json").write_text(
        '{"workflow":"vsr.api.json","inputs":{"video":[{"node":"1","field":"video"}],'
        '"scale_multiplier":[{"node":"1","field":"scale"}]},'
        '"output":{"node":"2","extensions":[".mp4"]}}',
        encoding="utf-8",
    )
    project.config.comfy.workflows["upscale"] = "vsr.bindings.json"
    import yaml

    project.path("project.yaml").write_text(
        yaml.safe_dump(project.config.model_dump(mode="json")), encoding="utf-8"
    )

    # Mod-16 native 1080p (1920x1072) & portrait (1072x1920) meet target
    assert upscale_mod._source_meets_target((1920, 1072), 1920, 1080) is True
    assert upscale_mod._source_meets_target((1072, 1920), 1080, 1920) is True
    assert upscale_mod._source_meets_target((1280, 720), 1920, 1080) is False

    sizes = {"s00_01.mp4": (1920, 1072), "s01_01.mp4": (1280, 720)}
    monkeypatch.setattr(
        media,
        "probe",
        lambda p: media.MediaInfo(
            width=sizes.get(p.name, (1920, 1080))[0],
            height=sizes.get(p.name, (1920, 1080))[1],
            fps=24.0,
            duration=2.0,
            has_audio=False,
        ),
    )

    class _FakeComfy:
        def ping(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return path.name

        def run(self, _g: dict[str, Any], _o: Any, dst: Path, **_k: Any) -> Path:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"up")
            return dst

    from contextlib import contextmanager

    class _FakeProvider:
        @contextmanager
        def lease(self, _p: Any) -> Any:
            yield _FakeComfy()

    # C1: Calling api.upscale(hold_project_lock=True) must NOT deadlock on project.run_lock()!
    written = mvd_api.upscale(
        project.root, force=True, comfy_provider=_FakeProvider(), hold_project_lock=True
    )
    assert len(written) == 1
    reloaded = project.load_manifest()
    r_s0 = next(s for s in reloaded.shots if s.id == "s00")
    assert r_s0.video.upscaled_path is None
    assert r_s0.video.upscaled_from_attempt is None
    assert r_s0.video.upscaled_key is None
    assert r_s0.video.upscaled_window is None

    # H1: Under merge_on_save=True, stale clear must not clobber a concurrent selected_attempt!
    s_concurrent = _make_shot(
        "s00",
        index=0,
        video_path="assets/videos/s00_01.mp4",
        upscaled_path="assets/upscaled/s00_old.mp4",
    )
    m2 = reloaded.model_copy(update={"shots": [s_concurrent]})
    project.save_manifest(m2)
    # Simulate another worker switching selected_attempt=2 on disk before merge_on_save commits!
    disk_m = project.load_manifest()
    disk_m.shots[0].video.attempts.append(
        Attempt(number=2, strategy=RetryStrategy.INITIAL, seed=2, prompt="p", path="assets/v2.mp4")
    )
    disk_m.shots[0].video.selected_attempt = 2
    disk_m.shots[0].video.upscaled_path = "assets/upscaled/s00_a02.mp4"
    disk_m.shots[0].video.upscaled_from_attempt = 2
    project.state.save_manifest(disk_m)

    tpl = WorkflowTemplate.load("upscale", wf_dir / "vsr.bindings.json")
    upscale_mod.upscale_videos(
        project,
        m2,
        _FakeComfy(),
        tpl,
        force=True,
        merge_on_save=True,  # type: ignore[arg-type]
    )
    after_merge = project.load_manifest()
    assert after_merge.shots[0].video.selected_attempt == 2
    assert after_merge.shots[0].video.upscaled_path == "assets/upscaled/s00_a02.mp4"


def test_runner_generate_video_and_evaluate_attempt_resolution_telemetry_e2e(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H2/M2: Composed ShotRunner._generate_video + _evaluate_prepared_attempt telemetry."""
    shot = _make_shot("s00")
    still_file = project.path("assets/stills/s00_a01.png")
    still_file.parent.mkdir(parents=True, exist_ok=True)
    still_file.write_bytes(b"png")
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="assets/stills/s00_a01.png",
        )
    ]
    audio_file = project.path("assets/audio_slices/s00.wav")
    _write_hot_wav(audio_file, duration_s=0.5, amplitude=0.3)

    manifest = Manifest(
        title="Runner Telemetry E2E",
        duration=4.0,
        fps=24,
        character=Character(name="Lead"),
        characters={"lead": Character(name="Lead")},
        visual_bible=VisualBible(style="cinematic"),
        shots=[shot],
    )
    project.config.video.width = 1920
    project.config.video.height = 1080
    project.config.video.draft_width = 960
    project.config.video.draft_height = 544

    class _CaptureComfy:
        def __init__(self) -> None:
            self.graphs: list[dict[str, Any]] = []

        def upload(self, path: Path) -> str:
            return path.name

        def run(self, graph: dict[str, Any], _o: Any, dst: Path, **_k: Any) -> Path:
            self.graphs.append(graph)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"mp4-stub")
            return dst

    # Case 1: requires_latent_size=True WITH latent_width/height & emit_native_latent=True
    tpl_native = WorkflowTemplate(
        name="native_lat",
        graph={"1": {"inputs": {}}},
        bindings=WorkflowBindings(
            workflow="native_lat.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="p")],
                "seed": [Binding(node="1", field="seed")],
                "image": [Binding(node="1", field="img")],
                "audio": [Binding(node="1", field="aud")],
                "latent_width": [Binding(node="1", field="lw")],
                "latent_height": [Binding(node="1", field="lh")],
                "width": [Binding(node="1", field="w")],
                "height": [Binding(node="1", field="h")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
    )
    prof_native = ResolvedProfile(
        profile_id="native_lat",
        template=tpl_native,
        metadata=ProfileMetadata(
            id="native_lat",
            capabilities=ProfileCapabilities(
                modality="video", inputs={"single_still", "audio_stem"}, requires_latent_size=True
            ),
            resolution=ResolutionSpec(size_multiple=32),
            extensions={"emit_native_latent": True},
        ),
    )
    # M2: size_multiple=32 -> latent dims are multiples of lcm(16, 32)=32
    comfy = _CaptureComfy()
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"lipsync": tpl_native},
        RunBudget(5),
        draft=True,
    )
    exp32 = runner._video_expected_size(prof_native)
    assert exp32 is not None and exp32[0] % 32 == 0 and exp32[1] % 32 == 0
    a1 = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p")
    dst1 = project.path("assets/videos/s00_a01.mp4")
    runner._generate_video(shot, a1, dst1, [], profile=prof_native)
    assert (a1.native_width, a1.native_height) == exp32
    assert comfy.graphs[-1]["1"]["inputs"]["w"] == exp32[0]
    assert comfy.graphs[-1]["1"]["inputs"]["h"] == exp32[1]

    # Composed _evaluate_prepared_attempt populates output_width/height & is_upscaled=False
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(
            width=exp32[0], height=exp32[1], fps=24.0, duration=2.0, has_audio=False
        ),
    )
    from mvdirector.generation.runner import _PreparedAttempt
    from mvdirector.models import AssetKind, QCReport
    from mvdirector.retry import AttemptPlan

    class _PassVideoGate:
        def evaluate(self, *_a: Any, **_k: Any) -> QCReport:
            return QCReport(passed=True, score=0.9)

    dummy_plan = AttemptPlan(number=1, strategy=RetryStrategy.INITIAL, seed=1)
    runner._gates = QualityGates(image=None, video=_PassVideoGate(), face_analyzer=None)  # type: ignore[arg-type]
    runner._evaluate_prepared_attempt(
        _PreparedAttempt(
            shot=shot,
            kind=AssetKind.VIDEO,
            plan=dummy_plan,
            attempt=a1,
            destination=dst1,
            prev_attempt=None,
            has_explicit_instruction=False,
            profile=prof_native,
        )
    )
    assert (a1.output_width, a1.output_height) == exp32
    assert a1.is_upscaled is False

    # Case 2 (H2): requires_latent_size=True WITHOUT latent_width/height bindings (bundled shape)
    tpl_wh_only = WorkflowTemplate(
        name="wh_only",
        graph={"1": {"inputs": {}}},
        bindings=WorkflowBindings(
            workflow="wh_only.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="p")],
                "seed": [Binding(node="1", field="seed")],
                "image": [Binding(node="1", field="img")],
                "audio": [Binding(node="1", field="aud")],
                "width": [Binding(node="1", field="w")],
                "height": [Binding(node="1", field="h")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
    )
    prof_wh_only = ResolvedProfile(
        profile_id="wh_only",
        template=tpl_wh_only,
        metadata=ProfileMetadata(
            id="wh_only",
            capabilities=ProfileCapabilities(
                modality="video", inputs={"single_still", "audio_stem"}, requires_latent_size=True
            ),
            extensions={"emit_native_latent": False},
        ),
    )
    a2 = Attempt(number=2, strategy=RetryStrategy.INITIAL, seed=2, prompt="p")
    dst2 = project.path("assets/videos/s00_a02.mp4")
    runner._generate_video(shot, a2, dst2, [], profile=prof_wh_only)
    # Must record bound width/height (960x544), NOT false 832x480!
    assert (a2.native_width, a2.native_height) == (960, 544)
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=960, height=544, fps=24.0, duration=2.0, has_audio=False),
    )
    runner._evaluate_prepared_attempt(
        _PreparedAttempt(
            shot=shot,
            kind=AssetKind.VIDEO,
            plan=dummy_plan,
            attempt=a2,
            destination=dst2,
            prev_attempt=None,
            has_explicit_instruction=False,
            profile=prof_wh_only,
        )
    )
    assert (a2.output_width, a2.output_height) == (960, 544)
    assert a2.is_upscaled is False

    # Case 3 (H2): Fixed-resolution graph without width/height leaves native_w/h=None until probe
    tpl_fixed = WorkflowTemplate(
        name="fixed_res",
        graph={"1": {"inputs": {}}},
        bindings=WorkflowBindings(
            workflow="fixed_res.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="p")],
                "seed": [Binding(node="1", field="seed")],
                "image": [Binding(node="1", field="img")],
                "audio": [Binding(node="1", field="aud")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
    )
    runner_fixed = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        QualityGates(image=None, video=_PassVideoGate(), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"lipsync": tpl_fixed},
        RunBudget(5),
        draft=True,
    )
    a3 = Attempt(number=3, strategy=RetryStrategy.INITIAL, seed=3, prompt="p")
    dst3 = project.path("assets/videos/s00_a03.mp4")
    runner_fixed._generate_video(shot, a3, dst3, [])
    assert a3.native_width is None and a3.native_height is None
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(
            width=1920, height=1080, fps=24.0, duration=2.0, has_audio=False
        ),
    )
    runner_fixed._evaluate_prepared_attempt(
        _PreparedAttempt(
            shot=shot,
            kind=AssetKind.VIDEO,
            plan=dummy_plan,
            attempt=a3,
            destination=dst3,
            prev_attempt=None,
            has_explicit_instruction=False,
        )
    )
    assert (a3.native_width, a3.native_height) == (1920, 1080)
    assert (a3.output_width, a3.output_height) == (1920, 1080)
    assert a3.is_upscaled is False

    # M2: String "false" in extensions must not be treated as truthy bool True
    prof_str_false = ResolvedProfile(
        profile_id="str_false",
        template=tpl_native,
        metadata=ProfileMetadata(
            id="str_false",
            capabilities=ProfileCapabilities(
                modality="video", inputs={"single_still", "audio_stem"}, requires_latent_size=True
            ),
            extensions={"emit_native_latent": "false"},
        ),
    )
    assert runner._profile_emits_native_latent(prof_str_false) is False


def test_assemble_real_ffmpeg_true_peak_guard_end_to_end(project: Any) -> None:
    """M3: Composed assemble() with real FFmpeg produces final .mp4 with ebur128 <= -1.0 dBTP."""
    # Replace mix.wav with a hot 2s stereo master so AAC 320k overshoots -1.0 dBTP unless guarded
    _write_hot_wav(project.path("inputs/mix.wav"), duration_s=2.0, amplitude=0.995)
    # Create a real 2s silent H.264 clip
    clip_path = project.path("assets/videos/s00_01.mp4")
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    media.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x334455:s=320x180:r=24:d=2.2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(clip_path),
        ]
    )
    s0 = _make_shot("s00", index=0, video_path="assets/videos/s00_01.mp4")
    manifest = Manifest(
        title="Real E2E Assemble TruePeak",
        duration=2.0,
        fps=24,
        character=Character(name="Lead"),
        characters={"lead": Character(name="Lead")},
        visual_bible=VisualBible(style="cinematic"),
        shots=[s0],
    )
    project.config.video.width = 320
    project.config.video.height = 180
    project.config.video.color_drift_correction = False
    project.config.video.audio_true_peak_guard = True

    out_mp4 = project.path("final_guarded.mp4")
    assemble_mod.assemble(project, manifest, out_mp4, force=True)
    assert out_mp4.is_file()
    tp_final = assemble_mod._measure_true_peak_dbtp(out_mp4)
    assert tp_final is not None and tp_final <= -1.0

    # Quiet WAV (-12 dB) & silent WAV (-inf dBFS) return pass0 with 0 trims
    quiet_wav = _write_hot_wav(project.path("quiet.wav"), duration_s=0.5, amplitude=0.2)
    silent_wav = _write_hot_wav(project.path("silent.wav"), duration_s=0.5, amplitude=0.0)
    assert (
        assemble_mod._encode_guarded_aac(quiet_wav, project.path("w_q")).name == "mix_aac_pass0.m4a"
    )
    assert (
        assemble_mod._encode_guarded_aac(silent_wav, project.path("w_s")).name
        == "mix_aac_pass0.m4a"
    )
