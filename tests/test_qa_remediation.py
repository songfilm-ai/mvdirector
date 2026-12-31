# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for all whitebox QA report remediation items (WB-05..WB-15 & Tier 2)."""

from __future__ import annotations

import threading
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector import api, media
from mvdirector.audio import analysis as audio_mod
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import ProfileCapabilities, ProfileMetadata
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.errors import ComfyJobError, ComfyTimeoutError
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    DefectTag,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    ReviewDecision,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts
from mvdirector.project import Project
from mvdirector.qc.common import vision_checks
from mvdirector.qc.faces import Face
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.lipsync import SyncMeasurement
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict, format_scoring_calibration
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy
from tests.conftest import FakeComfy, needs_ffmpeg


class _RecordingLLM:
    def __init__(self, verdict: VisionVerdict) -> None:
        self.verdict = verdict
        self.systems: list[str] = []
        self.user_texts: list[str] = []

    def complete_json(self, *, system: str, content: list[Any], schema: Any) -> Any:
        self.systems.append(system)
        self.user_texts.append("\n".join(b["text"] for b in content if b.get("type") == "text"))
        return self.verdict


def _make_manifest() -> Manifest:
    c1 = Character(
        name="Agnes",
        appearance="Warm expressive singer",
        wardrobe=[
            WardrobeState(id="base", description="Wool coat and dark boots"),
            WardrobeState(id="hat_off", description="Wool coat, bareheaded without hat"),
        ],
    )
    c2 = Character(
        name="Tomas",
        appearance="Bearded acoustic guitarist",
        wardrobe=[WardrobeState(id="base", description="Denim jacket and flannel shirt")],
    )
    return Manifest(
        title="QA Test",
        duration=12.0,
        fps=24,
        visual_bible=VisualBible(
            concept="Intimate dusk duet",
            style="35mm film",
            palette="warm amber and slate",
            lighting="soft practicals",
            negative_prompt="watermark, text",
        ),
        character=c1,
        characters={"agnes": c1, "tomas": c2},
        shots=[
            Shot(
                id="s001",
                index=0,
                start=0.0,
                end=3.0,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM_CLOSE,
                character="agnes",
                characters=["agnes"],
                singers=["agnes"],
                wardrobe="hat_off",
                setting="Cafe",
                still_prompt="Medium close-up of Agnes singing bareheaded in a quiet cafe.",
                motion_prompt="Agnes sings gently. Steady camera.",
                num_frames=81,
                audio_slice=AudioSlice(
                    path="inputs/vocals.wav", start=0.0, end=3.0, head_handle=0.0
                ),
            ),
            Shot(
                id="s002",
                index=1,
                start=3.0,
                end=6.0,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM_CLOSE,
                character="agnes",
                characters=["agnes", "tomas"],
                singers=["agnes", "tomas"],
                wardrobe="base",
                setting="Cafe",
                still_prompt="Medium close-up two-shot of Agnes and Tomas singing together.",
                motion_prompt="Both sing in harmony. Steady camera.",
                num_frames=81,
                audio_slice=AudioSlice(
                    path="inputs/vocals.wav", start=3.0, end=6.0, head_handle=0.0
                ),
            ),
        ],
    )


def test_wb14_vision_scoring_calibration_and_non_empty_hard_fail_detail() -> None:
    manifest = _make_manifest()
    shot = manifest.shots[0]
    verdict = VisionVerdict(
        spec_match=0.72,
        artifact_free=0.74,
        character_match=0.88,
        issues=[],
        fix="",
    )
    llm = _RecordingLLM(verdict)
    judge = VisionJudge(llm)  # type: ignore[arg-type]

    results = vision_checks(
        judge,
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        shot,
        manifest,
        AssetKind.STILL,
        hard_min=0.75,
        character_hard_min=0.70,
        spec_hard_min=0.75,
    )
    assert llm.systems
    assert "Active pass/fail cutoffs" not in llm.systems[-1]
    assert llm.user_texts
    assert "0.75" in llm.user_texts[-1]
    assert "Active pass/fail cutoffs" in llm.user_texts[-1]

    by_name = {c.name: c for c in results}
    assert by_name["vision_spec"].status is CheckStatus.FAILED
    assert "below threshold 0.75" in by_name["vision_spec"].detail
    assert by_name["vision_artifacts"].status is CheckStatus.FAILED
    assert "below threshold 0.75" in by_name["vision_artifacts"].detail
    assert by_name["vision_character"].status is CheckStatus.PASSED
    assert "0.70" in format_scoring_calibration()


def test_wb05_autogrow_compaction_drops_middle_loader_contiguously() -> None:
    graph = {
        "470": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
        "471": {"class_type": "LoadImage", "inputs": {"image": "b.png"}},
        "473": {"class_type": "LoadImage", "inputs": {"image": "c.png"}},
        "459:474": {
            "class_type": "TextEncodeMultiImage",
            "inputs": {
                "prompt": "p",
                "images.image_1": ["470", 0],
                "images.image_2": ["471", 0],
                "images.image_3": ["473", 0],
            },
        },
        "461": {"class_type": "SaveImage", "inputs": {"images": ["459:474", 0]}},
    }
    bindings = WorkflowBindings(
        workflow="still.api.json",
        inputs={
            "reference_image": [Binding(node="470", field="image")],
            "reference_image_2": [Binding(node="471", field="image")],
            "set_image": [Binding(node="473", field="image")],
        },
        required=["reference_image"],
        output=OutputSpec(node="461", extensions=[".png"]),
    )
    tpl = WorkflowTemplate("still", bindings, graph)

    # Solo shot with set_image only -> 471 dropped and images.image_3 compacted to images.image_2.
    rendered = tpl.render({"reference_image": "singer.png", "set_image": "cafe.png"})
    assert "471" not in rendered
    enc_inputs = rendered["459:474"]["inputs"]
    assert enc_inputs["images.image_1"] == ["470", 0]
    assert enc_inputs["images.image_2"] == ["473", 0]
    assert "images.image_3" not in enc_inputs


def test_wb05_video_attempt1_character_fail_restarts_still_with_director_note(
    project: Project, sample_png: bytes, sample_mp4: bytes
) -> None:
    manifest = _make_manifest()
    shot = manifest.shots[0]
    shot.type = ShotType.PERFORMANCE
    shot.still.attempts_allowed = 2
    shot.video.attempts_allowed = 2
    still_rel = "assets/stills/s001_a01.png"
    project.path(still_rel).parent.mkdir(parents=True, exist_ok=True)
    project.path(still_rel).write_bytes(sample_png)
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="initial still",
            path=still_rel,
            qc=QCReport(passed=True, score=0.9),
        )
    ]
    # Provide a locked character reference so the regenerated still can render.
    ref_rel = "assets/references/agnes_front.png"
    project.path(ref_rel).parent.mkdir(parents=True, exist_ok=True)
    project.path(ref_rel).write_bytes(sample_png)
    from mvdirector.models import ReferenceSet

    manifest.characters["agnes"].references["hat_off"] = ReferenceSet(
        sheet=ref_rel, panels={"front": ref_rel, "face": ref_rel}
    )

    class _CharFailThenPassVideoGate:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            self.calls += 1
            if self.calls == 1:
                return QCReport(
                    passed=False,
                    score=0.4,
                    checks=[
                        CheckResult(
                            name="vision_character",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.35,
                            detail="Tomas is missing his beard",
                            fix_hint="Restore full short dark beard matching reference.",
                        )
                    ],
                )
            return QCReport(passed=True, score=0.92, checks=[])

    class _PassImageGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95, checks=[])

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(
            image=_PassImageGate(),  # type: ignore[arg-type]
            video=_CharFailThenPassVideoGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        load_templates(project, ["t2i", "still", "lipsync", "i2v"]),
        RunBudget(10),
    )
    runner.run([AssetKind.VIDEO], shot_ids=[shot.id])
    assert shot.still_restarts == 1
    assert shot.still.status is AssetStatus.PASSED
    assert len(shot.still.attempts) == 2  # regenerated still after video attempt 1 char fail
    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 2


def test_wb06_native_latent_sizing_duet_routing_and_masks(
    project: Project, sample_png: bytes
) -> None:
    assert ShotRunner._compute_native_latent_size(1280, 720) == (848, 480)
    assert ShotRunner._compute_native_latent_size(720, 1280) == (480, 848)
    lat_w, lat_h = ShotRunner._compute_native_latent_size(1024, 1024)
    assert lat_w == lat_h and lat_w % 16 == 0 and lat_w * lat_h <= 832 * 480 + 16 * 1024

    manifest = _make_manifest()
    duet_shot = manifest.shots[1]
    still_path = project.path("assets/stills/s002_still.png")
    still_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color=(40, 40, 40)).save(still_path)

    class _FakeFaces:
        def faces(self, frame: np.ndarray) -> list[Face]:
            return [
                Face(bbox=(30, 30, 110, 120), confidence=0.95, height_fraction=0.5),
                Face(bbox=(210, 30, 290, 120), confidence=0.94, height_fraction=0.5),
            ]

    solo_tpl = WorkflowTemplate(
        "lipsync",
        WorkflowBindings(
            workflow="rescue_lipsync.api.json",
            inputs={"audio": [Binding(node="1", field="audio")]},
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
        {"1": {"class_type": "N", "inputs": {"audio": "a.wav"}}},
    )
    duet_tpl = WorkflowTemplate(
        "lipsync_duet",
        WorkflowBindings(
            workflow="duet_lipsync.api.json",
            inputs={
                "audio": [Binding(node="1", field="audio")],
                "audio_2": [Binding(node="1", field="audio_2")],
                "mask_1": [Binding(node="1", field="mask_1")],
                "mask_2": [Binding(node="1", field="mask_2")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
        {
            "1": {
                "class_type": "N",
                "inputs": {"audio": "a.wav", "audio_2": "b.wav", "mask_1": "m1", "mask_2": "m2"},
            }
        },
    )
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, sleep=lambda _: None),
        QualityGates(image=None, video=None, face_analyzer=_FakeFaces()),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"lipsync": solo_tpl, "lipsync_duet": duet_tpl, "i2v": solo_tpl},
        RunBudget(5),
    )
    assert runner._video_template(manifest.shots[0]) is solo_tpl
    assert runner._video_template(duet_shot) is duet_tpl

    m1_path, m2_path = runner._generate_duet_speaker_masks(duet_shot, still_path)
    m1 = np.asarray(Image.open(m1_path).convert("L"))
    m2 = np.asarray(Image.open(m2_path).convert("L"))
    assert m1.shape == (180, 320) and m2.shape == (180, 320)
    # Split midpoint between face centers 70 and 250 is x=160; masks are disjoint and cover frame.
    assert int(m1[90, 70]) == 255 and int(m2[90, 70]) == 0
    assert int(m1[90, 250]) == 0 and int(m2[90, 250]) == 255
    assert np.all((m1 > 0) ^ (m2 > 0))


def test_wb13_headwear_negative_and_sheet_prompts(project: Project) -> None:
    manifest = _make_manifest()
    shot = manifest.shots[0]  # wardrobe="hat_off", still_prompt mentions bareheaded
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, sleep=lambda _: None),
        QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {},
        RunBudget(1),
    )
    neg = runner._still_negative_prompt(shot)
    assert "hat" in neg and "headwear" in neg
    assert "headwear" in prompts.SHEET_NEGATIVE.lower()


def test_wb15_severe_syncnet_promotes_to_hard_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "slice.wav"
    t = np.linspace(0.0, 3.0, 48000, endpoint=False)
    tone = (12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    with wave.open(str(audio_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(tone.tobytes())

    monkeypatch.setattr(
        media,
        "probe",
        lambda p: media.MediaInfo(width=1280, height=720, fps=24.0, duration=3.0, has_audio=True),
    )
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(72)]
    monkeypatch.setattr(media, "extract_frames", lambda p, width: frames)

    class _SevereSyncNet:
        def score(self, *args: Any, **kwargs: Any) -> SyncMeasurement:
            return SyncMeasurement(
                correlation=0.18, lag_frames=3, face_presence=1.0, confidence=0.45, eval_fps=24.0
            )

    cfg = ProjectConfig()
    cfg.qc.lipsync_backend = "stable_syncnet"
    cfg.qc.video.lipsync_blocking = False
    cfg.qc.video.lipsync_min = 0.45
    cfg.qc.video.lipsync_severe_hard_min = 0.35

    gate = VideoQC(cfg.qc, cfg.video, None, None, None, lipsync_scorer=_SevereSyncNet())  # type: ignore[arg-type]
    manifest = _make_manifest()
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"mp4")
    report = gate.evaluate(vid, manifest.shots[0], manifest, audio_path, None)
    ls = next(c for c in report.checks if c.name == "lipsync")
    assert ls.status is CheckStatus.FAILED and ls.hard is True
    assert report.has_hard_failure is True


def test_wb08_sanitize_retry_params_clamps_distilled_steps() -> None:
    it_tpl = WorkflowTemplate(
        "lipsync",
        WorkflowBindings(
            workflow="rescue_lipsync.api.json",
            inputs={
                "steps": [Binding(node="1", field="steps")],
                "audio_scale": [Binding(node="1", field="audio_scale")],
            },
            defaults={"steps": 6, "audio_scale": 1.0},
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
        {"1": {"class_type": "N", "inputs": {"steps": 6, "audio_scale": 1.0}}},
    )
    attempt = Attempt(
        number=3,
        strategy=RetryStrategy.ADJUST_PARAMS,
        seed=42,
        prompt="p",
        params={"steps": 40},
    )
    sanitized = ShotRunner._sanitize_retry_params(it_tpl, attempt)
    assert sanitized["steps"] == 9  # capped from 40 for a 6-step distilled workflow
    assert sanitized["audio_scale"] == 1.15


def test_wb10a_detect_vocal_windows_catches_whisper_verse_before_belted_chorus() -> None:
    sr = audio_mod.ANALYSIS_SR
    duration = 16.0
    n = int(sr * duration)
    samples = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    # Quiet whispered verse (-35 dBFS) at [1.0, 5.0] and belted chorus (-1 dBFS) at [10.0, 14.0]
    whisper_amp = 10.0 ** (-35.0 / 20.0)
    belt_amp = 10.0 ** (-1.0 / 20.0)
    w_mask = (t >= 1.0) & (t <= 5.0)
    b_mask = (t >= 10.0) & (t <= 14.0)
    samples[w_mask] = whisper_amp * np.sin(2.0 * np.pi * 220.0 * t[w_mask])
    samples[b_mask] = belt_amp * np.sin(2.0 * np.pi * 440.0 * t[b_mask])

    rms, times = audio_mod.rms_envelope(samples, sr)
    windows = audio_mod.detect_vocal_windows(rms, times)
    assert len(windows) >= 2
    assert any(w.start <= 1.3 and w.end >= 4.7 for w in windows), f"Missed whisper verse: {windows}"
    assert any(w.start <= 10.3 and w.end >= 13.7 for w in windows), f"Missed belt chorus: {windows}"


def test_tier2_framing_readability_and_jump_cut_repair() -> None:
    shots = [
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=1.2,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Alley",
            intensity=0.8,
            still_prompt="Wide shot of a wet neon alley.",
            motion_prompt="Slow drift.",
            num_frames=33,
            audio_slice=AudioSlice(path="inputs/vocals.wav", start=0.0, end=1.2, head_handle=0.0),
        ),
        Shot(
            id="s002",
            index=1,
            start=1.2,
            end=3.6,
            type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            character="agnes",
            characters=["agnes"],
            singers=["agnes"],
            setting="Alley",
            camera_angle="eye-level",
            camera_side="center",
            intensity=0.75,
            still_prompt="Medium close-up of Agnes in the alley.",
            motion_prompt="Sings to camera.",
            num_frames=65,
            audio_slice=AudioSlice(path="inputs/vocals.wav", start=1.2, end=3.6, head_handle=0.0),
        ),
        Shot(
            id="s003",
            index=2,
            start=3.6,
            end=6.0,
            type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            character="agnes",
            characters=["agnes"],
            singers=["agnes"],
            setting="Alley",
            camera_angle="eye-level",
            camera_side="center",
            intensity=0.85,
            still_prompt="Medium close-up of Agnes singing.",
            motion_prompt="Sings intensely.",
            num_frames=65,
            audio_slice=AudioSlice(path="inputs/vocals.wav", start=3.6, end=6.0, head_handle=0.0),
        ),
    ]
    planner._enforce_framing_readability_and_cuts(shots, Framing.MEDIUM_CLOSE)
    # 1.2s wide shot was tightened away from WIDE.
    assert shots[0].framing is not Framing.WIDE
    # Consecutive same-framing lipsync jump cut in the same setting was stepped.
    assert shots[1].framing is not shots[2].framing


def test_wb05_character_fail_restart_skips_when_still_template_unloaded(
    project: Project, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Video-only runs omit the still template; a character fail must retry video, not KeyError."""
    manifest = _make_manifest()
    shot = manifest.shots[0]
    shot.type = ShotType.PERFORMANCE
    shot.still.attempts_allowed = 2
    shot.video.attempts_allowed = 2
    still_rel = "assets/stills/s001_a01.png"
    project.path(still_rel).parent.mkdir(parents=True, exist_ok=True)
    project.path(still_rel).write_bytes(sample_png)
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="initial still",
            path=still_rel,
            qc=QCReport(passed=True, score=0.9),
        )
    ]

    class _CharFailThenPass:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            self.calls += 1
            if self.calls == 1:
                return QCReport(
                    passed=False,
                    score=0.4,
                    checks=[
                        CheckResult(
                            name="vision_character",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.35,
                            detail="wrong jacket",
                        )
                    ],
                )
            return QCReport(passed=True, score=0.92, checks=[])

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    video_only_templates = load_templates(project, ["lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=None, video=_CharFailThenPass(), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        video_only_templates,
        RunBudget(5),
    )
    runner.run([AssetKind.VIDEO], shot_ids=[shot.id])
    assert shot.still_restarts == 0
    assert len(shot.still.attempts) == 1
    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 2


def test_wb15_opening_lipsync_shot_still_routes_to_rescue_when_hero_video_has_no_audio(
    project: Project,
) -> None:
    """An opening lip-sync shot must not bypass lipsync_rescue when hero_video is i2v-only."""
    project.config.qc.lipsync_backend = "stable_syncnet"
    project.config.qc.video.lipsync_severe_hard_min = 0.35
    manifest = _make_manifest()
    shot = manifest.shots[0]  # start=0.0 -> opening/hero shot
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="assets/videos/s001_a01.mp4",
            qc=QCReport(
                passed=False,
                score=0.2,
                checks=[
                    CheckResult(
                        name="lipsync",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.18,
                        metrics={"correlation": 0.18},
                    )
                ],
            ),
        )
    ]

    primary_tpl = WorkflowTemplate(
        "lipsync",
        WorkflowBindings(
            workflow="lipsync.api.json",
            inputs={"audio": [Binding(node="1", field="audio")]},
            output=OutputSpec(node="1", extensions=[".mp4"]),
            # A distilled primary that cannot use NAG is what makes the rescue slot eligible.
            profile=ProfileMetadata(
                capabilities=ProfileCapabilities(
                    modality="video", inputs={"audio_stem"}, supports_nag=False
                )
            ),
        ),
        {"1": {"class_type": "N", "inputs": {"audio": "a.wav"}}},
    )
    rescue_tpl = WorkflowTemplate(
        "lipsync_rescue",
        WorkflowBindings(
            workflow="rescue_lipsync.api.json",
            inputs={"audio": [Binding(node="1", field="audio")]},
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
        {"1": {"class_type": "N", "inputs": {"audio": "a.wav"}}},
    )
    hero_i2v_tpl = WorkflowTemplate(
        "hero_video",
        WorkflowBindings(
            workflow="hero_i2v.api.json",
            inputs={"image": [Binding(node="1", field="image")]},
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
        {"1": {"class_type": "N", "inputs": {"image": "still.png"}}},
    )
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, sleep=lambda _: None),
        QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {
            "lipsync": primary_tpl,
            "lipsync_rescue": rescue_tpl,
            "hero_video": hero_i2v_tpl,
            "i2v": hero_i2v_tpl,
        },
        RunBudget(5),
    )
    assert runner._video_template(shot) is rescue_tpl


def test_wb06_solo_shot_on_unified_duet_template_does_not_force_two_speakers(
    project: Project, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Optional audio_2/mask_1/mask_2 bindings must stay unset on solo lip-sync shots."""
    manifest = _make_manifest()
    solo_shot = manifest.shots[0]
    solo_shot.video.attempts_allowed = 2
    still_rel = "assets/stills/s001_a01.png"
    still_path = project.path(still_rel)
    still_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color=(40, 40, 40)).save(still_path)
    solo_shot.still.status = AssetStatus.PASSED
    solo_shot.still.selected_attempt = 1
    solo_shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=still_rel,
            qc=QCReport(passed=True, score=0.95),
        )
    ]

    unified_tpl = WorkflowTemplate(
        "lipsync",
        WorkflowBindings(
            workflow="unified_lipsync.api.json",
            inputs={
                "image": [Binding(node="1", field="image")],
                "num_frames": [Binding(node="2", field="length")],
                "audio": [Binding(node="3", field="audio")],
                "audio_2": [Binding(node="4", field="audio")],
                "mask_1": [Binding(node="5", field="image")],
                "mask_2": [Binding(node="6", field="image")],
                "speaker_mode": [Binding(node="9", field="mode")],
            },
            required=["image", "audio"],
            output=OutputSpec(node="9", extensions=[".mp4"]),
        ),
        {
            "1": {"class_type": "LoadImage", "inputs": {"image": "s.png"}},
            "2": {"class_type": "Sampler", "inputs": {"length": 81}},
            "3": {"class_type": "LoadAudio", "inputs": {"audio": "a.wav"}},
            "4": {"class_type": "LoadAudio", "inputs": {"audio": "b.wav"}},
            "5": {"class_type": "LoadImage", "inputs": {"image": "m1.png"}},
            "6": {"class_type": "LoadImage", "inputs": {"image": "m2.png"}},
            "9": {
                "class_type": "SaveVideo",
                "inputs": {
                    "image": ["1", 0],
                    "latent": ["2", 0],
                    "audio": ["3", 0],
                    "audio_2": ["4", 0],
                    "mask_1": ["5", 0],
                    "mask_2": ["6", 0],
                    "mode": "single_speaker",
                },
            },
        },
    )

    class _PassGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95)

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=_PassGate(), video=_PassGate(), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"lipsync": unified_tpl, "i2v": unified_tpl},
        RunBudget(5),
    )
    runner.run([AssetKind.VIDEO], shot_ids=[solo_shot.id])
    queued = fake.queued[-1]
    assert "4" not in queued and "5" not in queued and "6" not in queued
    assert queued["9"]["inputs"]["mode"] == "single_speaker"

    # On a duet shot, the same unified template attaches audio_2, mask_1, mask_2, and two_speakers.
    duet_shot = manifest.shots[1]
    duet_shot.video.attempts_allowed = 2
    duet_still_rel = "assets/stills/s002_a01.png"
    Image.new("RGB", (320, 180), color=(40, 40, 40)).save(project.path(duet_still_rel))
    duet_shot.still.status = AssetStatus.PASSED
    duet_shot.still.selected_attempt = 1
    duet_shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=duet_still_rel,
            qc=QCReport(passed=True, score=0.95),
        )
    ]
    runner.run([AssetKind.VIDEO], shot_ids=[duet_shot.id])
    duet_queued = fake.queued[-1]
    assert "4" in duet_queued and "5" in duet_queued and "6" in duet_queued
    assert duet_queued["9"]["inputs"]["mode"] == "two_speakers"


def test_tier2_short_lipsync_never_steps_back_to_wide() -> None:
    """Even when lipsync_widest is WIDE, a <1.5s lip-sync shot must stay tighter than WIDE."""
    shots = [
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=1.2,
            type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM,
            character="agnes",
            characters=["agnes"],
            singers=["agnes"],
            setting="Alley",
            camera_angle="eye-level",
            camera_side="center",
            intensity=0.3,
            still_prompt="Medium shot of Agnes.",
            motion_prompt="Sings.",
            num_frames=33,
            audio_slice=AudioSlice(path="inputs/vocals.wav", start=0.0, end=1.2, head_handle=0.0),
        ),
        Shot(
            id="s002",
            index=1,
            start=1.2,
            end=2.4,
            type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM,
            character="agnes",
            characters=["agnes"],
            singers=["agnes"],
            setting="Alley",
            camera_angle="eye-level",
            camera_side="center",
            intensity=0.3,
            still_prompt="Medium shot of Agnes.",
            motion_prompt="Sings.",
            num_frames=33,
            audio_slice=AudioSlice(path="inputs/vocals.wav", start=1.2, end=2.4, head_handle=0.0),
        ),
    ]
    planner._enforce_framing_readability_and_cuts(shots, Framing.WIDE)
    assert shots[1].framing is Framing.MEDIUM_CLOSE


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_still_restart_restores_prior_passing_still_on_same_error_and_exhaustion(
    project: Project,
    analysis: Any,
    sample_png: bytes,
    sample_mp4: bytes,
    max_concurrency: int,
) -> None:
    """Failed/exhausted still restarts restore the prior passing still so video proceeds."""
    project.config.retry.max_still_restarts = 1
    project.config.retry.restart_still_on_character_fail = True
    manifest = planner.build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot_a, shot_b = manifest.shots[0], manifest.shots[1]
    for shot in (shot_a, shot_b):
        shot.type = ShotType.BROLL
        shot.character = None
        shot.characters = []
        still_path = project.asset_path(shot, AssetKind.STILL, 1)
        still_path.parent.mkdir(parents=True, exist_ok=True)
        still_path.write_bytes(sample_png)
        shot.still.status = AssetStatus.PASSED
        shot.still.selected_attempt = 1
        shot.still.attempts = [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.still_prompt,
                path=project.rel(still_path),
                qc=QCReport(passed=True, score=0.9),
            )
        ]

    # shot_a's still restart hits a deterministic HTTP 400 twice (_same_error_twice);
    # shot_b's still restart exhausts its transient infra retries (429 / timeout).
    class _FailingStillRestartComfy:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.video_calls: dict[str, int] = {}

        def ping(self) -> dict[str, Any]:
            return {"system": {"comfyui_version": "test"}, "devices": []}

        def free_memory(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            shot_id = destination.name.split("_")[0]
            if ".mp4" not in output.extensions:
                if shot_id == shot_a.id:
                    raise ComfyJobError("HTTP 400 invalid request payload")
                raise ComfyTimeoutError(60.0, "HTTP 429 rate limited")
            with self._lock:
                self.video_calls[shot_id] = self.video_calls.get(shot_id, 0) + 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sample_mp4)
            return destination

    class _CharFailFirstVideoGate:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._seen: set[str] = set()

        def evaluate(self, path: Path, shot: Shot, *args: Any, **kwargs: Any) -> QCReport:
            with self._lock:
                first = shot.id not in self._seen
                self._seen.add(shot.id)
            if first:
                return QCReport(
                    passed=False,
                    score=0.35,
                    checks=[
                        CheckResult(
                            name="vision_character",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.35,
                            detail="Character likeness mismatch",
                        )
                    ],
                )
            return QCReport(passed=True, score=0.92, checks=[])

    class _PassImageGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95, checks=[])

    runner = ShotRunner(
        project,
        manifest,
        _FailingStillRestartComfy(),  # type: ignore[arg-type]
        QualityGates(
            image=_PassImageGate(),  # type: ignore[arg-type]
            video=_CharFailFirstVideoGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        load_templates(project, ["t2i", "still", "lipsync", "i2v"]),
        RunBudget(30),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=[shot_a.id, shot_b.id])

    for shot in (shot_a, shot_b):
        assert shot.still_restarts == 1
        assert shot.still.status is AssetStatus.PASSED
        assert shot.still.selected_attempt == 1
        assert shot.video.status is AssetStatus.PASSED
        assert len(shot.video.attempts) == 2


@needs_ffmpeg
def test_video_only_generate_recovers_shots_wedged_in_pending_still_restart(
    project: Project, analysis: Any, sample_png: bytes, sample_mp4: bytes, monkeypatch: Any
) -> None:
    """Video-only api.generate recovers interrupted still restarts without restoring rejects."""
    manifest = planner.build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    s_same_err, s_transient, s_rejected = manifest.shots[0], manifest.shots[1], manifest.shots[2]

    for shot in (s_same_err, s_transient, s_rejected):
        shot.type = ShotType.BROLL
        shot.character = None
        shot.characters = []
        still_path = project.asset_path(shot, AssetKind.STILL, 1)
        still_path.parent.mkdir(parents=True, exist_ok=True)
        still_path.write_bytes(sample_png)
        shot.still.status = AssetStatus.PASSED
        shot.still.selected_attempt = 1
        shot.still.attempts = [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.still_prompt,
                path=project.rel(still_path),
                qc=QCReport(passed=True, score=0.91),
            )
        ]

    # s_same_err was wedged after HTTP 400 twice on restart; s_transient after a 429 abort.
    s_same_err.still_restarts = 1
    s_same_err.still.reset(4, "Video attempt 1 failed vision_character")
    s_same_err.still.attempts.extend(
        [
            Attempt(
                number=2,
                strategy=RetryStrategy.INITIAL,
                seed=2,
                prompt="p",
                error="HTTP 400 invalid input",
            ),
            Attempt(
                number=3,
                strategy=RetryStrategy.NEW_SEED,
                seed=3,
                prompt="p",
                error="HTTP 400 invalid input",
            ),
        ]
    )
    s_same_err.video.reset(4, supersede=True)

    s_transient.still_restarts = 1
    s_transient.still.reset(4, "Video attempt 1 failed vision_character")
    s_transient.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.INITIAL,
            seed=2,
            prompt="p",
            error="HTTP 429 rate limited",
        )
    )
    s_transient.video.reset(4, supersede=True)

    # Reviewer explicitly rejected s_rejected's still -> must NEVER auto-restore attempt 1.
    review_policy.reject(
        manifest, s_rejected.id, "wrong composition", AssetKind.STILL, project.config
    )
    assert s_rejected.review.decision is ReviewDecision.REJECTED
    assert s_rejected.still.superseded_through == 1

    project.save_manifest(manifest)
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)

    class _Provider:
        @contextmanager
        def lease(self, proj: Any) -> Any:
            yield ComfyClient(proj.config.comfy, transport=fake.transport(), sleep=lambda _: None)

    class _PassGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.94, checks=[])

    monkeypatch.setattr(
        api,
        "build_quality_gates",
        lambda _cfg, _llm: QualityGates(
            image=_PassGate(),  # type: ignore[arg-type]
            video=_PassGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
    )

    res = api.generate(
        project.root,
        [AssetKind.VIDEO],
        shots=[s_same_err.id, s_transient.id, s_rejected.id],
        skip_preflight=True,
        comfy_provider=_Provider(),
    )
    for sid in (s_same_err.id, s_transient.id):
        healed = res.manifest.shot(sid)
        assert healed.still.status is AssetStatus.PASSED
        assert healed.still.selected_attempt == 1
        assert healed.video.status is AssetStatus.PASSED

    untouched = res.manifest.shot(s_rejected.id)
    assert untouched.still.status is AssetStatus.PENDING
    assert untouched.still.selected_attempt is None
    assert untouched.video.status is AssetStatus.PENDING


@pytest.mark.parametrize(
    ("failed_check", "detail", "fix_hint", "defect_tags", "expected_category"),
    [
        (
            "vision_spec",
            "Camera stayed at eye-level instead of the requested bird's-eye top-down angle.",
            "Lower angle is wrong; render true overhead zenith view.",
            [DefectTag.CAMERA_ANGLE],
            "extreme_camera_angle",
        ),
        (
            "vision_artifacts",
            "Random garbled text and smeared watermark letters printed on wall sign.",
            "Remove unwanted text from background wall.",
            [DefectTag.TEXT_ARTIFACT],
            "unwanted_micro_text",
        ),
        (
            "vision_spec",
            "Subject has back turned facing away from doorway instead of entering toward camera.",
            "Flip subject facing direction toward the doorway.",
            [DefectTag.SPATIAL_ORIENTATION],
            "spatial_orientation",
        ),
        (
            "vision_artifacts",
            "Oversized pocket timepiece floating at gigantic implausible prop scale near corner.",
            "Scale focal prop down to natural handheld size.",
            [DefectTag.PROP_GEOMETRY_SCALE],
            "fine_prop_geometry_scale",
        ),
        (
            "vision_artifacts",
            "Mirror reflection pose mismatches foreground arm position.",
            "Align reflection pose with foreground subject.",
            [DefectTag.OPTICAL_REFLECTION],
            "optical_reflection",
        ),
        (
            "vision_spec",
            "Shows 4 people instead of exact two characters; extra background clone present.",
            "Keep cast parity strictly to the 2 characters.",
            [DefectTag.SUBJECT_COUNT],
            "multi_constraint_count",
        ),
    ],
)
def test_classify_model_limit_failure_covers_all_categories_and_skips_transient(
    failed_check: str,
    detail: str,
    fix_hint: str,
    defect_tags: list[DefectTag],
    expected_category: str,
) -> None:
    from mvdirector.retry import classify_model_limit_failure

    report = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name=failed_check,
                status=CheckStatus.FAILED,
                score=0.35,
                hard=True,
                detail=detail,
                fix_hint=fix_hint,
                defect_tags=defect_tags,
            )
        ],
    )
    assert classify_model_limit_failure(report) == expected_category

    # Non-structural / non-vision failures (e.g. blur, face_framing, transient errors) do NOT
    # trigger model-limit classification.
    blur_report = QCReport(
        passed=False,
        score=0.40,
        checks=[
            CheckResult(
                name="blur",
                status=CheckStatus.FAILED,
                score=0.20,
                hard=True,
                detail="Image too blurry.",
            )
        ],
    )
    assert classify_model_limit_failure(blur_report) is None
    soft_report = QCReport(
        passed=True,
        score=0.78,
        checks=[
            CheckResult(
                name=failed_check,
                status=CheckStatus.PASSED,
                score=0.78,
                hard=False,
                detail=detail,
            )
        ],
    )
    assert classify_model_limit_failure(soft_report) is None


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_shot_runner_stops_after_two_model_limit_failures_without_workarounds(
    project: Project,
    analysis: Any,
    sample_png: bytes,
    max_concurrency: int,
) -> None:
    from mvdirector.models import AssetState, ReferenceSet
    from mvdirector.qc.factory import QualityGates
    from mvdirector.retry import RetryPolicy
    from tests.conftest import FakeComfy

    project.config.retry.max_attempts = 4
    project.config.retry.lipsync_fallback = True
    templates = load_templates(project, ["still", "i2v"])

    ref_file = project.path("assets/reference/default_front.png")
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    ref_file.write_bytes(sample_png)
    ref_set = ReferenceSet(
        sheet="assets/reference/default_front.png",
        panels={"front": "assets/reference/default_front.png"},
    )

    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        wardrobe="default",
        still=AssetState(attempts_allowed=4),
        still_prompt="Top-down bird's-eye view straight down onto a wet street.",
        motion_prompt="Camera hovers cleanly overhead.",
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
    )
    manifest = Manifest(
        title="Model Limit Stop Test",
        duration=8.0,
        fps=24,
        character=Character(
            name="The Performer",
            appearance="Performer in dark coat.",
            wardrobe=[WardrobeState(id="default", description="Dark coat.")],
            references={"default": ref_set},
        ),
        visual_bible=VisualBible(style="Cinema", palette="Cool", lighting="Overcast"),
        shots=[shot],
    )
    project.save_manifest(manifest)

    class _ModelLimitImageGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(
                passed=False,
                score=0.45,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        score=0.35,
                        hard=True,
                        detail=(
                            "Camera stayed at eye-level instead of true top-down bird's-eye angle."
                        ),
                        fix_hint="Render from overhead zenith camera elevation.",
                        defect_tags=[DefectTag.CAMERA_ANGLE],
                    )
                ],
            )

    class _PassVideoGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95, checks=[])

    fake = FakeComfy(png=sample_png)
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    gates = QualityGates(
        image=_ModelLimitImageGate(),  # type: ignore[arg-type]
        video=_PassVideoGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001"])

    saved = project.load_manifest()
    state = saved.shot("s001").still
    # Stops automatically after 2 consecutive failures (does NOT burn attempts 3 or 4).
    assert len(state.attempts) == 2
    assert len(fake.queued) == 2
    assert state.status is AssetStatus.EXHAUSTED
    assert state.exhausted_reason == "model_limit"
    assert state.model_limit is not None
    assert state.model_limit.category == "extreme_camera_angle"
    assert state.model_limit.label == "Model Limit"
    assert state.model_limit.explanation
    assert state.model_limit.suggested_fixes


def _run_still_with_unverified_gate(
    project: Project,
    sample_png: bytes,
    max_concurrency: int,
    *,
    judge_disabled: bool,
) -> tuple[Any, Any]:
    from mvdirector.models import AssetState
    from mvdirector.retry import RetryPolicy
    from tests.conftest import FakeComfy

    project.config.retry.max_attempts = 4
    templates = load_templates(project, ["still", "i2v"])
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.BROLL,
        framing=Framing.WIDE,
        wardrobe="default",
        still=AssetState(attempts_allowed=4),
        still_prompt="Wide shot of a rain-soaked street at night.",
        motion_prompt="Slow push in.",
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
    )
    manifest = Manifest(
        title="Vision Unverified Stop Test",
        duration=8.0,
        fps=24,
        character=Character(
            name="The Performer",
            appearance="Performer in dark coat.",
            wardrobe=[WardrobeState(id="default", description="Dark coat.")],
        ),
        visual_bible=VisualBible(style="Cinema", palette="Cool", lighting="Overcast"),
        shots=[shot],
    )
    project.save_manifest(manifest)
    metrics = {"vision_unverified": 1.0}
    if judge_disabled:
        metrics["vision_judge_disabled"] = 1.0

    class _UnverifiedImageGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(
                passed=False,
                score=0.9,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        score=None,
                        hard=True,
                        detail="vision unverified: connection refused",
                        metrics=dict(metrics),
                    )
                ],
            )

    class _PassVideoGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95, checks=[])

    fake = FakeComfy(png=sample_png)
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    gates = QualityGates(
        image=_UnverifiedImageGate(),  # type: ignore[arg-type]
        video=_PassVideoGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001"])
    return project.load_manifest().shot("s001").still, fake


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_shot_runner_stops_retrying_when_vision_judge_is_disabled(
    project: Project,
    sample_png: bytes,
    max_concurrency: int,
) -> None:
    state, fake = _run_still_with_unverified_gate(
        project, sample_png, max_concurrency, judge_disabled=True
    )
    # The judge is off for the run: one generation, then straight to review.
    assert len(state.attempts) == 1
    assert len(fake.queued) == 1
    assert state.status is AssetStatus.EXHAUSTED
    assert state.exhausted_reason == "vision_unverified"
    assert state.model_limit is None


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_shot_runner_keeps_retrying_transient_vision_unverified(
    project: Project,
    sample_png: bytes,
    max_concurrency: int,
) -> None:
    state, _fake = _run_still_with_unverified_gate(
        project, sample_png, max_concurrency, judge_disabled=False
    )
    # A transient outage may clear, so the normal attempt budget still applies.
    assert len(state.attempts) > 1
    assert state.exhausted_reason != "vision_unverified"


def test_recreate_sketch_reject_supersede_and_accept_clears_model_limit(
    project: Project, analysis: Any, sample_png: bytes, tmp_path: Path, monkeypatch: Any
) -> None:
    """Explicit still recreation/sketch/video-reject discard old still; accept clears limit."""
    from PIL import Image

    from mvdirector.models import AssetState
    from mvdirector.retry import detect_model_limit

    manifest = planner.build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    project.config.retry.max_attempts = 2
    project.config.retry.keep_still_on_video_fail = False
    shot = manifest.shots[0]
    shot.type = ShotType.BROLL
    shot.character = None
    shot.characters = []

    still_path = project.asset_path(shot, AssetKind.STILL, 1)
    still_path.parent.mkdir(parents=True, exist_ok=True)
    still_path.write_bytes(sample_png)
    shot.still_restarts = 1
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="old",
            path=project.rel(still_path),
            qc=QCReport(passed=True, score=0.9),
        )
    ]
    project.save_manifest(manifest)

    fake = FakeComfy(png=sample_png)

    class _Prov:
        @contextmanager
        def lease(self, proj: Any) -> Any:
            yield ComfyClient(proj.config.comfy, transport=fake.transport(), sleep=lambda _: None)

    class _FailGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(
                passed=False,
                score=0.3,
                checks=[
                    CheckResult(
                        name="blur", status=CheckStatus.FAILED, hard=True, detail="too blurry"
                    )
                ],
            )

    monkeypatch.setattr(
        api,
        "build_quality_gates",
        lambda _c, _l: QualityGates(
            image=_FailGate(),  # type: ignore[arg-type]
            video=_FailGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
    )

    # 1. Explicit regenerate_still(..., strategy="recreate") must supersede prior still so failing
    # recreation does NOT restore the discarded attempt 1.
    res = api.regenerate_still(
        project.root, shot.id, strategy="recreate", skip_preflight=True, comfy_provider=_Prov()
    )
    after = res.manifest.shot(shot.id)
    assert after.still.status is AssetStatus.EXHAUSTED
    assert after.still.selected_attempt != 1
    assert after.still_restarts == 0

    # 2. attach_shot_sketch(..., reset_still=True) also supersedes prior passing still.
    sketch_file = tmp_path / "sketch.png"
    Image.new("RGB", (64, 64), (100, 100, 100)).save(sketch_file)
    m2 = project.load_manifest()
    s2 = m2.shot(shot.id)
    s2.still_restarts = 1
    s2.still.status = AssetStatus.PASSED
    s2.still.selected_attempt = 2
    s2.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.INITIAL,
            seed=2,
            prompt="old2",
            path=project.rel(still_path),
            qc=QCReport(passed=True, score=0.92),
        )
    )
    project.save_manifest(m2)
    api.attach_shot_sketch(project.root, shot.id, sketch_file, reset_still=True)
    m2_after = project.load_manifest()
    assert m2_after.shot(shot.id).still.superseded_through >= 2
    assert m2_after.shot(shot.id).still_restarts == 0

    # 3. review_policy.reject(target=VIDEO) with keep_still_on_video_fail=False supersedes still.
    m3 = project.load_manifest()
    s3 = m3.shot(shot.id)
    s3.still_restarts = 1
    s3.still.status = AssetStatus.PASSED
    s3.still.attempts.append(
        Attempt(
            number=3,
            strategy=RetryStrategy.INITIAL,
            seed=3,
            prompt="old3",
            path=project.rel(still_path),
            qc=QCReport(passed=True, score=0.93),
        )
    )
    review_policy.reject(m3, shot.id, "replace still too", AssetKind.VIDEO, project.config)
    assert s3.still.superseded_through >= 3
    assert s3.still_restarts == 0

    # 4. accept_still clears stale exhausted_reason and model_limit.
    s3.still.status = AssetStatus.EXHAUSTED
    s3.still.selected_attempt = 3
    s3.still.exhausted_reason = "model_limit"
    s3.still.model_limit = detect_model_limit(
        AssetState(
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    qc=QCReport(
                        passed=False,
                        score=0.4,
                        checks=[
                            CheckResult(
                                name="vision_spec",
                                status=CheckStatus.FAILED,
                                hard=True,
                                detail="Eye-level instead of bird's-eye angle.",
                            )
                        ],
                    ),
                ),
                Attempt(
                    number=2,
                    strategy=RetryStrategy.NEW_SEED,
                    seed=2,
                    prompt="p",
                    qc=QCReport(
                        passed=False,
                        score=0.4,
                        checks=[
                            CheckResult(
                                name="vision_spec",
                                status=CheckStatus.FAILED,
                                hard=True,
                                detail="Eye-level instead of bird's-eye angle.",
                            )
                        ],
                    ),
                ),
            ]
        )
    )
    review_policy.accept_still(m3, shot.id)
    assert s3.still.status is AssetStatus.PASSED
    assert s3.still.exhausted_reason is None
    assert s3.still.model_limit is None


def test_repair_still_works_after_deferred_still_rejection(
    project: Project, analysis: Any, sample_png: bytes, monkeypatch: Any
) -> None:
    """Deferred reject(STILL) supersedes auto-restore yet allows explicit repair_still."""
    manifest = planner.build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    shot.type = ShotType.BROLL
    shot.character = None
    shot.characters = []

    still_path = project.asset_path(shot, AssetKind.STILL, 1)
    still_path.parent.mkdir(parents=True, exist_ok=True)
    still_path.write_bytes(sample_png)
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.still_prompt,
            path=project.rel(still_path),
            qc=QCReport(passed=True, score=0.9),
        )
    ]

    # Deferred rejection supersedes attempt 1 so auto still_restart can never resurrect it.
    review_policy.reject(manifest, shot.id, "fix background prop", AssetKind.STILL, project.config)
    assert shot.review.decision is ReviewDecision.REJECTED
    assert shot.still.superseded_through == 1
    assert shot.still.active_attempt() is None
    project.save_manifest(manifest)

    fake = FakeComfy(png=sample_png)

    class _Prov:
        @contextmanager
        def lease(self, proj: Any) -> Any:
            yield ComfyClient(proj.config.comfy, transport=fake.transport(), sleep=lambda _: None)

    class _PassGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95, checks=[])

    monkeypatch.setattr(
        api,
        "build_quality_gates",
        lambda _c, _l: QualityGates(
            image=_PassGate(),  # type: ignore[arg-type]
            video=_PassGate(),  # type: ignore[arg-type]
            face_analyzer=None,
        ),
    )

    # Explicit "Apply Frame Edit" (api.repair_still) must locate the superseded on-disk still
    # instead of raising ConfigError: no active still image on disk to repair.
    res = api.repair_still(
        project.root,
        shot.id,
        "replace background lamp",
        skip_preflight=True,
        comfy_provider=_Prov(),
    )
    repaired = res.manifest.shot(shot.id)
    assert repaired.still.status is AssetStatus.PASSED
    assert repaired.still.selected_attempt == 2
    assert repaired.still.attempts[-1].strategy is RetryStrategy.REPAIR_STILL
    assert fake.upload_files == [still_path.name]
