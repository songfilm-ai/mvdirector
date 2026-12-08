# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Phase 2 M2B tests: QC hard-fail short-circuit, batched face identity, static VisionJudge."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from mvdirector import media, plugins
from mvdirector.config import ProjectConfig, QCConfig
from mvdirector.errors import ImagesNotSupportedError, LLMUnavailableError
from mvdirector.models import (
    AssetKind,
    AssetState,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.qc.common import vision_checks, vision_identity_check
from mvdirector.qc.faces import Face, IdentityReference
from mvdirector.qc.image import ImageQC
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import (
    FaceIdentityBatchVerdict,
    FaceIdentityVerdict,
    VisionJudge,
    VisionVerdict,
)


def _make_shot(
    shot_id: str = "s001",
    *,
    start: float = 0.0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM_CLOSE,
    still_prompt: str = "Medium close-up of singer in neon hallway.",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=start + 2.0,
        num_frames=49,
        type=shot_type,
        framing=framing,
        setting="Hall",
        wardrobe="coat",
        still_prompt=still_prompt,
        motion_prompt="Singer turns slightly toward camera.",
        audio_slice=AudioSlice(path="slice.wav", start=start, end=start + 2.0, head_handle=0.0),
        still=AssetState(attempts_allowed=3),
        video=AssetState(attempts_allowed=3),
    )


def _make_manifest(shots: list[Shot] | None = None) -> Manifest:
    shot_list = shots or [_make_shot()]
    return Manifest(
        title="Test Song",
        duration=12.0,
        fps=24,
        character=Character(
            name="Singer",
            appearance="Performer with dark jacket.",
            invariants="silver ring on right hand",
            wardrobe=[WardrobeState(id="coat", description="Dark charcoal coat.")],
        ),
        visual_bible=VisualBible(
            style="35mm nocturnal live-action film",
            settings=[SetDesign(name="Hall", description="Dim brick hall.")],
            learned_rules=["Keep hands relaxed"],
            camera_bans=["whip pan"],
            lighting_bans=["strobe"],
        ),
        shots=shot_list,
    )


def _save_sharp_image(path: Path, size: tuple[int, int] = (1280, 704)) -> Path:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _save_ref_faces(tmp_path: Path, count: int = 2) -> list[Path]:
    paths: list[Path] = []
    for idx in range(count):
        p = tmp_path / f"ref_{idx}.png"
        Image.new("RGB", (256, 256), (90 + idx * 10, 70, 60)).save(p)
        paths.append(p)
    return paths


class _FixedFaces:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = faces

    def faces(self, _image: np.ndarray) -> list[Face]:
        return self._faces


def _face(height_px: int, *, frame_h: int = 704, x: int = 400, embedding: Any = None) -> Face:
    y1 = 80
    return Face(
        height_fraction=height_px / frame_h,
        embedding=embedding,
        bbox=(x, y1, x + int(height_px * 0.8), y1 + height_px),
    )


class _HintRecordingLLM:
    """Mock LLM accepting M2A hint kwargs and recording every call."""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        schema: type[Any],
        cache_system: bool = False,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> Any:
        self.calls.append(
            {
                "system": system,
                "content": content,
                "schema": schema,
                "cache_system": cache_system,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            }
        )
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if schema is FaceIdentityVerdict:
            return FaceIdentityVerdict(same_person=0.92, reason="matching facial structure")
        if schema is FaceIdentityBatchVerdict:
            face_count = sum(
                1 for b in content if b.get("type") == "text" and b["text"].startswith("FACE ")
            )
            return FaceIdentityBatchVerdict(
                verdicts=[
                    FaceIdentityVerdict(same_person=0.92, reason=f"face {i + 1} matches")
                    for i in range(face_count)
                ]
            )
        if schema.__name__ == "_BlindObservation":
            return schema(
                people_count=1,
                framing="medium_close",
                subjects="Performer in dark coat facing camera.",
                setting="Dim brick hall.",
                props_and_objects="none",
                artifacts_or_text=[],
            )
        return VisionVerdict(spec_match=0.90, artifact_free=0.92, character_match=0.90)


# ---------------------------------------------------------------------------
# R1: Model-agnosticism & default config
# ---------------------------------------------------------------------------


def test_qc_files_are_model_agnostic_and_skip_vision_defaults_to_true() -> None:
    cfg = ProjectConfig()
    assert cfg.qc.skip_vision_on_hard_fail is True
    assert QCConfig().skip_vision_on_hard_fail is True

    root = Path(__file__).resolve().parents[1] / "src" / "mvdirector" / "qc"
    prohibited = {"anthropic", "openai", "google", "google.genai", "replicate", "fal"}
    for py_file in root.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in prohibited, py_file.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in prohibited, py_file.name


# ---------------------------------------------------------------------------
# ImageQC: deterministic hard-fail short-circuit & WIDE softening preservation
# ---------------------------------------------------------------------------


def test_image_qc_skips_vlm_identity_and_vision_on_deterministic_hard_fail(
    tmp_path: Path,
) -> None:
    refs = _save_ref_faces(tmp_path)
    manifest = _make_manifest()
    llm = _HintRecordingLLM()
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    faces = [_face(220)]
    ref = IdentityReference(_FixedFaces(faces), refs)
    cfg = ProjectConfig()
    assert cfg.qc.skip_vision_on_hard_fail is True
    gate = ImageQC(cfg.qc, cfg.video, _FixedFaces(faces), judge)

    # 1. Bad dimensions (wrong aspect ratio) skips both vision_identity_check and vision_checks.
    bad_dim = _save_sharp_image(tmp_path / "bad_dim.png", size=(400, 704))
    rep_dim = gate.evaluate(bad_dim, _make_shot(), manifest, ref, reference_image=refs[0])
    assert not rep_dim.passed
    assert llm.calls == []
    by_name = {c.name: c for c in rep_dim.checks}
    assert by_name["dimensions"].status is CheckStatus.FAILED
    assert by_name["identity"].status is CheckStatus.SKIPPED
    assert by_name["vision_fast_failed"].status is CheckStatus.SKIPPED
    assert "dimensions" in by_name["vision_fast_failed"].detail

    # 2. Missing face (face_present hard fail when reference has a face) skips VLM calls.
    good_img = _save_sharp_image(tmp_path / "good.png", size=(1280, 704))

    class _RefHasFaceOnly:
        def faces(self, img: np.ndarray) -> list[Face]:
            return [_face(120, frame_h=256)] if img.shape[0] == 256 else []

    no_face_gate = ImageQC(cfg.qc, cfg.video, _RefHasFaceOnly(), judge)  # type: ignore[arg-type]
    rep_no_face = no_face_gate.evaluate(
        good_img, _make_shot(), manifest, ref, reference_image=refs[0]
    )
    assert not rep_no_face.passed
    assert llm.calls == []
    assert any(c.name == "vision_fast_failed" for c in rep_no_face.checks)

    # 3. B-roll unexpected face (no_people hard fail) skips vision_checks.
    broll_shot = _make_shot(shot_type=ShotType.BROLL, framing=Framing.WIDE)
    rep_broll = gate.evaluate(good_img, broll_shot, manifest, None)
    assert not rep_broll.passed
    assert llm.calls == []
    broll_ff = next(c for c in rep_broll.checks if c.name == "vision_fast_failed")
    assert "no_people" in broll_ff.detail

    # 4. Soft failure (blurry image) still runs VLM identity + vision_checks.
    blurry = tmp_path / "blurry.png"
    Image.new("RGB", (1280, 704), (80, 80, 80)).save(blurry)
    rep_blur = gate.evaluate(blurry, _make_shot(), manifest, ref, reference_image=refs[0])
    assert len(llm.calls) == 2
    assert all(c.name != "vision_fast_failed" for c in rep_blur.checks)


def test_image_qc_skips_vision_when_vision_identity_hard_fails(tmp_path: Path) -> None:
    refs = _save_ref_faces(tmp_path)
    manifest = _make_manifest()
    good_img = _save_sharp_image(tmp_path / "good.png", size=(1280, 704))
    faces = [_face(220)]
    ref = IdentityReference(_FixedFaces(faces), refs)

    llm = _HintRecordingLLM([FaceIdentityVerdict(same_person=0.15, reason="different person")])
    cfg = ProjectConfig()
    gate = ImageQC(cfg.qc, cfg.video, _FixedFaces(faces), VisionJudge(llm))  # type: ignore[arg-type]

    report = gate.evaluate(good_img, _make_shot(), manifest, ref, reference_image=refs[0])
    assert not report.passed
    assert len(llm.calls) == 1
    assert llm.calls[0]["schema"] is FaceIdentityVerdict
    by_name = {c.name: c for c in report.checks}
    assert by_name["identity"].status is CheckStatus.FAILED and by_name["identity"].hard
    assert by_name["vision_fast_failed"].status is CheckStatus.SKIPPED
    assert "identity" in by_name["vision_fast_failed"].detail

    # When skip_vision_on_hard_fail=False, vision_checks still runs even after hard identity fail.
    cfg_no_skip = ProjectConfig()
    cfg_no_skip.qc.skip_vision_on_hard_fail = False
    llm2 = _HintRecordingLLM([FaceIdentityVerdict(same_person=0.15, reason="different person")])
    gate2 = ImageQC(
        cfg_no_skip.qc,
        cfg_no_skip.video,
        _FixedFaces(faces),
        VisionJudge(llm2),  # type: ignore[arg-type]
    )
    rep2 = gate2.evaluate(good_img, _make_shot(), manifest, ref, reference_image=refs[0])
    assert len(llm2.calls) == 2
    assert all(c.name != "vision_fast_failed" for c in rep2.checks)


def test_image_qc_preserves_borderline_wide_face_framing_softening_under_default_skip(
    tmp_path: Path,
) -> None:
    refs = _save_ref_faces(tmp_path)
    good_img = _save_sharp_image(tmp_path / "wide.png", size=(1280, 704))
    wide_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide full-body shot of singer standing in the brick hall.",
    )
    manifest = _make_manifest([wide_shot])
    cfg = ProjectConfig()
    assert cfg.qc.skip_vision_on_hard_fail is True

    # 1. Borderline 11.72% (between 10.5% and 14% cap) runs Vision QC and softens if spec/art pass.
    borderline_face = _face(int(round(0.1172 * 704)))
    llm_soft = _HintRecordingLLM()
    gate_soft = ImageQC(
        cfg.qc,
        cfg.video,
        _FixedFaces([borderline_face]),
        VisionJudge(llm_soft),  # type: ignore[arg-type]
    )
    rep_soft = gate_soft.evaluate(good_img, wide_shot, manifest, None, reference_image=refs[0])
    assert len(llm_soft.calls) == 1
    assert llm_soft.calls[0]["schema"] is VisionVerdict
    framing_soft = next(c for c in rep_soft.checks if c.name == "face_framing")
    assert framing_soft.status is CheckStatus.FAILED and framing_soft.hard is False
    assert rep_soft.passed is True

    # 2. If dimensions ALSO fails alongside borderline WIDE face_framing, Vision IS skipped.
    bad_dim = _save_sharp_image(tmp_path / "wide_bad_dim.png", size=(400, 704))
    llm_dim = _HintRecordingLLM()
    gate_dim = ImageQC(
        cfg.qc,
        cfg.video,
        _FixedFaces([borderline_face]),
        VisionJudge(llm_dim),  # type: ignore[arg-type]
    )
    rep_dim = gate_dim.evaluate(bad_dim, wide_shot, manifest, None, reference_image=refs[0])
    assert llm_dim.calls == []
    assert any(c.name == "vision_fast_failed" for c in rep_dim.checks)

    # 3. Severe >14% scale collapse (15%) is NOT softenable -> Vision skipped and hard=True remains.
    collapse_face = _face(int(round(0.15 * 704)))
    llm_big = _HintRecordingLLM()
    gate_big = ImageQC(
        cfg.qc,
        cfg.video,
        _FixedFaces([collapse_face]),
        VisionJudge(llm_big),  # type: ignore[arg-type]
    )
    rep_big = gate_big.evaluate(good_img, wide_shot, manifest, None, reference_image=refs[0])
    assert llm_big.calls == []
    framing_big = next(c for c in rep_big.checks if c.name == "face_framing")
    assert framing_big.hard is True and not rep_big.passed

    # 4. Too-small face on LIPSYNC WIDE (<3%) is NOT softenable -> Vision skipped.
    lipsync_wide = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.WIDE)
    tiny_face = _face(10)  # ~1.4% < 3%
    llm_tiny = _HintRecordingLLM()
    gate_tiny = ImageQC(
        cfg.qc,
        cfg.video,
        _FixedFaces([tiny_face]),
        VisionJudge(llm_tiny),  # type: ignore[arg-type]
    )
    rep_tiny = gate_tiny.evaluate(good_img, lipsync_wide, manifest, None, reference_image=refs[0])
    assert llm_tiny.calls == []
    assert any(c.name == "vision_fast_failed" for c in rep_tiny.checks)

    # 5. If vision_identity hard-fails alongside borderline WIDE framing, vision_checks is skipped.
    big_enough_px_face = _face(int(round(0.12 * 704)))  # ~84px; lower min_face_px to test VLM id
    cfg_id = ProjectConfig()
    cfg_id.qc.image.vision_identity_min_face_px = 60
    llm_id_fail = _HintRecordingLLM([FaceIdentityVerdict(same_person=0.10, reason="wrong person")])
    gate_id = ImageQC(
        cfg_id.qc,
        cfg_id.video,
        _FixedFaces([big_enough_px_face]),
        VisionJudge(llm_id_fail),  # type: ignore[arg-type]
    )
    rep_id = gate_id.evaluate(
        good_img,
        wide_shot,
        manifest,
        IdentityReference(_FixedFaces([big_enough_px_face]), refs),
        reference_image=refs[0],
    )
    assert len(llm_id_fail.calls) == 1
    assert llm_id_fail.calls[0]["schema"] is FaceIdentityVerdict
    assert any(c.name == "vision_fast_failed" for c in rep_id.checks)


# ---------------------------------------------------------------------------
# VideoQC: deterministic & InsightFace before VLM identity & vision_checks
# ---------------------------------------------------------------------------


def _moving_frames(count: int = 24, size: tuple[int, int] = (512, 282)) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for idx in range(count):
        frame = np.full((size[1], size[0], 3), 30, dtype=np.uint8)
        x0 = (idx * 6) % (size[0] - 40)
        frame[40:120, x0 : x0 + 40] = 200
        frames.append(frame)
    return frames


def test_video_qc_skips_vlm_identity_and_vision_on_deterministic_hard_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = _save_ref_faces(tmp_path)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    wav = tmp_path / "slice.wav"
    sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000)

    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM_CLOSE)
    manifest = _make_manifest([shot])
    face = _face(80, frame_h=282, x=200)
    ref = IdentityReference(_FixedFaces([face]), refs)

    monkeypatch.setattr(
        media,
        "probe",
        lambda _: media.MediaInfo(duration=2.0, width=1280, height=720, fps=24.0, has_audio=False),
    )

    # 1. Jump cut (temporal hard fail) skips BOTH VLM identity and vision_checks.
    jump_frames = [np.full((282, 512, 3), 20, dtype=np.uint8) for _ in range(12)] + [
        np.full((282, 512, 3), 240, dtype=np.uint8) for _ in range(12)
    ]
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: jump_frames)

    cfg = ProjectConfig()
    llm_jump = _HintRecordingLLM()
    vqc_jump = VideoQC(cfg.qc, cfg.video, _FixedFaces([face]), None, VisionJudge(llm_jump))  # type: ignore[arg-type]
    rep_jump = vqc_jump.evaluate(clip, shot, manifest, wav, ref, reference_image=refs[0])
    assert not rep_jump.passed
    assert llm_jump.calls == []
    by_name = {c.name: c for c in rep_jump.checks}
    assert by_name["temporal"].status is CheckStatus.FAILED and by_name["temporal"].hard
    assert by_name["identity"].status is CheckStatus.SKIPPED
    assert by_name["vision_fast_failed"].status is CheckStatus.SKIPPED

    # 2. Moving frames + VLM identity hard fail skips vision_checks (1 VLM call, not 2).
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: _moving_frames())
    llm_id_fail = _HintRecordingLLM(
        [
            FaceIdentityBatchVerdict(
                verdicts=[
                    FaceIdentityVerdict(same_person=0.1, reason="wrong person"),
                    FaceIdentityVerdict(same_person=0.1, reason="wrong person"),
                ]
            )
        ]
    )
    vqc_id = VideoQC(cfg.qc, cfg.video, _FixedFaces([face]), None, VisionJudge(llm_id_fail))  # type: ignore[arg-type]
    rep_id = vqc_id.evaluate(clip, shot, manifest, wav, ref, reference_image=refs[0])
    assert not rep_id.passed
    assert len(llm_id_fail.calls) == 1
    assert llm_id_fail.calls[0]["schema"] is FaceIdentityBatchVerdict
    assert any(c.name == "vision_fast_failed" for c in rep_id.checks)

    # 3. InsightFace / embedding identity runs BEFORE hard_failures and skips vision on failure.
    cfg_if = ProjectConfig()
    cfg_if.qc.face_backend = "insightface"

    class _BadEmbeddingRef:
        paths = refs

        def similarity(self, _f: Face) -> float:
            return 0.05

    emb_face = _face(80, frame_h=282, x=200, embedding=np.array([1.0, 0.0]))
    llm_if = _HintRecordingLLM()
    vqc_if = VideoQC(
        cfg_if.qc,
        cfg_if.video,
        _FixedFaces([emb_face]),
        None,
        VisionJudge(llm_if),  # type: ignore[arg-type]
    )
    rep_if = vqc_if.evaluate(
        clip,
        shot,
        manifest,
        wav,
        _BadEmbeddingRef(),  # type: ignore[arg-type]
        reference_image=refs[0],
    )
    assert llm_if.calls == []
    by_if = {c.name: c for c in rep_if.checks}
    assert by_if["identity"].status is CheckStatus.FAILED and by_if["identity"].hard
    assert by_if["vision_fast_failed"].status is CheckStatus.SKIPPED
    assert "identity" in by_if["vision_fast_failed"].detail

    # 4. Plugin hard failure before VLM identity skips VLM identity too.
    def _hard_plugin(*_args: Any) -> list[CheckResult]:
        return [
            CheckResult(
                name="plugin_gate",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.0,
                detail="plugin failed",
            )
        ]

    monkeypatch.setattr(plugins, "load_plugin", lambda _g, _n: _hard_plugin)
    llm_plug = _HintRecordingLLM()
    vqc_plug = VideoQC(
        cfg.qc,
        cfg.video,
        _FixedFaces([face]),
        None,
        VisionJudge(llm_plug),  # type: ignore[arg-type]
        qc_check_plugins=("plugin_gate",),
    )
    rep_plug = vqc_plug.evaluate(clip, shot, manifest, wav, ref, reference_image=refs[0])
    assert llm_plug.calls == []
    assert any(c.name == "vision_fast_failed" for c in rep_plug.checks)


# ---------------------------------------------------------------------------
# Consolidated VLM Face Identity (batching + backward compatibility)
# ---------------------------------------------------------------------------


def test_judge_face_identity_batch_and_vision_identity_consolidation(tmp_path: Path) -> None:
    refs = _save_ref_faces(tmp_path)
    frame = np.zeros((704, 1280, 3), dtype=np.uint8)
    face_a = _face(240, x=200)
    face_b = _face(210, x=700)
    ref = IdentityReference(_FixedFaces([face_a]), refs)

    # 3 frames x 2 duet faces = 6 crops consolidated into 1 VLM call!
    # Frame 0: partner 0.1, singer 0.9 -> max 0.9
    # Frame 1: partner 0.2, singer 0.85 -> max 0.85
    # Frame 2: turned away 0.3, 0.25 -> max 0.3
    # Median across frames = 0.85 (passes!)
    batch_verdict = FaceIdentityBatchVerdict(
        verdicts=[
            FaceIdentityVerdict(same_person=0.10, reason="partner"),
            FaceIdentityVerdict(same_person=0.90, reason="singer f0"),
            FaceIdentityVerdict(same_person=0.20, reason="partner"),
            FaceIdentityVerdict(same_person=0.85, reason="singer f1"),
            FaceIdentityVerdict(same_person=0.30, reason="turned"),
            FaceIdentityVerdict(same_person=0.25, reason="partner"),
        ]
    )
    llm = _HintRecordingLLM([batch_verdict])
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    result = vision_identity_check(
        judge,
        [(frame, [face_a, face_b]), (frame, [face_a, face_b]), (frame, [face_a, face_b])],
        ref,
        min_face_px=100,
        hard_min=0.5,
        good=0.8,
    )
    assert result.status is CheckStatus.PASSED
    assert result.metrics["vision_identity"] == pytest.approx(0.85)
    assert result.metrics["frames_judged"] == 3.0
    assert len(llm.calls) == 1

    call = llm.calls[0]
    assert call["schema"] is FaceIdentityBatchVerdict
    assert call["cache_system"] is True
    assert call["max_tokens"] == 960
    assert call["reasoning_effort"] == "none"

    texts = [b["text"] for b in call["content"] if b.get("type") == "text"]
    assert texts == [
        "REFERENCE face:",
        "REFERENCE face:",
        "FACE 1:",
        "FACE 2:",
        "FACE 3:",
        "FACE 4:",
        "FACE 5:",
        "FACE 6:",
    ]
    ref_blocks = call["content"][:4]
    assert all(b.get("cacheable") is True for b in ref_blocks)
    crop_blocks = call["content"][4:]
    assert all("cacheable" not in b for b in crop_blocks)

    # Single crop uses judge_face_identity (not batch), still passing cache/token/effort hints.
    llm_single = _HintRecordingLLM()
    res_single = vision_identity_check(
        VisionJudge(llm_single),  # type: ignore[arg-type]
        [(frame, [face_a])],
        ref,
        min_face_px=100,
        hard_min=0.5,
        good=0.8,
    )
    assert res_single.status is CheckStatus.PASSED
    assert len(llm_single.calls) == 1
    assert llm_single.calls[0]["schema"] is FaceIdentityVerdict
    assert llm_single.calls[0]["cache_system"] is True
    assert llm_single.calls[0]["max_tokens"] == 512
    assert llm_single.calls[0]["reasoning_effort"] == "none"

    # Custom mock judge without judge_face_identity_batch falls back cleanly to judge_face_identity.
    class _LegacyJudge:
        disabled_reason = None

        def __init__(self) -> None:
            self.calls = 0

        def judge_face_identity(self, _crop: np.ndarray, _refs: list[Path]) -> FaceIdentityVerdict:
            self.calls += 1
            return FaceIdentityVerdict(same_person=0.88, reason="legacy match")

    legacy = _LegacyJudge()
    res_legacy = vision_identity_check(
        legacy,  # type: ignore[arg-type]
        [(frame, [face_a]), (frame, [face_a])],
        ref,
        min_face_px=100,
        hard_min=0.5,
        good=0.8,
    )
    assert res_legacy.status is CheckStatus.PASSED
    assert legacy.calls == 2

    # Batch error handling: ImagesNotSupportedError disables judge, LLMError skips.
    llm_nosup = _HintRecordingLLM([ImagesNotSupportedError("no vision")])
    judge_nosup = VisionJudge(llm_nosup)  # type: ignore[arg-type]
    res_nosup = vision_identity_check(
        judge_nosup,
        [(frame, [face_a]), (frame, [face_a])],
        ref,
        min_face_px=100,
        hard_min=0.5,
        good=0.8,
    )
    assert res_nosup.status is CheckStatus.SKIPPED
    assert judge_nosup.disabled_reason is not None

    llm_err = _HintRecordingLLM([LLMUnavailableError("timeout")])
    res_err = vision_identity_check(
        VisionJudge(llm_err),  # type: ignore[arg-type]
        [(frame, [face_a]), (frame, [face_a])],
        ref,
        min_face_px=100,
        hard_min=0.5,
        good=0.8,
    )
    assert res_err.status is CheckStatus.SKIPPED
    assert "errored" in res_err.detail


# ---------------------------------------------------------------------------
# Static VisionJudge system prompts & hint propagation
# ---------------------------------------------------------------------------


def test_vision_judge_system_prompts_stay_byte_identical_across_thresholds(
    tmp_path: Path,
) -> None:
    refs = _save_ref_faces(tmp_path)
    manifest = _make_manifest(
        [
            _make_shot("s001", start=0.0, still_prompt="Opening hook shot."),
            _make_shot("s002", start=20.0, still_prompt="Verse shot."),
        ]
    )

    # Single-pass judge: identical system prompt across normal (0.70) and opening (0.85) cutoffs.
    llm = _HintRecordingLLM()
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    still_img = _save_sharp_image(tmp_path / "still.png", size=(320, 180))

    vision_checks(
        judge,
        [still_img],
        manifest.shots[1],
        manifest,
        AssetKind.STILL,
        hard_min=0.50,
        character_hard_min=0.40,
        reference_image=refs[0],
        spec_hard_min=0.60,
    )
    vision_checks(
        judge,
        [still_img],
        manifest.shots[0],
        manifest,
        AssetKind.STILL,
        hard_min=0.70,
        character_hard_min=0.60,
        reference_image=refs[0],
        spec_hard_min=0.85,
    )

    assert len(llm.calls) == 2
    c_normal, c_opening = llm.calls
    assert c_normal["system"] == c_opening["system"]
    assert "Active pass/fail cutoffs" not in c_opening["system"]
    opening_user_text = "\n".join(
        b["text"] for b in c_opening["content"] if b.get("type") == "text"
    )
    assert "Active pass/fail cutoffs" in opening_user_text
    assert "spec_match < 0.85" in opening_user_text

    # Cache hints & detail on single still vs multi-frame video.
    assert c_normal["cache_system"] is True
    assert c_normal["max_tokens"] == 1536
    assert c_normal["reasoning_effort"] == "low"
    static_blocks = [b for b in c_normal["content"] if b.get("cacheable")]
    assert len(static_blocks) == 3  # PROJECT BIBLE + REFERENCE text + REFERENCE image
    still_candidate = [b for b in c_normal["content"] if b.get("type") == "image"][-1]
    assert "detail" not in still_candidate  # default "auto" omitted

    # Multi-frame video sets detail="low" on candidate frames.
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
    judge.judge(
        frames,
        manifest.shots[0],
        manifest,
        AssetKind.VIDEO,
        reference_image=refs[0],
        thresholds={"spec_match": 0.78, "artifact_free": 0.50, "character_match": 0.40},
    )
    vid_call = llm.calls[-1]
    assert vid_call["cache_system"] is True
    assert vid_call["max_tokens"] == 1536
    assert vid_call["reasoning_effort"] == "low"
    # Reference image is cacheable without detail="low"; 4 candidate frames have detail="low".
    img_blocks = [b for b in vid_call["content"] if b.get("type") == "image"]
    assert len(img_blocks) == 5
    assert img_blocks[0].get("cacheable") is True and "detail" not in img_blocks[0]
    assert all(b.get("detail") == "low" and "cacheable" not in b for b in img_blocks[1:])

    # Blind-observer + Split-auditor mode also keeps obs_system and auditor_system static.
    llm_blind = _HintRecordingLLM()
    blind_judge = VisionJudge(llm_blind, blind_observer=True)  # type: ignore[arg-type]
    blind_judge.judge(
        [still_img],
        manifest.shots[1],
        manifest,
        AssetKind.STILL,
        reference_image=refs[0],
        thresholds={"spec_match": 0.60, "artifact_free": 0.50, "character_match": 0.40},
    )
    blind_judge.judge(
        [still_img],
        manifest.shots[0],
        manifest,
        AssetKind.STILL,
        reference_image=refs[0],
        thresholds={"spec_match": 0.82, "artifact_free": 0.70, "character_match": 0.60},
    )
    assert len(llm_blind.calls) == 4
    obs1, aud1, obs2, aud2 = llm_blind.calls
    assert obs1["system"] == obs2["system"]
    assert aud1["system"] == aud2["system"]
    assert "Active pass/fail cutoffs" not in aud2["system"]
    aud2_user = "\n".join(b["text"] for b in aud2["content"] if b.get("type") == "text")
    assert "Active pass/fail cutoffs" in aud2_user
    assert "spec_match < 0.82" in aud2_user
    assert all(c["cache_system"] is True and c["max_tokens"] == 1536 for c in llm_blind.calls)
    assert aud1["reasoning_effort"] == "low" and aud2["reasoning_effort"] == "low"


def test_vision_judge_legacy_3arg_llm_compatibility(tmp_path: Path) -> None:
    refs = _save_ref_faces(tmp_path)
    manifest = _make_manifest()

    class _Legacy3ArgLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system, content
            self.calls += 1
            if schema is FaceIdentityBatchVerdict:
                return FaceIdentityBatchVerdict(
                    verdicts=[
                        FaceIdentityVerdict(same_person=0.9, reason="ok"),
                        FaceIdentityVerdict(same_person=0.9, reason="ok"),
                    ]
                )
            if schema is FaceIdentityVerdict:
                return FaceIdentityVerdict(same_person=0.9, reason="ok")
            return VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9)

    legacy = _Legacy3ArgLLM()
    judge = VisionJudge(legacy)  # type: ignore[arg-type]
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    judge.judge([frame], manifest.shots[0], manifest, AssetKind.STILL, reference_image=refs[0])
    judge.judge_face_identity(frame, refs)
    judge.judge_face_identity_batch([frame, frame], refs)
    assert legacy.calls == 3
