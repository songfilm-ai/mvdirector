# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for the 100% native-resolution hand-crop trace gate and forensic rubric updates."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector.config import ImageQCConfig, QCConfig, VideoConfig
from mvdirector.errors import ImagesNotSupportedError, LLMError
from mvdirector.models import (
    AudioSlice,
    Character,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.qc.common import hand_crop_check
from mvdirector.qc.hands import HandBox, MediaPipeHandDetector, crop_hand_boxes
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import (
    _FORENSIC_TELLS_RUBRIC,
    HandCropBatchVerdict,
    HandCropVerdict,
    VisionJudge,
    VisionVerdict,
)


class _StubHandDetector:
    def __init__(self, boxes: list[HandBox]) -> None:
        self._boxes = boxes
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[HandBox]:
        self.calls += 1
        return list(self._boxes)


class _FakeVisionLLM:
    def __init__(
        self,
        *,
        full_verdict: VisionVerdict | None = None,
        hand_verdicts: list[HandCropVerdict] | None = None,
        hand_error: Exception | None = None,
    ) -> None:
        self._full = full_verdict or VisionVerdict(
            spec_match=0.92, artifact_free=0.90, character_match=0.90, issues=[], fix=""
        )
        self._hand = hand_verdicts
        self._hand_error = hand_error
        self.hand_calls = 0
        self.last_hand_content: list[dict[str, Any]] = []

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: Any, **kwargs: Any
    ) -> Any:
        if schema is HandCropBatchVerdict:
            self.hand_calls += 1
            self.last_hand_content = content
            if self._hand_error is not None:
                raise self._hand_error
            return HandCropBatchVerdict(verdicts=list(self._hand or []))
        return self._full


def _make_still(tmp_path: Path, *, width: int = 1280, height: int = 720) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)
    path = tmp_path / "still.png"
    Image.fromarray(arr).save(path)
    return path, arr


def _make_shot(*, hands_detail: bool = False) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM if not hands_detail else Framing.CLOSE_UP,
        setting="Studio",
        character="lead",
        characters=["lead"],
        still_prompt=(
            "Close-up hands-only insert gripping a weathered key."
            if hands_detail
            else "Performer holding a vintage microphone."
        ),
        spec=ShotSpec(
            framing=Framing.CLOSE_UP if hands_detail else Framing.MEDIUM,
            face_visibility=(
                FaceVisibilityMode.HANDS_DETAIL if hands_detail else FaceVisibilityMode.FRONTAL
            ),
        ),
        audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=72,
    )


# ---------------------------------------------------------------------------
# 1. Config, model & forensic rubric tests
# ---------------------------------------------------------------------------


def test_image_qc_hand_crop_config_defaults_and_validation() -> None:
    cfg = ImageQCConfig()
    assert cfg.hand_crop_check is False
    assert cfg.hand_crop_hard is False
    assert cfg.hand_crop_hard_min == 0.60
    assert cfg.hand_crop_min_box_px == 32
    assert cfg.hand_crop_max_crops == 4

    for bad_bool in ("true", "false", 1, 0, None):
        with pytest.raises(ValidationError):
            ImageQCConfig(hand_crop_hard=bad_bool)  # type: ignore[arg-type]
    for bad_score in (True, False, -0.1, 1.2, math.nan, math.inf):
        with pytest.raises(ValidationError):
            ImageQCConfig(hand_crop_hard_min=bad_score)  # type: ignore[arg-type]
    for bad_px in (True, False, 8, 1024):
        with pytest.raises(ValidationError):
            ImageQCConfig(hand_crop_min_box_px=bad_px)  # type: ignore[arg-type]
    for bad_max in (True, False, 0, 12):
        with pytest.raises(ValidationError):
            ImageQCConfig(hand_crop_max_crops=bad_max)  # type: ignore[arg-type]


def test_forensic_rubric_covers_pause_test_hands_instruments_and_reflection_lag() -> None:
    assert "bread-roll" in _FORENSIC_TELLS_RUBRIC
    assert "palm side" in _FORENSIC_TELLS_RUBRIC
    assert "instrument keys" in _FORENSIC_TELLS_RUBRIC
    assert "lags behind" in _FORENSIC_TELLS_RUBRIC


# ---------------------------------------------------------------------------
# 2. Native-res cropping & deduplication tests
# ---------------------------------------------------------------------------


def test_crop_hand_boxes_extracts_native_pixels_deduplicates_and_filters_small() -> None:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Paint distinctive marker inside hand 1 region to verify 1:1 native-pixel preservation
    img[500:580, 800:860] = [210, 140, 90]
    boxes = [
        HandBox(800, 500, 860, 580, confidence=0.92),
        # Overlapping duplicate of hand 1 (IoU > 0.55) -> must be dropped
        HandBox(804, 502, 858, 578, confidence=0.80),
        # Tiny distant hand below 32px floor -> must be dropped
        HandBox(100, 100, 120, 120, confidence=0.95),
        # Second valid hand near right edge -> clamped cleanly inside 1920px
        HandBox(1860, 400, 1918, 470, confidence=0.88),
    ]
    pairs = crop_hand_boxes(img, boxes, pad_ratio=0.45, min_box_px=32, max_crops=4)
    assert len(pairs) == 2
    box0, crop0 = pairs[0]
    assert box0.x1 == 800 and box0.y1 == 500
    # Crop is square-padded around 80px side -> ~152x152 native pixels (no downscale)
    assert 140 <= crop0.shape[0] <= 160 and 140 <= crop0.shape[1] <= 160
    assert (crop0 == np.array([210, 140, 90], dtype=np.uint8)).all(axis=-1).any()
    _, crop1 = pairs[1]
    assert crop1.shape[0] > 0 and crop1.shape[1] > 0


# ---------------------------------------------------------------------------
# 3. hand_crop_check & ImageQC integration tests
# ---------------------------------------------------------------------------


def test_hand_crop_check_passes_clean_hands_and_fails_bread_roll_or_palm_nails() -> None:
    img = np.full((720, 1280, 3), 120, dtype=np.uint8)
    boxes = [HandBox(200, 300, 280, 390), HandBox(900, 300, 980, 390)]

    llm_pass = _FakeVisionLLM(
        hand_verdicts=[
            HandCropVerdict(
                handedness="left",
                surface="back",
                finger_count=5,
                thumb_and_fingers_valid=True,
                nails_and_knuckles_valid=True,
                natural_grip=True,
                passed=True,
                score=0.92,
            ),
            HandCropVerdict(
                handedness="right",
                surface="palm",
                finger_count=5,
                thumb_and_fingers_valid=True,
                nails_and_knuckles_valid=True,
                natural_grip=True,
                passed=True,
                score=0.88,
            ),
        ]
    )
    res_pass = hand_crop_check(VisionJudge(llm_pass), img, boxes, hard=True, hard_min=0.60)
    assert res_pass.status is CheckStatus.PASSED
    assert res_pass.score == pytest.approx(0.88)
    assert res_pass.metrics["hand_crops_checked"] == 2.0
    assert res_pass.metrics["hand_crops_failed"] == 0.0

    # Hand 2 has featureless bread-roll fingers & nails on palm -> must fail cleanly
    llm_fail = _FakeVisionLLM(
        hand_verdicts=[
            HandCropVerdict(handedness="left", surface="back", passed=True, score=0.90),
            HandCropVerdict(
                handedness="right",
                surface="palm",
                finger_count=5,
                thumb_and_fingers_valid=True,
                nails_and_knuckles_valid=False,
                natural_grip=True,
                passed=False,
                score=0.30,
                issue="featureless bread-roll fingers with nails on palm pads",
                fix="Render distinct knuckles and clean palm pads without nails.",
            ),
        ]
    )
    res_fail = hand_crop_check(VisionJudge(llm_fail), img, boxes, hard=True, hard_min=0.60)
    assert res_fail.status is CheckStatus.FAILED
    assert res_fail.hard is True
    assert "bread-roll" in res_fail.detail
    assert res_fail.fix_hint and "knuckles" in res_fail.fix_hint
    assert res_fail.metrics["hand_crops_failed"] == 1.0


def test_hand_crop_check_skips_gracefully_on_unsupported_images_or_llm_error() -> None:
    img = np.full((360, 640, 3), 100, dtype=np.uint8)
    boxes = [HandBox(100, 100, 180, 180)]

    judge_unsup = VisionJudge(_FakeVisionLLM(hand_error=ImagesNotSupportedError("text only")))
    res_unsup = hand_crop_check(judge_unsup, img, boxes)
    assert res_unsup.status is CheckStatus.SKIPPED
    assert judge_unsup.disabled_for_unsupported_images is True

    judge_err = VisionJudge(_FakeVisionLLM(hand_error=LLMError("bad json")))
    res_err = hand_crop_check(judge_err, img, boxes, transient_retries=0)
    assert res_err.status is CheckStatus.SKIPPED


def test_image_qc_runs_hand_crop_gate_and_handles_stylized_hands_detail_fallback(
    tmp_path: Path,
) -> None:
    still_path, _ = _make_still(tmp_path)
    manifest = Manifest(
        title="Hands",
        duration=3.0,
        fps=24,
        visual_bible=VisualBible(style="clay stop-motion animation", is_realistic_style=False),
        character=Character(name="Lead", appearance="clay figurine character"),
        shots=[],
    )
    qc_cfg = QCConfig(
        image=ImageQCConfig(hand_crop_check=True, hand_crop_hard=True, hand_crop_hard_min=0.60)
    )
    video_cfg = VideoConfig(width=1280, height=720, fps=24)

    # Stylized hands-detail shot where detector finds 0 human hands -> falls back to full frame
    llm = _FakeVisionLLM(
        hand_verdicts=[
            HandCropVerdict(
                handedness="left",
                surface="palm",
                finger_count=1,
                thumb_and_fingers_valid=False,
                passed=False,
                score=0.25,
                issue="thumb-only stub hand missing remaining fingers",
                fix="Show a complete hand with thumb and four separated fingers.",
            )
        ]
    )
    detector = _StubHandDetector(boxes=[])
    iqc = ImageQC(
        qc_cfg, video_cfg, face_analyzer=None, vision=VisionJudge(llm), hand_detector=detector
    )
    report = iqc.evaluate(still_path, _make_shot(hands_detail=True), manifest, reference=None)
    assert not report.passed
    hand_check = next(c for c in report.checks if c.name == "hand_anatomy_crop")
    assert hand_check.status is CheckStatus.FAILED
    assert "thumb-only stub" in hand_check.detail
    assert llm.hand_calls == 1
    assert any("stylized" in str(b.get("text", "")).lower() for b in llm.last_hand_content)


def test_image_qc_skips_hand_crop_when_full_frame_vision_already_hard_failed(
    tmp_path: Path,
) -> None:
    still_path, _ = _make_still(tmp_path)
    manifest = Manifest(
        title="SkipAfterFail",
        duration=3.0,
        fps=24,
        character=Character(name="Lead", appearance="singer"),
        shots=[],
    )
    qc_cfg = QCConfig(
        skip_vision_on_hard_fail=True,
        image=ImageQCConfig(hand_crop_check=True, hand_crop_hard=True),
    )
    video_cfg = VideoConfig(width=1280, height=720, fps=24)
    llm = _FakeVisionLLM(
        full_verdict=VisionVerdict(
            spec_match=0.2,
            artifact_free=0.9,
            character_match=0.9,
            issues=["wrong location"],
            fix="fix set",
        )
    )
    detector = _StubHandDetector(boxes=[HandBox(100, 100, 200, 200)])
    iqc = ImageQC(
        qc_cfg, video_cfg, face_analyzer=None, vision=VisionJudge(llm), hand_detector=detector
    )
    report = iqc.evaluate(still_path, _make_shot(hands_detail=False), manifest, reference=None)
    assert not report.passed
    assert llm.hand_calls == 0
    assert detector.calls == 0
    hand_check = next(c for c in report.checks if c.name == "hand_anatomy_crop")
    assert hand_check.status is CheckStatus.SKIPPED


# ---------------------------------------------------------------------------
# 5. Blind peer review & QA audit regression tests (H1-H3, M1-M5, LOW-1..6)
# ---------------------------------------------------------------------------


def test_h1_hand_anatomy_crop_enables_in_place_still_repair(tmp_path: Path) -> None:
    from mvdirector.config import RetryConfig
    from mvdirector.models import AssetState, Attempt, RetryStrategy
    from mvdirector.retry import RetryPolicy

    still_path, _ = _make_still(tmp_path)
    manifest = Manifest(
        title="Repair",
        duration=3.0,
        fps=24,
        character=Character(name="Lead", appearance="singer"),
        shots=[],
    )
    qc_cfg = QCConfig(image=ImageQCConfig(hand_crop_check=True, hand_crop_hard=True))
    video_cfg = VideoConfig(width=1280, height=720, fps=24)
    llm = _FakeVisionLLM(
        hand_verdicts=[
            HandCropVerdict(
                handedness="right",
                surface="back",
                thumb_and_fingers_valid=False,
                passed=False,
                score=0.30,
                issue="fused fingers",
                fix="Separate fingers cleanly.",
            )
        ]
    )
    detector = _StubHandDetector(boxes=[HandBox(200, 200, 320, 320)])
    iqc = ImageQC(
        qc_cfg, video_cfg, face_analyzer=None, vision=VisionJudge(llm), hand_detector=detector
    )
    shot = _make_shot(hands_detail=False)
    report = iqc.evaluate(still_path, shot, manifest, reference=None)
    assert not report.passed

    state = AssetState(
        attempts_allowed=3,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=7,
                prompt="singer holding mic",
                path=str(still_path),
                qc=report,
            )
        ],
    )
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=42, llm=None)
    assert policy.can_repair_still(state) is True


def test_h2_mediapipe_hand_detector_lifecycle_and_thread_safe_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import threading
    import types

    closed_count = 0
    detect_calls = 0

    class _FakeLandmark:
        def __init__(self, x: float, y: float) -> None:
            self.x = x
            self.y = y

    class _FakeLandmarker:
        def __init__(self) -> None:
            self.closed = False

        def detect(self, _mp_img: object) -> object:
            nonlocal detect_calls
            if self.closed:
                raise RuntimeError("use-after-close")
            detect_calls += 1
            return types.SimpleNamespace(
                hand_landmarks=[
                    # Valid hand + offscreen hand (M4)
                    [_FakeLandmark(0.2, 0.2), _FakeLandmark(0.4, 0.5)],
                    [_FakeLandmark(1.05, 0.4), _FakeLandmark(1.2, 0.6)],
                ],
                handedness=[
                    [types.SimpleNamespace(score=0.91)],
                    [types.SimpleNamespace(score=0.80)],
                ],
            )

        def close(self) -> None:
            nonlocal closed_count
            self.closed = True
            closed_count += 1

    fake_mp = types.ModuleType("mediapipe")
    fake_mp.Image = lambda image_format, data: (image_format, data)  # type: ignore[attr-defined]
    fake_mp.ImageFormat = types.SimpleNamespace(SRGB="SRGB")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    det = MediaPipeHandDetector(max_hands=4)
    fake_lm = _FakeLandmarker()
    det._landmarker = fake_lm

    img = np.zeros((400, 600, 3), dtype=np.uint8)
    boxes = det.detect(img)
    # M4: offscreen landmarks (>1.0) dropped; only in-bounds hand kept
    assert len(boxes) == 1
    assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2) == (120, 80, 240, 200)
    assert boxes[0].confidence == pytest.approx(0.91)

    # Concurrent detect() + close() stress: never raises use-after-close
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            for _ in range(25):
                det.detect(img)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    det.close()
    t1.join()
    t2.join()
    assert not errors
    assert closed_count == 1
    assert det.detect(img) == []  # no zombie re-init after close()


def test_h2_image_qc_and_quality_gates_close_owned_hand_detector() -> None:
    from mvdirector.qc.factory import QualityGates
    from mvdirector.qc.video import VideoQC

    closed_external = 0
    closed_internal = 0

    class _TrackableDetector:
        def __init__(self, *, is_external: bool) -> None:
            self._ext = is_external

        def detect(self, image: np.ndarray) -> list[HandBox]:
            return []

        def close(self) -> None:
            nonlocal closed_external, closed_internal
            if self._ext:
                closed_external += 1
            else:
                closed_internal += 1

    qc_cfg = QCConfig(image=ImageQCConfig(hand_crop_check=True))
    video_cfg = VideoConfig()
    ext = _TrackableDetector(is_external=True)
    iqc_ext = ImageQC(qc_cfg, video_cfg, None, None, hand_detector=ext)
    iqc_ext.close()
    assert closed_external == 0  # caller-owned detector not closed by ImageQC

    iqc_int = ImageQC(qc_cfg, video_cfg, None, None)
    iqc_int._hand_detector = _TrackableDetector(is_external=False)  # type: ignore[assignment]
    gates = QualityGates(
        image=iqc_int,
        video=VideoQC(qc_cfg, video_cfg, None, None, None),
        face_analyzer=None,
        hand_detector=ext,
        hand_crop_enabled=True,
        vision_enabled=True,
    )
    active, skipped_list = gates.check_summary()
    assert "hand_anatomy_crop" in active
    assert not any(name == "hand_anatomy_crop" for name, _ in skipped_list)
    gates.close()
    assert closed_internal == 1
    assert closed_external == 1


def test_h3_m2_m3_m5_escape_hatches_short_circuit_and_verdict_coercion(tmp_path: Path) -> None:
    import base64
    import io

    from PIL import Image as PILImage

    # M5: null issue/fix, uppercase enums, control characters, bool finger_count
    coerced = HandCropVerdict.model_validate(
        {
            "handedness": "Left",
            "surface": "PALM",
            "finger_count": True,
            "issue": None,
            "fix": "Clean\x00fix\x1btext",
            "passed": True,
            "score": 0.92,
        }
    )
    assert coerced.handedness == "left"
    assert coerced.surface == "palm"
    assert coerced.finger_count is None
    assert coerced.issue == ""
    assert coerced.fix == "Clean fix text"

    # M5: boolean failure with contradictory high score caps CheckResult.score below hard_min
    img = np.zeros((1400, 1400, 3), dtype=np.uint8)
    llm_contradict = _FakeVisionLLM(
        hand_verdicts=[
            HandCropVerdict(
                hand_visible=False,
                passed=True,
                score=0.20,  # H3: non-hand false positive must be ignored
            ),
            HandCropVerdict(
                hand_visible=True,
                thumb_and_fingers_valid=False,
                passed=False,
                score=0.90,  # contradictory high score
            ),
        ]
    )
    res_cap = hand_crop_check(
        VisionJudge(llm_contradict),
        img,
        [HandBox(50, 50, 250, 250), HandBox(500, 500, 1100, 1100)],
        hard=False,
        hard_min=0.60,
        stylized=True,
    )
    assert res_cap.status is CheckStatus.FAILED
    assert res_cap.score is not None and res_cap.score <= 0.45
    assert res_cap.metrics["hand_crops_checked"] == 1.0
    assert "nails" not in (res_cap.fix_hint or "").lower()  # stylized fallback fix hint

    # M1: large crop (600px box * 1.9 pad = 1140px) encoded above MAX_IMAGE_SIDE=1024
    img_blocks = [b for b in llm_contradict.last_hand_content if b.get("type") == "image"]
    raw_bytes = base64.standard_b64decode(img_blocks[0]["source"]["data"])
    with PILImage.open(io.BytesIO(raw_bytes)) as decoded:
        assert max(decoded.size) > 1024

    # H3: all crops marked hand_visible=False -> SKIPPED cleanly (no false fail)
    llm_fp = _FakeVisionLLM(hand_verdicts=[HandCropVerdict(hand_visible=False, passed=False)])
    res_fp = hand_crop_check(VisionJudge(llm_fp), img, [HandBox(100, 100, 220, 220)])
    assert res_fp.status is CheckStatus.SKIPPED

    # M3: unavailable detector reports real reason instead of "no hands large enough"
    res_unavail = hand_crop_check(
        VisionJudge(_FakeVisionLLM()),
        img,
        [],
        unavailable_reason="mediapipe missing",
    )
    assert res_unavail.status is CheckStatus.SKIPPED
    assert "mediapipe missing" in res_unavail.detail

    # M2: vision=None short-circuits before calling hand detector
    still_path, _ = _make_still(tmp_path)
    manifest = Manifest(
        title="NoVision",
        duration=3.0,
        fps=24,
        character=Character(name="Lead", appearance="singer"),
        shots=[],
    )
    det = _StubHandDetector(boxes=[HandBox(100, 100, 220, 220)])
    iqc_nov = ImageQC(
        QCConfig(image=ImageQCConfig(hand_crop_check=True)),
        VideoConfig(width=1280, height=720, fps=24),
        face_analyzer=None,
        vision=None,
        hand_detector=det,
    )
    rep = iqc_nov.evaluate(still_path, _make_shot(hands_detail=False), manifest, reference=None)
    assert det.calls == 0
    hc = next(c for c in rep.checks if c.name == "hand_anatomy_crop")
    assert hc.status is CheckStatus.SKIPPED


def test_qa_sliver_adversarial_and_telemetry_integration() -> None:
    from mvdirector import calibrate, report
    from mvdirector.qc.vision import _BLIND_AUDITOR_SYSTEM, _BLIND_OBSERVER_SYSTEM

    img = np.zeros((400, 600, 3), dtype=np.uint8)
    # M4: 2px-wide border sliver rejected even when height >= min_box_px
    assert crop_hand_boxes(img, [HandBox(598, 100, 600, 250)], min_box_px=32) == []
    # LOW-5: invalid dedup_iou & NaN confidence handled safely
    assert crop_hand_boxes(img, [HandBox(50, 50, 150, 150)], dedup_iou=0.0) == []
    assert crop_hand_boxes(img, [HandBox(50, 50, 150, 150)], dedup_iou=float("nan")) == []
    nan_boxes = [
        HandBox(50, 50, 150, 150, confidence=float("nan")),
        HandBox(250, 50, 350, 150, confidence=0.8),
    ]
    assert len(crop_hand_boxes(img, nan_boxes, min_box_px=32)) == 2

    # LOW-1 & LOW-4: blind rubric parity + calibrate/report telemetry wiring
    assert "pause-test hand-anatomy" in _BLIND_OBSERVER_SYSTEM
    assert "pause-test hand-anatomy" in _BLIND_AUDITOR_SYSTEM
    assert "hand_crops_checked" in calibrate._IGNORED_METRICS
    assert "hand_crops_failed" in calibrate._IGNORED_METRICS
    assert "min_hand_score" in calibrate.METRIC_CONFIG
    assert "hand_anatomy_crop" in report._CHECK_ORDER


def test_enlarge_crop_for_judge_upscales_small_crops_and_keeps_large_ones() -> None:
    # Review fix: image encoding only downscales, so small hand crops must be enlarged first.
    from mvdirector.qc.hands import enlarge_crop_for_judge

    small = np.zeros((40, 30, 3), dtype=np.uint8)
    small[10:30, 5:25] = 200
    big = enlarge_crop_for_judge(small)
    assert big.shape == (448, 336, 3) and big.dtype == np.uint8
    assert int(big[224, 168, 0]) > 150  # content preserved, not padded
    large = np.zeros((600, 500, 3), dtype=np.uint8)
    assert enlarge_crop_for_judge(large) is large or enlarge_crop_for_judge(large).shape == (
        600,
        500,
        3,
    )
    assert enlarge_crop_for_judge(np.zeros((0, 0, 3), dtype=np.uint8)).shape == (0, 0, 3)


def test_hand_crop_check_sends_enlarged_crops_to_the_judge() -> None:
    from mvdirector.qc.common import hand_crop_check

    seen: list[tuple[int, int]] = []

    class _Judge:
        disabled_reason: str | None = None

        def judge_hand_crops(
            self, crops: list[np.ndarray], *, stylized: bool = False
        ) -> list[HandCropVerdict]:
            seen.extend((c.shape[0], c.shape[1]) for c in crops)
            return [HandCropVerdict() for _ in crops]

    img = np.full((360, 640, 3), 90, dtype=np.uint8)
    box = HandBox(x1=100, y1=100, x2=136, y2=140, confidence=0.9)
    result = hand_crop_check(_Judge(), img, [box])  # type: ignore[arg-type]
    assert result.status.value == "passed"
    assert seen and min(max(h, w) for h, w in seen) >= 448


def test_mediapipe_detector_tiles_large_frames_for_small_hands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review fix: a hand too small for the full-frame palm detector is found on a tile,
    # mapped back to frame coordinates, deduplicated, and tile-edge truncations are dropped.
    import sys
    import types

    class _Lm:
        def __init__(self, x: float, y: float) -> None:
            self.x, self.y = x, y

    calls: list[tuple[int, int]] = []

    class _Landmarker:
        def detect(self, mp_img: tuple[str, np.ndarray]) -> object:
            data = mp_img[1]
            h, w = data.shape[:2]
            calls.append((w, h))
            if (w, h) == (1280, 720):  # full frame: only the large hand
                hands = [[_Lm(0.70, 0.60), _Lm(0.85, 0.90)]]
            elif data[0, 0, 0] == 1:  # top-left tile (marked pixel): small hand + an edge hit
                hands = [[_Lm(0.10, 0.10), _Lm(0.14, 0.16)], [_Lm(0.95, 0.40), _Lm(1.0, 0.5)]]
            else:  # other tiles re-see the large hand (dedup) or nothing
                hands = [[_Lm(0.55, 0.40), _Lm(0.78, 0.85)]] if data[-1, -1, 0] == 2 else []
            return types.SimpleNamespace(
                hand_landmarks=hands,
                handedness=[[types.SimpleNamespace(score=0.9)] for _ in hands],
            )

        def close(self) -> None:
            pass

    fake_mp = types.ModuleType("mediapipe")
    fake_mp.Image = lambda image_format, data: (image_format, data)  # type: ignore[attr-defined]
    fake_mp.ImageFormat = types.SimpleNamespace(SRGB="SRGB")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    det = MediaPipeHandDetector(max_hands=4)
    det._landmarker = _Landmarker()

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[0, 0, 0] = 1
    img[-1, -1, 0] = 2
    boxes = det.detect(img)
    assert len(calls) == 5  # full frame + 2x2 tiles of 853x480
    assert (1280, 720) in calls and (853, 480) in calls
    coords = sorted((b.x1, b.y1, b.x2, b.y2) for b in boxes)
    # Large hand from the full frame, plus the small top-left hand mapped from tile coords.
    assert coords == [(85, 48, 120, 77), (896, 432, 1088, 648)]

    small = np.zeros((400, 600, 3), dtype=np.uint8)
    calls.clear()
    det.detect(small)
    assert len(calls) == 1  # small frames are not tiled


def test_hand_crop_check_and_image_qc_default_to_advisory_until_opted_hard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import resources

    from mvdirector.config import QC_PROFILE_PRESETS, RetryConfig, load_config
    from mvdirector.models import AssetState, Attempt, RetryStrategy
    from mvdirector.retry import RetryPolicy

    still_path, arr = _make_still(tmp_path)
    boxes = [HandBox(200, 200, 320, 320)]
    failing_verdict = HandCropVerdict(
        handedness="right",
        surface="back",
        finger_count=6,
        thumb_and_fingers_valid=False,
        passed=False,
        score=0.25,
        issue="extra finger visible on grip",
        fix="Render five natural separated fingers.",
    )

    # Direct helper call defaults to advisory (hard=False, weight=0.0).
    direct = hand_crop_check(
        VisionJudge(_FakeVisionLLM(hand_verdicts=[failing_verdict])),
        arr,
        boxes,
    )
    assert direct.status is CheckStatus.FAILED
    assert direct.hard is False
    assert direct.weight == 0.0
    assert direct.metrics["hand_crops_checked"] == 1.0
    assert direct.metrics["hand_crops_failed"] == 1.0

    # End-to-end ImageQC with hand_crop_check=True and default hand_crop_hard (False):
    # failing hand crop is recorded for calibration telemetry without failing the still.
    manifest = Manifest(
        title="AdvisoryHands",
        duration=3.0,
        fps=24,
        character=Character(name="Lead", appearance="singer"),
        shots=[],
    )
    qc_cfg = QCConfig(image=ImageQCConfig(hand_crop_check=True))
    assert qc_cfg.image.hand_crop_hard is False
    video_cfg = VideoConfig(width=1280, height=720, fps=24)
    iqc = ImageQC(
        qc_cfg,
        video_cfg,
        face_analyzer=None,
        vision=VisionJudge(_FakeVisionLLM(hand_verdicts=[failing_verdict])),
        hand_detector=_StubHandDetector(boxes=boxes),
    )
    report = iqc.evaluate(still_path, _make_shot(hands_detail=False), manifest, reference=None)
    assert report.passed is True
    hand_check = next(c for c in report.checks if c.name == "hand_anatomy_crop")
    assert hand_check.status is CheckStatus.FAILED
    assert hand_check.hard is False
    assert hand_check.weight == 0.0
    assert "extra finger" in hand_check.detail
    assert hand_check.fix_hint and "five natural" in hand_check.fix_hint
    assert hand_check.metrics["hand_crops_failed"] == 1.0

    # Because the still passed, retry repair is not triggered.
    state = AssetState(
        attempts_allowed=3,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=11,
                prompt="performer holding mic",
                path=str(still_path),
                qc=report,
            )
        ],
    )
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=42, llm=None)
    assert policy.can_repair_still(state) is False

    # Starter template documents and resolves to the advisory default across all QC profiles.
    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.delenv("MVD_LLM_URL", raising=False)
    template_res = resources.files("mvdirector") / "templates" / "project.yaml"
    template_text = template_res.read_text(encoding="utf-8")
    assert "hand_crop_hard: false" in template_text
    with resources.as_file(template_res) as tpl_path:
        tpl_cfg = load_config(tpl_path, environ={})
    assert tpl_cfg.qc.image.hand_crop_check is False
    assert tpl_cfg.qc.image.hand_crop_hard is False

    from mvdirector import api

    for profile in sorted(QC_PROFILE_PRESETS):
        proj_dir = tmp_path / f"init_{profile}"
        api.init_project(proj_dir, qc_profile=profile)
        loaded = load_config(proj_dir / "project.yaml", environ={})
        assert loaded.qc.image.hand_crop_check is False
        assert loaded.qc.image.hand_crop_hard is False
