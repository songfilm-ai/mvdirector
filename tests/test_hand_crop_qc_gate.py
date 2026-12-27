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
from mvdirector.qc.hands import HandBox, crop_hand_boxes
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
    assert cfg.hand_crop_hard is True
    assert cfg.hand_crop_hard_min == 0.60
    assert cfg.hand_crop_min_box_px == 32
    assert cfg.hand_crop_max_crops == 4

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
