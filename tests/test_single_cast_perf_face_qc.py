# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for face and sharpness QC on single-cast vs multi-cast manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import (
    AssetState,
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.qc.faces import Face, IdentityReference
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionVerdict


class _StubFaceAnalyzer:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = faces

    def faces(self, _image: np.ndarray) -> list[Face]:
        return list(self._faces)


class _CountingVisionJudge:
    disabled_reason: str | None = None

    def __init__(self, verdict: VisionVerdict) -> None:
        self._verdict = verdict
        self.calls = 0

    def judge(self, *_args: Any, **_kwargs: Any) -> VisionVerdict:
        self.calls += 1
        return self._verdict


def _write_sharp_still(path: Path, size: tuple[int, int] = (640, 360)) -> Path:
    rng = np.random.default_rng(17)
    arr = rng.integers(20, 235, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _write_blurry_still(path: Path, size: tuple[int, int] = (640, 360)) -> Path:
    arr = np.full((size[1], size[0], 3), 128, dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _make_shot(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    camera_angle: str = "eye-level",
    still_prompt: str = "Performer standing on stage in warm spotlight facing camera.",
    character: str | None = None,
    characters: list[str] | None = None,
    singers: list[str] | None = None,
) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=shot_type,
        framing=framing,
        camera_angle=camera_angle,
        still_prompt=still_prompt,
        setting="Stage",
        character=character,
        characters=list(characters or []),
        singers=list(singers or []),
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        still=AssetState(attempts_allowed=4),
        video=AssetState(attempts_allowed=4),
    )


def _make_manifest(shot: Shot, *, cast_mode: str) -> Manifest:
    lead = Character(name="Vocalist", appearance="Performer in a dark tailored coat.")
    companion = Character(name="Instrumentalist", appearance="Musician in a linen shirt.")
    bible = VisualBible(
        style="35mm naturalistic cinema",
        settings=[SetDesign(name="Stage", description="Timber concert stage under warm lamps.")],
    )
    if cast_mode == "legacy_solo":
        return Manifest(
            title="Legacy Solo Track",
            duration=30.0,
            fps=24,
            character=lead,
            visual_bible=bible,
            shots=[shot],
        )
    if cast_mode == "single_cast":
        return Manifest(
            title="Named Single-Cast Track",
            duration=30.0,
            fps=24,
            characters={"lead": lead},
            visual_bible=bible,
            shots=[shot],
        )
    if cast_mode == "multi_cast":
        return Manifest(
            title="Ensemble Track",
            duration=30.0,
            fps=24,
            characters={"lead": lead, "companion": companion},
            visual_bible=bible,
            shots=[shot],
        )
    raise ValueError(f"Unknown cast_mode: {cast_mode}")


def _make_identity_ref(path: Path, embedding: list[float]) -> IdentityReference:
    ref_face = Face(
        height_fraction=0.35,
        embedding=np.asarray(embedding, dtype=np.float64),
        confidence=0.98,
    )
    return IdentityReference(_StubFaceAnalyzer([ref_face]), path)


@pytest.mark.parametrize("cast_mode", ["legacy_solo", "single_cast"])
def test_single_cast_performance_shot_enforces_face_present_and_face_sharpness_hint(
    tmp_path: Path,
    cast_mode: str,
) -> None:
    """Single-cast manifests with unset shot cast still enforce face checks on PERFORMANCE shots."""
    sharp_img = _write_sharp_still(tmp_path / "sharp.png")
    blurry_img = _write_blurry_still(tmp_path / "blurry.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        character=None,
        characters=[],
        singers=[],
    )
    manifest = _make_manifest(shot, cast_mode=cast_mode)
    assert len(manifest.visible_characters(shot)) == 1

    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(sharp_img, shot, manifest, None, expected_size=(640, 360))
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.FAILED and fp.hard is True
    assert fp.detail == "no face detected"
    assert vision.calls == 0
    assert not report.passed

    blurry_report = qc.evaluate(blurry_img, shot, manifest, None, expected_size=(640, 360))
    sharp_check = next(c for c in blurry_report.checks if c.name == "sharpness")
    assert sharp_check.status is CheckStatus.FAILED
    assert sharp_check.fix_hint == "Ask for sharp focus on the singer's face."


def test_single_cast_performance_shot_runs_face_framing_and_identity_checks(tmp_path: Path) -> None:
    """Single-cast manifest PERFORMANCE shots run face_framing and identity end-to-end."""
    still_img = _write_sharp_still(tmp_path / "still.png")
    ref_img = _write_sharp_still(tmp_path / "ref.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        character=None,
        characters=[],
        singers=[],
    )
    manifest = _make_manifest(shot, cast_mode="single_cast")
    ref = _make_identity_ref(ref_img, [1.0, 0.0, 0.0, 0.0])

    # 1. Oversize face fails deterministic face_framing hard before Vision QC.
    oversize_vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    oversize_face = Face(
        height_fraction=0.55,
        embedding=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        confidence=0.96,
    )
    rep_oversize = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([oversize_face]),
        oversize_vision,  # type: ignore[arg-type]
    ).evaluate(still_img, shot, manifest, ref, reference_image=ref_img, expected_size=(640, 360))
    assert next(c for c in rep_oversize.checks if c.name == "face_present").status is (
        CheckStatus.PASSED
    )
    ff = next(c for c in rep_oversize.checks if c.name == "face_framing")
    assert ff.status is CheckStatus.FAILED and ff.hard is True
    assert oversize_vision.calls == 0
    assert not rep_oversize.passed

    # 2. Well-framed face with mismatched embedding fails deterministic identity hard.
    wrong_id_vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    wrong_id_face = Face(
        height_fraction=0.16,
        embedding=np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        confidence=0.96,
    )
    rep_wrong_id = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([wrong_id_face]),
        wrong_id_vision,  # type: ignore[arg-type]
    ).evaluate(still_img, shot, manifest, ref, reference_image=ref_img, expected_size=(640, 360))
    assert next(c for c in rep_wrong_id.checks if c.name == "face_present").status is (
        CheckStatus.PASSED
    )
    assert next(c for c in rep_wrong_id.checks if c.name == "face_framing").status is (
        CheckStatus.PASSED
    )
    ident_fail = next(c for c in rep_wrong_id.checks if c.name == "identity")
    assert ident_fail.status is CheckStatus.FAILED and ident_fail.hard is True
    assert wrong_id_vision.calls == 0
    assert not rep_wrong_id.passed

    # 3. Well-framed face with matching embedding passes all deterministic face checks and vision.
    ok_vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.92, artifact_free=0.94, character_match=0.93)
    )
    matching_face = Face(
        height_fraction=0.16,
        embedding=np.asarray([0.99, 0.14, 0.0, 0.0], dtype=np.float64),
        confidence=0.96,
    )
    rep_ok = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([matching_face]),
        ok_vision,  # type: ignore[arg-type]
    ).evaluate(still_img, shot, manifest, ref, reference_image=ref_img, expected_size=(640, 360))
    for check_name in ("face_present", "face_framing", "identity"):
        assert next(c for c in rep_ok.checks if c.name == check_name).status is CheckStatus.PASSED
    assert ok_vision.calls == 1
    assert rep_ok.passed


def test_single_cast_performance_nonfrontal_exemption_still_applies(tmp_path: Path) -> None:
    """Explicit non-frontal cues on single-cast PERFORMANCE shots still skip face checks."""
    sharp_img = _write_sharp_still(tmp_path / "rear.png")
    blurry_img = _write_blurry_still(tmp_path / "rear_blurry.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        camera_angle="rear view",
        still_prompt="Performer seen from behind walking across a mist-lit harbor pier.",
        character=None,
        characters=[],
        singers=[],
    )
    manifest = _make_manifest(shot, cast_mode="single_cast")
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.91, artifact_free=0.93, character_match=0.89)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(sharp_img, shot, manifest, None, expected_size=(640, 360))
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.SKIPPED
    assert "rear-view" in fp.detail
    assert vision.calls == 1
    assert report.passed

    blurry_report = qc.evaluate(blurry_img, shot, manifest, None, expected_size=(640, 360))
    sharp_check = next(c for c in blurry_report.checks if c.name == "sharpness")
    assert sharp_check.status is CheckStatus.FAILED
    assert sharp_check.fix_hint == (
        "Ask for crisp, sharp focus on the primary subject and focal details."
    )


def test_multi_cast_empty_cast_performance_shot_defers_to_vision_and_nonface_hint(
    tmp_path: Path,
) -> None:
    """Multi-cast manifests (len >= 2) with empty shot cast defer PERFORMANCE face checks."""
    sharp_img = _write_sharp_still(tmp_path / "empty_stage.png")
    blurry_img = _write_blurry_still(tmp_path / "empty_stage_blurry.png")
    ref_img = _write_sharp_still(tmp_path / "ref.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Atmospheric view of an empty rehearsal studio with resting instruments.",
        character=None,
        characters=[],
        singers=[],
    )
    manifest = _make_manifest(shot, cast_mode="multi_cast")
    ref = _make_identity_ref(ref_img, [1.0, 0.0, 0.0, 0.0])
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.93, artifact_free=0.95, character_match=None)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(
        sharp_img, shot, manifest, ref, reference_image=ref_img, expected_size=(640, 360)
    )
    for check_name in ("face_present", "face_framing", "identity"):
        chk = next(c for c in report.checks if c.name == check_name)
        assert chk.status is CheckStatus.SKIPPED
        assert "empty cast" in chk.detail
    assert vision.calls == 1
    assert report.passed

    blurry_report = qc.evaluate(
        blurry_img, shot, manifest, ref, reference_image=ref_img, expected_size=(640, 360)
    )
    sharp_check = next(c for c in blurry_report.checks if c.name == "sharpness")
    assert sharp_check.status is CheckStatus.FAILED
    assert sharp_check.fix_hint == (
        "Ask for crisp, sharp focus on the primary subject and focal details."
    )


@pytest.mark.parametrize(
    ("character", "characters", "singers"),
    [
        ("lead", [], []),
        (None, ["companion"], []),
        (None, [], ["lead"]),
    ],
)
def test_multi_cast_assigned_performance_shot_enforces_face_checks(
    tmp_path: Path,
    character: str | None,
    characters: list[str],
    singers: list[str],
) -> None:
    """Populating any cast field in a multi-cast manifest re-enables PERFORMANCE face QC."""
    sharp_img = _write_sharp_still(tmp_path / "assigned.png")
    blurry_img = _write_blurry_still(tmp_path / "assigned_blurry.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        character=character,
        characters=characters,
        singers=singers,
    )
    manifest = _make_manifest(shot, cast_mode="multi_cast")
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(sharp_img, shot, manifest, None, expected_size=(640, 360))
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.FAILED and fp.hard is True
    assert vision.calls == 0
    assert not report.passed

    blurry_report = qc.evaluate(blurry_img, shot, manifest, None, expected_size=(640, 360))
    sharp_check = next(c for c in blurry_report.checks if c.name == "sharpness")
    assert sharp_check.status is CheckStatus.FAILED
    assert sharp_check.fix_hint == "Ask for sharp focus on the singer's face."


@pytest.mark.parametrize("cast_mode", ["single_cast", "multi_cast"])
def test_lipsync_shot_with_empty_shot_cast_always_enforces_face_present(
    tmp_path: Path,
    cast_mode: str,
) -> None:
    """LIPSYNC shots enforce face_present and face sharpness hints regardless of cast count."""
    sharp_img = _write_sharp_still(tmp_path / "lipsync.png")
    blurry_img = _write_blurry_still(tmp_path / "lipsync_blurry.png")
    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        character=None,
        characters=[],
        singers=[],
    )
    manifest = _make_manifest(shot, cast_mode=cast_mode)
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(sharp_img, shot, manifest, None, expected_size=(640, 360))
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.FAILED and fp.hard is True
    assert vision.calls == 0
    assert not report.passed

    blurry_report = qc.evaluate(blurry_img, shot, manifest, None, expected_size=(640, 360))
    sharp_check = next(c for c in blurry_report.checks if c.name == "sharpness")
    assert sharp_check.status is CheckStatus.FAILED
    assert sharp_check.fix_hint == "Ask for sharp focus on the singer's face."


@pytest.mark.parametrize("cast_mode", ["single_cast", "multi_cast"])
def test_broll_shot_uses_no_people_and_nonface_sharpness_hint(
    tmp_path: Path,
    cast_mode: str,
) -> None:
    """BROLL shots use no_people rather than singer face checks across single/multi-cast."""
    sharp_img = _write_sharp_still(tmp_path / "broll.png")
    blurry_img = _write_blurry_still(tmp_path / "broll_blurry.png")
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_prompt="Raindrops rippling across an empty rooftop puddle under city lamps.",
        character=None,
        characters=[],
        singers=[],
    )
    manifest = _make_manifest(shot, cast_mode=cast_mode)
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.92, artifact_free=0.94, character_match=None)
    )

    rep_clean = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([]),
        vision,  # type: ignore[arg-type]
    ).evaluate(sharp_img, shot, manifest, None, expected_size=(640, 360))
    check_names = {c.name for c in rep_clean.checks}
    assert "no_people" in check_names
    assert "face_present" not in check_names
    assert next(c for c in rep_clean.checks if c.name == "no_people").status is CheckStatus.PASSED
    assert rep_clean.passed

    rep_person = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([Face(height_fraction=0.20, confidence=0.95)]),
        _CountingVisionJudge(
            VisionVerdict(spec_match=0.92, artifact_free=0.94, character_match=None)
        ),  # type: ignore[arg-type]
    ).evaluate(sharp_img, shot, manifest, None, expected_size=(640, 360))
    no_people = next(c for c in rep_person.checks if c.name == "no_people")
    assert no_people.status is CheckStatus.FAILED and no_people.hard is True
    assert not rep_person.passed

    blurry_report = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([]),
        vision,  # type: ignore[arg-type]
    ).evaluate(blurry_img, shot, manifest, None, expected_size=(640, 360))
    sharp_check = next(c for c in blurry_report.checks if c.name == "sharpness")
    assert sharp_check.status is CheckStatus.FAILED
    assert sharp_check.fix_hint == (
        "Ask for crisp, sharp focus on the primary subject and focal details."
    )
