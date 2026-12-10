# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for non-lip-sync face gating and undersize framing tolerance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import (
    AssetKind,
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
from mvdirector.qc.faces import Face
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
    rng = np.random.default_rng(13)
    arr = rng.integers(20, 235, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _make_shot(
    *,
    shot_id: str = "s001",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM_CLOSE,
    camera_angle: str = "",
    still_prompt: str = "Performer standing on stage in moody tungsten light.",
    character: str | None = None,
    characters: list[str] | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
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
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        still=AssetState(attempts_allowed=4),
        video=AssetState(attempts_allowed=4),
    )


def _make_manifest(
    shot: Shot,
    *,
    style: str = "35mm naturalistic cinema",
    multichar: bool = False,
) -> Manifest:
    char_a = Character(name="Vocalist", appearance="Performer in a dark tailored coat.")
    char_b = Character(name="Instrumentalist", appearance="Musician in a linen shirt.")
    bible = VisualBible(
        style=style,
        settings=[SetDesign(name="Stage", description="An empty timber stage under warm lamps.")],
    )
    if multichar:
        return Manifest(
            title="Ensemble Track",
            duration=30.0,
            fps=24,
            characters={"vocalist": char_a, "instrumentalist": char_b},
            visual_bible=bible,
            shots=[shot],
        )
    return Manifest(
        title="Solo Track",
        duration=30.0,
        fps=24,
        character=char_a,
        visual_bible=bible,
        shots=[shot],
    )


# ---------------------------------------------------------------------------
# Fix 4a: Non-lip-sync face_present / face_framing gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("framing", "camera_angle", "still_prompt"),
    [
        # Rear / behind / back-view via camera_angle or prose
        (Framing.MEDIUM_CLOSE, "rear view", "Performer standing near a rain-streaked window."),
        (Framing.MEDIUM, "over-the-shoulder", "Looking down a dim subway platform."),
        (
            Framing.MEDIUM,
            "rear three-quarter",
            "Musician tuning an acoustic guitar by stage light.",
        ),
        (Framing.CLOSE_UP, "behind", "Performer facing the glowing horizon."),
        (Framing.WIDE, "", "Walking away from the camera down an empty neon corridor."),
        (Framing.MEDIUM, "", "Seen from the back as mist drifts across the harbor dock."),
        # Silhouette via camera_angle
        (Framing.MEDIUM, "backlit silhouette", "Performer standing in a bright doorway."),
        (Framing.CLOSE_UP, "silhouette", "Dark outline framed against crimson stage haze."),
        # Strict profile via camera_angle or prose
        (Framing.CLOSE_UP, "strict side profile", "Performer illuminated by cool blue rim light."),
        (Framing.MEDIUM_CLOSE, "profile", "Vocalist standing beside an upright piano."),
        (Framing.CLOSE_UP, "90-degree profile", "Warm amber sidelight across cheekbones."),
        (Framing.MEDIUM, "side-on", "Standing motionless in a tiled gallery hallway."),
        (Framing.CLOSE_UP, "", "Close-up in strict side profile lit by warm streetlamp glow."),
        # Occluded / head-down via camera_angle or prose
        (Framing.MEDIUM_CLOSE, "occluded", "Performer standing behind drifting stage smoke."),
        (Framing.CLOSE_UP, "head down", "Sitting quietly at a wooden workbench."),
        (Framing.MEDIUM_CLOSE, "", "Face cast in deep shadow beneath a low wool cap brim."),
        (Framing.CLOSE_UP, "", "Hood pulled low over eyes while standing in falling snow."),
        (Framing.MEDIUM_CLOSE, "", "Viewed through frosted glass in a steam-filled conservatory."),
        (Framing.MEDIUM, "", "Head bowed low over an old brass metronome in quiet thought."),
        # Overhead via camera_angle
        (Framing.WIDE, "bird's-eye", "Performer standing in the center of a stone courtyard."),
        (Framing.MEDIUM, "top-down", "Seated beside scattered sheet music on a studio floor."),
        # Distant wide via camera_angle or extreme wide prose
        (Framing.WIDE, "distant wide", "Performer standing beside a concrete seawall."),
        (Framing.MEDIUM, "extreme wide", "Lone figure standing under vast twilight clouds."),
        (Framing.WIDE, "", "Extreme wide shot across a desert canyon with a lone figure."),
        # Non-face macro / insert shots in CLOSE_UP
        (Framing.CLOSE_UP, "insert", "Muddy leather boots stepping onto wet cobblestones."),
        (Framing.CLOSE_UP, "macro detail", "Brass tuning pegs glinting under stage spotlights."),
        (Framing.CLOSE_UP, "", "Extreme close-up insert of fingertips on piano keys, no face."),
        (Framing.CLOSE_UP, "", "Macro detail shot of rain droplets sliding down a brass horn."),
    ],
)
def test_non_lipsync_nonfrontal_occluded_distant_and_insert_skip_face_present(
    tmp_path: Path,
    framing: Framing,
    camera_angle: str,
    still_prompt: str,
) -> None:
    img = _write_sharp_still(tmp_path / "still.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=framing,
        camera_angle=camera_angle,
        still_prompt=still_prompt,
    )
    manifest = _make_manifest(shot)
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.90, artifact_free=0.92, character_match=0.88)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(img, shot, manifest, None, expected_size=(640, 360))
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.SKIPPED
    assert vision.calls == 1
    assert report.passed


def test_non_lipsync_empty_cast_in_multichar_manifest_skips_face_checks(tmp_path: Path) -> None:
    img = _write_sharp_still(tmp_path / "empty_cast.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Atmospheric view of an empty rehearsal studio with instruments resting.",
        character=None,
        characters=[],
    )
    manifest = _make_manifest(shot, multichar=True)
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.92, artifact_free=0.94, character_match=None)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(img, shot, manifest, None, expected_size=(640, 360))
    assert next(c for c in report.checks if c.name == "face_present").status is CheckStatus.SKIPPED
    assert next(c for c in report.checks if c.name == "face_framing").status is CheckStatus.SKIPPED
    assert report.passed


def test_non_lipsync_partial_detection_defers_undersize_but_keeps_oversize_hard_fail(
    tmp_path: Path,
) -> None:
    img = _write_sharp_still(tmp_path / "partial.png")
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.90, artifact_free=0.92, character_match=0.88)
    )

    # Strict profile performance close-up with small partial face detection (15% < 30%) ->
    # undersize face_framing is deferred/skipped rather than failing or dragging score down.
    profile_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        camera_angle="strict side profile",
        still_prompt="Close-up in side profile beside a rain-streaked window.",
    )
    rep_prof = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([Face(height_fraction=0.15, confidence=0.9)]),
        vision,  # type: ignore[arg-type]
    ).evaluate(img, profile_shot, _make_manifest(profile_shot), None, expected_size=(640, 360))
    assert next(c for c in rep_prof.checks if c.name == "face_present").status is CheckStatus.PASSED
    assert (
        next(c for c in rep_prof.checks if c.name == "face_framing").status is CheckStatus.SKIPPED
    )
    assert rep_prof.passed

    # Distant wide performance shot with oversized foreground cutout (18% > 10%) -> hard-fails.
    distant_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        camera_angle="distant wide",
        still_prompt="Wide architectural shot of a tiny figure crossing an empty plaza.",
    )
    rep_cutout = ImageQC(
        QCConfig(),
        VideoConfig(width=640, height=360),
        _StubFaceAnalyzer([Face(height_fraction=0.18, confidence=0.95)]),
        vision,  # type: ignore[arg-type]
    ).evaluate(img, distant_shot, _make_manifest(distant_shot), None, expected_size=(640, 360))
    ff_cutout = next(c for c in rep_cutout.checks if c.name == "face_framing")
    assert ff_cutout.status is CheckStatus.FAILED and ff_cutout.hard
    assert not rep_cutout.passed


@pytest.mark.parametrize(
    ("shot_type", "framing", "camera_angle", "still_prompt"),
    [
        # Lip-sync MUST still enforce face_present even with non-frontal/occluded cues
        (ShotType.LIPSYNC, Framing.CLOSE_UP, "strict side profile", "Close-up singing in profile."),
        (ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, "rear view", "Over-the-shoulder singing shot."),
        (
            ShotType.LIPSYNC,
            Framing.CLOSE_UP,
            "occluded",
            "Hood pulled low over eyes while singing.",
        ),
        (ShotType.LIPSYNC, Framing.CLOSE_UP, "insert", "Close-up of hands holding a microphone."),
        (ShotType.LIPSYNC, Framing.WIDE, "distant wide", "Tiny distant singer on stage."),
        # Standard frontal / three-quarter PERFORMANCE shots MUST still enforce face_present
        (ShotType.PERFORMANCE, Framing.CLOSE_UP, "eye-level", "Frontal portrait in warm light."),
        (
            ShotType.PERFORMANCE,
            Framing.MEDIUM_CLOSE,
            "low three-quarter",
            "Performer standing on stage looking slightly off-lens.",
        ),
        (
            ShotType.PERFORMANCE,
            Framing.MEDIUM_CLOSE,
            "3/4 profile",
            "Three-quarter portrait under cool studio light.",
        ),
        (
            ShotType.PERFORMANCE,
            Framing.MEDIUM,
            "high oblique",
            "Performer standing beside a vintage amplifier.",
        ),
        # Non-CLOSE_UP insert keeps face_present enforcement
        (
            ShotType.PERFORMANCE,
            Framing.MEDIUM,
            "",
            "Medium shot, insert of hands strumming an acoustic guitar on a porch.",
        ),
        # Insert camera_angle cannot waive an explicit portrait prompt
        (
            ShotType.PERFORMANCE,
            Framing.CLOSE_UP,
            "insert",
            "Close-up portrait of the vocalist's face under stage lights.",
        ),
    ],
)
def test_lipsync_and_standard_frontal_or_three_quarter_portraits_still_enforce_face_present(
    tmp_path: Path,
    shot_type: ShotType,
    framing: Framing,
    camera_angle: str,
    still_prompt: str,
) -> None:
    img = _write_sharp_still(tmp_path / "missing_face.png")
    shot = _make_shot(
        shot_type=shot_type,
        framing=framing,
        camera_angle=camera_angle,
        still_prompt=still_prompt,
    )
    manifest = _make_manifest(shot)
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=640, height=360), _StubFaceAnalyzer([]), vision)  # type: ignore[arg-type]

    report = qc.evaluate(img, shot, manifest, None, expected_size=(640, 360))
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.FAILED and fp.hard
    assert not report.passed
    assert vision.calls == 0


# ---------------------------------------------------------------------------
# Fix 4c: Narrow soft-tolerance band on undersize face_framing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("framing", "near_miss_frac", "too_small_frac"),
    [
        (Framing.CLOSE_UP, 0.285, 0.25),
        (Framing.MEDIUM_CLOSE, 0.165, 0.14),
        (Framing.MEDIUM, 0.075, 0.05),
        (Framing.WIDE, 0.021, 0.01),
    ],
)
def test_undersize_face_framing_softens_only_in_narrow_band_with_high_vision_score(
    tmp_path: Path,
    framing: Framing,
    near_miss_frac: float,
    too_small_frac: float,
) -> None:
    img = _write_sharp_still(tmp_path / f"{framing.value}.png", size=(1280, 704))
    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=framing,
        still_prompt=f"{framing.value.replace('_', ' ')} shot of singer performing.",
    )
    manifest = _make_manifest(shot)

    # 1. Near-miss undersize + high Vision QC score -> softens hard=False and passes.
    high_vis = _CountingVisionJudge(
        VisionVerdict(spec_match=0.88, artifact_free=0.90, character_match=0.86)
    )
    rep_pass = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([Face(height_fraction=near_miss_frac, confidence=0.95)]),
        high_vis,  # type: ignore[arg-type]
    ).evaluate(img, shot, manifest, None, expected_size=(1280, 704))
    ff_pass = next(c for c in rep_pass.checks if c.name == "face_framing")
    assert high_vis.calls == 1
    assert ff_pass.status is CheckStatus.FAILED and ff_pass.hard is False
    assert rep_pass.passed is True

    # 2. Near-miss undersize + mediocre Vision QC score (< 0.75) -> remains hard=True.
    mediocre_vis = _CountingVisionJudge(
        VisionVerdict(spec_match=0.65, artifact_free=0.60, character_match=0.60)
    )
    rep_low = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([Face(height_fraction=near_miss_frac, confidence=0.95)]),
        mediocre_vis,  # type: ignore[arg-type]
    ).evaluate(img, shot, manifest, None, expected_size=(1280, 704))
    ff_low = next(c for c in rep_low.checks if c.name == "face_framing")
    assert mediocre_vis.calls == 1
    assert ff_low.status is CheckStatus.FAILED and ff_low.hard is True
    assert not rep_low.passed

    # 3. Near-miss undersize + vision_character failure -> remains hard=True.
    bad_char_vis = _CountingVisionJudge(
        VisionVerdict(spec_match=0.90, artifact_free=0.92, character_match=0.25)
    )
    rep_char = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([Face(height_fraction=near_miss_frac, confidence=0.95)]),
        bad_char_vis,  # type: ignore[arg-type]
    ).evaluate(img, shot, manifest, None, expected_size=(1280, 704))
    ff_char = next(c for c in rep_char.checks if c.name == "face_framing")
    assert ff_char.status is CheckStatus.FAILED and ff_char.hard is True
    assert not rep_char.passed

    # 4. Near-miss undersize without Vision QC -> remains hard=True.
    rep_no_vis = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([Face(height_fraction=near_miss_frac, confidence=0.95)]),
        None,
    ).evaluate(img, shot, manifest, None, expected_size=(1280, 704))
    ff_no_vis = next(c for c in rep_no_vis.checks if c.name == "face_framing")
    assert ff_no_vis.status is CheckStatus.FAILED and ff_no_vis.hard is True
    assert not rep_no_vis.passed

    # 5. Below the narrow undersize tolerance band -> fast-fails BEFORE calling Vision QC.
    fast_fail_vis = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    rep_too_small = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([Face(height_fraction=too_small_frac, confidence=0.95)]),
        fast_fail_vis,  # type: ignore[arg-type]
    ).evaluate(img, shot, manifest, None, expected_size=(1280, 704))
    ff_small = next(c for c in rep_too_small.checks if c.name == "face_framing")
    assert fast_fail_vis.calls == 0
    assert ff_small.status is CheckStatus.FAILED and ff_small.hard is True
    assert not rep_too_small.passed


def test_undersize_two_shot_co_singer_never_softens(tmp_path: Path) -> None:
    img = _write_sharp_still(tmp_path / "duet.png", size=(1280, 704))
    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Medium close-up two-shot of both singers performing together.",
        character="vocalist",
        characters=["vocalist", "instrumentalist"],
    )
    shot.singers = ["vocalist", "instrumentalist"]
    manifest = _make_manifest(shot, multichar=True)
    high_vis = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    # Co-singer face (0.125) is below co_singer_minimum (0.18 * 0.75 = 0.135) -> fast-fails hard.
    rep = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([Face(height_fraction=0.22), Face(height_fraction=0.125)]),
        high_vis,  # type: ignore[arg-type]
    ).evaluate(img, shot, manifest, None, expected_size=(1280, 704))
    ff = next(c for c in rep.checks if c.name == "face_framing")
    assert high_vis.calls == 0
    assert ff.status is CheckStatus.FAILED and ff.hard is True
    assert not rep.passed


def test_insert_out_suffix_regex_avoids_quadratic_backtracking() -> None:
    import time

    from mvdirector.planning import prompts
    from mvdirector.qc import image as image_qc

    adversarial = " " * 5000 + "x"
    for pattern in (image_qc._INSERT_OUT_SUFFIX_RE, prompts._HANDS_EXCLUDE_OUT_SUFFIX_RE):
        t0 = time.perf_counter()
        assert pattern.search(adversarial) is None
        assert pattern.match(adversarial) is None
        assert (time.perf_counter() - t0) < 0.05


def test_face_present_skips_plural_silhouettes_and_small_in_frame_wide(tmp_path: Path) -> None:
    img = _write_sharp_still(tmp_path / "silhouette_group.png", size=(1280, 704))
    vis = _CountingVisionJudge(
        VisionVerdict(spec_match=0.92, artifact_free=0.92, character_match=0.90)
    )
    qc = ImageQC(
        QCConfig(),
        VideoConfig(),
        _StubFaceAnalyzer([]),  # zero detected faces
        vis,  # type: ignore[arg-type]
    )

    # 1. Plural dark backlit silhouettes (even with "frontal" in camera_angle) skip face_present.
    sil_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt=(
            "Wide low-angle backlit view from center: the trio are pure dark backlit silhouettes "
            "against the rising sun."
        ),
        camera_angle="low backlit frontal",
    )
    rep_sil = qc.evaluate(img, sil_shot, _make_manifest(sil_shot), None, expected_size=(1280, 704))
    fp_sil = next(c for c in rep_sil.checks if c.name == "face_present")
    assert fp_sil.status is CheckStatus.SKIPPED
    assert rep_sil.passed

    # 2. Wide shot with named subject "small in the frame" skips face_present when no face found.
    dist_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt=(
            "High wide shot across the grand hall: Maya, small in the frame, strides across the "
            "empty parquet floor beneath the chandeliers."
        ),
        camera_angle="high wide",
    )
    rep_dist = qc.evaluate(
        img, dist_shot, _make_manifest(dist_shot), None, expected_size=(1280, 704)
    )
    fp_dist = next(c for c in rep_dist.checks if c.name == "face_present")
    assert fp_dist.status is CheckStatus.SKIPPED
    assert rep_dist.passed

    # 3. Negative control: frontal performer with strap over shoulder and silhouetted background
    # crowd must STILL require face_present!
    frontal_crowd_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt=(
            "Medium frontal shot of the singer walking toward camera with a guitar strap over her "
            "shoulder; rows of deeply backlit featureless black silhouettes stand behind her."
        ),
        camera_angle="eye-level",
    )
    rep_front = qc.evaluate(
        img,
        frontal_crowd_shot,
        _make_manifest(frontal_crowd_shot),
        None,
        expected_size=(1280, 704),
    )
    fp_front = next(c for c in rep_front.checks if c.name == "face_present")
    assert fp_front.status is CheckStatus.FAILED and fp_front.hard is True
    assert not rep_front.passed


def test_wide_context_gating_and_soft_warning_diagnostic_retention(tmp_path: Path) -> None:
    from mvdirector.qc.common import vision_checks
    from mvdirector.qc.vision import VisionVerdict

    img = _write_sharp_still(tmp_path / "booth_wide.png", size=(1280, 704))
    vision = _CountingVisionJudge(
        VisionVerdict(spec_match=0.88, artifact_free=0.90, character_match=0.86)
    )

    # 1. Medium-wide / two-shot seated booth composition with 15% face height must NOT fast-fail
    # at deterministic face_framing before Vision QC runs.
    char_a = Character(name="Vocalist", appearance="Performer in a dark sweater.")
    char_b = Character(name="Listener", appearance="Companion in a tan jacket.")
    booth_shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.WIDE,
        still_prompt="Wide two-shot seated together across a cafe booth under warm pendant light.",
    ).model_copy(update={"characters": ["a", "b"], "character": "a"})
    booth_manifest = Manifest(
        title="Wide Context Test",
        duration=12.0,
        fps=24,
        character=char_a,
        characters={"a": char_a, "b": char_b},
        visual_bible=VisualBible(style="Cinema", palette="Warm", lighting="Practical lamps"),
        shots=[booth_shot],
    )
    rep_booth = ImageQC(
        QCConfig(),
        VideoConfig(width=1280, height=704),
        _StubFaceAnalyzer([Face(height_fraction=0.15, confidence=0.95)]),
        vision,  # type: ignore[arg-type]
    ).evaluate(img, booth_shot, booth_manifest, None, expected_size=(1280, 704))
    assert vision.calls == 1
    assert rep_booth.passed

    # 2. Distant solo wide shot at 18% still hard-fails before Vision QC!
    distant_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        camera_angle="distant wide",
        still_prompt="Distant wide establishing shot of a tiny figure on an empty cliff.",
    )
    vision_dist = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    rep_dist = ImageQC(
        QCConfig(),
        VideoConfig(width=1280, height=704),
        _StubFaceAnalyzer([Face(height_fraction=0.18, confidence=0.95)]),
        vision_dist,  # type: ignore[arg-type]
    ).evaluate(img, distant_shot, _make_manifest(distant_shot), None, expected_size=(1280, 704))
    assert vision_dist.calls == 0
    assert not rep_dist.passed
    assert any(c.name == "face_framing" and c.hard for c in rep_dist.checks)

    # 3. vision_checks keeps issues/fix_hint when passing score < 0.85, leaves >= 0.85 quiet.
    soft_judge = _CountingVisionJudge(
        VisionVerdict(
            spec_match=0.76,
            artifact_free=0.91,
            character_match=0.88,
            issues=["Slight placement drift near edge."],
            fix="Nudge prop slightly left.",
        )
    )
    vchecks = vision_checks(
        soft_judge,  # type: ignore[arg-type]
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        booth_shot,
        booth_manifest,
        AssetKind.STILL,
        hard_min=0.50,
        spec_hard_min=0.70,
        character_hard_min=0.40,
    )
    spec_check = next(c for c in vchecks if c.name == "vision_spec")
    art_check = next(c for c in vchecks if c.name == "vision_artifacts")
    assert spec_check.status is CheckStatus.PASSED
    assert "Slight placement drift" in spec_check.detail
    assert spec_check.fix_hint == "Nudge prop slightly left."
    assert art_check.detail == ""

    # 4. Rewritten prompt_override switching to distant wide disables context wide relaxation.
    overridden_shot = booth_shot.model_copy(
        update={
            "still": AssetState(
                attempts_allowed=4,
                prompt_override="Distant wide establishing view of a tiny lone figure.",
            )
        }
    )
    vision_override = _CountingVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    rep_override = ImageQC(
        QCConfig(),
        VideoConfig(width=1280, height=704),
        _StubFaceAnalyzer([Face(height_fraction=0.15, confidence=0.95)]),
        vision_override,  # type: ignore[arg-type]
    ).evaluate(img, overridden_shot, booth_manifest, None, expected_size=(1280, 704))
    assert vision_override.calls == 0
    assert not rep_override.passed
    assert any(c.name == "face_framing" and c.hard for c in rep_override.checks)
