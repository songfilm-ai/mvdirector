# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Wave 3 (SF-116): structured ShotSpec & Character signals driving deterministic QC waivers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mvdirector import media
from mvdirector.config import ProjectConfig, QCConfig, VideoConfig
from mvdirector.models import (
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    MotionFacts,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    shot_prose_fingerprint,
)
from mvdirector.qc.image import Face, ImageQC, _has_nonhuman_face, _is_context_relaxed_wide
from mvdirector.qc.video import VideoQC


def _make_shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM_CLOSE,
    still_scene: str = "Performer stands in a quiet sunlit room.",
    motion_action: str = "Performer glances slowly across the room.",
    spec_kwargs: dict[str, Any] | None = None,
) -> Shot:
    spec = ShotSpec(
        framing=framing,
        still_scene=still_scene,
        motion_action=motion_action,
        **(spec_kwargs or {}),
    )
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=shot_type,
        framing=framing,
        setting="Main Set",
        still_prompt=still_scene,
        motion_prompt=motion_action,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        spec=spec,
    )


def _make_manifest(
    shot: Shot,
    *,
    character: Character | None = None,
    characters: dict[str, Character] | None = None,
    style: str = "35mm naturalistic film.",
) -> Manifest:
    lead = character or Character(name="Elena", appearance="Woman in dark wool coat.")
    return Manifest(
        title="Wave 3 QC Waivers Test",
        duration=8.0,
        fps=24,
        character=lead,
        characters=characters or {},
        visual_bible=VisualBible(
            style=style,
            palette="Warm ochre and cool slate.",
            settings=[
                SetDesign(
                    name="Main Set",
                    is_exterior=False,
                    description="Quiet wooden rehearsal room.",
                )
            ],
        ),
        shots=[shot],
    )


def _exposure_clip(scale_end: float) -> list[np.ndarray]:
    base = np.full((48, 48, 3), 120, dtype=np.uint8)
    end_val = int(np.clip(round(120 * scale_end), 0, 255))
    end = np.full((48, 48, 3), end_val, dtype=np.uint8)
    return [base.copy() for _ in range(5)] + [end.copy() for _ in range(7)]


def test_video_qc_lighting_change_precedence_and_stale_override_guard() -> None:
    cfg = ProjectConfig()
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)

    # 1. Typed lighting_change='moving_source' waives both darken and brighten without prose words.
    moving = _make_shot(
        motion_action="Performer shifts beside the amber fixture.",
        spec_kwargs={"lighting_change": "moving_source"},
    )
    assert (
        gate._color_exposure_drift_check(_exposure_clip(0.05), moving).status is CheckStatus.PASSED
    )  # type: ignore[union-attr]
    assert (
        gate._color_exposure_drift_check(_exposure_clip(3.5), moving).status is CheckStatus.PASSED
    )  # type: ignore[union-attr]

    # 2. Typed lighting_change='none' blocks waivers even if legacy prose says "fade to black".
    steady = _make_shot(
        motion_action="Shadows fade to black while strobe lights flash.",
        spec_kwargs={"lighting_change": "none"},
    )
    assert (
        gate._color_exposure_drift_check(_exposure_clip(0.05), steady).status is CheckStatus.FAILED
    )  # type: ignore[union-attr]
    assert (
        gate._color_exposure_drift_check(_exposure_clip(3.5), steady).status is CheckStatus.FAILED
    )  # type: ignore[union-attr]

    # 3. Stale guard: prompt_override diverging from spec.motion_action ignores lighting_change.
    overridden = _make_shot(
        motion_action="Original steady motion.",
        spec_kwargs={"lighting_change": "darken"},
    )
    overridden.video.prompt_override = "Performer walks calmly down a steady hallway."
    assert (
        gate._color_exposure_drift_check(_exposure_clip(0.05), overridden).status  # type: ignore[union-attr]
        is CheckStatus.FAILED
    )


def test_video_qc_expected_oscillation_and_expected_open_mouth_precedence(
    tmp_path: Path, monkeypatch: Any
) -> None:
    cfg = ProjectConfig()
    rng = np.random.default_rng(7)
    canvas = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    offsets = [0, 6, 0, 6, 0, 6, 0, 6, 0, 6, 0, 6]
    jitter_frames = [
        np.roll(np.roll(canvas, off, axis=1), off // 2, axis=0) for off in offsets for _ in range(2)
    ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=128, height=128, fps=24.0, duration=4.0, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: jitter_frames)
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)

    # expected_oscillation=True waives motion_smoothness even without oscillation prose keywords.
    osc_true = _make_shot(
        motion_action="Performer moves in rhythm across the platform.",
        spec_kwargs={"expected_oscillation": True},
    )
    rep_true = gate.evaluate(
        tmp_path / "v.mp4",
        osc_true,
        _make_manifest(osc_true),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    assert any(c.name == "temporal" for c in rep_true.checks)
    assert all(c.name != "motion_smoothness" for c in rep_true.checks)

    # expected_oscillation=False strictly enforces smoothness even if prose says "headbanging".
    osc_false = _make_shot(
        motion_action="Performer is headbanging and dancing wildly.",
        spec_kwargs={"expected_oscillation": False},
    )
    rep_false = gate.evaluate(
        tmp_path / "v.mp4",
        osc_false,
        _make_manifest(osc_false),
        tmp_path / "a.wav",
        None,
        expected_size=(128, 128),
    )
    ms_false = next(c for c in rep_false.checks if c.name == "motion_smoothness")
    assert ms_false.status is CheckStatus.FAILED

    # expected_open_mouth=True waives mouth_leak; expected_open_mouth=False enforces it.
    class _FlapMouth:
        def track(self, frames: list[np.ndarray]) -> np.ndarray:
            return np.array([0.05, 0.05, 0.05, 0.25, 0.30, 0.28, 0.27, 0.29, 0.26], dtype=float)

    gate_m = VideoQC(cfg.qc, cfg.video, None, _FlapMouth(), None)  # type: ignore[arg-type]
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(9)]

    om_true = _make_shot(
        motion_action="Performer raises chin toward the bright sky.",
        spec_kwargs={"expected_open_mouth": True},
    )
    assert gate_m._mouth_leak_check(frames, om_true) is None

    om_false = _make_shot(
        motion_action="Performer laughs and shouts with open mouth.",
        spec_kwargs={"expected_open_mouth": False},
    )
    chk_false = gate_m._mouth_leak_check(frames, om_false)
    assert chk_false is not None and chk_false.status is CheckStatus.FAILED

    # Fresh MotionFacts(speaks=True) waives when expected_open_mouth is unset.
    s_txt, m_txt = "Performer looks over shoulder.", "Delivers spoken ad-lib line."
    om_facts = _make_shot(
        still_scene=s_txt,
        motion_action=m_txt,
        spec_kwargs={
            "motion_facts": MotionFacts(
                prose_hash=shot_prose_fingerprint(s_txt, m_txt),
                speaks=True,
            )
        },
    )
    assert gate_m._mouth_leak_check(frames, om_facts) is None


def test_image_qc_nonhuman_flag_expected_extra_faces_and_wide_context(tmp_path: Path) -> None:
    img_path = tmp_path / "still.png"
    rng = np.random.default_rng(11)
    Image.fromarray(rng.integers(20, 230, size=(360, 640, 3), dtype=np.uint8)).save(img_path)

    # 1. Character.is_nonhuman_or_stylized=True skips missing human face check without keywords.
    stylized_char = Character(
        name="Vesper",
        appearance="Luminous origami heron with geometric paper wings.",
        is_nonhuman_or_stylized=True,
    )
    s_nonhuman = _make_shot(framing=Framing.MEDIUM)
    m_nonhuman = _make_manifest(s_nonhuman, character=stylized_char)
    assert _has_nonhuman_face(m_nonhuman, s_nonhuman) is True

    class _NoFaces:
        def faces(self, image: Any) -> list[Face]:
            return []

    qc_none = ImageQC(QCConfig(), VideoConfig(), _NoFaces(), None)  # type: ignore[arg-type]
    rep_nh = qc_none.evaluate(img_path, s_nonhuman, m_nonhuman, None, expected_size=(640, 360))
    assert any(c.name == "face_present" and c.status is CheckStatus.SKIPPED for c in rep_nh.checks)

    # 2. ShotSpec.expected_extra_faces=True exempts extra prominent faces without prose words;
    # expected_extra_faces=False strictly rejects extra faces even if prose says "crowd".
    class _TwoFaces:
        def faces(self, image: Any) -> list[Face]:
            return [
                Face(height_fraction=0.22, confidence=0.96),
                Face(height_fraction=0.20, confidence=0.95),
            ]

    qc_two = ImageQC(QCConfig(), VideoConfig(), _TwoFaces(), None)  # type: ignore[arg-type]
    two_cast = {
        "lead": Character(name="Elena", appearance="Woman in dark wool coat."),
        "partner": Character(name="Marcus", appearance="Man in linen jacket."),
    }

    s_allow = _make_shot(
        framing=Framing.MEDIUM,
        still_scene="Elena stands under amber lights beside a timber doorway.",
        spec_kwargs={"expected_extra_faces": True},
    ).model_copy(update={"character": "lead", "characters": ["lead"]})
    rep_allow = qc_two.evaluate(
        img_path,
        s_allow,
        _make_manifest(s_allow, characters=two_cast),
        None,
        expected_size=(640, 360),
    )
    assert any(
        c.name == "face_present" and c.status is CheckStatus.PASSED for c in rep_allow.checks
    )

    s_forbid = _make_shot(
        framing=Framing.MEDIUM,
        still_scene="Elena performs before a cheering crowd and mirrors.",
        spec_kwargs={"expected_extra_faces": False},
    ).model_copy(update={"character": "lead", "characters": ["lead"]})
    rep_forbid = qc_two.evaluate(
        img_path,
        s_forbid,
        _make_manifest(s_forbid, characters=two_cast),
        None,
        expected_size=(640, 360),
    )
    assert any(
        c.name == "face_present" and c.status is CheckStatus.FAILED for c in rep_forbid.checks
    )

    # 3. _is_context_relaxed_wide uses typed ensemble_stage/expected_extra_faces/is_distant_subject.
    s_wide = _make_shot(
        framing=Framing.WIDE,
        still_scene="Elena stands on an illuminated wooden floor.",
        spec_kwargs={"ensemble_stage": True},
    )
    assert _is_context_relaxed_wide(_make_manifest(s_wide), s_wide, Framing.WIDE) is True
    assert (
        _is_context_relaxed_wide(_make_manifest(s_wide), s_wide, Framing.WIDE, is_distant=True)
        is False
    )
