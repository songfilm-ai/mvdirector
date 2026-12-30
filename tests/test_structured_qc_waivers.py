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

    # 4. Solo WIDE with is_distant_subject=False must NOT relax max_face_fraction by 1.6x.
    s_solo_wide = _make_shot(
        framing=Framing.WIDE,
        still_scene="Elena stands alone in a sunlit stone plaza.",
        spec_kwargs={"is_distant_subject": False},
    )
    assert _is_context_relaxed_wide(_make_manifest(s_solo_wide), s_solo_wide, Framing.WIDE) is False

    # 5. Background set_dressing (portraits, paintings, screen door) must NOT exempt duplicated
    # prominent faces when expected_extra_faces is unset on a multi-character manifest.
    s_decor = _make_shot(
        framing=Framing.MEDIUM,
        still_scene="Elena stands calmly beside the window.",
        spec_kwargs={},
    ).model_copy(update={"character": "lead", "characters": ["lead"]})
    m_decor = _make_manifest(s_decor, characters=two_cast)
    m_decor.visual_bible.settings[0].set_dressing = [
        "framed oil paintings",
        "vintage portraits",
        "weathered screen door",
    ]
    rep_decor = qc_two.evaluate(img_path, s_decor, m_decor, None, expected_size=(640, 360))
    assert any(
        c.name == "face_present" and c.status is CheckStatus.FAILED for c in rep_decor.checks
    )

    # 6. singing_only=True distinguishes a human lead singer from a stylized background dancer.
    mixed_cast = {
        "lead": Character(name="Elena", appearance="Woman in wool coat."),
        "bot": Character(
            name="Automaton",
            appearance="Porcelain dancer.",
            is_nonhuman_or_stylized=True,
        ),
    }
    s_mixed = _make_shot(framing=Framing.MEDIUM).model_copy(
        update={"character": "lead", "characters": ["lead", "bot"], "singers": ["lead"]}
    )
    m_mixed = _make_manifest(s_mixed, characters=mixed_cast)
    assert _has_nonhuman_face(m_mixed, s_mixed, singing_only=False) is True
    assert _has_nonhuman_face(m_mixed, s_mixed, singing_only=True) is False


def test_wave3_raw_override_overlay_and_legacy_darkening_boundaries(tmp_path: Path) -> None:
    from mvdirector.models import RawPromptOverride
    from mvdirector.planning.compiled import compile_shot_for_qc
    from mvdirector.planning.resolver import PromptOverlay

    cfg = ProjectConfig()
    gate = VideoQC(cfg.qc, cfg.video, None, None, None)

    # 1. RawPromptOverride(bypass_structured_render=True) ignores stale lighting_change even when
    # compiled is None.
    raw_shot = _make_shot(
        motion_action="Steady hallway walk.",
        spec_kwargs={"lighting_change": "darken"},
    )
    raw_shot.raw_override = RawPromptOverride(
        still="Bright daylight alley.",
        motion="Performer walks calmly under steady daylight.",
        bypass_structured_render=True,
    )
    res_raw = gate._color_exposure_drift_check(_exposure_clip(0.05), raw_shot, compiled=None)
    assert res_raw is not None and res_raw.status is CheckStatus.FAILED

    # 2. PromptOverlay(motion_action_replace=...) sets compiled.motion_matches_spec=False and
    # invalidates stale spec.lighting_change='darken'.
    ov_shot = _make_shot(
        motion_action="Lights fade to black.",
        spec_kwargs={"lighting_change": "darken"},
    )

    class _MotionReplaceHook:
        def resolve_overlays(self, _m: Any, _s: Any, _c: Any) -> list[PromptOverlay]:
            return [
                PromptOverlay(
                    priority=1,
                    source="retry_rewrite",
                    motion_action_replace="Performer stands under steady constant lamps.",
                )
            ]

    compiled_ov = compile_shot_for_qc(
        _make_manifest(ov_shot),
        ov_shot,
        overlay_hook=_MotionReplaceHook(),
    )
    assert compiled_ov.motion_matches_spec is False
    res_ov = gate._color_exposure_drift_check(_exposure_clip(0.05), ov_shot, compiled=compiled_ov)
    assert res_ov is not None and res_ov.status is CheckStatus.FAILED

    # 3. Legacy _LEGACY_DARKENING_RE does NOT waive crush-to-black on static gaze prose.
    for static_gaze in (
        "She stares into darkness across the empty porch.",
        "He gazes into the shadows beside the doorway.",
    ):
        gaze_shot = _make_shot(motion_action=static_gaze)
        res_gaze = gate._color_exposure_drift_check(_exposure_clip(0.05), gaze_shot)
        assert res_gaze is not None and res_gaze.status is CheckStatus.FAILED, static_gaze

    # 4. Stale still.prompt_override invalidates expected_extra_faces=True on ImageQC.
    img_path = tmp_path / "override.png"
    rng = np.random.default_rng(19)
    Image.fromarray(rng.integers(20, 230, size=(360, 640, 3), dtype=np.uint8)).save(img_path)

    class _TwoFaces:
        def faces(self, image: Any) -> list[Face]:
            return [
                Face(height_fraction=0.22, confidence=0.96),
                Face(height_fraction=0.20, confidence=0.95),
            ]

    two_cast = {
        "lead": Character(name="Elena", appearance="Woman in wool coat."),
        "partner": Character(name="Marcus", appearance="Man in linen jacket."),
    }
    ov_img_shot = _make_shot(
        framing=Framing.MEDIUM,
        still_scene="Elena performs before a bustling festival crowd.",
        spec_kwargs={"expected_extra_faces": True},
    ).model_copy(update={"character": "lead", "characters": ["lead"]})
    ov_img_shot.still.prompt_override = "Elena stands alone in a bare sunlit room."
    rep_ov_img = ImageQC(QCConfig(), VideoConfig(), _TwoFaces(), None).evaluate(  # type: ignore[arg-type]
        img_path,
        ov_img_shot,
        _make_manifest(ov_img_shot, characters=two_cast),
        None,
        expected_size=(640, 360),
    )
    assert any(
        c.name == "face_present" and c.status is CheckStatus.FAILED for c in rep_ov_img.checks
    )
