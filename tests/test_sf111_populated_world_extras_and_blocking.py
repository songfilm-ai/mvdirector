# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for SF-111 (mvdirector half): typed inhabited-background defaults,
grounded character blocking prompt guidance, and Vision/Image QC compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    AudioSlice,
    CameraAnglePreset,
    Character,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    ProjectMode,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.planning.planner import SetReply, ShotCreative
from mvdirector.planning.renderer import (
    inhabited_background_clause,
    render_negative_prompt,
    render_semantic_qc_prompt,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import resolve_inhabited_background, resolve_shot_intent
from mvdirector.qc.image import Face, ImageQC
from mvdirector.qc.vision import _build_specification


def _make_shot(
    shot_id: str = "s01",
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.THREE_QUARTER,
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL,
    ots_shoulder: str = "",
    setting: str = "Harbor Cafe",
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    still_scene: str = "Nora leans an elbow on the sunlit brass counter, turning a ceramic cup.",
    inhabited_background: bool | None = None,
    expected_extra_faces: bool | None = None,
    is_uninhabited: bool | None = None,
    contains_people: bool | None = None,
    background_crowd_receding: bool = False,
) -> Shot:
    chars = ["lead"] if characters is None else list(characters)
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=shot_type,
        framing=framing,
        section="Verse 1",
        setting=setting,
        character=chars[0] if chars else None,
        characters=chars,
        singers=list(singers or ([] if shot_type is not ShotType.LIPSYNC else chars[:1])),
        ots_shoulder=ots_shoulder,  # type: ignore[arg-type]
        still_prompt=still_scene,
        motion_prompt="Nora lifts the ceramic cup and gazes across the terrace.",
        spec=ShotSpec(
            framing=framing,
            camera_angle=camera_angle,
            face_visibility=face_visibility,
            still_scene=still_scene,
            motion_action="Nora lifts the ceramic cup and gazes across the terrace.",
            inhabited_background=inhabited_background,
            expected_extra_faces=expected_extra_faces,
            is_uninhabited=is_uninhabited,
            contains_people=contains_people,
            background_crowd_receding=background_crowd_receding,
        ),
    )


def _make_manifest(
    shots: list[Shot],
    *,
    set_inhabited: bool | None = True,
    mode: ProjectMode = ProjectMode.STANDARD,
    characters: dict[str, Character] | None = None,
    setting_name: str = "Harbor Cafe",
) -> Manifest:
    cast = characters or {
        "lead": Character(
            name="Nora",
            appearance="Woman in her late twenties with auburn hair and olive linen jacket.",
        ),
        "companion": Character(
            name="Tariq",
            appearance="Man in his early thirties with curly dark hair and tan canvas overshirt.",
        ),
    }
    return Manifest(
        mode=mode,
        title="Morning Crossing",
        duration=12.0,
        fps=24,
        character=next(iter(cast.values())),
        characters=cast,
        visual_bible=VisualBible(
            style="Naturalistic 35mm photography with warm daylight grain.",
            palette="Warm ochre, coastal slate blue, weathered brass.",
            lighting="Soft morning sun slanting across glazed tiles.",
            settings=[
                SetDesign(
                    name=setting_name,
                    description="Open corner cafe terrace overlooking sunlit stone steps.",
                    is_exterior=True,
                    inhabited_background=set_inhabited,
                )
            ],
        ),
        shots=shots,
    )


# =============================================================================
# 1. Typed schema & LLM reply validation
# =============================================================================


def test_typed_inhabited_background_schema_roundtrip_and_reply_coercion() -> None:
    default_spec = ShotSpec(framing=Framing.MEDIUM)
    assert default_spec.inhabited_background is None
    assert "inhabited_background" not in default_spec.model_dump()

    explicit_spec = ShotSpec(framing=Framing.MEDIUM, inhabited_background=False)
    assert explicit_spec.model_dump()["inhabited_background"] is False
    assert ShotSpec.model_validate(explicit_spec.model_dump()).inhabited_background is False

    with pytest.raises(ValidationError):
        ShotSpec(framing=Framing.MEDIUM, inhabited_background="yes")  # type: ignore[arg-type]

    sd_default = SetDesign(name="Jazz Club")
    assert "inhabited_background" not in sd_default.model_dump()
    sd = SetDesign(name="Jazz Club", inhabited_background=True)
    assert sd.inhabited_background is True
    assert sd.model_dump()["inhabited_background"] is True
    with pytest.raises(ValidationError):
        SetDesign(name="Jazz Club", inhabited_background="yes")  # type: ignore[arg-type]

    set_reply = SetReply.model_validate({"name": "Plaza", "inhabited_background": "true"})
    assert set_reply.inhabited_background is True
    assert SetDesign(**set_reply.model_dump()).inhabited_background is True

    shot_reply = ShotCreative.model_validate(
        {
            "id": "s01",
            "type": "performance",
            "setting": "Harbor Cafe",
            "still_scene": "Nora leans on the rail.",
            "inhabited_background": "false",
        }
    )
    assert shot_reply.inhabited_background is False


# =============================================================================
# 2. Resolution precedence, suppressions, and prompt rendering
# =============================================================================


def test_communal_setting_populates_soft_focus_background_plane_on_narrative_and_broll() -> None:
    # Solo narrative MEDIUM shot inherits SetDesign.inhabited_background=True.
    s_solo = _make_shot("s01", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    # Multi-cast WIDE shot uses plural hero wording while keeping foreground identities clear.
    s_duo = _make_shot(
        "s02",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        characters=["lead", "companion"],
        still_scene="Nora leans against the brass counter while Tariq rests a notebook beside her.",
    )
    # Establishing WIDE B-roll on communal set inherits inhabited_background (not stamped empty).
    s_broll = _make_shot(
        "s03",
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.NONE,
        characters=[],
        still_scene="Sunlit corner cafe tables overlooking cobblestone harbor steps.",
    )
    manifest = _make_manifest([s_solo, s_duo, s_broll], set_inhabited=True)

    res_solo = resolve_shot_intent(manifest, s_solo, kind=AssetKind.STILL)
    assert res_solo.inhabited_background is True
    still_solo, _ = render_still_prompt_with_report(res_solo)
    assert "Soft-focus anonymous background figures" in still_solo
    assert "distinct from the sharply focused foreground subject" in still_solo
    assert "Soft-focus anonymous background figures" in render_semantic_qc_prompt(
        res_solo, kind=AssetKind.STILL
    )

    res_duo = resolve_shot_intent(manifest, s_duo, kind=AssetKind.STILL)
    assert res_duo.inhabited_background is True
    assert "sharply focused foreground subjects" in inhabited_background_clause(res_duo)
    still_duo, _ = render_still_prompt_with_report(res_duo)
    assert "All 2 named foreground performers" in still_duo
    assert "sole figures in frame" not in still_duo

    res_broll = resolve_shot_intent(manifest, s_broll, kind=AssetKind.STILL)
    assert res_broll.is_uninhabited_broll is False
    assert res_broll.inhabited_background is True
    still_broll, _ = render_still_prompt_with_report(res_broll)
    assert "uninhabited empty scene" not in still_broll.lower()
    assert "Soft-focus anonymous background figures" in still_broll
    neg_broll = render_negative_prompt(res_broll)
    assert "people" not in neg_broll.lower()


def test_solitude_overrides_private_sets_and_strict_suppressions() -> None:
    # 1. Explicit ShotSpec.inhabited_background=False overrides communal SetDesign=True.
    s_solitary = _make_shot(
        "s01", shot_type=ShotType.PERFORMANCE, framing=Framing.WIDE, inhabited_background=False
    )
    # 2. Explicit is_uninhabited=True on communal B-roll stays deserted/empty.
    s_deserted_broll = _make_shot(
        "s02",
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.NONE,
        characters=[],
        still_scene="Empty cafe tables after closing under damp dawn mist.",
        is_uninhabited=True,
    )
    # 3. Close-up B-roll prop insert on communal set stays uninhabited close-up.
    s_prop_cu = _make_shot(
        "s03",
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.NONE,
        characters=[],
        still_scene="Steaming ceramic espresso cup on weathered brass.",
    )
    # 4. LIPSYNC shot suppresses inhabited_background and records ClampRecord when forced True.
    s_lip = _make_shot(
        "s04",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        face_visibility=FaceVisibilityMode.FRONTAL,
        inhabited_background=True,
    )
    # 5. Solo CLOSE_UP PERFORMANCE suppresses inhabited_background.
    s_cu = _make_shot(
        "s05",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.FRONTAL,
        inhabited_background=True,
    )
    # 6. OTS shot suppresses inhabited_background.
    s_ots = _make_shot(
        "s06",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="right",
        characters=["lead", "companion"],
    )
    # 7. expected_extra_faces=False suppresses inhabited_background (no self-contradiction).
    s_no_extra = _make_shot(
        "s07",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        expected_extra_faces=False,
    )
    manifest = _make_manifest(
        [s_solitary, s_deserted_broll, s_prop_cu, s_lip, s_cu, s_ots, s_no_extra],
        set_inhabited=True,
    )

    for shot in (s_solitary, s_deserted_broll, s_prop_cu, s_lip, s_cu, s_ots, s_no_extra):
        res = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
        assert res.inhabited_background is False, f"{shot.id} should suppress inhabited_background"
        still_text, _ = render_still_prompt_with_report(res)
        assert "Soft-focus anonymous background figures" not in still_text

    assert resolve_shot_intent(
        manifest, s_deserted_broll, kind=AssetKind.STILL
    ).is_uninhabited_broll
    assert resolve_shot_intent(manifest, s_prop_cu, kind=AssetKind.STILL).is_uninhabited_broll

    res_lip = resolve_shot_intent(manifest, s_lip, kind=AssetKind.STILL)
    assert any(c.axis == "inhabited_background" and c.clamped_to == "false" for c in res_lip.clamps)

    # 8. Private/solitary set (set_inhabited=False) and Mix Mode never inject background extras.
    private_manifest = _make_manifest([_make_shot("p1")], set_inhabited=False)
    assert resolve_shot_intent(
        private_manifest, private_manifest.shots[0]
    ).inhabited_background is (False)
    assert (
        resolve_inhabited_background(
            ShotType.BROLL,
            Framing.WIDE,
            FaceVisibilityMode.NONE,
            spec_flag=True,
            set_flag=True,
            is_mix_mode=True,
        )
        is False
    )


# =============================================================================
# 3. Vision QC & Deterministic Image QC compatibility
# =============================================================================


def test_vision_qc_accepts_soft_focus_extras_while_preserving_strict_solo_clone_gates() -> None:
    s_communal_med = _make_shot("s01", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    s_communal_duo = _make_shot(
        "s02",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        characters=["lead", "companion"],
    )
    s_communal_cu = _make_shot(
        "s03",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.FRONTAL,
    )
    s_communal_lip = _make_shot(
        "s04",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        face_visibility=FaceVisibilityMode.FRONTAL,
    )
    s_solitary_med = _make_shot(
        "s05",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        inhabited_background=False,
    )
    manifest = _make_manifest(
        [s_communal_med, s_communal_duo, s_communal_cu, s_communal_lip, s_solitary_med],
        set_inhabited=True,
    )

    # Communal solo MEDIUM still: soft-focus background figures accepted, clones still hard-failed.
    spec_med_still = _build_specification(
        s_communal_med,
        manifest,
        kind=AssetKind.STILL,
        compiled=compile_shot_for_qc(manifest, s_communal_med, kind=AssetKind.STILL),
    )
    assert "Foreground solo parity (inhabited background):" in spec_med_still
    assert "soft-focus anonymous background figures" in spec_med_still.lower()
    assert "duplicated/cloned onto a second body" in spec_med_still
    assert "Solo cast parity: ONLY 1 performer" not in spec_med_still

    # Communal solo MEDIUM video (Frame-1 approved): temporal foreground parity, NOT strict solo.
    s_communal_med_approved = s_communal_med.model_copy(
        update={"still": AssetState(status=AssetStatus.PASSED, reviewer_approved=True)}
    )
    spec_med_vid = _build_specification(
        s_communal_med_approved,
        manifest,
        kind=AssetKind.VIDEO,
        compiled=compile_shot_for_qc(manifest, s_communal_med_approved, kind=AssetKind.VIDEO),
    )
    assert "Temporal foreground solo parity (frames 2 -> N only):" in spec_med_vid
    assert "Temporal solo parity (frames 2 -> N only):" not in spec_med_vid

    # Communal multi-character WIDE: allows soft-focus background figures without exact-count fail.
    spec_duo = _build_specification(
        s_communal_duo,
        manifest,
        kind=AssetKind.STILL,
        compiled=compile_shot_for_qc(manifest, s_communal_duo, kind=AssetKind.STILL),
    )
    assert "intentional soft-focus anonymous background figures" in spec_duo.lower()
    assert "EXACTLY 2 distinct named performers" not in spec_duo

    # Solo CLOSE_UP, LIPSYNC, and solitary MEDIUM keep strict SF-29 solo cast parity!
    for strict_shot in (s_communal_cu, s_communal_lip, s_solitary_med):
        spec_strict = _build_specification(
            strict_shot,
            manifest,
            kind=AssetKind.STILL,
            compiled=compile_shot_for_qc(manifest, strict_shot, kind=AssetKind.STILL),
        )
        assert "Solo cast parity: ONLY 1 performer" in spec_strict, strict_shot.id


def test_image_qc_exempts_communal_background_faces_without_relaxing_closeup_or_solitary(
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "still.png"
    rng = np.random.default_rng(7)
    Image.fromarray(rng.integers(30, 225, size=(360, 640, 3), dtype=np.uint8)).save(img_path)

    class _TwoFaces:
        def faces(self, image: Any) -> list[Face]:
            return [
                Face(height_fraction=0.22, confidence=0.96),
                Face(height_fraction=0.19, confidence=0.94),
            ]

    qc = ImageQC(QCConfig(), VideoConfig(), _TwoFaces(), None)  # type: ignore[arg-type]

    # Communal MEDIUM narrative shot: exempt from extra-face rejection.
    s_communal = _make_shot("s01", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    # Solitary override on same communal set: strictly rejects extra prominent face!
    s_solitary = _make_shot(
        "s02", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM, inhabited_background=False
    )
    # Solo CLOSE_UP on same communal set: strictly rejects extra prominent face!
    s_closeup = _make_shot(
        "s03",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.FRONTAL,
    )
    # LIPSYNC on same communal set: strictly rejects extra prominent face!
    s_lipsync = _make_shot(
        "s04",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        face_visibility=FaceVisibilityMode.FRONTAL,
    )
    manifest = _make_manifest([s_communal, s_solitary, s_closeup, s_lipsync], set_inhabited=True)

    rep_comm = qc.evaluate(img_path, s_communal, manifest, None, expected_size=(640, 360))
    assert any(c.name == "face_present" and c.status is CheckStatus.PASSED for c in rep_comm.checks)

    for strict_shot in (s_solitary, s_closeup, s_lipsync):
        rep = qc.evaluate(img_path, strict_shot, manifest, None, expected_size=(640, 360))
        assert any(
            c.name == "face_present" and c.status is CheckStatus.FAILED for c in rep.checks
        ), f"Expected face_present FAILED on {strict_shot.id}, got {rep.checks}"

    # Communal establishing B-roll skips no_people rejection; solitary B-roll still rejects faces!
    s_broll_comm = _make_shot(
        "b01",
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.NONE,
        characters=[],
        still_scene="Sunlit corner cafe tables overlooking harbor steps.",
    )
    s_broll_sol = _make_shot(
        "b02",
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.NONE,
        characters=[],
        still_scene="Empty cafe tables at dawn.",
        inhabited_background=False,
    )
    m_broll = _make_manifest([s_broll_comm, s_broll_sol], set_inhabited=True)
    rep_broll_comm = qc.evaluate(img_path, s_broll_comm, m_broll, None, expected_size=(640, 360))
    assert not any(
        c.name == "no_people" and c.status is CheckStatus.FAILED for c in rep_broll_comm.checks
    )
    rep_broll_sol = qc.evaluate(img_path, s_broll_sol, m_broll, None, expected_size=(640, 360))
    assert any(
        c.name == "no_people" and c.status is CheckStatus.FAILED for c in rep_broll_sol.checks
    )


# =============================================================================
# 4. Planner system prompts: grounded blocking, inhabited_background & word caps
# =============================================================================


def test_planner_system_prompts_steer_inhabited_background_and_grounded_blocking() -> None:
    bible = " ".join(prompts.BIBLE_SYSTEM.split())
    shots = " ".join(prompts.SHOTS_SYSTEM.split())

    assert len(prompts.BIBLE_SYSTEM.split()) < 600
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert "inhabited_background" in bible
    assert "inhabited_background" in shots
    assert "concrete physical action or environmental contact" in shots.lower()
    assert "standing-at-attention" in shots.lower()
    # Preserve critical pinned invariants across SF-127, SF-29, and multilingual suites.
    assert "in English" in prompts.BIBLE_SYSTEM
    assert "in English" in prompts.SHOTS_SYSTEM
    assert "rule-of-thirds blocking on wide performance shots" in shots
    assert '"locked-off camera"' in shots
    assert "prefer close_up/medium_close/medium and ONE instant beat" in shots
    assert "chair backrest" in shots.lower()


# =============================================================================
# 6. Review regressions: typed people facts and prose overrides beat the set default
# =============================================================================


def test_typed_people_visible_false_keeps_communal_broll_uninhabited() -> None:
    from mvdirector.models import MotionFacts, shot_prose_fingerprint

    s_detail = _make_shot(
        "s01",
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        face_visibility=FaceVisibilityMode.NONE,
        characters=[],
        still_scene="A chipped ceramic cup steams on the brass counter.",
    )
    assert s_detail.spec is not None
    s_detail.spec = s_detail.spec.model_copy(
        update={
            "motion_facts": MotionFacts(
                people_visible=False,
                prose_hash=shot_prose_fingerprint(
                    s_detail.spec.still_scene, s_detail.spec.motion_action
                ),
            )
        }
    )
    manifest = _make_manifest([s_detail], set_inhabited=True)
    res = resolve_shot_intent(manifest, s_detail, kind=AssetKind.STILL)
    assert res.is_uninhabited_broll is True
    assert res.inhabited_background is False
    still, _ = render_still_prompt_with_report(res)
    assert "Soft-focus anonymous background figures" not in still


@pytest.mark.parametrize("spec_flag", [None, False])
def test_prompt_override_never_inherits_communal_set_extras(spec_flag: bool | None) -> None:
    # Retry rewrites and user edits both land in still.prompt_override.
    shot = _make_shot(
        "s01",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        inhabited_background=spec_flag,
    )
    shot.still.prompt_override = "Nora stands alone on the deserted terrace at dawn."
    manifest = _make_manifest([shot], set_inhabited=True)
    res = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert res.inhabited_background is False
    still, _ = render_still_prompt_with_report(res)
    assert "Soft-focus anonymous background figures" not in still
    assert compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL).inhabited_background is False
