# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for SF-131 PR 2: MINIMAL identity anchor default on character references."""

from __future__ import annotations

import pytest

from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.renderer import has_character_ref, render_still_prompt_with_report
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent


def _make_verbose_shot(
    *,
    framing: Framing = Framing.MEDIUM_CLOSE,
    spec_identity_mode: IdentityAnchorMode | None = None,
) -> tuple[Manifest, Shot]:
    lead = Character(
        name="Elena",
        appearance=(
            "Adult vocalist in her early 30s with warm olive complexion, high cheekbones, "
            "warm hazel eyes, expressive dark brows, subtle freckles across the bridge of "
            "her nose, and long wavy auburn hair parted on the left"
        ),
        invariants="faint scar near left temple, silver crescent earring",
        wardrobe=[
            WardrobeState(
                id="base",
                description=(
                    "tailored midnight-blue velvet jacket with structured shoulders and "
                    "ivory silk blouse"
                ),
            )
        ],
    )
    scene = (
        "Elena leans toward the sunlit casement window resting her fingers lightly on the "
        "weathered cedar sill while turning a calm focused gaze directly into the camera lens."
    )
    spec = ShotSpec(
        framing=framing,
        face_visibility=FaceVisibilityMode.FRONTAL,
        identity_anchor_mode=spec_identity_mode,
        still_scene=scene,
        motion_action="Subtle breath and calm focus toward the lens.",
    )
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=framing,
        section="Verse 1",
        setting="Loft",
        character="lead",
        characters=["lead"],
        singers=["lead"],
        still_prompt=scene,
        motion_prompt="Subtle breath and calm focus toward the lens.",
        spec=spec,
    )
    manifest = Manifest(
        title="Default Minimal Study",
        duration=4.0,
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=VisualBible(
            style="Naturalistic 35mm cinema with tactile grain and shallow optical focus.",
            palette="Warm amber highlights and cool slate shadows.",
            lighting="Soft directional morning window light.",
            settings=[SetDesign(name="Loft", description="Quiet cedar loft with tall casements.")],
        ),
        shots=[shot],
    )
    return manifest, shot


@pytest.mark.parametrize("pin", [True, False])
def test_reference_attached_defaults_to_minimal_regardless_of_pin_character_details(
    pin: bool,
) -> None:
    manifest, shot = _make_verbose_shot()
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, pin_character_details=pin),
    )
    assert resolved.identity_anchor_mode is IdentityAnchorMode.MINIMAL
    prompt, _ = render_still_prompt_with_report(resolved, bound_references=["reference_image"])
    if pin:
        assert "Always: faint scar near left temple, silver crescent earring" in prompt
    else:
        assert "Always:" not in prompt
    # Verbose tail of 30+ word bio is condensed under MINIMAL
    assert "long wavy auburn hair parted on the left" not in prompt


@pytest.mark.parametrize(
    ("bound_refs", "expected_mode"),
    [
        (["reference_image"], IdentityAnchorMode.MINIMAL),
        (["reference_image", "set_image"], IdentityAnchorMode.MINIMAL),
        (["reference_face"], IdentityAnchorMode.MINIMAL),
        (["reference_image_2"], IdentityAnchorMode.MINIMAL),
        (["set_image"], IdentityAnchorMode.FULL),
        (["prop_image"], IdentityAnchorMode.FULL),
        (["set_image", "prop_image", "lighting_anchor_image"], IdentityAnchorMode.FULL),
        (None, IdentityAnchorMode.FULL),
    ],
)
def test_compose_still_sets_reference_attached_from_character_roles_only(
    bound_refs: list[str] | None,
    expected_mode: IdentityAnchorMode,
) -> None:
    manifest, shot = _make_verbose_shot()
    prompt, resolved = prompts.compose_still_prompt_with_intent(
        manifest,
        shot,
        plate_attached=bool(bound_refs and "set_image" in bound_refs),
        bound_references=bound_refs,
        pin_character_details=True,
    )
    assert resolved.identity_anchor_mode is expected_mode
    if expected_mode is IdentityAnchorMode.FULL:
        assert "long wavy auburn hair parted on the left" in prompt
    else:
        assert "long wavy auburn hair parted on the left" not in prompt


def test_explicit_spec_or_dialect_full_override_still_takes_precedence() -> None:
    manifest_spec, shot_spec = _make_verbose_shot(spec_identity_mode=IdentityAnchorMode.FULL)
    res_spec = resolve_shot_intent(
        manifest_spec,
        shot_spec,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, pin_character_details=True),
    )
    assert res_spec.identity_anchor_mode is IdentityAnchorMode.FULL

    manifest_d, shot_d = _make_verbose_shot()
    full_dialect = PromptDialectSpec(identity_anchor_mode=IdentityAnchorMode.FULL)
    res_d = resolve_shot_intent(
        manifest_d,
        shot_d,
        kind=AssetKind.STILL,
        context=ResolveContext(
            dialect=full_dialect, reference_attached=True, pin_character_details=True
        ),
    )
    assert res_d.identity_anchor_mode is IdentityAnchorMode.FULL


def test_minimal_default_protects_scene_on_115w_dialect_with_character_ref() -> None:
    manifest, shot = _make_verbose_shot()
    dialect_115 = PromptDialectSpec(still_word_budget=115)  # no explicit identity_anchor_mode
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(
            dialect=dialect_115,
            plate_attached=True,
            reference_attached=True,
            pin_character_details=True,
        ),
    )
    prompt, drops = render_still_prompt_with_report(
        resolved,
        bound_references=["reference_image", "set_image"],
        dialect=dialect_115,
    )
    assert resolved.identity_anchor_mode is IdentityAnchorMode.MINIMAL
    # Full scene survives intact with zero scene drops and within the MINIMAL budget (+22w reserve)
    assert (
        "weathered cedar sill while turning a calm focused gaze directly into the camera lens"
        in (prompt)
    )
    assert not any(c.axis == "budget:scene" for c in drops)
    assert len(prompt.split()) <= 115 + 22


@pytest.mark.parametrize(
    "face_vis",
    [
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.HANDS_DETAIL,
    ],
)
def test_rear_silhouette_and_hands_detail_retain_none_over_minimal_default(
    face_vis: FaceVisibilityMode,
) -> None:
    manifest, shot = _make_verbose_shot()
    shot.type = ShotType.PERFORMANCE
    shot.singers = []
    assert shot.spec is not None
    shot.spec.face_visibility = face_vis
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, pin_character_details=True),
    )
    assert resolved.face_visibility is face_vis
    assert resolved.identity_anchor_mode is IdentityAnchorMode.NONE


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (["reference_image"], True),
        (["reference_profile"], True),
        (["reference_three_quarter"], True),
        (["reference_video"], True),
        (["reference_video_2"], True),
        (["reference_image_2_face"], True),
        (["sketch_image"], False),
        (["previous_frame"], False),
        (["set_spot_image"], False),
        (["grade_ref_image"], False),
        (["previz_video"], False),
        (["driving_video"], False),
        (["context_video"], False),
        (["repair_source"], False),
        ([], False),
        (None, False),
    ],
)
def test_has_character_ref_covers_all_character_and_non_character_roles(
    roles: list[str] | None, expected: bool
) -> None:
    assert has_character_ref(roles) is expected


def test_all_prompt_entrypoints_honor_character_ref_only_minimal_default() -> None:
    manifest, shot = _make_verbose_shot()

    # 1. compose_still_clauses
    _, clauses_char = prompts.compose_still_clauses(
        manifest, shot, bound_references=["reference_profile"], pin_character_details=True
    )
    _, clauses_env = prompts.compose_still_clauses(
        manifest, shot, bound_references=["set_spot_image"], pin_character_details=True
    )
    char_text_c = " ".join(c.text for c in clauses_char)
    char_text_e = " ".join(c.text for c in clauses_env)
    assert "long wavy auburn hair parted on the left" not in char_text_c
    assert "long wavy auburn hair parted on the left" in char_text_e

    # 2. compose_motion_prompt_with_intent & compose_motion_clauses
    _, res_m_char = prompts.compose_motion_prompt_with_intent(
        manifest, shot, bound_references=["reference_video_2"], pin_character_details=True
    )
    _, res_m_env = prompts.compose_motion_prompt_with_intent(
        manifest,
        shot,
        bound_references=["previz_video", "driving_video", "context_video"],
        pin_character_details=True,
    )
    assert res_m_char.identity_anchor_mode is IdentityAnchorMode.MINIMAL
    assert res_m_env.identity_anchor_mode is IdentityAnchorMode.FULL
    assert prompts.compose_motion_clauses(
        manifest, shot, bound_references=["reference_three_quarter"]
    )

    # 3. compose_still_prompt_with_intent with sketch_attached=True only (no char ref) -> FULL
    _, res_sketch = prompts.compose_still_prompt_with_intent(
        manifest, shot, sketch_attached=True, bound_references=None, pin_character_details=True
    )
    assert res_sketch.identity_anchor_mode is IdentityAnchorMode.FULL

    # 4. compile_shot_prompts
    res_compiled_char, _, _ = prompts.compile_shot_prompts(
        manifest, shot, bound_references=["reference_image_2_face"]
    )
    res_compiled_env, _, _ = prompts.compile_shot_prompts(
        manifest, shot, bound_references=["grade_ref_image", "repair_source"]
    )
    assert res_compiled_char.identity_anchor_mode is IdentityAnchorMode.MINIMAL
    assert res_compiled_env.identity_anchor_mode is IdentityAnchorMode.FULL

    # 5. compose_end_frame_prompt & draft_grid_prompt execute cleanly with char vs env refs
    ef_char = prompts.compose_end_frame_prompt(
        manifest, shot, bound_references=["reference_profile"]
    )
    ef_env = prompts.compose_end_frame_prompt(manifest, shot, bound_references=["previous_frame"])
    assert ef_char and ef_env
    grid_char = prompts.draft_grid_prompt(
        manifest, [shot], "2x2", bound_references=["reference_image"], pin_character_details=True
    )
    grid_env = prompts.draft_grid_prompt(
        manifest, [shot], "2x2", bound_references=["set_image"], pin_character_details=True
    )
    # draft_grid_prompt resolves identity_anchor_mode cleanly for char vs env refs
    assert grid_char and grid_env
