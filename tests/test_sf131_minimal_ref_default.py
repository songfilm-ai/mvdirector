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
from mvdirector.planning.renderer import render_still_prompt_with_report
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
    prompt, resolved = prompts.compose_still_prompt_with_intent(
        manifest,
        shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
        pin_character_details=True,
        dialect=dialect_115,
    )
    assert resolved.identity_anchor_mode is IdentityAnchorMode.MINIMAL
    # Full scene survives intact instead of being sliced or dropped by FULL bio bloat
    assert (
        "weathered cedar sill while turning a calm focused gaze directly into the camera lens"
        in (prompt)
    )


def test_minimal_condenses_long_wardrobe_unless_fallback_wardrobe_is_true() -> None:
    manifest, shot = _make_verbose_shot()
    manifest.character.wardrobe[0].description = (
        "tailored midnight-blue velvet jacket with structured shoulders, "
        "pleated ivory silk blouse with ruffled cuffs, braided gold lapel pin, "
        "hand-stitched satin lining, and embroidered cufflinks"
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, pin_character_details=True),
    )
    normal_prompt, _ = render_still_prompt_with_report(
        resolved,
        bound_references=["reference_image"],
        fallback_wardrobe=False,
    )
    fallback_prompt, _ = render_still_prompt_with_report(
        resolved,
        bound_references=["reference_image"],
        fallback_wardrobe=True,
    )
    assert "embroidered cufflinks" not in normal_prompt
    assert "embroidered cufflinks" in fallback_prompt
