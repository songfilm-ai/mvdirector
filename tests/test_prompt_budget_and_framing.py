# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for prompt budget, boilerplate conflict removal, and framing sync."""

from __future__ import annotations

import pytest

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts


def _make_shot(
    *,
    shot_id: str = "s001",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    setting: str = "Rooftop",
    still_prompt: str = "Medium shot of the performer striding across wet slate.",
    motion_prompt: str = "Smooth tracking move following the stride.",
    camera_angle: str = "",
    props: list[str] | None = None,
    wardrobe: str | None = "main",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=3.5,
        num_frames=85,
        type=shot_type,
        framing=framing,
        setting=setting,
        wardrobe=wardrobe if shot_type.shows_singer else None,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        camera_angle=camera_angle,
        props=props or [],
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=0.0,
            end=3.5,
            head_handle=0.0,
        ),
    )


def _make_manifest(
    shot: Shot,
    *,
    style: str = "35mm live-action cinema, practical sodium and tungsten lighting",
    appearance: str = (
        "Musician in their late twenties with angular cheekbones, tousled auburn hair, "
        "faint freckles across the bridge of the nose, and weathered knuckles. "
        "Long neck and expressive brows with subtle laugh lines around deep hazel eyes."
    ),
    wardrobe_desc: str = (
        "Weathered olive canvas field jacket over a ribbed charcoal sweater, dark wool trousers, "
        "scuffed leather boots, and a thin braided cord bracelet on the wrist."
    ),
    invariants: str = "tousled auburn hair, braided cord bracelet",
    set_desc: str = (
        "Rain-slicked slate rooftop overlooking industrial smokestacks and sodium streetlamps. "
        "Rusting iron railings line the perimeter beside puddles reflecting distant amber windows "
        "and drifting evening mist."
    ),
    props: list[PropDesign] | None = None,
    learned_rules: list[str] | None = None,
) -> Manifest:
    char = Character(
        name="Devon",
        appearance=appearance,
        invariants=invariants,
        wardrobe=[WardrobeState(id="main", description=wardrobe_desc)],
    )
    return Manifest(
        title="BudgetAndFramingTest",
        duration=12.0,
        fps=24,
        character=char,
        visual_bible=VisualBible(
            style=style,
            palette="deep slate, warm sodium amber",
            lighting="directional streetlamp rim light",
            settings=[SetDesign(name="Rooftop", description=set_desc)],
            props=props or [],
            learned_rules=learned_rules or [],
        ),
        shots=[shot],
    )


# ---------------------------------------------------------------------------
# Fix 1: Prompt bloat reduction, single ref block, front-loaded action & tail echo
# ---------------------------------------------------------------------------


def test_compose_still_prompt_collapses_duplicate_ref_blocks_and_fits_budget() -> None:
    multi_para_bio = (
        "Performer in their early thirties with sharp cheekbones, wavy dark hair parted on the "
        "side, warm olive complexion, thin silver scar near the temple, and steady amber eyes. "
        "Years of touring left subtle callouses on their fingertips and an upright posture. "
        "Always wears a matte charcoal wool trench coat over a pleated ivory collar shirt, "
        "tailored slate trousers, and polished leather derby shoes with brass eyelets. "
        "Fine silver signet ring on the pinky finger and delicate ear cuff."
    )
    multi_para_set = (
        "Cavernous timber-truss train concourse with arched clerestory windows pouring diffused "
        "morning mist onto wet terrazzo tiles. Vintage brass departure boards line the upper "
        "balcony while empty iron benches stretch down the distant colonnade. "
        "Reflections shimmer in shallow rainwater tracks near the threshold."
    )
    prop = PropDesign(
        id="brass_compass",
        name="Brass Compass",
        description=(
            "Engraved pocket brass compass with cracked glass bevel and worn leather lanyard."
        ),
    )
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        camera_angle="low three-quarter",
        still_prompt=(
            "Low three-quarter medium shot of Devon pivoting mid-stride across wet stone "
            "while raising the brass compass toward the lantern glow."
        ),
        props=["brass_compass"],
    )
    manifest = _make_manifest(
        shot,
        appearance=multi_para_bio,
        wardrobe_desc=multi_para_bio,
        set_desc=multi_para_set,
        props=[prop],
        learned_rules=["Maintain crisp 35mm optical grain"],
    )
    composed = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        props_attached=True,
        reference_notation="prose",
        bound_references=["reference_image", "reference_face", "set_image", "prop_image"],
        bound_prop_names={"prop_image": "Brass Compass"},
    )

    # Single unified mapping block (never duplicate "The first reference image shows...").
    assert "The first reference image shows" not in composed
    assert "Picture 1 defines Devon's appearance" in composed
    assert "Picture 2 defines Devon's close-up facial features" in composed
    assert "Picture 3 defines" in composed
    assert "Picture 4 defines Brass Compass's design" in composed

    # Multi-paragraph set bio is omitted when set plate is attached; char bio is condensed.
    assert "terrazzo tiles" not in composed
    assert "callouses on their fingertips" not in composed

    # Action/pose & hero prop sit near the front AND are echoed concisely at the end.
    action_idx = composed.find("pivoting mid-stride")
    prop_idx = composed.find("Brass Compass")
    style_idx = composed.find("Style:")
    assert 0 <= action_idx < style_idx
    assert 0 <= prop_idx < style_idx
    assert "Maintain" in composed[style_idx:]
    assert "Brass Compass" in composed[style_idx:]

    # Prompt stays compact within the ~800-1,400 character budget target.
    assert 600 <= len(composed) <= 1450


def test_compose_still_prompt_injects_camera_angle_at_front_when_omitted_in_prose() -> None:
    shot = _make_shot(
        framing=Framing.MEDIUM,
        camera_angle="dutch low angle",
        still_prompt="Devon leans into a tight turn clutching a weathered violin bow.",
    )
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    angle_idx = composed.find("Camera angle: dutch low angle.")
    style_idx = composed.find("Style:")
    assert 0 <= angle_idx < style_idx
    assert "at human eye height" not in composed


def test_tags_notation_uses_single_block_and_adapts_plate_fidelity() -> None:
    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of Devon singing softly beside frosted glass.",
    )
    manifest = _make_manifest(shot)
    tagged = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        reference_notation="tags",
        bound_references=["reference_image", "set_image"],
    )
    assert "@image1 shows" in tagged
    assert "@image2 shows" in tagged
    assert "Picture 1 defines" not in tagged
    assert "preserve its architectural materials and palette" in tagged
    assert "match its layout, lighting and color grade exactly" not in tagged


# ---------------------------------------------------------------------------
# Fix 2a: Non-eye-level gating, adapted plate fidelity, affirmative kinetic pose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("camera_angle", "still_prompt"),
    [
        ("high angle", "Medium shot of Devon walking beneath steel arches."),
        ("overhead", "Medium shot looking down across the courtyard."),
        ("low angle", "Devon steps over fallen branches."),
        ("dutch", "Devon turns sharply in the corridor."),
        ("", "High-angle medium shot from the balcony overlooking Devon."),
        ("", "Overhead top-down shot of Devon standing on painted tiles."),
        ("", "Low-angle wide shot looking upward along concrete pillars."),
        ("", "Ground-level shot skimming wet asphalt toward Devon."),
        ("", "Floor-level camera tilted upward at the guitarist."),
        ("", "Bird's-eye view of Devon crossing an empty plaza."),
        ("", "Worm's-eye angle beneath a wrought-iron staircase."),
        ("", "Canted frame as Devon races past neon storefronts."),
    ],
)
def test_non_eye_level_elevation_gates_out_eye_height_boilerplate(
    camera_angle: str, still_prompt: str
) -> None:
    shot = _make_shot(
        framing=Framing.MEDIUM,
        camera_angle=camera_angle,
        still_prompt=still_prompt,
    )
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "at human eye height" not in composed
    assert "at subject eye height" not in composed
    assert "preserve its architectural materials and palette" in composed
    assert "match its layout, lighting and color grade exactly" not in composed


@pytest.mark.parametrize(
    "still_prompt",
    [
        "Medium shot of Devon under an overhead tungsten lamp with low-key lighting.",
        "Medium shot wearing high-waisted wool trousers on the ground floor.",
        "Medium shot of Devon looking up from a weathered notebook with high contrast shadows.",
    ],
)
def test_non_eye_level_detector_avoids_lighting_wardrobe_and_gaze_false_positives(
    still_prompt: str,
) -> None:
    assert not prompts.has_non_eye_level_angle("", still_prompt)
    shot = _make_shot(framing=Framing.MEDIUM, camera_angle="eye-level", still_prompt=still_prompt)
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "at human eye height" in composed
    assert "match its layout, lighting and color grade exactly" in composed


def test_plate_fidelity_adapts_on_tight_insert_and_backlit_silhouette_shots() -> None:
    tight_shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of Devon singing in soft side light.",
    )
    backlit_medium = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Medium backlit silhouette of Devon framed in a bright doorway.",
    )
    insert_broll = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_prompt="Insert shot of rainwater pooling on a brass key.",
    )
    for shot in (tight_shot, backlit_medium, insert_broll):
        manifest = _make_manifest(shot)
        composed = prompts.compose_still_prompt(
            manifest,
            shot,
            plate_attached=True,
            bound_references=["reference_image", "set_image"]
            if shot.type.shows_singer
            else ["set_image", "prop_image"],
        )
        assert "preserve its architectural materials and palette" in composed
        assert "match its layout, lighting and color grade exactly" not in composed


@pytest.mark.parametrize("framing", list(Framing))
@pytest.mark.parametrize(
    "style",
    [
        "35mm live-action cinema",
        "hand-crafted stop-motion felt miniature animation",
    ],
)
def test_negative_stiff_pose_phrasing_replaced_with_affirmative_kinetic_cue(
    framing: Framing, style: str
) -> None:
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=framing,
        still_prompt=f"{framing.value} shot of Devon moving naturally in the rain.",
    )
    manifest = _make_manifest(shot, style=style)
    composed = prompts.compose_still_prompt(manifest, shot)
    lower = composed.lower()
    assert "do not copy the stiff" not in lower
    assert "rather than the stiff" not in lower
    assert (
        "captured mid-action with natural weight shift and body turned per the shot direction"
        in composed
    )


# ---------------------------------------------------------------------------
# Fix 4b: Reconcile shot.framing against opening still_prompt clause
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("planned_framing", "still_prompt", "expected_framing"),
    [
        (
            Framing.CLOSE_UP,
            "Wide shot of a solitary cello player on a misty pier.",
            Framing.WIDE,
        ),
        (
            Framing.CLOSE_UP,
            "Extreme wide establishing view across flooded salt flats at twilight.",
            Framing.WIDE,
        ),
        (
            Framing.MEDIUM,
            "Establishing shot of an iron bridge humming in dawn fog.",
            Framing.WIDE,
        ),
        (
            Framing.CLOSE_UP,
            "Full-body shot of a dancer spinning across polished concrete.",
            Framing.WIDE,
        ),
        (
            Framing.WIDE,
            "Close-up of weathered knuckles gripping a vintage microphone.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.WIDE,
            "Extreme close-up of rain beading across an antique silver locket.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.MEDIUM,
            "Insert shot of a cracked pocket watch resting on wet slate.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.CLOSE_UP,
            "Medium shot of the pianist leaning over upright keys.",
            Framing.MEDIUM,
        ),
        (
            Framing.WIDE,
            "Medium close-up of the vocalist turning toward an amber window.",
            Framing.MEDIUM_CLOSE,
        ),
        # Negative boundaries: non-framing modifiers must NOT flip framing.
        (
            Framing.CLOSE_UP,
            "Close-up of the singer with wide eyes reflecting neon rain.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.CLOSE_UP,
            "Wide eyes glistening under warm sodium light, tight portrait.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.CLOSE_UP,
            "Wide smile as she turns her chin, close-up portrait.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.CLOSE_UP,
            "Wide-angle 24mm lens, tight close-up of his weathered jaw.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.WIDE,
            "Wide shot of a courier stopping to insert a brass key into an iron gate.",
            Framing.WIDE,
        ),
        (
            Framing.CLOSE_UP,
            "Intimate portrait rather than a wide shot, soft candlelight on cheeks.",
            Framing.CLOSE_UP,
        ),
    ],
)
def test_planner_reconciles_shot_framing_against_opening_still_prompt_clause(
    planned_framing: Framing,
    still_prompt: str,
    expected_framing: Framing,
) -> None:
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=planned_framing)
    bible = VisualBible(
        style="35mm film",
        palette="amber",
        lighting="practical",
        settings=[SetDesign(name="Rooftop", description="Wet slate roof.")],
    )
    creative = planner.ShotCreative(
        id=shot.id,
        type=ShotType.PERFORMANCE,
        framing=planned_framing,
        setting="Rooftop",
        still_prompt=still_prompt,
        motion_prompt="Subtle camera drift.",
    )
    planner._apply_creative(shot, creative, bible, lipsync_widest=Framing.MEDIUM_CLOSE)
    assert shot.framing is expected_framing


def test_lipsync_opening_framing_reconciliation_still_respects_lipsync_widest() -> None:
    shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    bible = VisualBible(
        style="35mm film",
        palette="amber",
        lighting="practical",
        settings=[SetDesign(name="Rooftop", description="Wet slate roof.")],
    )
    # Within lipsync_widest -> adopts MEDIUM_CLOSE from opening prompt clause.
    mc_creative = planner.ShotCreative(
        id=shot.id,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        setting="Rooftop",
        still_prompt="Medium close-up of Devon singing softly toward camera.",
        motion_prompt="Subtle breath and push-in.",
    )
    planner._apply_creative(shot, mc_creative, bible, lipsync_widest=Framing.MEDIUM_CLOSE)
    assert shot.framing is Framing.MEDIUM_CLOSE

    # Wider than lipsync_widest -> clamps to MEDIUM_CLOSE and aligns prose.
    wide_creative = planner.ShotCreative(
        id=shot.id,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        setting="Rooftop",
        still_prompt="Wide shot of Devon singing on the open roof.",
        motion_prompt="Slow crane drift.",
    )
    planner._apply_creative(shot, wide_creative, bible, lipsync_widest=Framing.MEDIUM_CLOSE)
    assert shot.framing is Framing.MEDIUM_CLOSE
    assert "medium close-up" in shot.still_prompt.lower()


def test_opening_framing_echo_quotes_and_single_set_plate_broll_edge_cases() -> None:
    # Negated overhead phrase followed by positive overhead wide cue still infers WIDE.
    assert (
        prompts.infer_opening_framing(
            "Not a tight overhead view, overhead wide shot of the harbor."
        )
        is Framing.WIDE
    )

    # Long quoted lyrics truncated in continuity echo never leave an unclosed quote.
    echo = prompts._pose_prop_continuity_echo(
        'Medium close-up of the vocalist singing "We are chasing distant horizons through rain"',
        "high-angle",
        ["brass compass"],
        has_subject=True,
    )
    assert echo is not None
    assert echo.count('"') % 2 == 0

    # Single set_image reference on B-roll still emits a concise location note
    # when Setting text is omitted.
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_prompt="Empty rain-slicked rooftop puddles reflecting amber streetlamps.",
    )
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(
        manifest, shot, plate_attached=True, bound_references=["set_image"]
    )
    assert "Setting:" not in composed
    assert "attached reference image defines" in composed.lower()


def test_plural_silhouettes_distant_in_frame_and_wearable_over_shoulder() -> None:
    # Plural group silhouettes match, including "as dark backlit silhouettes".
    assert prompts.is_silhouette_prompt(
        "Wide backlit sunset view: the three dancers are dark silhouettes against the horizon."
    )
    assert prompts.is_silhouette_prompt(
        "The band stands mid-leap as pure dark backlit silhouettes against bright stage lights."
    )
    # Background/crowd silhouettes behind a lit foreground performer must NOT mark the shot as a
    # subject silhouette.
    assert not prompts.is_silhouette_prompt(
        "Low wide angle of the lead guitarist marching forward; rows of deeply backlit featureless "
        "black silhouettes stretch far behind in the mist."
    )
    assert not prompts.is_silhouette_prompt(
        "The singer stands lit under a streetlamp, surrounded by an anonymous blurred crowd of "
        "silhouettes."
    )

    # Predicative "small/tiny in the frame" marks distant wide shots even for named subjects.
    assert prompts.is_distant_subject_prompt(
        "High wide hall shot: Elena, small in the frame, walks across the empty marble floor."
    )
    assert prompts.is_distant_subject_prompt(
        "The violinist, tiny in frame, crosses the suspension bridge at dusk."
    )
    # Foreground override still blocks distant-subject classification.
    assert not prompts.is_distant_subject_prompt(
        "The violinist stands in the near foreground, holding a small violin in the frame."
    )

    # Wearable straps/slings/coats or glances "over his/her shoulder" must NOT trigger rear-view.
    assert not prompts.is_rear_view_prompt(
        "Medium frontal shot of the drummer walking toward camera with a canvas sling over his "
        "shoulder."
    )
    assert not prompts.is_rear_view_prompt(
        "The singer holds a leather guitar strap draped loosely over her shoulder, facing camera."
    )
    assert not prompts.is_rear_view_prompt(
        "Medium shot of the pianist glancing over his shoulder toward the lens."
    )
    # Genuine over-the-shoulder camera staging remains rear-view.
    assert prompts.is_rear_view_prompt(
        "Over-the-shoulder view looking down the rain-wet corridor past the singer."
    )
    assert prompts.is_rear_view_prompt(
        "Camera framed over her left shoulder toward the glowing theater stage."
    )


def test_reconcile_lipsync_non_face_shot_demotes_impossible_angles() -> None:
    # Aerial/rear/silhouette/distant LIPSYNC shots demote to mouth-locked PERFORMANCE when another
    # LIPSYNC shot exists, releasing the lipsync_widest clamp.
    aerial = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        still_prompt="Wide, elevated aerial-height view down an empty coastal highway.",
        camera_angle="high aerial rear",
    )
    aerial.singers = ["lead"]
    assert planner.reconcile_lipsync_non_face_shot(aerial, has_other_lipsync=True) is True
    assert aerial.type is ShotType.PERFORMANCE
    assert aerial.singers == []
    assert aerial.lock_mouth is True
    assert aerial.requires_audio_input is False
    assert aerial.framing is Framing.WIDE

    # Sole LIPSYNC shot in a manifest is never stripped.
    sole_aerial = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        still_prompt="Wide, elevated aerial-height view down an empty coastal highway.",
        camera_angle="high aerial rear",
    )
    assert planner.reconcile_lipsync_non_face_shot(sole_aerial, has_other_lipsync=False) is False
    assert sole_aerial.type is ShotType.LIPSYNC

    # Normal frontal singing shot (even with a strap over shoulder or crowd silhouettes behind)
    # stays LIPSYNC.
    normal = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=(
            "Medium close-up of the vocalist singing toward camera with a guitar strap over her "
            "shoulder, surrounded by a blurred crowd of silhouettes."
        ),
        camera_angle="eye-level slight three-quarter",
    )
    assert planner.reconcile_lipsync_non_face_shot(normal, has_other_lipsync=True) is False
    assert normal.type is ShotType.LIPSYNC


def test_general_framing_contradictions_detect_and_reconcile() -> None:
    bible = _make_manifest(
        _make_shot(
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            still_prompt="Placeholder",
        )
    ).visual_bible

    # 1. WIDE framing with intimate facial micro-details -> detects & tightens to MEDIUM_CLOSE,
    #    and _apply_creative rewrites the opening "Wide shot" label accordingly.
    wide_face_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt=(
            "Wide shot from the car rig: her face in the left-center with small hoops catching "
            "faint light, lips softly closed, eyes half-lowered, and windblown strands off her "
            "cheek."
        ),
        camera_angle="eye-level three-quarter",
    )
    assert "wide_facial_microdetail" in planner.detect_framing_contradictions(wide_face_shot)
    creative_wide_face = planner.ShotCreative(
        id=wide_face_shot.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Rooftop",
        still_prompt=wide_face_shot.still_prompt,
        motion_prompt="Gentle wind and steady hold.",
        camera_angle="eye-level three-quarter",
    )
    planner._apply_creative(wide_face_shot, creative_wide_face, bible)
    assert wide_face_shot.framing is Framing.MEDIUM_CLOSE
    assert "medium close-up" in wide_face_shot.still_prompt.lower()
    assert planner.detect_framing_contradictions(wide_face_shot) == []

    # Negative control: genuine wide full-body performance shot stays WIDE.
    true_wide = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt=(
            "Wide shot of the guitarist in a full-body stance across the stage, lips parted in a "
            "shout under spotlights."
        ),
    )
    assert planner.detect_framing_contradictions(true_wide) == []
    assert planner.reconcile_shot_framing_from_prompt(true_wide) is Framing.WIDE

    # 2. CLOSE_UP without explicit tight keyword but spatial depth + locomotion -> widens.
    cu_spatial = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Low rear three-quarter view: the singer mid-step onto the wet steel platform, small "
            "against the full moon. Far across the platform, a second figure stands by a column."
        ),
        camera_angle="low rear three-quarter",
    )
    assert "closeup_spatial_locomotion" in planner.detect_framing_contradictions(cu_spatial)
    assert planner.reconcile_shot_framing_from_prompt(cu_spatial) is Framing.WIDE
    assert planner.detect_framing_contradictions(cu_spatial) == []

    # Full-body locomotion alone without face anchor widens CLOSE_UP -> MEDIUM.
    cu_stride = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Side three-quarter view: the dancer mid-stride leaping across the courtyard.",
    )
    assert "closeup_spatial_locomotion" in planner.detect_framing_contradictions(cu_stride)
    assert planner.reconcile_shot_framing_from_prompt(cu_stride) is Framing.MEDIUM

    # Negative control: explicit opening "Close-up" stays CLOSE_UP even with background depth.
    explicit_cu = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Close-up of the vocalist's face with tears on her cheek; far across the hall a "
            "window glows."
        ),
    )
    assert planner.detect_framing_contradictions(explicit_cu) == []
    assert planner.reconcile_shot_framing_from_prompt(explicit_cu) is Framing.CLOSE_UP

    # 3a. Aerial camera_angle paired with tight non-lipsync framing -> widens to WIDE.
    aerial_tight = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="The runner crosses the sunlit viaduct.",
        camera_angle="high aerial",
    )
    assert "aerial_tight_framing" in planner.detect_framing_contradictions(aerial_tight)
    assert planner.reconcile_shot_framing_from_prompt(aerial_tight) is Framing.WIDE

    # 3b. Opposite vertical elevation between camera_angle and still_prompt -> clears angle.
    elev_conflict = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="High-angle view looking down from the catwalk onto the drummer below.",
        camera_angle="low upward oblique",
    )
    assert "vertical_elevation_conflict" in planner.detect_framing_contradictions(elev_conflict)
    planner.reconcile_shot_framing_from_prompt(elev_conflict)
    assert elev_conflict.camera_angle == ""
    assert planner.detect_framing_contradictions(elev_conflict) == []

    # Negative control: matching elevations and headroom/crop phrases produce no conflict.
    elev_match = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Low-angle view looking upward at the brass section on the balcony.",
        camera_angle="low upward",
    )
    assert planner.detect_framing_contradictions(elev_match) == []

    headroom_crop = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Close view from slightly below, framed from above the head to the collarbone with "
            "dark space overhead."
        ),
        camera_angle="low frontal",
    )
    assert planner.detect_framing_contradictions(headroom_crop) == []

    # Combined conflict: WIDE + facial micro-details + aerial camera_angle resolves idempotently
    # without ping-ponging back to WIDE.
    combo = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt=(
            "Wide shot: her face in the center, earrings catching light, lips softly closed, "
            "eyes half-lowered, strands off her cheek."
        ),
        camera_angle="high aerial rear",
    )
    assert planner.reconcile_shot_framing_from_prompt(combo) is Framing.MEDIUM_CLOSE
    assert combo.camera_angle == ""
    assert planner.detect_framing_contradictions(combo) == []
    assert planner.reconcile_shot_framing_from_prompt(combo) is Framing.MEDIUM_CLOSE
