# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for prompt budget, boilerplate conflict removal, and framing sync."""

from __future__ import annotations

import pytest

from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    VocalTurn,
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

    # Prompt stays compact (multi-paragraph bio and set description are condensed without
    # clipping distinctive appearance or wardrobe clauses).
    assert 600 <= len(composed) <= 1650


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


@pytest.mark.parametrize(
    "still_prompt",
    [
        "Seated-height side three-quarter view of the vocalist from the chest up by a window.",
        "Low side-angle view of the dancer from the knees up mid-stride along a neon alley.",
        "Low hip-height wide view down a forest path in cold moonlight.",
        "Close slightly high three-quarter view of the singer's face against a dark backdrop.",
        "Medium close-up, high right three-quarter angle from the upper balcony.",
        "Close view from slightly above looking over a wooden table.",
        "Table-height medium shot across a cluttered workshop desk.",
    ],
)
def test_non_eye_level_detector_covers_seated_hip_and_compound_angles(still_prompt: str) -> None:
    assert prompts.has_non_eye_level_angle("", still_prompt)
    shot = _make_shot(framing=Framing.MEDIUM, camera_angle="", still_prompt=still_prompt)
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(manifest, shot)
    assert "at human eye height" not in composed
    assert "at subject eye height" not in composed


def test_bible_constraint_clauses_filters_planning_only_meta_rules() -> None:
    shot = _make_shot(framing=Framing.MEDIUM, still_prompt="Medium shot in rain.")
    manifest = _make_manifest(shot)
    manifest.visual_bible.learned_rules = [
        "Translate lyric imagery from all languages in the song into concrete English visual "
        "descriptions without placing raw lyric text or subtitles on screen.",
        "Match musical builds and drops with bold lighting contrast, clean geometric environments, "
        "and decisive kinetic cut rhythm across extended instrumental drops.",
        "Keep practical warm tungsten highlights and natural film grain.",
    ]
    still_composed = prompts.compose_still_prompt(manifest, shot)
    motion_composed = prompts.compose_motion_prompt(manifest, shot)

    for text in (still_composed, motion_composed):
        assert "Translate lyric imagery" not in text
        assert "kinetic cut rhythm" not in text
        assert "Keep practical warm tungsten highlights and natural film grain." in text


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


# ---------------------------------------------------------------------------
# Voice-to-character mapping & empty-scene lipsync guard (R3 Shard C fixes)
# ---------------------------------------------------------------------------


def test_map_voices_to_characters_prioritizes_singers_and_matches_f0_polarity() -> None:
    from mvdirector.models import Analysis, LyricLine, TimeSpan, VocalTurn

    # 1. Duet with a non-singing -1 register supporting character listed BEFORE the +1 co-lead:
    # voice_1 (low F0) matches male lead via overlap; voice_2 (high F0) MUST map to +1 co-lead,
    # never to the -1 non-singing supporting character.
    cast_with_supporting = {
        "lead_baritone": Character(
            name="Julian",
            appearance="28-year-old male baritone lead singer with dark wavy hair.",
        ),
        "silent_cleric": Character(
            name="Brother Tomas",
            appearance="65-year-old male parish priest, non-singing supporting character.",
        ),
        "colead_soprano": Character(
            name="Nadia",
            appearance="25-year-old female soprano co-lead vocalist with copper hair.",
        ),
    }
    manifest_1 = Manifest(
        title="DuetPlusSupporting",
        duration=20.0,
        fps=24,
        character=cast_with_supporting["lead_baritone"],
        characters=cast_with_supporting,
        visual_bible=VisualBible(style="35mm", palette="cool", lighting="moonlight"),
    )
    analysis_1 = Analysis(
        duration=20.0,
        tempo_bpm=110.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[TimeSpan(start=0.0, end=20.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=10.0, voice="voice_1", median_f0_hz=128.0),
            VocalTurn(start=10.0, end=20.0, voice="voice_2", median_f0_hz=285.0),
        ],
        lyric_lines=[
            LyricLine(
                text="Cold rain on the slate",
                section="Verse 1: Julian",
                start=0.5,
                end=9.5,
                timing_source="aligned",
            ),
            LyricLine(
                text="Open the lantern",
                section="Verse 2",
                start=10.5,
                end=19.5,
                timing_source="aligned",
            ),
        ],
    )
    map_1 = planner._map_voices_to_characters(analysis_1, manifest_1)
    assert map_1 == {"voice_1": "lead_baritone", "voice_2": "colead_soprano"}

    # 2. No lyric tags at all + supporting priest without explicit "non-singing" tag:
    # high voice_2 still pairs with female soprano rather than the male parish priest.
    cast_untagged_support = {
        "male_lead": Character(
            name="Julian",
            appearance="28-year-old male singer with dark wavy hair.",
        ),
        "parish_cleric": Character(
            name="Father Tomas",
            appearance="65-year-old male parish priest in black cassock.",
        ),
        "female_colead": Character(
            name="Nadia",
            appearance="25-year-old female singer with copper hair.",
        ),
    }
    manifest_2 = manifest_1.model_copy(
        update={
            "character": cast_untagged_support["male_lead"],
            "characters": cast_untagged_support,
        }
    )
    analysis_untagged = analysis_1.model_copy(update={"lyric_lines": []})
    map_2 = planner._map_voices_to_characters(analysis_untagged, manifest_2)
    assert map_2 == {"voice_1": "male_lead", "voice_2": "female_colead"}

    # 3. Same-gender high-F0 duet + non-singing male bystander: both voices map to the singers.
    cast_same_gender = {
        "soprano_a": Character(name="Lin", appearance="24-year-old female vocalist."),
        "bystander": Character(name="Guard", appearance="40-year-old male security guard."),
        "soprano_b": Character(name="Maya", appearance="26-year-old female co-lead vocalist."),
    }
    manifest_3 = manifest_1.model_copy(
        update={
            "character": cast_same_gender["soprano_a"],
            "characters": cast_same_gender,
        }
    )
    analysis_same_gender = analysis_untagged.model_copy(
        update={
            "vocal_turns": [
                VocalTurn(start=0.0, end=10.0, voice="voice_1", median_f0_hz=240.0),
                VocalTurn(start=10.0, end=20.0, voice="voice_2", median_f0_hz=310.0),
            ]
        }
    )
    map_3 = planner._map_voices_to_characters(analysis_same_gender, manifest_3)
    assert set(map_3.values()) == {"soprano_a", "soprano_b"}

    # 4. Reversed roster order (high female first, low male second) aligns with F0 polarity.
    cast_reversed = {
        "soprano": Character(name="Nadia", appearance="25-year-old female soprano."),
        "baritone": Character(name="Julian", appearance="28-year-old male baritone."),
    }
    manifest_4 = manifest_1.model_copy(
        update={
            "character": cast_reversed["soprano"],
            "characters": cast_reversed,
        }
    )
    map_4 = planner._map_voices_to_characters(analysis_untagged, manifest_4)
    assert map_4 == {"voice_1": "baritone", "voice_2": "soprano"}

    # 5. Fallback when no explicit singer exists in remaining cast: still maps cleanly.
    cast_fallback = {
        "lead_singer": Character(name="Aria", appearance="20s female indie vocalist."),
        "story_partner": Character(name="Theo", appearance="20s male courier."),
    }
    manifest_5 = manifest_1.model_copy(
        update={
            "character": cast_fallback["lead_singer"],
            "characters": cast_fallback,
        }
    )
    analysis_5 = analysis_1.model_copy(
        update={
            "lyric_lines": [
                LyricLine(
                    text="Line one",
                    section="Verse 1: Aria",
                    start=10.5,
                    end=19.5,
                    timing_source="aligned",
                )
            ]
        }
    )
    map_5 = planner._map_voices_to_characters(analysis_5, manifest_5)
    assert map_5 == {"voice_2": "lead_singer", "voice_1": "story_partner"}


@pytest.mark.parametrize(
    ("still_prompt", "motion_prompt"),
    [
        (
            "Wide shot down an empty candlelit sanctuary aisle with dark oak pews.",
            "Slow steady push-in along the unoccupied wooden aisle as candle flames flicker.",
        ),
        (
            "Empty dim hallway with rain streaking tall arched windows, no people present.",
            "Gentle camera drift past deserted wooden benches.",
        ),
        (
            "Vacant neon diner interior with steaming coffee mugs on a worn counter.",
            "Slow lateral track across the empty diner floor.",
        ),
        (
            "Wide shot of an abandoned stone walkway lined with carved angel statues.",
            "Slow ambient pan across the uninhabited walkway.",
        ),
    ],
)
def test_empty_scene_lipsync_guard_demotes_unoccupied_shots_to_broll(
    still_prompt: str, motion_prompt: str
) -> None:
    chars = {"lead": Character(name="Julian", appearance="28-year-old male singer.")}
    assert planner.is_empty_unoccupied_scene(still_prompt, motion_prompt, chars) is True

    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )
    shot.character = "lead"
    shot.characters = ["lead"]
    shot.singers = ["lead"]

    changed = planner.reconcile_empty_scene_lipsync_shot(shot, characters=chars)
    assert changed is True
    assert shot.type is ShotType.BROLL
    assert shot.character is None
    assert shot.characters == []
    assert shot.singers == []
    assert shot.lock_mouth is False
    assert shot.requires_audio_input is False


@pytest.mark.parametrize(
    ("still_prompt", "motion_prompt"),
    [
        (
            "Medium close-up of Julian singing alone inside an empty stone hallway.",
            "Julian sings softly while turning toward the arched window.",
        ),
        (
            "Close-up of the vocalist in a deserted warehouse, lips parting on the chorus.",
            "Slow push-in as the singer delivers the refrain.",
        ),
        (
            "Close singing shot.",
            "Sings softly.",
        ),
        (
            "Empty stage bathed in spotlight as a lone figure steps forward to sing.",
            "Slow dolly toward the figure at the microphone.",
        ),
    ],
)
def test_empty_scene_lipsync_guard_preserves_occupied_shots_in_empty_settings(
    still_prompt: str, motion_prompt: str
) -> None:
    chars = {"lead": Character(name="Julian", appearance="28-year-old male singer.")}
    assert planner.is_empty_unoccupied_scene(still_prompt, motion_prompt, chars) is False

    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )
    shot.character = "lead"
    shot.characters = ["lead"]
    shot.singers = ["lead"]

    changed = planner.reconcile_empty_scene_lipsync_shot(shot, characters=chars)
    assert changed is False
    assert shot.type is ShotType.LIPSYNC
    assert shot.characters == ["lead"]
    assert shot.singers == ["lead"]


def test_direct_shots_never_forces_singer_into_empty_room_lipsync_shot() -> None:
    from mvdirector.config import ProjectConfig

    chars = {"lead": Character(name="Julian", appearance="28-year-old male baritone.")}
    empty_shot = _make_shot(
        shot_id="s030",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Close singing shot.",
        motion_prompt="Sings.",
    )
    sung_shot = _make_shot(
        shot_id="s031",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close singing shot.",
        motion_prompt="Sings.",
    )
    sung_shot.index = 1
    sung_shot.start = 3.5
    sung_shot.end = 7.0
    manifest = Manifest(
        title="EmptyRoomGuardTest",
        duration=7.0,
        fps=24,
        character=chars["lead"],
        characters=chars,
        visual_bible=VisualBible(
            style="35mm",
            palette="amber",
            lighting="candlelight",
            settings=[SetDesign(name="Sanctuary", description="Dim stone sanctuary.")],
        ),
        shots=[empty_shot, sung_shot],
    )

    class _MockLLM:
        def complete_json(self, *, system: str, content: object, schema: object) -> object:
            return planner.ShotBatchReply(
                shots=[
                    planner.ShotCreative(
                        id="s030",
                        type=ShotType.LIPSYNC,
                        framing=Framing.WIDE,
                        setting="Sanctuary",
                        character="lead",
                        still_prompt=(
                            "Wide shot down an empty candlelit sanctuary aisle, no people present."
                        ),
                        motion_prompt="Slow push-in down the empty aisle.",
                    ),
                    planner.ShotCreative(
                        id="s031",
                        type=ShotType.LIPSYNC,
                        framing=Framing.CLOSE_UP,
                        setting="Sanctuary",
                        character="lead",
                        still_prompt="Close-up of Julian singing in warm candlelight.",
                        motion_prompt="Julian sings the lyric with subtle head tilt.",
                    ),
                ]
            )

    cfg = ProjectConfig()
    planner._direct_shots(manifest, cfg, _MockLLM(), solo_vocals=True)  # type: ignore[arg-type]

    s030 = manifest.shot("s030")
    s031 = manifest.shot("s031")
    assert s030.type is ShotType.BROLL
    assert s030.framing is Framing.WIDE
    assert s030.character is None
    assert s030.characters == []
    assert s030.singers == []

    assert s031.type is ShotType.LIPSYNC
    assert s031.character == "lead"
    assert s031.characters == ["lead"]
    assert s031.singers == ["lead"]


@pytest.mark.parametrize(
    ("still_prompt", "motion_prompt"),
    [
        (
            "Crowded club with empty tables in the foreground",
            "Slow pan",
        ),
        (
            "Bustling diner with empty chairs in the corner",
            "Static camera",
        ),
        (
            "A solo cellist performing in a deserted cathedral",
            "Slow dolly in",
        ),
        (
            "A lone guitarist on an empty stage",
            "Gentle zoom",
        ),
    ],
)
def test_empty_scene_lipsync_guard_rejects_crowded_or_instrumentalist_false_positives(
    still_prompt: str, motion_prompt: str
) -> None:
    """Empty foreground furniture or instrumentalists in an empty venue are NOT uninhabited."""
    chars = {"lead": Character(name="Julian", appearance="28-year-old male singer.")}
    assert planner.is_empty_unoccupied_scene(still_prompt, motion_prompt, chars) is False

    shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )
    shot.character = "lead"
    shot.characters = ["lead"]
    shot.singers = ["lead"]

    assert planner.reconcile_empty_scene_lipsync_shot(shot, characters=chars) is False
    assert shot.type is ShotType.LIPSYNC
    assert shot.singers == ["lead"]


def test_map_voices_to_characters_ignores_non_finite_f0_values() -> None:
    """Non-finite F0 readings (inf/-inf/nan) must be ignored rather than corrupting polarity."""
    cast = {
        "baritone_lead": Character(
            name="Marcus", appearance="Deep baritone male singer in dark coat."
        ),
        "soprano_lead": Character(
            name="Elena", appearance="Bright soprano female vocalist in silver dress."
        ),
    }
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        vocal_turns=[
            VocalTurn.model_construct(
                start=0.0, end=5.0, voice="voice_1", median_f0_hz=float("inf")
            ),
            VocalTurn(start=5.0, end=10.0, voice="voice_1", median_f0_hz=130.0),
            VocalTurn.model_construct(
                start=10.0, end=15.0, voice="voice_2", median_f0_hz=float("nan")
            ),
            VocalTurn(start=15.0, end=20.0, voice="voice_2", median_f0_hz=260.0),
        ],
    )
    manifest = Manifest(
        title="Duet",
        duration=20.0,
        fps=24,
        character=cast["baritone_lead"],
        characters=cast,
        visual_bible=VisualBible(style="35mm", palette="cool", lighting="dusk"),
    )
    mapping = planner._map_voices_to_characters(analysis, manifest)
    assert mapping == {"voice_1": "baritone_lead", "voice_2": "soprano_lead"}


def test_distant_wide_omits_closeup_face_directive() -> None:
    """Distant wide shots must not force close-up facial features onto a tiny background head."""
    shot = _make_shot(
        framing=Framing.WIDE,
        still_prompt=(
            "Wide establishing view far down the rain-drenched stone arcade where the singer "
            "appears as a small distant figure in the background under flickering streetlamps."
        ),
    )
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        reference_notation="prose",
        bound_references=["reference_image", "reference_face", "set_image"],
    )
    assert "close-up facial features" not in composed
    assert "head shape and hair" in composed
    assert "barely visible in silhouette, profile, or deep shadow" in composed


def test_axial_corridor_adds_lengthwise_orientation_guard() -> None:
    """Narrow axial spaces with a plate orient the subject lengthwise, even without lateral cues."""
    for angle, prompt in [
        (
            "side profile tracking",
            "Side profile medium shot of the singer walking across the narrow brick alleyway "
            "between damp walls under sodium lamps.",
        ),
        (
            "high oblique",
            "Wide high oblique view of a concrete corridor where the singer pauses mid-breath "
            "beneath a single overhead beam.",
        ),
    ]:
        shot = _make_shot(
            framing=Framing.MEDIUM,
            camera_angle=angle,
            still_prompt=prompt,
        )
        manifest = _make_manifest(shot)
        composed = prompts.compose_still_prompt(
            manifest,
            shot,
            plate_attached=True,
            reference_notation="prose",
            bound_references=["reference_image", "set_image"],
        )
        assert "lengthwise depth axis" in composed


@pytest.mark.parametrize(
    "still_prompt",
    [
        "Medium shot of the singer at eye level beside street-level shopfronts at dusk.",
        "Eye-level medium shot, singer in knee-height boots by a table-height counter.",
        "Eye-level portrait, she leans on a waist-height railing.",
        "Eye-level shot of a seated-height bench in the park.",
        "Eye-level close-up with low wide portrait lighting.",
    ],
)
def test_non_eye_level_detector_ignores_set_dressing_height_modifiers(still_prompt: str) -> None:
    assert not prompts.has_non_eye_level_angle("", still_prompt)


@pytest.mark.parametrize(
    "still_prompt",
    [
        "Camera at knee height looking along the wet street toward the singer.",
        "Shot from waist height across the crowded bar.",
        "Street-level wide view of the singer under neon signs.",
    ],
)
def test_non_eye_level_detector_keeps_camera_anchored_height_cues(still_prompt: str) -> None:
    assert prompts.has_non_eye_level_angle("", still_prompt)
